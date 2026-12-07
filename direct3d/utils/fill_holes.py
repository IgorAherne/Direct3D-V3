import numpy as np
import torch

from .unique import unique as unique_values


SIDES = ((0, 1), (1, 2), (2, 0))


def _edges(faces, index):
    """The directed edges `index` of the faces' edge list (every face's side [0, 1], then [1, 2], then [2, 0]) [K, 2],
    made from the faces where they are needed: the whole list is never held."""
    face, side = index % len(faces), index // len(faces)
    starts, ends = faces.new_tensor([a for a, _ in SIDES]), faces.new_tensor([b for _, b in SIDES])
    return torch.stack((faces[face, starts[side]], faces[face, ends[side]]), dim=1)


def _group_edges(faces, num_vertices):
    # Group the undirected keys of the directed edges (in _edges' order; the winding is read there).
    count = len(faces)
    keys = torch.empty(3 * count, dtype=faces.dtype, device=faces.device)
    for side, (a, b) in enumerate(SIDES):
        keys[side * count:(side + 1) * count] = (torch.minimum(faces[:, a], faces[:, b]) * num_vertices
                                                 + torch.maximum(faces[:, a], faces[:, b]))
    unique, inverse, counts = unique_values(keys, return_counts=True)
    del keys
    first = torch.full_like(unique, 3 * count)
    first.scatter_reduce_(0, inverse, torch.arange(3 * count, device=faces.device), reduce="amin")
    return unique, counts, first


def fill_holes_torch(vertices, faces):
    num_vertices = len(vertices)
    unique, counts, first = _group_edges(faces, num_vertices)
    face_ids = first[counts == 1] % len(faces)
    ids, number = torch.unique(face_ids, return_counts=True)
    keep = torch.ones(len(faces), device=faces.device, dtype=torch.bool)
    keep[ids[number == 2]] = False
    # Edges were concatenated by side, so the owning face is the index modulo face count.
    keep[first[counts > 2] % len(faces)] = False
    del face_ids, ids, number
    if not keep.all():
        faces = faces[keep]
        if not len(faces):
            return faces
        del unique, counts, first, keep         # (the regrouping's own tables take their place)
        unique, counts, first = _group_edges(faces, num_vertices)

    boundary = first[counts == 1]
    if not len(boundary):
        return faces
    _, inverse, counts = torch.unique(boundary % len(faces), return_inverse=True, return_counts=True)
    boundary_edges = _edges(faces, boundary[counts[inverse] < 3])[:, [1, 0]]
    if not len(boundary_edges):
        return faces
    unique_edges = torch.stack((unique // num_vertices, unique % num_vertices), dim=1)
    filled = _fill_loops(vertices.float().cpu(), boundary_edges.int().cpu(), unique_edges.int().cpu())
    return torch.cat((faces, filled.to(device=faces.device, dtype=faces.dtype))) if filled.numel() else faces


def _boundary_loops(boundary_edges):
    """The reference's build_boundary_loops1 (third_party/fill_holes/src/fillhole.cpp), step for step."""
    edge_map = {}
    edge_stat = {}
    for v0, v1 in boundary_edges.tolist():
        edge_map.setdefault(v0, []).append(v1)
        edge_stat[v0] = 0
        edge_stat[v1] = 0
    visited = set()
    loops = []
    for start in sorted(edge_map):
        if start in visited:
            continue
        loop = [start]
        seen = {start}
        visited.add(start)
        curr, prev, next_v = start, -1, -1
        while True:
            neighbors = edge_map.get(curr, ())
            if not neighbors:
                break
            if len(neighbors) == 1 or prev == -1:
                next_v = neighbors[0]
            else:
                next_v = neighbors[edge_stat.get(curr, 0) % 2]
            if next_v == -1 or next_v in seen:
                break
            loop.append(next_v)
            seen.add(next_v)
            prev, curr = curr, next_v
        if next_v != loop[0]:
            edge_stat[next_v] = edge_stat.get(next_v, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                edge_stat[v] += 1
                visited.add(v)
            loops.append(loop)
    return loops


def _ear_clip(loop, vertices, edge_keys, num_vertices):
    """The reference's ear_clipping_batch_kernel for one loop: clip the vertex of the smallest interior angle (by
    the loop's own normal), +10 where the ear's new edge already exists in the mesh."""
    loop = np.asarray(loop, dtype=np.int64)
    p = vertices[loop]
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(0)
    normal = normal / (np.sqrt((normal * normal).sum()) + np.float32(1e-12))
    out = []
    while len(loop) > 2:
        prev, nxt = np.roll(loop, 1), np.roll(loop, -1)
        a, b, c = vertices[prev], vertices[loop], vertices[nxt]
        v1, v2 = b - a, c - b
        l1 = np.sqrt((v1 * v1).sum(1)) + np.float32(1e-8)
        l2 = np.sqrt((v2 * v2).sum(1)) + np.float32(1e-8)
        cos = np.clip(-(v1 * v2).sum(1) / (l1 * l2), -1.0, 1.0)
        theta = np.arccos(cos)
        reflex = (np.cross(v1, v2) * normal).sum(1) < 0
        theta = np.where(reflex, np.float32(2 * np.pi) - theta, theta)
        keys = np.minimum(prev, nxt) * num_vertices + np.maximum(prev, nxt)
        pos = np.searchsorted(edge_keys, keys).clip(max=len(edge_keys) - 1)
        theta = theta + np.float32(10.0) * (edge_keys[pos] == keys)
        i = int(np.argmin(theta))
        out.append((prev[i], loop[i], nxt[i]))
        loop = np.delete(loop, i)
    return out


def _fill_loops(vertices, boundary_edges, unique_edges):
    loops = _boundary_loops(boundary_edges)
    if not loops:
        return torch.empty((0, 3), dtype=torch.int32)
    vertices = vertices.float().numpy()                   # float32, as the reference kernel computes
    edges = unique_edges.long().numpy()
    n = len(vertices)
    edge_keys = np.sort(edges.min(1) * n + edges.max(1))
    tris = [t for loop in loops for t in _ear_clip(loop, vertices, edge_keys, n)]
    return torch.tensor(tris, dtype=torch.int32).reshape(-1, 3)
