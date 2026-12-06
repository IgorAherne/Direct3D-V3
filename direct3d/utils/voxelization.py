from itertools import product

import torch

# Candidate voxels tested at once; bounds the voxelizer's transient memory (about 450 bytes each).
_CANDIDATES_PER_PASS = 1 << 20


def _cross(a, b):
    return torch.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), dim=-1)


def _triangles_hit_cubes(tri, centers, half):
    """The separating-axis test of the reference CUDA voxelizer: triangle [M, 3, 3] against the cube of half side
    `half` about each centre [M, 3]. True where they overlap (touching counts)."""
    tv = tri - centers[:, None, :]
    e = torch.stack((tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 1], tv[:, 0] - tv[:, 2]), dim=1)       # [M, 3, 3]
    zero = torch.zeros_like(e[..., 0])
    axes = [_cross(e[:, 0], e[:, 1])[:, None]]
    axes.append(torch.stack((zero, -e[..., 2], e[..., 1]), dim=-1))     # x cross edges
    axes.append(torch.stack((e[..., 2], zero, -e[..., 0]), dim=-1))     # y cross edges
    axes.append(torch.stack((-e[..., 1], e[..., 0], zero), dim=-1))     # z cross edges
    axes = torch.cat(axes, dim=1)                                        # [M, 10, 3]
    a, t = axes[:, :, None, :], tv[:, None, :, :]
    proj = a[..., 0] * t[..., 0] + a[..., 1] * t[..., 1] + a[..., 2] * t[..., 2]     # [M, 10, 3], no GEMM
    r = half * axes[..., 0].abs() + half * axes[..., 1].abs() + half * axes[..., 2].abs()
    hit = (proj.amin(-1) <= r) & (proj.amax(-1) >= -r)
    hit |= (axes == 0).all(-1)                                           # a zero axis separates nothing
    box = (tv.amin(1) <= half) & (tv.amax(1) >= -half)                   # the three cube axes
    return hit.all(1) & box.all(1)


def voxelize(vertices, faces, dim, patch_size):
    """The occupied patches of the voxels the surface crosses, each voxel dilated by one along +x, +y, +z, as
    [N, 4] (batch 0, patch x, y, z) in the reference's order. Same rule as upstream's CUDA voxelizer (a voxel is
    marked when its cube overlaps a triangle), done sparsely: no dense dim**3 grid is ever made."""
    device = vertices.device
    vertices = vertices.to(torch.float32).contiguous() * 0.5
    faces = faces.to(device=device, dtype=torch.long)
    half = torch.tensor(0.5, dtype=torch.float32) / (dim - 1)
    grid = dim // patch_size
    occupied = torch.zeros(grid**3, device=device, dtype=torch.bool)
    tri = vertices[faces]                                                # [F, 3, 3]
    g = (tri + 0.5) * (dim - 1)
    lo = torch.ceil(g.amin(1) - 1 - 1e-5).clamp_(0, dim - 1).long()      # cube i touches [i, i + 1]
    hi = torch.floor(g.amax(1) + 1e-5).clamp_(0, dim - 1).long()
    size = (hi - lo + 1).clamp_min_(0)
    count = size.prod(1)
    ends = count.cumsum(0)
    start_tri = 0
    while start_tri < len(faces):
        base = ends[start_tri - 1] if start_tri else ends.new_zeros(())
        stop = int(torch.searchsorted(ends, base + _CANDIDATES_PER_PASS, right=True))
        stop = max(stop, start_tri + 1)
        part = slice(start_tri, stop)
        n = count[part]
        owner = torch.repeat_interleave(torch.arange(start_tri, stop, device=device), n)
        if len(owner):
            local = torch.arange(len(owner), device=device) + base - torch.repeat_interleave(ends[part] - n, n)
            sy, sz = size[owner, 1], size[owner, 2]
            ijk = torch.stack((local // (sy * sz), local // sz % sy, local % sz), 1) + lo[owner]
            corner = ((ijk.float() / (dim - 1)).double() - 0.5).float()     # the reference's rounding
            hit = _triangles_hit_cubes(tri[owner], corner + half, half)
            points = ijk[hit]
            p_lo = points // patch_size
            p_hi = (points + 1).clamp_max_(dim - 1) // patch_size
            for x, y, z in product((p_lo, p_hi), repeat=3):
                occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
        start_tri = stop
    coords = occupied.reshape(grid, grid, grid).nonzero()
    return torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)


def mesh_patches(vertices, faces, resolution, patch_size, max_tokens, *, shrink=True):
    """The stage's tokens and the frame they were made in: grid points (in [-0.5, 0.5], as marching cubes returns
    them) = (vertices - center) * factor. Upstream shrinks the mesh by 1 % at a time until max_tokens is met;
    `shrink=False` raises instead (the picture is not shrunk with it, so they stop matching)."""
    low, high = vertices.amin(dim=0), vertices.amax(dim=0)
    extent = (high - low).max()
    if extent <= 0:
        raise ValueError("The coarse mesh has zero extent.")
    center = (low + high) / 2
    centered = (vertices - center) * (1.9 / extent)
    scale = 1.0
    while True:
        coords = voxelize(centered * scale, faces, dim=resolution, patch_size=patch_size)
        if not len(coords):
            raise ValueError(f"No occupied patches at resolution {resolution}.")
        if len(coords) <= max_tokens:
            return coords, (center, 0.95 * scale / extent)
        if not shrink:
            raise ValueError(f"At resolution {resolution} the mesh needs {len(coords)} tokens (max_tokens {max_tokens}).")
        # Once the centered mesh fits inside the central voxel, further scaling cannot free patches.
        if scale < 1 / (resolution - 1):
            raise ValueError(f"At resolution {resolution} the mesh needs at least {len(coords)} tokens.")
        scale *= 0.99
