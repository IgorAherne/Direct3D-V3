import base64
import warnings

import numpy as np
import torch

from .fill_holes import fill_holes_torch
from .mc_cases import CASESCLASSIC
from .unique import unique as unique_values

CELLS_PER_BLOCK = 1 << 20       # surface cells turned into edge keys at a time
SAMPLES_PER_SORT = 1 << 22      # samples sorted at a time (whole x slabs)


def surface_cells(keys, sdf, resolution):
    # A cell is eligible only if all eight sparse samples exist and their signs differ.
    # Keep the classic marching cubes corner order when assembling the edge table.
    r = resolution
    offsets = keys.new_tensor([0, 1, r + 1, r, r * r, r * r + 1, r * r + r + 1, r * r + r])
    bits = 2 ** torch.arange(8, device=keys.device)
    cells, cases = [], []
    for origins in keys.split(131072):
        neighbors = origins[:, None] + offsets
        index = torch.searchsorted(keys, neighbors).clamp_max_(len(keys) - 1)
        case = ((sdf[index] < 0).long() * bits).sum(1)
        active = (case != 0) & (case != 255) & (keys[index] == neighbors).all(1)
        cells.append(index[active])
        cases.append(case[active])
    return torch.cat(cells), torch.cat(cases)


def get_mesh(sparse_sdf, keys, voxel_size, card=None):
    """The surface's vertices (on `card`, else where the tables are) and faces (where the tables are). The tables go
    where `keys` and `sparse_sdf` are; the vertices' arithmetic is done on `card` whatever they are, so the answer has
    the same bits wherever the tables were. Every table is let go as soon as it is spent."""
    cubes, case_ids = surface_cells(keys, sparse_sdf, voxel_size)
    device = keys.device
    if not len(cubes):
        raise ValueError("No surface crosses the requested marching cubes threshold.")
    shape, encoded = CASESCLASSIC
    table = np.frombuffer(base64.b64decode(encoded), dtype=np.int8).reshape(shape).copy()
    table = torch.from_numpy(table).to(device)
    edges = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]],
        device=device,
    )
    # Pack each undirected sample pair into one integer to deduplicate shared edges (cells a block at a time: the
    # same keys in the same order as all cells at once).
    n = len(keys)
    pair_keys = []
    for start in range(0, len(cubes), CELLS_PER_BLOCK):
        rows = table[case_ids[start:start + CELLS_PER_BLOCK]]
        owners, slots = (rows >= 0).nonzero(as_tuple=True)
        ends = cubes[start:start + CELLS_PER_BLOCK][owners[:, None], edges[rows[owners, slots].long()]]
        pair_keys.append(ends.amin(1) * n + ends.amax(1))
        del rows, owners, slots, ends
    del cubes, case_ids
    pair_keys = torch.cat(pair_keys)
    unique, faces = unique_values(pair_keys)
    del pair_keys
    a, b = unique // n, unique % n

    card = device if card is None else card

    def positions(indices):
        k = keys[indices]
        return torch.stack((k // voxel_size**2, k // voxel_size % voxel_size, k % voxel_size), 1).float().to(card)

    at_a, at_b = sparse_sdf[a].to(card), sparse_sdf[b].to(card)
    t = at_a / (at_a - at_b)
    vertices = torch.lerp(positions(a), positions(b), t[:, None])
    return vertices / (voxel_size - 1) - 0.5, faces.reshape(-1, 3)


def _sorted_samples(keys, valid, slab):
    """keys[valid] sorted, and where each came from. With the tokens in rising x patch (`slab`, as the voxelizer makes
    them) the samples of a run of tokens in the same x patch lie in an x slab of their own, so the slabs are sorted a
    few at a time: the same result as one sort of all (the keys are distinct), without its temporary tables."""
    keys = keys[valid]
    if len(slab) < 2 or not bool((slab[1:] >= slab[:-1]).all()):
        return keys.sort()
    ends = valid.sum(1).cumsum(0)
    firsts = torch.nonzero(slab[1:] != slab[:-1]).flatten() + 1
    bounds = [0, *ends[firsts - 1].tolist(), len(keys)]
    sorted_keys, order = torch.empty_like(keys), torch.empty_like(keys)
    start = 0
    for stop in bounds[1:]:
        if stop - start < SAMPLES_PER_SORT and stop != len(keys):
            continue
        sorted_keys[start:stop], part = keys[start:stop].sort()
        order[start:stop] = part + start
        start = stop
    return sorted_keys, order


def sparse_mc_infer(latent_sdf, latent_index, voxel_size, patch_size, mc_threshold, tables=None):
    """The surface of the sparse field: vertices [V, 3] and faces [F, 3] on the field's device. `tables`: a device for
    the integer tables (samples, cells, edges, the hole filling's), e.g. "cpu" where the card has no room for them,
    which go with the face count: the same surface, bit for bit."""
    if len(latent_index) == 0:
        raise ValueError("The sparse SDF is empty.")
    card = latent_sdf.device
    if tables is not None:
        latent_sdf, latent_index = latent_sdf.to(tables), latent_index.to(tables)
    origins = latent_index.long() * patch_size
    i = torch.arange(patch_size**3, device=latent_sdf.device)
    offsets = (i // patch_size**2, i // patch_size % patch_size, i % patch_size)
    strides = (voxel_size**2, voxel_size, 1)
    base = sum(origins[:, axis] * stride for axis, stride in enumerate(strides))
    delta = sum(offset * stride for offset, stride in zip(offsets, strides))
    valid = torch.ones((len(origins), len(delta)), dtype=torch.bool, device=latent_sdf.device)
    for axis, offset in enumerate(offsets):
        coord = origins[:, axis, None] + offset
        valid &= (coord >= 0) & (coord < voxel_size - 1)
        del coord
    keys, order = _sorted_samples(base[:, None] + delta, valid, latent_index[:, 0])
    del base
    if not len(keys):
        raise ValueError("No SDF samples fall inside the voxel grid.")
    sdf = latent_sdf.reshape_as(valid)[valid][order] - mc_threshold
    del valid, order, latent_sdf         # (the caller may hand over its only reference to latent_sdf)
    vertices, faces = get_mesh(sdf, keys, voxel_size, card)
    del sdf, keys
    try:
        faces = fill_holes_torch(vertices, faces)
    except torch.OutOfMemoryError:
        raise                           # (the caller's to handle: a surface without its holes filled is another)
    except RuntimeError as error:
        warnings.warn(f"Hole filling failed: {error}", RuntimeWarning, stacklevel=2)
    return vertices, faces.to(card)
