import torch

KEYS_PER_BLOCK = 1 << 23        # keys a block of unique() sorts at a time


def unique(keys, *, return_counts=False):
    """torch.unique(keys, sorted=True, return_inverse=True[, return_counts]) of a 1-D integer tensor, done over ranges
    of the values a block at a time: the same uniques, inverse and counts, without one sort's temporary tables for
    all the keys at once."""
    blocks = -(-len(keys) // KEYS_PER_BLOCK)
    if blocks <= 1:
        return torch.unique(keys, return_inverse=True, return_counts=return_counts)
    low, high = int(keys.min()), int(keys.max()) + 1
    step = -(-(high - low) // blocks)
    inverse = torch.empty_like(keys)
    uniques, counts = [], []
    for start in range(low, high, step):
        where = ((keys >= start) & (keys < start + step)).nonzero().squeeze(1)
        found = torch.unique(keys[where], return_inverse=True, return_counts=return_counts)
        inverse[where] = found[1] + sum(len(part) for part in uniques)
        uniques.append(found[0])
        if return_counts:
            counts.append(found[2])
        del where, found
    if return_counts:
        return torch.cat(uniques), inverse, torch.cat(counts)
    return torch.cat(uniques), inverse
