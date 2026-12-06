"""The attention kernels Direct3D-V3's layers call, and the only module that names flash-attn.

q, k and v are fp16 or bf16, laid out [tokens, heads, head_dim] as flash-attn's packed functions take them. A caller
on a card without flash-attn's kernels assigns its own functions of the same signatures to this module's names
before the first forward: the layers look them up here at every call."""


def _flash():
    import flash_attn

    return flash_attn


def cross(q, kv, cu_seqlens_q, cu_seqlens_kv, max_q, max_kv):
    """q [Nq, H, D] against kv [Nkv, 2, H, D], sequences cut by the cumulative lengths -> [Nq, H, D]."""
    return _flash().flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_kv, max_q, max_kv)


def windows(qkv):
    """Self-attention within equal windows: qkv [B, N, 3, H, D] -> [B, N, H, D]."""
    return _flash().flash_attn_qkvpacked_func(qkv)


def windows_varlen(qkv, cu_seqlens, max_len):
    """Self-attention within windows of any length: qkv [M, 3, H, D], cut by the cumulative lengths -> [M, H, D]."""
    return _flash().flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_len)
