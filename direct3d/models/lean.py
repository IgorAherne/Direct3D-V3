"""The denoiser's forward for one sequence in a fraction of the card's memory, with the same bits as the plain one at
the same row blocks.

Every GEMM runs on the same rows as in a forward of `rows`-token blocks (the decoder's per-patch layers on 1024-token
blocks, its final layer on max(1024, rows // 4)), so every value is rounded as there. What changes is what stays alive:

- the token table is updated in place, block after block; no block keeps its input, output or normed copy whole;
- the attention's projections are made block by block straight into the two packed tables of its halves (regular
  and shifted windows), and its outputs stay in window order until the block that needs them gathers its rows;
- the eight skips wait in `host` (page-locked RAM) and come back block by block; the decoder's per-pixel state
  between its two layers waits there too (the skips are spent by then), and its input is made again where needed.

Work the plain forward repeats is done once, with the same bits: the cross-attention's keys and values of the picture
context once a block (not once a row block), and none at all for the sampler's unconditional branch, whose context
of zeros makes the cross-attention a constant (`_cross`).

At its peak (the attention's projections) the card holds the token table and both halves' tables: about 13 KiB a
token beside the sampler's own [N, 512] tables and a few hundred MiB of row-block temporaries, against the plain
forward's ~30 KiB.
"""

import torch

from .sparse_atten import (calc_window_partition, sparse_scaled_dot_product_attention,
                           sparse_windowed_scaled_dot_product_self_attention)

DECODER_ROWS = 1024         # the decoder's per-patch blocks (PixelAttentionBlock's chunk_size)
ROW_WISE_ROWS = 4096        # rows a time through the attention's rotary embedding and norms (no GEMM: any count)


def host_bytes(config, tokens):
    """Bytes of page-locked RAM the forward needs for `tokens` tokens: the eight skips, later the decoder's state
    (fp16). `config`: the denoiser's (SparseDiT's arguments)."""
    skips = config["depth"] // 2 * tokens * config["hidden_size"]
    decoder = tokens * config["patch_size"] ** 3 * config["decoder_hidden_size"]
    return 2 * max(skips, decoder)


def forward(model, x, index, t, cond, rows, host=None):
    """SparseDiT.forward for one sequence (layout [slice(0, N)]): x [N, patch^3] -> sdf [N, patch^3], clamped.
    `host`: a page-locked uint8 tensor of at least host_bytes(config, N) bytes, or None to keep it all on the card."""
    n_tokens = len(x)
    dtype, device = cond.dtype, x.device
    c = model.t_embedder(t.to(dtype) * model.time_factor)
    s = model.x_embedder(x.to(dtype))
    windows = (calc_window_partition(index, model.window_size, 0),
               calc_window_partition(index, model.window_size, model.shift_window))
    half = model.depth // 2
    width, kept = s.shape[-1], s.dtype         # (`dtype` is the inputs' cast; autocast makes the tables fp16)
    # The sampler's unconditional branch, a context of zeros: values without a bias are zeros, so the cross-attention
    # gives out_proj's answer to zeros (`_cross`). One sync, at the start where the window partitions sync anyway.
    zeros = all(block.attn2.to_v.bias is None for block in model.blocks) and not bool(cond.any())
    if host is not None:
        skips = host[:2 * half * n_tokens * width].view(kept).view(half, n_tokens, width)
    else:
        skips = torch.empty((half, n_tokens, width), dtype=kept, device=device)
    for layer, block in enumerate(model.blocks):
        skip = skips[model.depth - 1 - layer] if layer > half else None
        _block(block, s, c, None if zeros else cond, index, skip, windows, model.window_size, rows)
        if layer < half:
            skips[layer].copy_(s, non_blocking=True)     # queued before the next block overwrites `s`
    del skips
    channels = model.decoder.model_channels
    if host is not None:
        state = host[:2 * n_tokens * model.patch_size**3 * channels].view(kept).view(n_tokens, -1, channels)
    else:
        state = torch.empty((n_tokens, model.patch_size**3, channels), dtype=kept, device=device)
    sdf = _decoder(model.decoder, x, dtype, s, index, windows, model.window_size, rows, state)
    sdf = sdf.squeeze(-1).clamp(-1.0, 1.0)
    if host is not None:
        torch.cuda.current_stream(device).synchronize()     # the next forward writes `host` again
    return sdf


def _parts(start, stop, size):
    return [slice(at, min(at + size, stop)) for at in range(start, stop, size)]


def _block(block, s, c, text, index, skip, windows, window_size, rows):
    """SparseDiTBlock.forward on the token table `s` [N, width], in place."""
    n_tokens = len(s)
    if block.skip_linear is not None:
        for part in _parts(0, n_tokens, rows):
            s[part] = block.skip_norm(block.skip_linear(torch.cat([skip[part].to(s.device, non_blocking=True),
                                                                   s[part]], dim=-1)))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        block.adaLN_modulation(c).squeeze(1).chunk(6, dim=1)
    )
    halves = _attention(block.attn1, lambda part: block.norm1(s[part]) * (1 + scale_msa[0:1]) + shift_msa[0:1],
                        n_tokens, index, windows, window_size, rows)
    context = None if text is None else _context(block.attn2, text)
    for part in _parts(0, n_tokens, rows):
        y = s[part] + _attended(block.attn1, halves, windows, part) * gate_msa[0:1]
        y = y + _cross(block.attn2, block.norm2(y), context)
        m = block.norm3(y) * (1 + scale_mlp[0:1]) + shift_mlp[0:1]
        s[part] = y + _mlp(block.mlp, m) * gate_mlp[0:1]


def _context(attn, text):
    """The cross-attention's keys and values of the picture context `text` [1, T, C], [1, T, 2, heads, head_dim]:
    made once a block, where CrossAttention.forward makes them again for every row block."""
    k = attn.k_norm(attn.to_k(text).unflatten(-1, (attn.num_heads, attn.head_dim)))
    v = attn.to_v(text).unflatten(-1, (attn.num_heads, attn.head_dim))
    return torch.stack([k, v], dim=-3)


def _cross(attn, x, context):
    """CrossAttention.forward on the rows `x` against `context` (_context's), or against a context of zeros (None):
    its values are zeros, so is what it attends to, and out_proj answers zeros."""
    if context is None:
        return attn.out_proj(x.new_zeros((1, x.shape[-1])))
    q = attn.q_norm(attn.to_q(x).reshape(len(x), attn.num_heads, attn.head_dim))
    attended = sparse_scaled_dot_product_attention(q, context, [slice(0, len(x))])
    return attn.out_proj(attended.reshape(len(x), -1))


def _mlp(mlp, x):
    """MLP.forward with its GELU in place (the same values, one [rows, 4 x width] table fewer)."""
    hidden = mlp.fc1(x)
    torch.ops.aten.gelu_(hidden, approximate=mlp.gelu.approximate)
    return mlp.fc2(hidden)


def _attention(attn, inputs, n_tokens, index, windows, window_size, rows):
    """Attention.forward up to its out_proj, the input made a row block at a time by `inputs(part)`: the two halves'
    outputs [N, heads / 2, head_dim], each in its own windows' order."""
    half = attn.num_heads // 2
    tables = [None, None]
    for part in _parts(0, n_tokens, rows):
        h = inputs(part)
        q = attn.to_q(h).unflatten(-1, (attn.num_heads, -1))
        k = attn.to_k(h).unflatten(-1, (attn.num_heads, -1))
        v = attn.to_v(h).unflatten(-1, (attn.num_heads, -1))
        del h
        for sub in _parts(part.start, part.stop, ROW_WISE_ROWS):    # rope and norms: fp32 copies, row by row
            at = slice(sub.start - part.start, sub.stop - part.start)
            q_sub, k_sub = attn.rope(q[at], k[at], index[sub, 1:])
            q_sub, k_sub = attn.q_norm(q_sub), attn.k_norm(k_sub)
            for i, heads in enumerate((slice(0, half), slice(half, None))):
                if tables[i] is None:
                    tables[i] = q.new_empty((n_tokens, 3, half, q.shape[-1]))
                tables[i][windows[i][1][sub]] = torch.stack((q_sub[:, heads], k_sub[:, heads], v[at, heads]), dim=1)
            del q_sub, k_sub
        del q, k, v
    outputs = []
    for i in range(2):
        table, tables[i] = tables[i], None
        outputs.append(sparse_windowed_scaled_dot_product_self_attention(
            table, window_size, windows[i], presorted=True, restore_order=False))
        del table
    return outputs


def _attended(attn, halves, windows, part):
    """The attention's output rows `part` (token order): both halves gathered, joined and projected."""
    joined = torch.cat([halves[0][windows[0][1][part]], halves[1][windows[1][1][part]]], dim=1)
    return attn.out_proj(joined.reshape(len(joined), -1))


def _decoder(decoder, x, dtype, y, index, windows, window_size, rows, state):
    """PixelAttentionDecoder.forward: x [N, patch^3] (the latents, cast to `dtype` as they are read), y [N, z] ->
    [N, patch^3, 1]. Its first layer's input is made again from x where it is read; its output waits in `state`
    [N, patch^3, C] for the second layer, whose output goes through the final layer as it comes."""
    n_tokens = len(x)
    first, second = decoder.res_blocks

    def given(part):
        return decoder.input_proj(x[part].to(dtype).unsqueeze(-1))

    def kept(part):
        return state[part].to(y.device, non_blocking=True)

    def keep(part, value):
        state[part].copy_(value, non_blocking=True)

    final_rows = max(DECODER_ROWS, rows // 4)
    out = None
    group = None

    def finish(part, value):
        nonlocal out, group
        at = part.start % final_rows
        if group is None or at == 0:
            group = value.new_empty((min(final_rows, n_tokens - part.start), *value.shape[1:]))
        group[at:at + len(value)] = value
        if at + len(value) == len(group):
            result = decoder.final_layer(group)
            if out is None:
                out = result.new_empty((n_tokens, *result.shape[1:]))
            begin = part.start - at
            out[begin:begin + len(group)] = result
            group = None

    _pixel_block(first, given, keep, y, index, windows, window_size, rows)
    _pixel_block(second, kept, finish, y, index, windows, window_size, rows)
    return out


def _pixel_block(block, read, write, y, index, windows, window_size, rows):
    """PixelAttentionBlock.forward with its per-pixel state read by `read(part)` and handed to `write(part, value)`."""
    n_tokens = len(y)
    patches = block.patch_size**3

    def compact(part):
        table = None
        for sub in _parts(part.start, part.stop, DECODER_ROWS):
            scale_shift = block.adaLN_modulation(y[sub]).reshape(-1, patches, 6, block.channels)
            shift, scale = scale_shift[:, :, 0], scale_shift[:, :, 1]
            normalized = (1 + scale) * block.norm1(read(sub)) + shift
            rows_out = block.compact_proj(normalized.flatten(1))
            if table is None:
                table = rows_out.new_empty((part.stop - part.start, rows_out.shape[-1]))
            table[sub.start - part.start:sub.stop - part.start] = rows_out
        return table

    halves = _attention(block.attn1, compact, n_tokens, index, windows, window_size, rows)
    for part in _parts(0, n_tokens, rows):
        attended = _attended(block.attn1, halves, windows, part)
        for sub in _parts(part.start, part.stop, DECODER_ROWS):
            modulation = block.adaLN_modulation(y[sub]).reshape(-1, patches, 6, block.channels)
            gate, shift, scale, mlp_gate = modulation[:, :, 2:].unbind(dim=2)
            unprojected = block.compact_unproj(attended[sub.start - part.start:sub.stop - part.start])
            residual = read(sub) + gate * unprojected.reshape(-1, patches, block.channels)
            write(sub, residual + mlp_gate * block.mlp((1 + scale) * block.norm2(residual) + shift))
