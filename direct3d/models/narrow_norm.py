"""The decoder's per-pixel layer norms (8 channels) as one Triton kernel with the bits of PyTorch's CUDA layer norm.

PyTorch gives every row its own block of 128 threads; for a row of 8 two of them hold values (4 each, a Welford update
over them), and the warp combines the two. At the 1536 stage the decoder normalises some 28 M such rows five times a
forward, ~0.2 s each. This kernel does the same arithmetic one row per lane: the same updates with nvcc's fused
multiply-adds written out, rsqrt.approx as c10's rsqrt, reading the fp16 rows and writing fp16 as the model's
LayerNorm casts them (~40 times faster). It checks itself against F.layer_norm on each card once and stands aside where
the bits differ or Triton cannot run there.

    layer_norm(norm, x)     norm(x) for the model's LayerNorm `norm`
"""

import torch
import torch.nn.functional as F

WIDTH = 8
BLOCK = 256
_checked: dict = {}         # device index -> whether the kernel gives F.layer_norm's bits there
_kernel = None


def layer_norm(norm, x):
    """norm(x), x [..., 8] fp16 contiguous on the card, through the kernel where it has passed its check."""
    if (x.dtype != torch.float16 or not x.is_cuda or tuple(norm.normalized_shape) != (WIDTH,)
            or not x.is_contiguous() or not _usable(x.device)):
        return norm(x)
    return _run(x, norm.weight, norm.bias, norm.eps)


def _run(x, weight, bias, eps):
    y = torch.empty_like(x)
    rows = x.numel() // WIDTH
    affine = weight is not None
    _kernel[((rows + BLOCK - 1) // BLOCK,)](x, weight if affine else x, bias if affine else x, y, rows, eps, affine,
                                            BLOCK=BLOCK, enable_fp_fusion=False)
    return y


def _reference(x, weight, bias, eps):
    return F.layer_norm(x.float(), (WIDTH,), None if weight is None else weight.float(),
                        None if bias is None else bias.float(), eps).type_as(x)


def _usable(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _checked:
        try:
            _build()
            g = torch.Generator(device=device).manual_seed(0)
            rows = 1 << 18
            x = (torch.randn(rows, WIDTH, device=device, generator=g) * 30
                 * torch.rand(rows, 1, device=device, generator=g).pow(4)
                 + torch.randn(rows, 1, device=device, generator=g) * 4).half()
            w = (torch.randn(WIDTH, device=device, generator=g) * 0.5 + 1).half()
            b = (torch.randn(WIDTH, device=device, generator=g) * 0.2).half()
            _checked[index] = all(torch.equal(_run(x, *wb, 1e-6), _reference(x, *wb, 1e-6))
                                  for wb in ((w, b), (None, None)))
        except Exception:       # noqa: BLE001 - no Triton, no compiler, an old card: PyTorch's kernel
            _checked[index] = False
    return _checked[index]


def _build():
    global _kernel
    if _kernel is not None:
        return
    import triton
    import triton.language as tl

    @triton.jit
    def rsqrt(x):
        return tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True,
                                         pack=1)

    @triton.jit
    def welford(v, mean, m2, r):
        # cuWelfordOnlineSum: r = 1 / count
        delta = v - mean
        new = tl.fma(delta, r, mean)
        return new, tl.fma(delta, v - new, m2)

    @triton.jit
    def store(out, j: tl.constexpr, x, mean, rstd, w_ptr, b_ptr, mask, AFFINE: tl.constexpr):
        n = rstd * (x - mean)
        if AFFINE:
            n = tl.fma(tl.load(w_ptr + j).to(tl.float32), n, tl.load(b_ptr + j).to(tl.float32))
        tl.store(out + j, n.to(tl.float16), mask=mask)

    @triton.jit
    def norm8(x_ptr, w_ptr, b_ptr, y_ptr, rows, eps, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = r < rows
        at = r.to(tl.int64) * 8
        x0 = tl.load(x_ptr + at + 0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + at + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + at + 2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + at + 3, mask=mask, other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + at + 4, mask=mask, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + at + 5, mask=mask, other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + at + 6, mask=mask, other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + at + 7, mask=mask, other=0.0).to(tl.float32)
        zero = tl.zeros_like(x0)
        # PyTorch's thread 0 takes values 0..3, thread 1 values 4..7; 1/3 as fp32 rounds it
        a, sa = welford(x0, zero, zero, 1.0)
        a, sa = welford(x1, a, sa, 0.5)
        a, sa = welford(x2, a, sa, 0.3333333432674408)
        a, sa = welford(x3, a, sa, 0.25)
        b, sb = welford(x4, zero, zero, 1.0)
        b, sb = welford(x5, b, sb, 0.5)
        b, sb = welford(x6, b, sb, 0.3333333432674408)
        b, sb = welford(x7, b, sb, 0.25)
        # cuWelfordCombine of two counts of 4 (the warp's other lanes hold none and change nothing)
        delta = a - b
        mean = 0.5 * b + 0.5 * a
        m2 = (sb + sa) + delta * delta * 4.0 * 0.5
        rstd = rsqrt(m2 / 8.0 + eps)
        out = y_ptr + at
        store(out, 0, x0, mean, rstd, w_ptr, b_ptr, mask, AFFINE)
        store(out, 1, x1, mean, rstd, w_ptr, b_ptr, mask, AFFINE)
        store(out, 2, x2, mean, rstd, w_ptr, b_ptr, mask, AFFINE)
        store(out, 3, x3, mean, rstd, w_ptr, b_ptr, mask, AFFINE)
        store(out, 4, x4, mean, rstd, w_ptr, b_ptr, mask, AFFINE)
        store(out, 5, x5, mean, rstd, w_ptr, b_ptr, mask, AFFINE)
        store(out, 6, x6, mean, rstd, w_ptr, b_ptr, mask, AFFINE)
        store(out, 7, x7, mean, rstd, w_ptr, b_ptr, mask, AFFINE)

    _kernel = norm8
