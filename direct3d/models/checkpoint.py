import torch
from safetensors import safe_open

from .sparse_dit import SparseDiT

# The int8 storage format of MostAadTech/Direct3D-V3-int8: each large linear weight as int8 `<name>.q8` [out, in]
# with one float32 scale `<name>.s` per 32 inputs [out, in / 32]; every other tensor fp16 under its own name.
W8G32 = "direct3d-v3-w8g32"


def dequantize_w8g32(q, s, dtype):
    out_f, in_f = q.shape
    w = q.float().view(out_f, in_f // 32, 32) * s.float().view(out_f, in_f // 32, 1)
    return w.view(out_f, in_f).to(dtype)


def load_denoiser(path, config, dtype, *, allow_wrapped=False, device="cpu"):
    """The stage's SparseDiT in `dtype` on `device`, read tensor by tensor (an fp32 or w8g32 file never sits in
    RAM whole)."""
    with torch.device("meta"):
        model = SparseDiT(**config)
    keys = model.state_dict().keys()
    with safe_open(path, framework="pt", device="cpu") as archive:
        compressed = (archive.metadata() or {}).get("format") == W8G32
        raw = set(archive.keys())
        names = ({k[:-3] for k in raw if k.endswith(".q8")} | {k for k in raw if not k.endswith((".q8", ".s"))}
                 if compressed else raw)
        prefix = ""
        if names != keys:
            prefixes = ("", "model.", "model.model.") if allow_wrapped else ()
            for candidate in prefixes:
                if all(candidate + key in names for key in keys):
                    prefix = candidate
                    break
            else:
                raise ValueError(f"Checkpoint {path} does not match the configured SparseDiT parameters.")
        tensors = {}
        for key in keys:
            name = prefix + key
            if compressed and name + ".q8" in raw:
                q, s = archive.get_tensor(name + ".q8").to(device), archive.get_tensor(name + ".s").to(device)
                tensors[key] = dequantize_w8g32(q, s, dtype)
                del q, s
            else:
                # cast before the copy: no fp32 blocks on the card to fragment its pool
                tensors[key] = archive.get_tensor(name).to(dtype).to(device)
    model.load_state_dict(tensors, assign=True, strict=True)
    return model.eval()
