"""Convert the official AudioVAE checkpoint to normalized safetensors.

Weight normalization is folded into the convolution weights once, so the
native engine never runs PyTorch's weight_norm hooks. The source checkpoint is
only read; the derived file is written beside the model directory by default
as ``VoxCPM2-aila/vae_f32.safetensors``.
"""

import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True,
                        help="VoxCPM2 directory containing audiovae.pth")
    parser.add_argument("--output-dir", default="",
                        help="derived-weight directory (default: sibling VoxCPM2-aila)")
    args = parser.parse_args()
    model_dir = os.path.abspath(args.model_dir)
    src = os.path.join(model_dir, "audiovae.pth")
    dst_dir = os.path.abspath(args.output_dir) if args.output_dir else \
        os.path.join(os.path.dirname(model_dir), "VoxCPM2-aila")
    dst = os.path.join(dst_dir, "vae_f32.safetensors")
    if not os.path.isfile(src):
        raise SystemExit(f"missing source checkpoint: {src}")

    os.makedirs(dst_dir, exist_ok=True)
    t0 = time.perf_counter()
    loaded = torch.load(src, map_location="cpu", weights_only=True)
    state = loaded.get("state_dict", loaded)
    state = dict(state)
    for key in [k for k in state if k.endswith(".weight_g")]:
        prefix = key[:-len(".weight_g")]
        v_key = prefix + ".weight_v"
        v = state.pop(v_key)
        g = state.pop(key)
        state[prefix + ".weight"] = torch._weight_norm(v, g, 0).contiguous()
    out = {}
    for key, value in state.items():
        if key.endswith("sr_bin_boundaries"):
            continue
        if key.endswith(".alpha") and value.ndim == 3 and value.shape[0] == 1:
            value = value.reshape(-1).contiguous()
        else:
            value = value.contiguous()
        out[key] = value
    save_file(out, dst, metadata={"format": "pt", "source": "voxcpm-2.0.3 audiovae.pth"})
    manifest = {
        "source": src,
        "derived": dst,
        "tensor_count": len(out),
        "bytes": os.path.getsize(dst),
        "seconds": time.perf_counter() - t0,
        "dtype": "float32",
        "weight_norm": "folded along dim 0",
    }
    with open(os.path.join(dst_dir, "vae_f32_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
