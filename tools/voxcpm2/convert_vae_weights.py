"""Convert the official AudioVAE checkpoint to normalized safetensors.

Weight normalization is folded into the convolution weights once, so the
native engine never runs PyTorch's weight_norm hooks. The source checkpoint is
only read; the derived file goes to the approved F: model-assets directory.
"""

import json
import os
import time

import torch
from safetensors.torch import save_file


SRC = r"F:\LLM_Model\aila\VoxCPM2\audiovae.pth"
DST_DIR = r"F:\LLM_Model\aila\VoxCPM2-aila"
DST = os.path.join(DST_DIR, "vae_f32.safetensors")


def main() -> None:
    os.makedirs(DST_DIR, exist_ok=True)
    t0 = time.perf_counter()
    loaded = torch.load(SRC, map_location="cpu", weights_only=True)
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
    save_file(out, DST, metadata={"format": "pt", "source": "voxcpm-2.0.3 audiovae.pth"})
    manifest = {
        "source": SRC,
        "derived": DST,
        "tensor_count": len(out),
        "bytes": os.path.getsize(DST),
        "seconds": time.perf_counter() - t0,
        "dtype": "float32",
        "weight_norm": "folded along dim 0",
    }
    with open(os.path.join(DST_DIR, "vae_f32_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
