"""Export only the VoxCPM2 DiT decoder linears as Aila-compatible NF4."""

import json
import os
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from bitsandbytes.functional import quantize_4bit


SRC = r"F:\LLM_Model\aila\VoxCPM2\model.safetensors"
DST_DIR = r"F:\LLM_Model\aila\VoxCPM2-aila"
DST = os.path.join(DST_DIR, "dit_nf4.safetensors")
PATTERNS = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def main():
    os.makedirs(DST_DIR, exist_ok=True)
    t0 = time.perf_counter()
    out = {}
    keys = []
    with safe_open(SRC, framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith("feat_decoder.estimator.decoder.layers."):
                continue
            if not key.endswith(PATTERNS):
                continue
            keys.append(key)
            w = f.get_tensor(key).to(torch.bfloat16)
            packed, state = quantize_4bit(
                w,
                quant_type="nf4",
                blocksize=64,
                compress_statistics=False,
                quant_storage=torch.uint8,
            )
            # Aila's bitsandbytes loader consumes these three side tensors.
            out[key] = packed.reshape(-1).contiguous().to(torch.uint8)
            out[key + ".absmax"] = state.absmax.float().contiguous()
            out[key + ".quant_map"] = state.code.float().contiguous()
    if not keys:
        raise RuntimeError("no DiT decoder linear weights found")
    save_file(out, DST, metadata={"format": "pt", "source": SRC})
    info = {
        "source": SRC,
        "derived": DST,
        "weights": len(keys),
        "tensors": len(out),
        "bytes": os.path.getsize(DST),
        "quant": "NF4 blocksize=64, compress_statistics=False",
        "seconds": time.perf_counter() - t0,
    }
    with open(os.path.join(DST_DIR, "dit_nf4_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
