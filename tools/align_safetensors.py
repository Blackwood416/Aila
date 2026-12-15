"""Create and verify a separate, page-aligned Aila inference checkpoint."""

import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile

PAGE = 4096
MAX_HEADER = 100_000_000
INDEX = "model.safetensors.index.json"
PAD = "__win10_pad_"
SIDECARS = (
    "config.json", "configuration.json", "generation_config.json", "LICENSE",
    "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
    "chat_template.jinja", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer.model",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "tiktoken.model",
)


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def read_header(f):
    size = int.from_bytes(f.read(8), "little")
    if not 0 < size <= MAX_HEADER:
        raise ValueError("invalid header length")
    raw = f.read(size)
    if len(raw) != size:
        raise ValueError("truncated header")
    header = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(header, dict):
        raise ValueError("expected a safetensors object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError("invalid metadata")
    for key, desc in header.items():
        if not isinstance(desc, dict) or not isinstance(desc.get("dtype"), str):
            raise ValueError(f"invalid descriptor for {key}")
        shape, offsets = desc.get("shape"), desc.get("data_offsets")
        if (not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(i) is not int or i < 0 for i in shape + offsets)):
            raise ValueError(f"invalid shape or offsets for {key}")
    # At equal starts, an empty tensor must come before a non-empty one.
    ordered = sorted(header.items(), key=lambda item: item[1]["data_offsets"])
    cursor = 0
    for key, desc in ordered:
        start, end = desc["data_offsets"]
        if start != cursor or end < start:
            raise ValueError(f"non-contiguous or reversed offsets for {key}")
        cursor = end
    if f.tell() + cursor != Path(f.name).stat().st_size:
        raise ValueError("tensor ranges do not cover the data section")
    return metadata, dict(ordered)


def transfer(src, dst, size, verify=False):
    while size:
        block = src.read(min(size, 4 << 20))
        if not block:
            raise ValueError("unexpected end of tensor")
        if verify:
            if dst.read(len(block)) != block:
                raise ValueError("tensor payload mismatch")
        else:
            dst.write(block)
        size -= len(block)


def convert_shard(src, dst, number, expected):
    with src.open("rb") as f, dst.open("xb") as out:
        metadata, tensors = read_header(f)
        if expected is not None and tensors.keys() != expected:
            raise ValueError(f"index does not match {src.name}")
        header = {}
        cursor = 0
        for i, (key, desc) in enumerate(tensors.items()):
            if key.startswith(PAD):
                raise ValueError(f"reserved tensor name {key} (already aligned?)")
            start, end = desc["data_offsets"]
            pad = -cursor % PAGE
            if pad:
                # Explicit U8 tensors avoid unreferenced holes in the data section.
                header[f"{PAD}{number}_{i}"] = {
                    "dtype": "U8", "shape": [pad], "data_offsets": [cursor, cursor + pad]}
                cursor += pad
            header[key] = dict(desc, data_offsets=[cursor, cursor + end - start])
            cursor += end - start
        document = {"__metadata__": metadata, **header} if metadata else header
        raw = json.dumps(document, separators=(",", ":")).encode("utf-8")
        raw += b" " * (-(8 + len(raw)) % PAGE)
        if len(raw) > MAX_HEADER:
            raise ValueError("aligned header too large")
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for key, desc in header.items():
            start, end = desc["data_offsets"]
            if key.startswith(PAD):
                out.write(bytes(end - start))
            else:
                transfer(f, out, end - start)

    # Reopen the staged output and check actual file positions and every original byte.
    with src.open("rb") as f, dst.open("rb") as out:
        original_base = 8 + int.from_bytes(f.read(8), "little")
        actual_metadata, actual = read_header(out)
        base = out.tell()
        if actual_metadata != metadata or actual != header:
            raise ValueError(f"header mismatch in {src.name}")
        for key, desc in tensors.items():
            start, end = desc["data_offsets"]
            offset = base + actual[key]["data_offsets"][0]
            if offset % PAGE:
                raise ValueError(f"unaligned tensor {key}")
            f.seek(original_base + start)
            out.seek(offset)
            transfer(f, out, end - start, verify=True)
    return len(tensors), src.stat().st_size - original_base


def convert(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("choose a new destination outside the source directory")
    index = source / INDEX
    shards = {}
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        weights = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weights, dict) or not weights:
            raise ValueError("missing or invalid weight_map")
        for key, name in weights.items():
            if (not isinstance(name, str) or not name.endswith(".safetensors")
                    or any(c in name for c in "/\\:") or Path(name).name != name):
                raise ValueError(f"invalid shard name {name!r}")
            shards.setdefault(name, set()).add(key)
    else:
        shards["model.safetensors"] = None

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        count = size = 0
        for number, name in enumerate(sorted(shards), 1):
            print(f"[{number}/{len(shards)}] {name}", flush=True)
            n, length = convert_shard(source / name, stage / name, number, shards[name])
            count += n
            size += length
        if index.is_file():
            # The index continues to describe only the original model parameters.
            shutil.copyfile(index, stage / INDEX)
        for parent in (Path(), Path("tokenizer-compat")):
            for name in SIDECARS:
                path = parent / name
                if (source / path).is_file():
                    (stage / parent).mkdir(exist_ok=True)
                    shutil.copyfile(source / path, stage / path)
        stage.rename(destination)
    print(f"Verified {count} tensors ({size} bytes) in {len(shards)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original model directory")
    parser.add_argument("destination", type=Path, help="new sibling directory for Aila")
    args = parser.parse_args()
    try:
        convert(args.source, args.destination)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
