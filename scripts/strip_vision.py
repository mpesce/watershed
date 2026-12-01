#!/usr/bin/env python3
"""Make a text-only copy of an MLX Qwen3.5-family checkpoint.

Copies every tensor except the vision tower into a single new
model.safetensors, and copies only the files the Swift loader needs
(config, tokenizer, chat template, licence). Pure standard library: the
safetensors format is an 8-byte little-endian header length, a JSON header
mapping tensor names to dtype/shape/byte offsets, then raw tensor bytes.

usage: strip_vision.py <source-dir> <dest-dir>
"""

import json
import shutil
import struct
import sys
from pathlib import Path

DROP_PREFIXES = ("vision_tower.", "model.visual.", "visual.")
KEEP_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "LICENSE.txt",
    "NOTICE.txt",
)
CHUNK = 64 * 1024 * 1024


def read_header(path: Path):
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return header, 8 + n


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        print(f"no .safetensors files in {src}")
        return 1

    # Collect kept tensors across all shards, preserving order by offset.
    kept = []  # (name, info, shard_path, data_start)
    metadata = {}
    dropped = 0
    for shard in shards:
        header, data_start = read_header(shard)
        metadata.update(header.pop("__metadata__", {}) or {})
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if name.startswith(DROP_PREFIXES):
                dropped += 1
                continue
            kept.append((name, info, shard, data_start))

    new_header = {"__metadata__": metadata} if metadata else {}
    offset = 0
    for name, info, _, _ in kept:
        begin, end = info["data_offsets"]
        size = end - begin
        new_header[name] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [offset, offset + size],
        }
        offset += size

    header_bytes = json.dumps(new_header, separators=(",", ":")).encode()
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)  # 8-byte alignment

    out_path = dst / "model.safetensors"
    tmp_path = out_path.with_suffix(".tmp")
    with tmp_path.open("wb") as out:
        out.write(struct.pack("<Q", len(header_bytes)))
        out.write(header_bytes)
        handles = {}
        try:
            for name, info, shard, data_start in kept:
                f = handles.get(shard) or handles.setdefault(shard, shard.open("rb"))
                begin, end = info["data_offsets"]
                f.seek(data_start + begin)
                remaining = end - begin
                while remaining:
                    buf = f.read(min(CHUNK, remaining))
                    if not buf:
                        raise IOError(f"unexpected EOF reading {name} from {shard}")
                    out.write(buf)
                    remaining -= len(buf)
        finally:
            for f in handles.values():
                f.close()
    tmp_path.replace(out_path)

    for fname in KEEP_FILES:
        if (src / fname).exists():
            shutil.copy2(src / fname, dst / fname)

    # Mark the config as language-model only (informational; the loader
    # already ignores vision weights).
    cfg_path = dst / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["language_model_only"] = True
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    print(f"kept {len(kept)} tensors, dropped {dropped} vision tensors")
    print(f"wrote {out_path} ({out_path.stat().st_size / 2**30:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
