"""Filter NemoChonk rollouts before packing: drop length-capped outputs that end in a repetition loop.

A rollout is degenerate when it hit ``max_tokens`` and the zlib compression ratio of its last ``--tail`` tokens is
below ``--min-ratio`` (a loop compresses to almost nothing). Everything else is kept, including long non-looping
outputs that hit the cap. ``--keep mix=fraction`` downsamples a source deterministically (by row id), e.g. SWE-smith
rows, which are ~98% prompt and cost ~2.4x more target compute per training anchor; ``--dev-out`` holds out a small
deterministic slice (by row id, all turns of a conversation together) for monitoring.

  python -m nemochonk.data.filter --inputs rollouts/train_w*.jsonl --out rollouts/train_filtered.jsonl \
      --keep swe_smith=0.33 --dev-out rollouts/dev.jsonl --dev-fraction 0.004
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import zlib

import numpy as np


def tail_ratio(ids: list[int], tail: int) -> float:
    raw = np.asarray(ids[-tail:], dtype=np.int32).tobytes()
    return len(zlib.compress(raw, 6)) / max(1, len(raw))


def unit_hash(key: str, salt: str) -> float:
    digest = hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") / 2**64


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tail", type=int, default=2048)
    parser.add_argument("--min-ratio", type=float, default=0.12)
    parser.add_argument("--keep", nargs="*", default=[], metavar="MIX=FRACTION")
    parser.add_argument("--dev-out", default=None)
    parser.add_argument("--dev-fraction", type=float, default=0.004)
    args = parser.parse_args()
    keep = {k: float(v) for k, v in (item.split("=", 1) for item in args.keep)}
    stats = collections.Counter()
    tokens = collections.Counter()
    dev = open(args.dev_out, "w") if args.dev_out else None
    with open(args.out, "w") as out:
        for path in args.inputs:
            with open(path) as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        stats["bad_json"] += 1
                        continue
                    ids = row["output_ids"]
                    mix = row.get("mix", "")
                    if mix in keep and unit_hash(str(row["id"]), "keep") >= keep[mix]:
                        stats[f"downsampled_{mix}"] += 1
                        continue
                    if row.get("finish_reason") == "length" and len(ids) >= args.tail:
                        if tail_ratio(ids, args.tail) < args.min_ratio:
                            stats["loop"] += 1
                            tokens["loop"] += len(ids)
                            continue
                        stats["capped_kept"] += 1
                    text = line if line.endswith("\n") else line + "\n"
                    if dev is not None and unit_hash(str(row["id"]), "dev") < args.dev_fraction:
                        stats["dev"] += 1
                        dev.write(text)
                        continue
                    stats["kept"] += 1
                    tokens["kept"] += len(ids)
                    tokens["prompt"] += len(row["prompt_ids"])
                    out.write(text)
    if dev is not None:
        dev.close()
    print(json.dumps({"rows": dict(stats), "tokens": dict(tokens)}))


if __name__ == "__main__":
    main()
