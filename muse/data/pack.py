"""Pack rollout JSONL files into a memory-mapped training set.

Layout of ``--out``: ``tokens.bin`` (int32, concatenated ``prompt_ids + output_ids``) and ``meta.npz``
with ``offsets`` (int64), ``lengths`` / ``response_starts`` (int32), ``mix`` / ``effort`` codes (int16)
and the code tables. Sequences are right-truncated to ``--max-len``; rows with fewer than 2 generated
tokens after truncation are dropped.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-len", type=int, default=32768)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    offsets, lengths, starts, mixes, efforts = [], [], [], [], []
    mix_codes: dict[str, int] = {}
    effort_codes: dict[str, int] = {}
    seen: set[str] = set()
    dropped = {"duplicate": 0, "short": 0, "bad_json": 0}
    position = 0
    with open(os.path.join(args.out, "tokens.bin"), "wb") as tokens_out:
        for path in args.inputs:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:  # a partial last line of a stopped generator
                        dropped["bad_json"] += 1
                        continue
                    key = f"{row['id']}#{row.get('turn', 0)}"
                    if key in seen:
                        dropped["duplicate"] += 1
                        continue
                    seen.add(key)
                    prompt, output = row["prompt_ids"], row["output_ids"]
                    sequence = (prompt + output)[: args.max_len]
                    if len(sequence) - len(prompt) < 2:
                        dropped["short"] += 1
                        continue
                    np.asarray(sequence, dtype=np.int32).tofile(tokens_out)
                    offsets.append(position)
                    lengths.append(len(sequence))
                    starts.append(len(prompt))
                    mix = row.get("mix") or row.get("id", "").split("/")[1]
                    mixes.append(mix_codes.setdefault(mix, len(mix_codes)))
                    efforts.append(effort_codes.setdefault(row.get("effort") or "", len(effort_codes)))
                    position += len(sequence)
    np.savez(
        os.path.join(args.out, "meta.npz"),
        offsets=np.asarray(offsets, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int32),
        response_starts=np.asarray(starts, dtype=np.int32),
        mix=np.asarray(mixes, dtype=np.int16),
        effort=np.asarray(efforts, dtype=np.int16),
        mix_names=np.asarray(sorted(mix_codes, key=mix_codes.get)),
        effort_names=np.asarray(sorted(effort_codes, key=effort_codes.get)),
    )
    generated = int(np.sum(np.asarray(lengths) - np.asarray(starts)))
    print(
        json.dumps(
            {
                "sequences": len(lengths),
                "tokens": position,
                "generated_tokens": generated,
                "dropped": dropped,
                "mix": {name: int(np.sum(np.asarray(mixes) == code)) for name, code in mix_codes.items()},
            },
            indent=1,
        )
    )


class PackedDataset:
    """Random access to a packed set: ``ds[i] -> (np.int32 tokens, response_start)``."""

    def __init__(self, path: str) -> None:
        meta = np.load(os.path.join(path, "meta.npz"))
        self.offsets = meta["offsets"]
        self.lengths = meta["lengths"]
        self.response_starts = meta["response_starts"]
        self.mix = meta["mix"]
        self.mix_names = list(meta["mix_names"])
        self.tokens = np.memmap(os.path.join(path, "tokens.bin"), dtype=np.int32, mode="r")

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, index: int):
        start = int(self.offsets[index])
        return (
            np.asarray(self.tokens[start : start + int(self.lengths[index])]),
            int(self.response_starts[index]),
        )


if __name__ == "__main__":
    main()
