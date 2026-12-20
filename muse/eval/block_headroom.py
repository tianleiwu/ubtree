"""Upper bound on the acceptance a 2x larger block (e.g. B16 -> B32) could add, from a TF-EAL run.

Reads ``<prefix>.npz`` (per-point E[L]) and ``<prefix>.depth.npz`` (per-point P(full depth), rollout index) and
simulates free-running decoding over each rollout: a step anchored at token x uses the stats of the stride point at
or before x and accepts the whole block with probability P(full depth), otherwise a length with the remaining mean.
The *ideal* doubled block lets a full step continue with a fresh step re-anchored one block later, i.e. its deep
positions are drafted with target features for the first block and the first block's bonus token is free, so no
single-pass drafter with twice the block can exceed it. Run TF-EAL with ``--stride`` equal to the block.

  python -m muse.eval.block_headroom reports/tf_b32/ubtree_b16_63w16_t1
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def _sampler(rng: np.random.Generator, block: int):
    def sample(mean: float, full: float) -> int:
        if rng.random() < full:
            return block
        rest = min(max((mean - block * full) / max(1e-9, 1.0 - full), 1.0), block - 1.0)
        low = int(rest)
        return low + int(rng.random() < rest - low)

    return sample


def simulate(lengths: np.ndarray, full: np.ndarray, block: int, ideal: bool, reps: int, rng) -> tuple[int, int]:
    """Accepted tokens and steps of ``reps`` free-running passes over one rollout's points."""

    sample = _sampler(rng, block)
    n = len(lengths)
    tokens = steps = 0
    for _ in range(reps):
        x = 0
        while x < block * n - 1:
            i = min(x // block, n - 1)
            step = sample(lengths[i], full[i])
            if ideal and step == block and (x + block) // block < n:
                j = (x + block) // block
                step += sample(lengths[j], full[j])
            x += step
            tokens += step
            steps += 1
    return tokens, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefix", help="TF-EAL --out prefix")
    parser.add_argument("--reps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    block = json.load(open(args.prefix + ".json"))["stride"]
    lengths, depth = np.load(args.prefix + ".npz"), np.load(args.prefix + ".depth.npz")
    rng = np.random.default_rng(args.seed)
    print(f"{'suite':24s} {'points':>6s} {'P(full)':>7s} {'AL B' + str(block):>8s} {'ideal B' + str(2 * block):>9s} gain")
    totals = np.zeros(4)
    for suite in lengths.files:
        el, full, row = lengths[suite], depth[f"{suite}__full"], depth[f"{suite}__row"]
        counts = np.zeros(4)
        for r in np.unique(row):
            sel = row == r
            counts += [*simulate(el[sel], full[sel], block, False, args.reps, rng),
                       *simulate(el[sel], full[sel], block, True, args.reps, rng)]
        base, ideal = counts[0] / counts[1], counts[2] / counts[3]
        print(f"{suite:24s} {el.size:6d} {full.mean():7.3f} {base:8.2f} {ideal:9.2f} {ideal / base - 1:+.1%}")
        totals += counts
    base, ideal = totals[0] / totals[1], totals[2] / totals[3]
    print(f"{'overall':24s} {'':6s} {'':7s} {base:8.2f} {ideal:9.2f} {ideal / base - 1:+.1%}")


if __name__ == "__main__":
    main()
