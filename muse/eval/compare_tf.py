"""Paired comparison of TF-EAL runs (same rollouts, positions and stride): AL ratios with paired errors.

  python -m muse.eval.compare_tf reports/tf/a.npz reports/tf/b.npz [...]   # ratios relative to the first
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def _al(lengths: np.ndarray) -> float:
    return float(1.0 / np.mean(1.0 / lengths))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    runs = [(os.path.basename(p).removesuffix(".npz"), dict(np.load(p))) for p in args.runs]
    base_name, base = runs[0]
    suites = list(base)
    print(f"{'suite':24s} {base_name:>22s}" + "".join(f"{name:>34s}" for name, _ in runs[1:]))
    rows = suites + ["overall"]
    for suite in rows:
        ref = np.concatenate([base[s] for s in suites]) if suite == "overall" else base[suite]
        cells = [f"{_al(ref):22.3f}"]
        for _, run in runs[1:]:
            other = np.concatenate([run[s] for s in suites]) if suite == "overall" else run[suite]
            if other.shape != ref.shape:
                cells.append(f"{'(positions differ)':>34s}")
                continue
            # AL ratio = mean(1/ref) / mean(1/other); paired delta-method error on the ratio.
            a, b = 1.0 / ref, 1.0 / other
            ratio = a.mean() / b.mean()
            grad = np.stack([1.0 / b.mean() * np.ones_like(a), -a.mean() / b.mean() ** 2 * np.ones_like(b)])
            centered = np.stack([a - a.mean(), b - b.mean()])
            var = np.mean(np.sum(grad * centered, axis=0) ** 2) / max(1, a.size - 1)
            cells.append(f"{_al(other):10.3f} ({ratio:.4f}x +- {np.sqrt(var):.4f})")
        print(f"{suite:24s}" + "".join(cells))


if __name__ == "__main__":
    main()
