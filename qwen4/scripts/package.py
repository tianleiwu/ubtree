"""Package a trained Qwen4 UBTree drafter as a self-contained model folder (see ``muse.scripts.package``).

  python -m qwen4.scripts.package --checkpoint ckpt/s2/step_N --output /data/models/Qwen4-35B-A3B-UBTree \
      --profile bs1=15:12:0.5 --profile bs4=15:8:0.5 [--eval-summaries reports/final/*.json]

Writes ``model.safetensors``, ``config.json`` (with ``dflash_config.bigram_selector.inference_profiles``),
``ubtree_factor_tables.safetensors`` (materialized predecessor/successor tables), the DFlash-2 drafter's LICENSE and
evaluation summaries under ``eval/``.
"""

from __future__ import annotations

from muse.scripts import package
from qwen4.eval.replay_eval import load_draft
from qwen4.target import DEFAULT_DRAFT_PATH, DEFAULT_TARGET_PATH

if __name__ == "__main__":
    package.main(__doc__, assistant=DEFAULT_DRAFT_PATH, target=DEFAULT_TARGET_PATH, load_draft=load_draft)
