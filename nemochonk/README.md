# NemoChonk-Nano-95B-A7B DFlash 2 drafter

From-scratch DFlash 2 drafter (block 16, causal in block, candidate selector) for
`NemoChonk-Nano-95B-A7B-Preview`, trained on on-policy rollouts against a colocated PyTorch target, exported to an
ONNX Runtime GenAI package. Published drafters: `/data/models/NemoChonk-Nano-95B-A7B-DFlash2-B16`, `-B16-v2` (coding and agentic data) and
`/data/models/NemoChonk-Nano-95B-A7B-UBTree-B16`; notes and results:
`~/git/dev/docs/memory/nemochonk_nano_95b_dflash2_h200.md`.

| Stage | Code | Launch script (`scripts/`) |
|---|---|---|
| Target | `model.py` (fast BF16/MXFP4 target, FLA Gated DeltaProduct, DSA), `target.py` (readout taps), `tests/check_target.py` | |
| Prompts | `data/chat.py` (package chat template), `data/long_mix.py` (decontaminated long-context set), `data/std_eval.py` (GSM8K / MATH-500 / AIME 2026 / HumanEval / MBPP / MT-Bench) | |
| Rollouts | `data/rollouts.py` (Mistral vLLM fork, one engine per GPU), `data/filter.py` (loop filter, mix downsampling, dev split), `muse/data/pack.py` | `run_rollouts2.sh`, `run_rollouts_long.sh`, `scripts_long_data.sh` |
| Training | `init_drafter.py` (configs A/B/C), `train_dflash2.py` (FSDP2; several drafters per target pass with `--names`) | `scripts_pilot.sh`, `scripts_pilot2.sh`, `scripts_full.sh`, `scripts_ft_long.sh` |
| Coding / agentic data (v2) | `data/code_mix.py` (decontaminated coding and agentic prompts) | `run_rollouts4.sh`, `scripts_code2_data.sh`, `scripts_ft_code2.sh`, `scripts_eval_code2.sh` |
| UBTree | `init_ubtree.py` (warm start from a DFlash 2 drafter), `train_dflash2.py` (trains it next to a control), `fold_ubtree.py` (back to the DFlash 2 layout) | `scripts_ft_ubtree.sh` |
| Evaluation | `eval/tf_eval.py` (teacher-forced chain/tree acceptance, `--simulate N` greedy-run replay, `--dump`), `eval/width_policy.py`, `scripts/tf_queue.py` | `scripts_post_ft.sh` |
| ONNX checks | `eval/onnx_drafter_parity.py`, `eval/onnx_tf_check.py`, `eval/drafter_bench.py`, `eval/verify_cost.py` | |

Environment: `~/venvs/ubtree` (torch 2.15, FLA), `PYTHONPATH=$PWD:$PWD/training`; rollouts use `~/venvs/vllm_nemochonk`.
The ONNX package builder and GenAI benchmark tools live in onnxruntime-genai `tools/python/nemochonk`
(`make_dflash2_package.py`, `make_tree_package.py`, `bench_requests.py`).
