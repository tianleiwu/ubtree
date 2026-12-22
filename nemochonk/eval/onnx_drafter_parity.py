"""PyTorch vs ONNX parity of a NemoChonk DFlash 2 drafter on identical inputs (isolates the drafter export).

Both drafters see the same target taps (``--aux``: a torch.save'd dict with ``ids`` [L] and ``aux`` [L, 5H] BF16,
e.g. ``aux_hidden_states`` fetched from the ONNX target), no past KV, context rows 0..C-1 and the block
[ids[C], mask x 15] at positions C..C+15. Reports per depth: top-1 candidate agreement, candidate-set overlap
(top-K), and agreement of the greedy lattice path.

  PYTHONPATH=~/eval_work/py_ort_nemochonk:$PWD:$PWD/training python -m nemochonk.eval.onnx_drafter_parity \
      --package <onnx>/scratch_dflash2_p200B --drafter ckpt/pilot/B/step_0000200 --aux tmp/auxcmp/onnx_aux.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

PLUGIN = "/home/tlwu/git/ort_nemochonk/build/cuda13.5/Release/libonnxruntime_providers_cuda.so"
TARGET = "/data/models/NemoChonk-Nano-95B-A7B-Preview"


def load_target_tensors(names: list[str]) -> dict:
    from safetensors import safe_open

    out = {}
    for shard in sorted(Path(TARGET).glob("consolidated-*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for name in names:
                if name in f.keys():  # noqa: SIM118
                    out[name] = f.get_tensor(name)
    return out


class OnnxDrafter:
    def __init__(self, package: Path):
        import onnxruntime as ort

        cfg = json.loads((package / "genai_config.json").read_text())
        self.d = d = cfg["model"]["dflash2"]
        self.block, self.layers = d["block_size"], d["num_hidden_layers"]
        self.kvh, self.head = d["num_key_value_heads"], d["head_size"]
        self.paged = int(cfg["engine"]["dynamic_batching"]["block_size"])
        try:
            ort.register_execution_provider_library("CUDAExecutionProvider", PLUGIN)
        except Exception as exc:  # noqa: BLE001
            if "already" not in str(exc).lower():
                raise
        so = ort.SessionOptions()
        for k, v in d.get("session_options", {}).items():
            if k not in ("provider_options", "log_id"):
                so.add_session_config_entry(k, str(v))
        dev = [x for x in ort.get_ep_devices() if x.ep_name == "CUDAExecutionProvider"][0]
        so.add_provider_for_devices([dev], {"enable_cuda_graph": "0"})
        self.sess = ort.InferenceSession(str(package / d["filename"]), sess_options=so)

    def run(self, aux: torch.Tensor, block_ids: torch.Tensor, past_len: int = 0, caches=None, max_blocks: int = 0):
        """One draft pass; ``caches`` (from a previous call) continue a request whose ring holds ``past_len`` rows."""
        from onnx import TensorProto

        dev = aux.device
        n, block = aux.shape[0], self.block
        rows = n + block
        qkv_row_map = torch.tensor([block + i for i in range(n)] + list(range(block)), dtype=torch.int32, device=dev)
        block_row_index = torch.arange(n, n + block, dtype=torch.int32, device=dev)
        cu = torch.tensor([0, rows], dtype=torch.int32, device=dev)
        past = torch.full((1,), past_len, dtype=torch.int32, device=dev)
        blocks = max(max_blocks, math.ceil((past_len + rows) / self.paged))
        table = torch.arange(blocks, dtype=torch.int32, device=dev).reshape(1, blocks)
        if caches is None:
            caches = [torch.zeros(blocks, self.paged, self.kvh, self.head, dtype=torch.bfloat16, device=dev)
                      for _ in range(2 * self.layers)]
        self.caches = caches
        top_k = int(self.d["selector_top_k"])
        cand = torch.empty(1, block - 1, top_k, dtype=torch.int32, device=dev)
        scores = torch.empty(1, block - 1, top_k, top_k, dtype=torch.float32, device=dev)
        types = {torch.bfloat16: TensorProto.BFLOAT16, torch.int64: TensorProto.INT64,
                 torch.int32: TensorProto.INT32, torch.float32: TensorProto.FLOAT}
        io = self.sess.io_binding()

        def bind(name, t, out=False):
            (io.bind_output if out else io.bind_input)(name, "cuda", 0, types[t.dtype], list(t.shape), t.data_ptr())

        aux = aux.contiguous()
        bind("aux_hidden_states", aux)
        bind("input_ids", block_ids)
        bind("qkv_row_map", qkv_row_map)
        bind("block_row_index", block_row_index)
        bind("cumulative_sequence_lengths", cu)
        bind("past_sequence_lengths", past)
        bind("block_table", table)
        io.bind_cpu_input("attention_metadata", np.array([rows, past_len + rows, 0], dtype=np.int32))
        for i in range(self.layers):
            bind(f"past_key_values.{i}.key", caches[2 * i])
            bind(f"past_key_values.{i}.value", caches[2 * i + 1])
            bind(f"present.{i}.key", caches[2 * i], out=True)
            bind(f"present.{i}.value", caches[2 * i + 1], out=True)
        bind("draft_candidate_ids", cand, out=True)
        bind("draft_scores", scores, out=True)
        torch.cuda.synchronize()
        self.sess.run_with_iobinding(io)
        torch.cuda.synchronize()
        return cand[0].long(), scores[0]


def lattice_path(cand: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Greedy walk of a [D, K(prev), K(cand)] lattice; depth 0 transitions from the anchor (row 0)."""
    prev, path = 0, []
    for j in range(cand.shape[0]):
        c = int(scores[j, prev].argmax())
        path.append(int(cand[j, c]))
        prev = c
    return torch.tensor(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--aux", type=Path, required=True)
    ap.add_argument("--anchors", type=int, nargs="+", default=[32, 64, 100, 150, 200, 240])
    ap.add_argument("--incremental", action="store_true",
                    help="also check one-shot vs incremental (ring continued from the previous anchor) ONNX passes")
    args = ap.parse_args()

    from muse.train_ubtree import dense_block_mask
    from nemochonk.eval.tf_eval import load_drafter

    dev = torch.device("cuda")
    torch.backends.cuda.enable_cudnn_sdp(False)  # ORT's cuDNN on LD_LIBRARY_PATH breaks torch's cuDNN SDPA
    data = torch.load(args.aux)
    ids = torch.tensor(data["ids"], device=dev)
    aux = data["aux"].to(dev)
    tensors = load_target_tensors(["tok_embeddings.weight", "output.weight"])
    embed = tensors["tok_embeddings.weight"].to(dev)
    head = tensors["output.weight"].to(dev)
    draft = load_drafter(str(args.drafter), dev)
    onnx = OnnxDrafter(args.package)
    block, mask_id = int(draft.block_size), int(draft.mask_token_id)
    selector = draft.candidate_selector
    stats = {"top1": np.zeros(block - 1), "overlap": np.zeros(block - 1), "path": np.zeros(block - 1),
             "path_prefix": [], "n": 0}
    for c in args.anchors:
        if c + 1 >= ids.numel():
            continue
        block_ids = torch.full((block,), mask_id, dtype=torch.int64, device=dev)
        block_ids[0] = ids[c]
        o_cand, o_scores = onnx.run(aux[:c], block_ids)
        with torch.no_grad():
            noise = torch.nn.functional.embedding(block_ids, embed)[None]
            if getattr(draft, "_tf_mask_embedding", None) is not None:
                noise[:, 1:] = draft._tf_mask_embedding
            pos = torch.cat([torch.arange(c, device=dev), c + torch.arange(block, device=dev)])[None]
            mask = dense_block_mask(torch.tensor([c], device=dev), c, block, draft.sliding_window, dev,
                                    block_causal=True)
            hidden = draft(position_ids=pos, noise_embedding=noise, target_hidden=aux[:c][None],
                           attention_mask={t: mask for t in set(draft.layer_types)})[0, 1:]
            unary = torch.nn.functional.linear(hidden, head).float()
            top_vals, p_cand = unary.topk(selector.top_k, dim=-1)
            p_path = selector.greedy_path(candidate_ids=p_cand[None], unary_logits=top_vals[None],
                                          hidden_states=hidden.float()[None], anchor_token_ids=ids[c:c + 1])[0]
        o_path = lattice_path(o_cand.cpu(), o_scores.cpu())
        stats["top1"] += (o_cand[:, 0] == p_cand[:, 0]).float().cpu().numpy()
        stats["overlap"] += np.array([len(set(o_cand[j].tolist()) & set(p_cand[j].tolist())) / selector.top_k
                                      for j in range(block - 1)])
        same = (o_path == p_path.cpu()).float().numpy()
        stats["path"] += same
        stats["path_prefix"].append(int(np.cumprod(same).sum()))
        stats["n"] += 1
        print(f"anchor {c}: onnx path {o_path[:6].tolist()} torch path {p_path[:6].tolist()} "
              f"truth {ids[c + 1:c + 7].tolist()}")
    if args.incremental:
        anchors = [c for c in args.anchors if c + 1 < ids.numel()]
        caches, prev = None, 0
        for c in anchors:
            block_ids = torch.full((block,), mask_id, dtype=torch.int64, device=dev)
            block_ids[0] = ids[c]
            o_cand, o_scores = onnx.run(aux[:c], block_ids)
            i_cand, i_scores = onnx.run(aux[prev:c], block_ids, past_len=prev, caches=caches,
                                        max_blocks=math.ceil((ids.numel() + block) / onnx.paged))
            caches, prev = onnx.caches, c
            same = (i_cand == o_cand).float().mean().item()
            diff = (i_scores - o_scores).abs().max().item()
            print(f"incremental anchor {c}: candidate equality {same:.3f}, max |score diff| {diff:.4f}, paths "
                  f"{lattice_path(o_cand.cpu(), o_scores.cpu())[:5].tolist()} vs "
                  f"{lattice_path(i_cand.cpu(), i_scores.cpu())[:5].tolist()}")
    n = max(1, stats["n"])
    print("top1 agreement per depth", np.round(stats["top1"] / n, 3).tolist())
    print("top-K overlap per depth ", np.round(stats["overlap"] / n, 3).tolist())
    print("greedy path agreement   ", np.round(stats["path"] / n, 3).tolist())
    print("identical path prefix lengths", stats["path_prefix"])


if __name__ == "__main__":
    main()
