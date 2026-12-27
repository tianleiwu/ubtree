"""The drafter graph of a package against the PyTorch drafter on random features, one draft block after C context rows.

  python test_drafter_graph.py <package> <checkpoint>
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from safetensors import safe_open

from muse.train_ubtree import dense_block_mask
from qwen4.scratch.model import reader_rows
from qwen4.scratch.sim_eval import prepare

torch.manual_seed(0)
torch.set_grad_enabled(False)
torch.backends.cuda.enable_cudnn_sdp(False)
package, checkpoint = Path(sys.argv[1]), sys.argv[2]
TARGET = Path("/data/models/Qwen4-35B-A3B")
SITE = "/home/tlwu/eval_work/py_ort_ubtree_scratch/onnxruntime/capi/libonnxruntime_providers_cuda.so"
index = json.loads((TARGET / "model.safetensors.index.json").read_text())["weight_map"]


def tensor(tail):
    key = next(k for k in index if k.endswith(tail))
    with safe_open(TARGET / index[key], "pt") as handle:
        return handle.get_tensor(key).to(torch.bfloat16).cuda()


embed, head = tensor("language_model.embed_tokens.weight"), tensor("lm_head.weight")
draft = prepare(checkpoint, 8, "cuda")
for name, module in draft.named_modules():  # the INT4 rounding of the export
    if isinstance(module, torch.nn.Linear) and (name == "fc" or ".self_attn." in name or ".mlp." in name):
        w = module.weight.float().reshape(module.weight.shape[0], -1, 32)
        step = (w.abs().amax(-1, keepdim=True) / 7).to(torch.bfloat16).float()
        module.weight.copy_((torch.where(step != 0, (w / step).round(), 0).clamp(-8, 7) * step).reshape(module.weight.shape))
readers = {int(k): int(v) for k, v in (draft.config.dflash_config.get("kv_reader_layers") or {}).items()}
sources = [readers[layer] for layer in sorted(readers)]
taps = len(draft.target_layer_ids)
model = onnx.load(package / "ubtree.onnx", load_external_data=False)
own = sum(i.name.endswith(".key") and i.name.startswith("past_key_values.") for i in model.graph.input)
kept = torch.from_numpy(numpy_helper.to_array(next(t for t in model.graph.initializer if t.name == "draft_head.token_ids")).copy()).cuda()
target = onnx.load(package / "model_int8kv.onnx", load_external_data=False).graph
scales = {}
for source in sources:
    node = next(n for n in target.node if n.op_type == "DynamicSparseAttention" and n.input[3] == f"past_key_values.{source}.key")
    scales[source] = [torch.from_numpy(numpy_helper.to_array(next(t for t in target.initializer if t.name == node.input[i]), str(package)).astype(np.float32).reshape(2, 256)).cuda()
                      for i in (18, 19)]

ort.register_execution_provider_library("cuda_plugin", SITE)
device = [d for d in ort.get_ep_devices() if "cuda" in d.ep_name.lower()][0]
so = ort.SessionOptions()
if readers:
    so.register_custom_ops_library(str(package / "libubtree_ops.so"))
so.add_provider_for_devices([device], {})
model.graph.output.append(onnx.helper.make_tensor_value_info("/dflash2/norm/output_0", onnx.TensorProto.BFLOAT16, None))
probe = package / "ubtree_probe.onnx"
onnx.save(model, probe)
session = ort.InferenceSession(str(probe), so)
probe.unlink()

state = {k: v.float() for k, v in draft.state_dict().items() if k.startswith("bigram_selector.")}
prefix = "bigram_selector.tied_token_factorizer."
tables = []
for role in ("predecessor", "successor"):
    inner = F.silu(F.linear(embed.float(), state[f"{prefix}{role}_mlp.input_projection.weight"]))
    tables.append(state[f"{prefix}{role}_codebook"] + F.linear(inner, state[f"{prefix}{role}_mlp.output_projection.weight"]))

cap, block = 6016, 8
if len(sys.argv) > 3:
    draft.float()
    embed = embed.float()
cache = {s: [torch.randint(-90, 90, (1, 2, cap, 256), dtype=torch.int8) for _ in range(2)] for s in sources}


def run_onnx(aux, anchor, context, kv_rows=None, rows=None, caches=None):
    """With ``rows`` the last ones arrive in a step of their own, after a step with the context before them."""
    if caches is None:
        caches = [torch.zeros(cap // 128, 128, 2, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2 * own)]
    if rows is not None:
        run_onnx(aux, anchor, context - rows, caches=caches)
    first = max(0, context - 2048) if rows is None else context - rows
    rows = context - first
    blocks = cap // 128
    maps = np.concatenate([block + np.arange(rows), np.arange(block)]).astype(np.int32)
    ids = np.full(block, int(draft.mask_token_id), np.int64)
    ids[0] = anchor
    feeds = {
        "aux_hidden_states": aux[first:context], "input_ids": ids, "qkv_row_map": maps,
        "block_row_index": np.arange(rows, rows + block, dtype=np.int32),
        "cumulative_sequence_lengths": np.array([0, rows + block], np.int32), "past_sequence_lengths": np.array([first], np.int32),
        "block_table": np.arange(blocks, dtype=np.int32)[None], "attention_metadata": np.array([rows + block, context + block, context + block], np.int32),
    }
    binding = session.io_binding()
    keep = []
    for name, value in feeds.items():
        if name == "aux_hidden_states":
            value = ort.OrtValue.ortvalue_from_numpy_with_onnx_type(value.cpu().view(torch.int16).numpy(), onnx.TensorProto.BFLOAT16)
        else:
            value = ort.OrtValue.ortvalue_from_numpy(value)
        keep.append(value)
        binding.bind_ortvalue_input(name, value)
    shape = (blocks, 128, 2, 128)
    for i in range(own):
        for tail in ("key", "value"):
            buffer = caches[2 * i + (tail == "value")]
            binding.bind_input(f"past_key_values.{i}.{tail}", "cuda", 0, onnx.TensorProto.BFLOAT16, shape, buffer.data_ptr())
            binding.bind_output(f"present.{i}.{tail}", "cuda", 0, onnx.TensorProto.BFLOAT16, shape, buffer.data_ptr())
    torch.cuda.synchronize()
    if readers:
        value = ort.OrtValue.ortvalue_from_numpy(np.arange(8, dtype=np.int32) if kv_rows is None else kv_rows)
        keep.append(value)
        binding.bind_ortvalue_input("target_kv_rows", value)
        for source in sources:
            for tail, tensor_ in zip(("key", "value"), cache[source]):
                value = ort.OrtValue.ortvalue_from_numpy(tensor_.numpy())
                keep.append(value)
                binding.bind_ortvalue_input(f"target_{tail}.{source}", value)
    out = torch.zeros(block, 2048, dtype=torch.bfloat16, device="cuda")
    binding.bind_output("/dflash2/norm/output_0", "cuda", 0, onnx.TensorProto.BFLOAT16, (block, 2048), out.data_ptr())
    binding.bind_output("draft_candidate_ids", "cpu")
    binding.bind_output("draft_scores", "cpu")
    session.run_with_iobinding(binding)
    return out.float()


def run_torch(features, chosen, anchor, context):
    windows = draft.windows
    start = max(0, context - (max(windows.values()) - 1))
    anchors = torch.tensor([context], device="cuda")
    masks = {kind: dense_block_mask(anchors - start, context - start, block, window, "cuda", block_causal=True) for kind, window in windows.items()}
    noise = torch.full((1, block), int(draft.mask_token_id), device="cuda")
    noise[0, 0] = anchor
    extra = {}
    if readers:
        kv = {}
        for i, source in enumerate(sources):
            groups = chosen[i][:, None]
            tokens = (groups * 4 + torch.arange(4, device="cuda")).masked_fill(groups < 0, -1).flatten()[None]
            where, count = reader_rows(tokens, anchors)
            k, v = ((c[0].cuda().float() * s[:, None])[:, where[0]].transpose(0, 1)[None] for c, s in zip(cache[source], scales[source]))
            kv[source] = {"k": k, "v": v, "count": count, "start": anchors}
        extra["kv_features"] = kv
    hidden = draft(
        position_ids=torch.cat([torch.arange(start, context, device="cuda"), context + torch.arange(block, device="cuda")])[None],
        noise_embedding=embed[noise].reshape(1, block, -1), target_hidden=features[start:context][None].to(embed.dtype), attention_mask=masks, **extra,
    ).reshape(1, block, -1)
    logits = F.linear(hidden[:, 1:].float(), head[kept].float())[0]
    return hidden, logits


worst = 1.0
for context in (5, 300, 2040, 5000):
    features = (torch.randn(context, 2048 * taps, device="cuda") * 2).to(torch.bfloat16)
    aux, chosen = features, []
    if readers:
        coded = torch.zeros(context, 1024 * len(sources), device="cuda", dtype=torch.bfloat16)
        for i in range(len(sources)):
            ids = torch.full((512,), -1, device="cuda")
            pick = torch.randperm(context // 4, device="cuda")[:512]
            ids[: len(pick)] = pick
            chosen.append(ids)
            coded[-1, 1024 * i : 1024 * (i + 1)] = torch.cat([(ids + 1) // 256, (ids + 1) % 256]).to(torch.bfloat16)
        aux = torch.cat([features, coded], -1)
    anchor = 1000 + context
    hidden, logits = run_torch(features, chosen, anchor, context)
    got = run_onnx(aux, anchor, context)
    similarity = F.cosine_similarity(got, hidden[0].float(), dim=-1)
    worst = min(worst, similarity.min().item())
    line = f"context {context:5d}: cosine of the hidden states per row {[round(x, 4) for x in similarity.tolist()]}"
    if readers and context == 5000:
        # accepted rows 1.. of the last step are at other places of the cache; the result follows only with the row map
        kv_rows = np.array([0, 2, 3, 5, 6, 7, 4, 1], np.int32)
        saved = {s: [c.clone() for c in pair] for s, pair in cache.items()}
        first = context - 5
        for pair in cache.values():
            for c in pair:
                c[:, :, first + torch.from_numpy(kv_rows[:5]).long()] = c[:, :, first : first + 5].clone()
        moved = run_onnx(aux, anchor, context, kv_rows, rows=5)
        unmapped = run_onnx(aux, anchor, context, rows=5)
        cache.update(saved)
        plain = run_onnx(aux, anchor, context, rows=5)
        line += f"; rows moved and mapped: equal {bool((moved == plain).all())}, moved only: equal {bool((unmapped == plain).all())}, step of 5: {F.cosine_similarity(got, plain, dim=-1).min().item():.4f}"
    print(line)
print("worst", worst)
