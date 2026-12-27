"""Packages a UBTree checkpoint on the target of an existing v2 tree package; only the drafter's files and config change.

The export is GenAI's own (``graph_builder.build_dflash2_from_hf``: INT4 linears in the SM80 layout, the INT4 LM head of the
first DFlash2 package), followed by the two drafter rewrites of ``build_package.py --fused-kernels`` (trimmed head,
ShiftMixTransition). Everything else is hard-linked from ``--base``.

  python swap_drafter.py --base <v2 tree package> --drafter <checkpoint> --out <package>
"""

import argparse
import dataclasses
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TOOLS = Path("/home/tlwu/git/genai_ubtree_scratch/tools/python")
sys.path[:0] = [str(TOOLS), str(TOOLS / "qwen4"), str(TOOLS / "qwen4_ubtree")]
import build_package  # noqa: E402
import fused_kernels as fk  # noqa: E402
import graph_builder as gb  # noqa: E402
from drafter_package import source_int4_lm_head, target_feature_taps, target_name  # noqa: E402

HEAD_SOURCE = Path("/data/models/Qwen4-35B-A3B-ONNX/qmoe_int4_dflash2")
TARGET = Path("/data/models/Qwen4-35B-A3B")
OPS_LIBRARY = Path("/home/tlwu/ubtree_qwen4_scratch/onnx/lib_kv/libubtree_ops.so")
OPS_DOMAIN = "com.dspine2"
ID_COLUMNS = 1024  # per reader layer: 512 selected blocks, as id + 1 = 256 hi + lo
DRAFTER_FILES = (OPS_LIBRARY.name, "ubtree.onnx", "ubtree.onnx.data", "fused_drafter.data", "genai_config.json", "README.md")


def embedding() -> torch.Tensor:
    index = json.loads((TARGET / "model.safetensors.index.json").read_text())["weight_map"]
    key = next(k for k in index if k.endswith("language_model.embed_tokens.weight"))
    with safe_open(TARGET / index[key], "pt") as handle:
        return handle.get_tensor(key).to(torch.bfloat16)


def convert(drafter: Path, work: Path, block: int, top_k: int):
    """DFlash2-layout copy with materialized factor tables; returns its folder and the selector's depth scales."""
    config = json.loads((drafter / "config.json").read_text())
    dfl = config["dflash_config"]
    selector = dfl["bigram_selector"]
    state = load_file(str(drafter / "model.safetensors"))
    prefix = "bigram_selector.tied_token_factorizer."
    tables = drafter / "ubtree_factor_tables.safetensors"
    if tables.is_file():
        shipped = load_file(str(tables))
        factors = {role: shipped[f"{role}_table"].to(torch.bfloat16) for role in ("predecessor", "successor")}
    else:
        rows = embedding().float()
        factors = {}
        for role in ("predecessor", "successor"):
            inner = torch.nn.functional.linear(rows, state[f"{prefix}{role}_mlp.input_projection.weight"].float())
            mlp = torch.nn.functional.linear(
                torch.nn.functional.silu(inner), state[f"{prefix}{role}_mlp.output_projection.weight"].float()
            )
            factors[role] = (state[f"{prefix}{role}_codebook"].float() + mlp).to(torch.bfloat16)
    weights = {k: v for k, v in state.items() if not k.startswith("bigram_selector.")}
    weights["candidate_selector.predecessor_codebook"] = factors["predecessor"].contiguous()
    weights["candidate_selector.successor_codebook"] = factors["successor"].contiguous()
    weights["candidate_selector.hidden_projection.weight"] = state["bigram_selector.hidden_projection.weight"]
    for layer in dfl.get("kv_reader_layers") or {}:
        # build_dflash2_from_hf writes a layer with its own cache, which add_kv_readers replaces
        prefix = f"layers.{layer}.self_attn."
        for name in [n for n in weights if n.startswith(prefix)]:
            del weights[name]
        own = next(i for i in range(config["num_hidden_layers"]) if str(i) not in dfl["kv_reader_layers"])
        for name in [n for n in weights if n.startswith(f"layers.{own}.self_attn.")]:
            weights[prefix + name.split(".self_attn.")[1]] = weights[name].clone()
    if dfl.get("no_conv"):
        add_identity_convs(weights, config["num_hidden_layers"], config["hidden_size"], dfl["conv_group_size"])
    scales = [
        state[f"bigram_selector.depth_conditioner.{name}_log_scale"].float().exp().numpy()[: block - 1]
        for name in ("unary", "correction")
    ]
    config["dflash_config"] = {
        **{k: v for k, v in dfl.items() if k != "bigram_selector"},
        "selector_rank": int(selector["rank"]),
        "selector_top_k": top_k,
        "block_size": block,
    }
    config["block_size"] = block
    work.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(work / "model.safetensors"))
    (work / "config.json").write_text(json.dumps(config, indent=1))
    return work, scales, int(selector.get("hidden_context", 1))


def add_identity_convs(weights: dict, layers: int, hidden: int, group: int) -> None:
    """The exporter expects the dynamic convolutions; a drafter without them gets identities, which strip_convs removes."""
    for layer in range(layers):
        for kind in ("attention_conv", "mlp_conv"):
            base = torch.zeros(2, 2, hidden, dtype=torch.bfloat16)
            base[:, 0] = 1
            weights[f"layers.{layer}.{kind}.base_kernel"] = base
            weights[f"layers.{layer}.{kind}.kernel_projection.weight"] = torch.zeros(
                4 * hidden // group, hidden, dtype=torch.bfloat16
            )


def _prune(graph) -> None:
    needed, live = {o.name for o in graph.output}, []
    for node in reversed(graph.node):
        if any(o in needed for o in node.output if o):
            live.append(node)
            needed.update(n for n in node.input if n)
    del graph.node[:]
    graph.node.extend(reversed(live))
    fk._remove_unused_initializers(graph)
    del graph.value_info[:]


def strip_convs(model, layers: int) -> int:
    """Rewires every sublayer around its convolutions: norm -> projections -> residual."""
    graph = model.graph
    producer = {o: n for n in graph.node for o in n.output if o}
    rename = {}
    for layer in range(layers):
        for kind in ("attention_conv", "mlp_conv"):
            prefix = f"/dflash2/layers.{layer}/{kind}"
            for side in ("prepare", "finish"):
                source = producer[f"{prefix}/{side}/term0/Mul/output_0"].input[0]
                rename[f"{prefix}/{side}/sum1/Add/output_0"] = source
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
    _prune(graph)
    return len(rename)


def two_row_gate(model, block: int) -> None:
    """The selector's gate reads the hidden states of a depth and of the row before it."""
    graph = model.graph
    index = next(i for i, n in enumerate(graph.node) if n.name == "/dflash2/selector/hidden_projection/MatMul")
    gate = graph.node[index]
    ends = numpy_helper.from_array(np.asarray([block - 1], dtype=np.int64), "dflash2.gate.ends")
    graph.initializer.append(ends)
    nodes = [
        helper.make_node("Slice", ["/dflash2/select/Reshape/output_0", "dflash2.const.7", "dflash2.gate.ends", "dflash2.const.8"],
                         ["/dflash2/gate/previous"], "/dflash2/gate/Slice"),
        helper.make_node("Reshape", ["/dflash2/gate/previous", "dflash2.const.6"], ["/dflash2/gate/previous2d"], "/dflash2/gate/Reshape"),
        helper.make_node("Concat", [gate.input[0], "/dflash2/gate/previous2d"], ["/dflash2/gate/rows"], "/dflash2/gate/Concat", axis=-1),
    ]
    gate.input[0] = "/dflash2/gate/rows"
    for offset, node in enumerate(nodes):
        graph.node.insert(index + offset, node)


def set_windows(model, windows: list[int]) -> None:
    for node in model.graph.node:
        if node.op_type == "PagedAttention":
            layer = int(node.name.split("layers.")[1].split("/")[0])
            fk._set_int(node, "local_window_size", windows[layer])


def _external(base: Path, graph, name: str) -> np.ndarray:
    return numpy_helper.to_array(next(t for t in graph.initializer if t.name == name), str(base)).astype(np.float32)


def add_kv_readers(model, weights, base: Path, state: dict, readers: dict[int, int], features: int, eps: float) -> int:
    """Layers that read the KV cache of a target layer replace the ones that build_dflash2_from_hf wrote in their place."""
    graph = model.graph
    order = sorted(readers)
    target = onnx.load(base / target_name(base), load_external_data=False).graph
    caches = {n.input[3]: n for n in target.node if n.op_type == "DynamicSparseAttention"}

    def initializer(name: str, value: np.ndarray) -> str:
        graph.initializer.append(numpy_helper.from_array(value, name))
        return name

    aux = next(i for i in graph.input if i.name == "aux_hidden_states")
    aux.type.tensor_type.shape.dim[-1].dim_value = features + ID_COLUMNS * len(order)
    first = next(n for n in graph.node if "aux_hidden_states" in n.input)
    first.input[0] = "/ubtree/aux/features"
    vi = helper.make_tensor_value_info
    graph.input.append(vi("target_kv_rows", TensorProto.INT32, [8]))
    front = [
        helper.make_node("UBTreeKvRows", ["aux_hidden_states", "cumulative_sequence_lengths", "past_sequence_lengths", "target_kv_rows"],
                         ["/ubtree/kv/positions", "/ubtree/kv/counts", "/ubtree/aux/features"], "/ubtree/kv/Rows", domain=OPS_DOMAIN,
                         layers=len(order), id_column=features),
    ]
    inv_freq = initializer("ubtree.inv_freq", (1.0 / (1e7 ** (np.arange(0, 64, 2, dtype=np.float64) / 64))).astype(np.float32))
    for index, layer in enumerate(order):
        source, prefix, reader = readers[layer], f"/dflash2/layers.{layer}/attn", f"layers.{layer}.self_attn.reader."
        nodes = {n.name: n for n in graph.node}
        rows = nodes[f"{prefix}/qkv_rows/Concat"].input[0]
        qkv, o_proj = nodes[f"{prefix}/qkv_proj/MatMul"], nodes[f"{prefix}/o_proj/MatMul"]
        kernels = {
            "qkv": torch.cat([state[f"{reader}{k}_proj.weight"] for k in "qkv"]), "o": state[f"{reader}o_proj.weight"]
        }
        names = {}
        for kind, kernel in kernels.items():
            packed, scales = build_package.fast_quant_prepack_batch(kernel.to(torch.bfloat16).contiguous(), bits=4, block_size=32, is_qmoe=False)
            packed, scales = packed.cpu().view(torch.uint8).numpy(), scales.cpu().view(torch.uint16).numpy()
            name = f"dflash2.layers.{layer}.reader.{kind}_proj.MatMul.weight"
            names[kind] = [
                weights.add(graph, f"{name}.qweight", packed, TensorProto.UINT8, packed.shape),
                weights.add(graph, f"{name}.scales", scales, TensorProto.BFLOAT16, scales.shape),
            ]
        qkv.input[0], qkv.input[1], qkv.input[2] = rows, *names["qkv"]
        fk._set_int(qkv, "N", 9216)
        o_proj.input[0], o_proj.input[1], o_proj.input[2] = f"{prefix}/KvAttention/output_0", *names["o"]
        fk._set_int(o_proj, "K", 4096)
        cache = caches[f"past_key_values.{source}.key"]
        base_name = f"dflash2.layers.{layer}.reader"
        vectors = [
            initializer(f"{base_name}.{kind}", state[f"{reader}{kind}{suffix}"].float().numpy())
            for kind, suffix in (("q_norm", ".weight"), ("k_norm", ".weight"), ("sink", ""))
        ] + [
            initializer(f"{base_name}.{kind}_scale", _external(base, target, cache.input[slot]).reshape(2, 256))
            for kind, slot in (("key", 18), ("value", 19))
        ]
        for tail in ("key", "value"):
            graph.input.append(vi(f"target_{tail}.{source}", TensorProto.INT8, [1, 2, "kv_capacity", 256]))
        attention = helper.make_node(
            "UBTreeKvAttention",
            [qkv.output[0], "/ubtree/kv/positions", "/ubtree/kv/counts", f"target_key.{source}", f"target_value.{source}", *vectors, inv_freq],
            [f"{prefix}/KvAttention/output_0", f"{prefix}/KvAttention/partials"], f"{prefix}/KvAttention", domain=OPS_DOMAIN,
            layer=index, layers=len(order), epsilon=eps,
        )
        graph.node.insert(list(graph.node).index(qkv) + 1, attention)
    for offset, node in enumerate(front):
        graph.node.insert(offset, node)
    # the other layers keep their caches under consecutive numbers
    own = [int(n.name.split("layers.")[1].split("/")[0]) for n in graph.node if n.op_type == "PagedAttention"]
    own = [layer for layer in own if layer not in readers]
    dropped = {f"{kind}.{layer}.{tail}" for layer in order for kind in ("past_key_values", "present") for tail in ("key", "value")}
    for values in (graph.input, graph.output):
        kept = [v for v in values if v.name not in dropped]
        del values[:]
        values.extend(kept)
    _prune(graph)
    rename = {f"{kind}.{layer}.{tail}": f"{kind}.{i}.{tail}" for i, layer in enumerate(own)
              for kind in ("past_key_values", "present") for tail in ("key", "value")}
    for value in [*graph.input, *graph.output]:
        value.name = rename.get(value.name, value.name)
    for node in graph.node:
        for names in (node.input, node.output):
            for i, name in enumerate(names):
                names[i] = rename.get(name, name)
    add_ops_domain(model)
    return len(own)


def compact(model, out: Path, name: str, alignment: int = 4096) -> None:
    """Drops the parts of an external data file that the graph no longer reads."""
    entries = {}
    for tensor in model.graph.initializer:
        fields = {e.key: e for e in tensor.external_data}
        if fields and fields["location"].value == name:
            key = int(fields["offset"].value), int(fields["length"].value)
            entries.setdefault(key, []).append(fields["offset"])
    source, packed = out / name, out / f"{name}.packed"
    with open(source, "rb") as src, open(packed, "wb") as dst:
        for (offset, length), users in sorted(entries.items()):
            dst.write(b"\0" * (-dst.tell() % alignment))
            for entry in users:
                entry.value = str(dst.tell())
            src.seek(offset)
            dst.write(src.read(length))
    os.replace(packed, source)


def add_ops_domain(model) -> None:
    if all(o.domain != OPS_DOMAIN for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid(OPS_DOMAIN, 1))


def write_target(base: Path, out: Path, taps: list[int], sources: list[int]) -> None:
    """A copy of the target graph whose aux_hidden_states holds the features of ``taps``, then the blocks that the indexers
    of the layers ``sources`` selected."""
    name = target_name(base)
    model = onnx.load(base / name, load_external_data=False)
    graph = model.graph
    concat = next(n for n in graph.node if "aux_hidden_states" in n.output)
    produced = {o for n in graph.node for o in n.output if o}
    head = next(n for n in graph.node if n.op_type == "MatMulNBits" and "logits" in n.output)
    inputs = []
    for tap in taps:
        prefix = f"v_model.layers.{tap + 1}.attn_hyper_connection.HyperConnectionPreMix_"
        found = [o for o in produced if re.fullmatch(re.escape(prefix) + r"\d+", o)]  # not a cast of the feature
        if len(found) > 1:
            raise SystemExit(f"the target has several features for tap {tap}: {found}")
        inputs.append(found[0] if found else head.input[0])
        if not found and tap != 39:
            raise SystemExit(f"the target has no feature for tap {tap}")
    ids = []
    for source in sources:
        attention = next(n for n in graph.node if n.op_type == "DynamicSparseAttention" and n.input[3] == f"past_key_values.{source}.key")
        ids.append(helper.make_node("UBTreeBlockIds", [attention.input[7]], [f"ubtree.block_ids.{source}"], f"ubtree/BlockIds.{source}",
                                    domain=OPS_DOMAIN))
        graph.node.insert(1 + max(i for i, n in enumerate(graph.node) if attention.input[7] in n.output), ids[-1])
        inputs.append(ids[-1].output[0])
    if ids:
        add_ops_domain(model)
    # the Concat has to follow the last feature
    graph.node.remove(concat)
    del concat.input[:]
    concat.input.extend(inputs)
    last = max(i for i, n in enumerate(graph.node) if set(n.output) & set(inputs))
    graph.node.insert(last + 1, concat)
    info = next(o for o in graph.output if o.name == "aux_hidden_states")
    info.type.tensor_type.shape.dim[-1].dim_value = 2048 * len(taps) + ID_COLUMNS * len(sources)
    del graph.value_info[:]
    (out / name).unlink()
    onnx.save(model, out / name)


def shared_embedding(base: Path) -> dict:
    names = {"model.embed_tokens.weight", "model.embed_tokens.weight.row_scales"}
    found = {}
    for graph in (target_name(base), "ubtree.onnx"):
        for tensor in onnx.load(base / graph, load_external_data=False).graph.initializer:
            if tensor.name in names and tensor.name not in found and tensor.external_data:
                ext = {e.key: e.value for e in tensor.external_data}
                found[tensor.name] = {
                    "location": ext["location"], "offset": int(ext["offset"]), "length": int(ext["length"]),
                    "dtype": tensor.data_type, "dims": list(tensor.dims),
                }
    if set(found) != names:
        raise ValueError(f"no shared embedding in {base}: {sorted(found)}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--drafter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/home/tlwu/tmp/swap_drafter"))
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--full-head", action="store_true", help="keep every row of the drafter's LM head")
    parser.add_argument("--readme", type=Path)
    args = parser.parse_args()
    base, out = args.base, args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((base / "genai_config.json").read_text())
    section = config["model"]["dflash2"]
    block = int(section["block_size"])
    for entry in base.iterdir():
        if entry.is_file() and entry.name not in DRAFTER_FILES:
            os.link(entry, out / entry.name)

    (out / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n")
    converted, scales, context = convert(args.drafter, args.work / out.name, block, args.top_k)
    arch = gb.DFlashArchSpec.from_hf_dir(converted)
    taps, premix = target_feature_taps(onnx.load(base / target_name(base), load_external_data=False))
    if not premix:
        raise SystemExit("the target exports the wrong kind of features")
    trained = json.loads((args.drafter / "config.json").read_text())
    dfl = trained["dflash_config"]
    readers = {int(layer): int(source) for layer, source in (dfl.get("kv_reader_layers") or {}).items()}
    if list(arch.target_layer_ids) != taps or readers:
        write_target(base, out, list(arch.target_layer_ids), [readers[layer] for layer in sorted(readers)])
    windows = [dfl.get("long_window") if kind == "full_attention" else trained["sliding_window"] for kind in trained["layer_types"]]
    base_drafter = onnx.load(base / "ubtree.onnx", load_external_data=False)
    positions = next(int(t.dims[0]) for t in base_drafter.graph.initializer if t.name == "dflash2.cos_cache")
    gb.build_dflash2_from_hf(
        converted, out, shared_embedding(base), build_package.fast_quant_prepack_batch, max_position=positions,
        dflash_arch=dataclasses.replace(arch, is_causal=True), filename="ubtree.onnx",
        int4_lm_head=source_int4_lm_head(HEAD_SOURCE), selector_depth_scales=tuple(np.asarray(s) for s in scales),
    )
    weights = fk._Weights(out)
    model = onnx.load(out / "ubtree.onnx", load_external_data=False)
    if context == 2:
        two_row_gate(model, block)
    set_windows(model, windows)
    counts = {}
    if dfl.get("no_conv"):
        counts["removed convs"] = strip_convs(model, arch.num_hidden_layers)
    else:
        counts["transitions"] = fk.fuse_draft_transitions(model, block)
    if not args.full_head:
        counts["head"] = fk.shrink_draft_head(model, weights)
    counts["scores"] = fk.fuse_draft_scores(model)
    if readers:
        counts["own caches"] = add_kv_readers(model, weights, base, load_file(str(args.drafter / "model.safetensors")), readers,
                                              2048 * len(arch.target_layer_ids), trained["rms_norm_eps"])
        shutil.copy(OPS_LIBRARY, out)
        for part in (config["model"]["decoder"], section):
            part["session_options"]["custom_ops_library"] = OPS_LIBRARY.name
    if not all(counts.values()):
        raise SystemExit(f"a drafter rewrite did not apply: {counts}")
    weights.save(model.graph, out, "fused_drafter.data")
    if readers:
        compact(model, out, "ubtree.onnx.data")
    fk._replace_model(model, out / "ubtree.onnx")
    section.update(
        num_hidden_layers=arch.num_hidden_layers - len(readers), num_key_value_heads=arch.num_key_value_heads, head_size=arch.head_dim,
        selector_top_k=arch.selector_top_k, mask_token_id=arch.mask_token_id, sliding_window=max(windows),
    )
    (out / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n")
    if args.readme:
        (out / "README.md").write_bytes(args.readme.read_bytes())
    print(f"{out}: {counts}, {arch.num_hidden_layers} layers, rank {arch.selector_rank}, K {arch.selector_top_k}")


if __name__ == "__main__":
    main()
