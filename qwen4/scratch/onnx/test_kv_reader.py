"""UBTreeKvRows / UBTreeKvAttention against the PyTorch reader that is trained (qwen4.scratch.model.TargetKVReader)."""
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from qwen4.scratch.model import TargetKVReader, partial_rope, reader_rows  # noqa: F401

LIB = "/home/tlwu/ubtree_qwen4_scratch/onnx/lib_kv/libubtree_ops.so"
PROVIDER = "/home/tlwu/eval_work/py_ort_ubtree_scratch/onnxruntime/capi/libonnxruntime_providers_cuda.so"
D = "com.dspine2"
torch.manual_seed(0)
torch.set_grad_enabled(False)
cap, width, layers = 9000, 10240 + 2048, 2
reader = TargetKVReader(2048, 1e-6).cuda().to(torch.bfloat16)
torch.nn.init.normal_(reader.sink, std=1.0)
for norm in (reader.q_norm, reader.k_norm):
    norm.weight.normal_(1.0, 0.1)
k_scale = (torch.rand(2, 256) * 0.02 + 0.01).float()
v_scale = (torch.rand(2, 256) * 0.02 + 0.01).float()
# keys that resemble the cache: some rows score high
key = (torch.randn(1, 2, cap, 256) * 40 * (1 + 0.5 * torch.randn(1, 1, cap, 1).abs())).clamp(-127, 127).round().to(torch.int8)
value = (torch.randn(1, 2, cap, 256) * 40).clamp(-127, 127).round().to(torch.int8)
inv_freq = 1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))
init = lambda n, t: numpy_helper.from_array(t.float().cpu().numpy(), n)  # noqa: E731


def graph(layer):
    nodes = [
        helper.make_node("Cast", ["aux_f"], ["aux"], to=T.BFLOAT16),
        helper.make_node("Cast", ["qkv_f"], ["qkv"], to=T.BFLOAT16),
        helper.make_node("UBTreeKvRows", ["aux", "cum", "past", "kv_rows"], ["pos", "counts", "feat"], domain=D, layers=layers, id_column=10240),
        helper.make_node("UBTreeKvAttention", ["qkv", "pos", "counts", "key", "value", "q_norm", "k_norm", "sink", "ks", "vs", "freq"],
                         ["out", "partials"], domain=D, layer=layer, layers=layers, epsilon=1e-6),
        helper.make_node("Cast", ["out"], ["out_f"], to=T.FLOAT),
        helper.make_node("Cast", ["feat"], ["feat_f"], to=T.FLOAT),
    ]
    vi = helper.make_tensor_value_info
    g = helper.make_graph(nodes, "g", [vi("aux_f", T.FLOAT, [None, width]), vi("qkv_f", T.FLOAT, [8, 9216]), vi("cum", T.INT32, [2]),
                                       vi("past", T.INT32, [1]), vi("kv_rows", T.INT32, [8]), vi("key", T.INT8, [1, 2, cap, 256]), vi("value", T.INT8, [1, 2, cap, 256])],
                          [vi("out_f", T.FLOAT, [8, 4096]), vi("pos", T.INT32, [layers, 2048]), vi("counts", T.INT32, [layers + 1]), vi("feat_f", T.FLOAT, [None, 10240])],
                          [init("q_norm", reader.q_norm.weight), init("k_norm", reader.k_norm.weight), init("sink", reader.sink),
                           init("ks", k_scale), init("vs", v_scale), init("freq", inv_freq)])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(D, 1)], ir_version=10)


ort.register_execution_provider_library("cuda_plugin", PROVIDER)
device = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider" or "cuda" in d.ep_name.lower()][0]
sessions = []
for layer in range(layers):
    so = ort.SessionOptions()
    so.register_custom_ops_library(LIB)
    so.add_provider_for_devices([device], {})
    sessions.append(ort.InferenceSession(graph(layer).SerializeToString(), so))
worst = 0.0
for committed in (1, 5, 63, 700, 2048, 2049, 2300, 5000, 8990):
    for layer in range(layers):
        rows = min(committed, 1 + committed % 8)
        aux = torch.randn(rows + 3, width)
        blocks = committed // 4
        ids = torch.full((layers, 512), -1)
        for i in range(layers):
            chosen = torch.randperm(blocks)[: min(512, blocks)]
            ids[i, : len(chosen)] = chosen
        coded = ids + 1
        aux[rows - 1, 10240:] = torch.cat([torch.cat([c // 256, c % 256]) for c in coded]).float()
        x = torch.randn(1, 8, 2048, device="cuda", dtype=torch.bfloat16)
        qkv = torch.cat([reader.q_proj(x), reader.k_proj(x), reader.v_proj(x)], -1)[0]
        # after a tree step the accepted rows are not contiguous in the cache
        kv_rows = np.sort(np.random.default_rng(committed).permutation(np.arange(1, 8))[: rows - 1]).astype(np.int32)
        kv_rows = np.concatenate([[0], kv_rows, np.arange(rows, 8)]).astype(np.int32)
        out, pos, counts, feat = sessions[layer].run(None, {"kv_rows": kv_rows, "aux_f": aux.numpy(), "qkv_f": qkv.float().cpu().numpy(),
                                                      "cum": np.array([0, rows + 8], np.int32), "past": np.array([committed - rows], np.int32),
                                                      "key": key.numpy(), "value": value.numpy()})
        token_list = (ids[layer][:, None] * 4 + torch.arange(4)).masked_fill(ids[layer][:, None] < 0, -1).flatten()[None]
        want, count = reader_rows(token_list, torch.tensor([committed]))
        n = int(count)
        assert (feat == aux[:, :10240].to(torch.bfloat16).float().numpy()).all()
        want = want.clone()
        recent = want[0] >= committed - rows
        recent[n:] = False
        want[0, recent] = committed - rows + torch.from_numpy(kv_rows).long()[want[0, recent] - (committed - rows)]
        assert counts[layer] == n and counts[layers] == committed, (committed, counts, n)
        assert (pos[layer][:n] == want[0, :n].numpy()).all(), committed
        k = (key[0].float() * k_scale[:, None])[:, want[0, :n]].transpose(0, 1)[None].cuda()
        v = (value[0].float() * v_scale[:, None])[:, want[0, :n]].transpose(0, 1)[None].cuda()
        ref = reader.float()
        gate_in = {"k": k, "v": v, "count": torch.tensor([n]).cuda(), "start": torch.tensor([committed]).cuda()}
        captured = {}
        hook = ref.o_proj.register_forward_pre_hook(lambda m, a: captured.update(x=a[0]))
        ref(x.float(), gate_in)
        hook.remove()
        reader.to(torch.bfloat16)
        expect = captured["x"][0].cpu().numpy()
        error = np.abs(out - expect).mean() / np.abs(expect).mean()
        worst = max(worst, error)
        print(f"committed {committed:5d} layer {layer}: rows read {n:5d}, relative error {error:.4f}")
print("worst", worst)
sys.exit(int(worst > 0.02))
