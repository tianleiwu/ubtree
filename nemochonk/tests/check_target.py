"""Validate ``nemochonk.model`` against the reference (``genai tools/python/nemochonk/pytorch_ref.py``).

Per layer, both implementations get the same residual streams (no error accumulation) and every branch output is
compared; then both run a full forward and the final logits are compared (KLD, top-1 agreement). Use a prompt longer
than 2048 tokens to exercise the DSA top-2048 path.

  python -m nemochonk.tests.check_target --ours cuda:2 --ref cuda:3 --tokens 3000
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F

REF_DIR = "/home/tlwu/git/genai_nemochonk/tools/python/nemochonk"
PACKAGE = "/data/models/NemoChonk-Nano-95B-7A7B-Preview-ONNX/qmoe_mxfp4_int8_mtp"


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten().to(a.device), dim=0))


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float().to(a.device)
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def sample_tokens(n: int) -> torch.Tensor:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(f"{PACKAGE}/tokenizer.json")
    text = open(f"{REF_DIR}/pytorch_ref.py").read() + open(f"{REF_DIR}/build_package.py").read()
    ids = tok.encode(text).ids
    return torch.tensor([1] + ids[: n - 1], dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours", default="cuda:2")
    parser.add_argument("--ref", default="cuda:3")
    parser.add_argument("--tokens", type=int, default=3000)
    parser.add_argument("--skip-layers", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, REF_DIR)
    from pytorch_ref import NemoChonkRef, dequant_mxfp4 as ref_dequant

    from nemochonk.model import FINAL, NemoChonkText, dequant_mxfp4, stable_topk_desc

    t0 = time.time()
    ours = NemoChonkText(device=args.ours, verbose=True)
    print(f"ours loaded in {time.time() - t0:.0f}s")
    t0 = time.time()
    ref = NemoChonkRef("/data/models/NemoChonk-Nano-95B-A7B-Preview", device=args.ref, verbose=False)
    print(f"ref loaded in {time.time() - t0:.0f}s")

    L = ours.layers[5]
    a = dequant_mxfp4(L["e_w2"][:8], L["e_w2_scale"][:8])
    b = ref_dequant(L["e_w2"][:8], L["e_w2_scale"][:8])
    print("dequant exact:", torch.equal(a, b))
    ref_device = torch.cuda.device(args.ref)

    s = torch.randint(-4, 5, (64, 7000), device=args.ours).float() * 0.25
    s[s == 0] = torch.where(torch.rand_like(s[s == 0]) < 0.5, -0.0, 0.0)
    want = torch.sort(s, dim=-1, descending=True, stable=True).indices[:, :2048]
    got = stable_topk_desc(s, 2048)
    print("stable top-k exact:", torch.equal(want, got))

    tokens = sample_tokens(args.tokens)
    T = tokens.numel()
    print(f"T = {T}")
    if not args.skip_layers:
        streams = F.embedding(tokens.to(args.ours), ours.embed_weight).float().unsqueeze(1).repeat(1, 3, 1)
        worst = {}
        for idx, kind, has_moe in ours.blocks:
            Lo, Lr = ours.layers[idx], ref.layers[idx]
            sr = streams.to(args.ref)
            report = []
            routed = None
            if has_moe:
                xi = ours.read(streams, Lo["shortcut_read"], Lo["shortcut_norm"])
                routed = ours.routed_experts(Lo, xi)
                with ref_device:
                    want, _ = ref.routed_experts(Lr, ref.read(sr, Lr["shortcut_read"], Lr["shortcut_norm"]))
                report.append(("moe", cos(routed, want), rel(routed, want)))
            if kind in "M*":
                x = ours.read(streams, Lo["mixer_conn"][0], Lo["mixer_norm"])
                xr = ref.read(sr, Lr["mixer_conn"][0], Lr["mixer_norm"])
                report.append(("read", cos(x, xr), rel(x, xr)))
                y = ours.gdp(Lo, x) if kind == "M" else ours.attention(Lo, x)
                with ref_device:
                    yr = ref.gdp(Lr, xr) if kind == "M" else ref.attention(Lr, xr)
                report.append(("gdp" if kind == "M" else "attn", cos(y, yr), rel(y, yr)))
                streams = ours.write(streams, Lo["mixer_conn"], y)
                sr = streams.to(args.ref)
            if kind == "-" or has_moe:
                x = ours.read(streams, Lo["ffn_conn"][0], Lo["ffn_norm"])
                w1, w2 = (Lo["w1"], Lo["w2"]) if kind == "-" else (Lo["sw1"], Lo["sw2"])
                from nemochonk.model import relu2_clamped

                y = F.linear(relu2_clamped(F.linear(x, w1)), w2)
                streams = ours.write(streams, Lo["ffn_conn"], y.float() + routed.float() if routed is not None else y)
            line = " ".join(f"{n} cos={c:.6f} rel={r:.2e}" for n, c, r in report)
            print(f"layer {idx:2d} {kind}{'E' if has_moe else ' '} {line}")
            for n, c, r in report:
                worst[n] = min(worst.get(n, 1.0), c)
        print("worst cosine per branch:", {k: round(v, 6) for k, v in worst.items()})

    t0 = time.time()
    final, taps = ours.forward(tokens, capture=[5, 21, 39, 57, FINAL])
    torch.cuda.synchronize(args.ours)
    print(f"ours forward {time.time() - t0:.2f}s ({T / (time.time() - t0):.0f} tok/s incl. first-call overheads)")
    t0 = time.time()
    final, taps = ours.forward(tokens, capture=[5, 21, 39, 57, FINAL])
    torch.cuda.synchronize(args.ours)
    print(f"ours forward (warm) {time.time() - t0:.2f}s ({T / (time.time() - t0):.0f} tok/s)")
    with ref_device:
        hidden_ref = ref.forward(tokens, return_hidden=True)
    print("final hidden cos", cos(final, hidden_ref), "rel", rel(final, hidden_ref))
    lo = ours.logits(final).float()
    with ref_device:
        lr = torch.cat([ref._head_fp32(hidden_ref[s : s + 512]) for s in range(0, T, 512)]).to(args.ours)
    kld = (F.softmax(lr, -1) * (F.log_softmax(lr, -1) - F.log_softmax(lo, -1))).sum(-1)
    agree = (lo.argmax(-1) == lr.argmax(-1)).float().mean()
    print(f"logits: mean KLD {float(kld.mean()):.5f}, max {float(kld.max()):.4f}, top-1 agreement {float(agree):.4f}")
    late = slice(2048, T)
    if T > 2048:
        print(
            f"  positions >= 2048: mean KLD {float(kld[late].mean()):.5f}, "
            f"top-1 {float((lo[late].argmax(-1) == lr[late].argmax(-1)).float().mean()):.4f}"
        )
    print("taps:", {k: tuple(v.shape) for k, v in taps.items()})


if __name__ == "__main__":
    main()
