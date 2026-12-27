"""Trains UBTree drafters for Qwen4-35B-A3B from scratch; several drafters can share every target pass.

``--slots`` is a JSON list, one entry per drafter: ``{"name", "init", "teacher", "weighting", "gamma", "lr"}``. All slots
see the same sequences, anchors and target features, so their curves and checkpoints are paired; block size, taps,
attention windows and target KV readers come from each slot's checkpoint config.

* the drafter's LM head has the rows of the served one only (``ScratchTarget.draft_head``);
* teacher ``full``: KL(target at T=1 || drafter) over that vocabulary; ``filtered``: the same against the distribution
  that sampling uses (top-k 20, top-p 0.95 of the target);
* weighting ``decay``: depth j weighs exp(-(j-1)/gamma); ``survival``: the detached probability that a tree step reaches
  depth j, i.e. the product of the teacher mass on the selector's two best tokens at the depths before it (with a floor);
* optimizer ``adamw`` (FSDP), or ``muon`` for the backbone's matrices with AdamW for everything else: that backbone is
  replicated, because Muon needs whole matrices, and runs in BF16 on FP32 master weights like the FSDP one.

  torchrun --standalone --nproc-per-node 8 -m qwen4.scratch.train --slots slots.json --data data/x --output ckpt/pilot
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from muse import train_ubtree as base
from muse.data.pack import PackedDataset
from muse.sampling import sparse_target_probs
from nemochonk import train_dflash2 as scratch_base
from qwen4.scratch.target import DEFAULT_TARGET_PATH, gather_kv, load_target

SLOT_ATTRS = ("args", "draft", "selector_params", "selector_trainable", "backbone_trainable", "optimizers", "schedulers",
              "config_dict", "block", "window", "layer_ids", "mask_token_id", "support", "depth_weights", "kv_layers", "replicated")
HITS = (1, 2, 4)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slots", required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--target", default=DEFAULT_TARGET_PATH)
    p.add_argument("--ngram-device", default="cpu")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-tokens", type=float, default=0, help="optimizer steps = tokens / mean tokens per step")
    p.add_argument("--stop-step", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lr-selector", type=float, default=0.0)
    p.add_argument("--lr-rest", type=float, default=6e-4, help="AdamW parameters of a Muon slot's backbone")
    p.add_argument("--schedule", choices=["cosine", "wsd"], default="wsd")
    p.add_argument("--warmup-ratio", type=float, default=0.02)
    p.add_argument("--decay-ratio", type=float, default=0.2)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-anchors", type=int, default=512)
    p.add_argument("--selector-weight", type=float, default=1.0)
    p.add_argument("--survival-floor", type=float, default=0.1)
    p.add_argument("--full-head", action="store_true", help="train over the whole vocabulary, not the served head's rows")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--chunk-blocks", type=int, default=64)
    p.add_argument("--max-len", type=int, default=32768)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--keep", type=int, default=6)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    return p


class Trainer(scratch_base.Trainer):
    def __init__(self, args, slots: list[dict]) -> None:
        self.args = args
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(args.seed + self.rank)
        random.seed(args.seed + self.rank)
        self.target = load_target(args.target, device=self.device, ngram_device=args.ngram_device or None)
        self.head, self.head_ids, self.head_rows = self.target.draft_head(args.full_head)
        self.datasets = [PackedDataset(path) for path in args.data]
        self.items = [(d, i) for d, ds in enumerate(self.datasets) for i in range(len(ds))]
        per_step = self.world * args.grad_accum
        if args.max_tokens and not args.max_steps:
            mean = np.mean([min(int(self.datasets[d].lengths[i]), args.max_len) for d, i in self.items])
            args.max_steps = max(1, round(args.max_tokens / (mean * per_step)))
        self.total_steps = args.max_steps or max(1, int(len(self.items) // per_step * args.epochs))
        self.slots = []
        for spec in slots:
            merged = {**vars(args), "gamma": 7.0, "teacher": "full", "weighting": "decay", "optimizer": "adamw", **spec}
            merged["output"] = os.path.join(args.output, spec["name"])
            self.args = argparse.Namespace(**merged)
            self.step = self.micro = 0
            self._build_draft()
            self._build_optimizer()
            if args.resume:
                self._load_resume()
            self.slots.append({"name": spec["name"], "step": self.step, "micro": self.micro,
                               **{a: getattr(self, a) for a in SLOT_ATTRS}})
        if len({(s["step"], s["micro"]) for s in self.slots}) != 1:
            raise ValueError("slots resumed at different steps")
        self.args = args
        self.taps = sorted({t for s in self.slots for t in s["layer_ids"]})
        self.kv_union = sorted({t for s in self.slots for t in s["kv_layers"]})
        self.max_depth = max(s["block"] for s in self.slots) - 1

    def _activate(self, slot):
        for attr in SLOT_ATTRS:
            setattr(self, attr, slot[attr])

    def _build_draft(self) -> None:
        from specforge.modeling.draft.ubtree import DFlashHiddenBigramSelector
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        from qwen4.scratch.model import load_scratch

        args = self.args
        DFlashHiddenBigramSelector.forward = base._selector_forward
        draft = load_scratch(args.init)
        draft.config._attn_implementation = "flex_attention"
        self.block, self.window = int(draft.block_size), draft.sliding_window
        self.layer_ids, self.mask_token_id = list(draft.target_layer_ids), int(draft.mask_token_id)
        self.support = int(draft.config.dflash_config["bigram_selector"]["training_kl_support_k"])
        self.kv_layers = draft.kv_layers
        self.depth_weights = torch.exp(-torch.arange(self.block - 1, dtype=torch.float32) / args.gamma).to(self.device)
        draft.to(self.device).train()
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        self.selector_params = list(draft.bigram_selector.parameters())
        self.replicated = args.optimizer == "muon"
        if not self.replicated:
            for layer in draft.layers:
                fully_shard(layer, mp_policy=policy)
            fully_shard(draft, mp_policy=policy, ignored_params=set(self.selector_params))
        self.draft = draft
        self.config_dict = json.load(open(os.path.join(args.init, "config.json")))

    def _build_optimizer(self) -> None:
        super()._build_optimizer()
        if not self.replicated:
            return
        args = self.args
        matrices = [p for p in self.backbone_trainable if p.ndim == 2]
        rest = [p for p in self.backbone_trainable if p.ndim != 2]
        schedule = self.schedulers[1].lr_lambdas[0]
        muon = torch.optim.Muon(matrices, lr=args.lr, weight_decay=args.weight_decay, momentum=0.95,
                                adjust_lr_fn="match_rms_adamw")
        adamw = torch.optim.AdamW([{"params": rest, "lr": args.lr_rest, "weight_decay": 0.0}], betas=(0.9, 0.95), eps=1e-8,
                                  fused=True)
        self.optimizers = [self.optimizers[0], muon, adamw]
        self.schedulers = [self.schedulers[0], *(torch.optim.lr_scheduler.LambdaLR(o, schedule) for o in (muon, adamw))]

    def _reduce_and_clip(self) -> float:
        if self.replicated and self.world > 1:  # the base class averages the selector's gradients only
            grads = [p.grad for p in self.backbone_trainable if p.grad is not None]
            flat = torch.cat([g.reshape(-1) for g in grads])
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            offset = 0
            for g in grads:
                g.copy_(flat[offset : offset + g.numel()].view_as(g))
                offset += g.numel()
        return super()._reduce_and_clip()

    def _run_draft(self, **inputs):
        if not self.replicated:
            return self.draft(**inputs)
        selector = {id(p) for p in self.selector_params}
        cast = {n: p.to(torch.bfloat16) for n, p in self.draft.named_parameters() if id(p) not in selector}
        return torch.func.functional_call(self.draft, cast, kwargs=inputs)

    # -- target ------------------------------------------------------------------------------------
    @torch.no_grad()
    def target_step(self, tokens: np.ndarray, response_start: int) -> dict:
        length = len(tokens)
        ids = torch.from_numpy(tokens.astype(np.int64)).to(self.device)
        anchors = self._sample_anchors(length, response_start)
        if anchors.numel() < 2:
            anchors = anchors.repeat(2)[:2]
        final, taps, captured = self.target.features(ids, self.taps, self.kv_union)
        index = anchors[:, None] + 1 + torch.arange(self.max_depth, device=self.device)
        rows = (index - 1).clamp(max=length - 1)
        # Anchors overlap: the sampling distribution is computed once per distinct row.
        unique, inverse = rows.flatten().unique(return_inverse=True)
        parts = [sparse_target_probs(self.target.true_logits(final[r]), 1.0, self.args.top_k, self.args.top_p)
                 for r in unique.split(1024)]
        t_ids = torch.cat([p[0] for p in parts])[inverse].view(*rows.shape, -1)
        t_probs = torch.cat([p[1] for p in parts])[inverse].view(*rows.shape, -1)
        t_rows = self.head_rows[t_ids]
        t_probs = torch.where(t_rows >= 0, t_probs, 0.0)  # tokens the served drafter cannot propose
        t_ids = t_rows.clamp(min=0)
        return {"ids": ids, "anchors": anchors, "final": final, "taps": taps, "index": index, "rows": rows,
                "t_ids": t_ids, "t_probs": t_probs, "kv": gather_kv(captured, self.kv_union, anchors) if captured else None}

    # -- drafter -----------------------------------------------------------------------------------
    def _chunk(self, tables, hidden, sel_hidden, labels, predecessors, valid, teacher_hidden, t_ids, t_probs):
        args = self.args
        unary = F.linear(hidden, self.head).float()  # t_ids and top_rows are rows of the trimmed head
        top_logits, top_rows = unary.topk(self.support, dim=-1)
        candidates = self.head_ids[top_rows]
        scores = self.draft.bigram_selector("score", sel_hidden, predecessors, candidates, top_logits, *tables).float()
        with torch.no_grad():
            mass = (t_probs[..., None, :] * (t_ids[..., None, :] == top_rows[..., :, None])).sum(-1)  # [n, D, support]
        if args.teacher == "filtered":
            log_q = unary.gather(-1, t_ids) - unary.logsumexp(-1, keepdim=True)
            kl = (t_probs * (t_probs.clamp_min(1e-20).log() - log_q)).sum(-1)
            covered = mass.sum(-1)
            teacher = mass / covered[..., None].clamp_min(1e-9)
            sel_kl = (teacher * (teacher.clamp_min(1e-20).log() - scores.log_softmax(-1))).sum(-1) * (covered > 0)
        else:
            from specforge.core.ubtree import candidate_restricted_forward_kl

            with torch.no_grad():
                t_logits = F.linear(teacher_hidden, self.head).float()
                t_log = t_logits.log_softmax(-1)
            kl = (t_log.exp() * (t_log - unary.log_softmax(-1))).sum(-1)
            sel_kl = candidate_restricted_forward_kl(t_logits.gather(-1, top_rows), scores)
        with torch.no_grad():
            v = valid.float()
            best = scores.topk(max(HITS), dim=-1).indices
            hits = mass.gather(-1, best).cumsum(-1)[..., [h - 1 for h in HITS]]  # teacher mass on the best 1 / 2 / 4
            recall = mass[..., :16].sum(-1, keepdim=True)
            if args.weighting == "survival":
                reach = torch.cumprod(hits[..., 1], dim=1)
                reach = torch.cat([torch.ones_like(reach[:, :1]), reach[:, :-1]], dim=1)
                weight = v * (args.survival_floor + (1 - args.survival_floor) * reach)
            else:
                weight = v * self.depth_weights
            right = candidates.gather(-1, best[..., :1])[..., 0] == labels
        kl_sum, sel_sum = (kl * weight).sum(), (sel_kl * weight).sum()
        with torch.no_grad():
            stats = torch.stack([weight.sum(), kl_sum, sel_sum, v.sum(), (right.float() * v).sum()])
            depth = torch.cat([(torch.cat([hits, recall], -1) * v[..., None]).sum(0), v.sum(0)[:, None]], -1)  # [D, 5]
        return kl_sum + args.selector_weight * sel_sum, stats, depth

    def draft_step(self, f: dict):
        from specforge.core.chunking import checkpointed_chunk_reduce

        args, block, depth = self.args, self.block, self.block - 1
        ids, anchors = f["ids"], f["anchors"]
        length, num = int(ids.numel()), int(anchors.numel())
        windows = self.draft.windows
        ctx_start = 0 if None in windows.values() else max(0, int(anchors[0]) - (max(windows.values()) - 1))
        ctx_end = int(anchors[-1])
        context = torch.cat([f["taps"][t][ctx_start:ctx_end] for t in self.layer_ids], dim=-1).unsqueeze(0)
        offsets = torch.arange(block, device=self.device)
        noise = torch.full((num, block), self.mask_token_id, dtype=torch.long, device=self.device)
        noise[:, 0] = ids[anchors]
        position_ids = torch.cat([torch.arange(ctx_start, ctx_end, device=self.device),
                                  (anchors[:, None] + offsets).reshape(-1)]).unsqueeze(0)
        masks = {kind: base.flex_block_mask(anchors - ctx_start, ctx_end - ctx_start, block, window, self.device,
                                            block_causal=True) for kind, window in windows.items()}
        extra = {"kv_features": {t: f["kv"][t] for t in self.kv_layers}} if self.kv_layers else {}
        hidden = self._run_draft(
            position_ids=position_ids, noise_embedding=self.target.raw_embed(noise).reshape(1, num * block, -1),
            target_hidden=context, attention_mask=masks, kernel_options={"BACKEND": "TRITON"}, **extra,
        ).reshape(num, block, -1)
        index = f["index"][:, :depth]
        labels = torch.where(index < length, ids[index.clamp(max=length - 1)], torch.full_like(index, -1))
        rows = f["rows"][:, :depth]
        tables = self.draft.bigram_selector("tables", self.target.embed_weight)
        loss, stats, per_depth = checkpointed_chunk_reduce(
            functools.partial(self._chunk, tables), hidden[:, 1:].contiguous(), self.draft.selector_hidden(hidden).contiguous(),
            labels, ids[rows], index < length, f["final"][rows], f["t_ids"][:, :depth], f["t_probs"][:, :depth],
            chunk_size=args.chunk_blocks, dim=0,
        )
        (loss / stats[0].clamp_min(1) / args.grad_accum).backward()
        return stats.detach(), per_depth.detach(), num

    # -- loop --------------------------------------------------------------------------------------
    def train(self) -> None:
        args = self.args
        stream = self._iterate()
        for _ in range(self.micro):
            next(stream)
        count = len(self.slots)
        totals = torch.zeros(count, 5, device=self.device)
        depths = [torch.zeros(s["block"] - 1, 5, device=self.device) for s in self.slots]
        norms, tokens_seen, start = [0.0] * count, 0, time.time()
        stop = min(args.stop_step or self.total_steps, self.total_steps)
        while self.step < stop:
            for _ in range(args.grad_accum):
                d, item = next(stream)
                tokens, response_start = self.datasets[d][item]
                tokens = tokens[: args.max_len]
                tokens_seen += len(tokens)
                features = self.target_step(tokens, response_start)
                for k, slot in enumerate(self.slots):
                    self._activate(slot)
                    stats, per_depth, _ = self.draft_step(features)
                    totals[k] += stats
                    depths[k] += per_depth
                del features
                self.micro += 1
            for k, slot in enumerate(self.slots):
                self._activate(slot)
                norms[k] = self._reduce_and_clip()
                for optimizer, scheduler in zip(self.optimizers, self.schedulers):
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            self.step += 1
            if self.step % args.log_every == 0:
                dist.all_reduce(totals)
                elapsed = time.time() - start
                for k, slot in enumerate(self.slots):
                    dist.all_reduce(depths[k])
                    rate = depths[k][:, :4] / depths[k][:, 4:].clamp_min(1)  # hit1, hit2, hit4, recall16 per depth
                    t = totals[k]
                    record = {
                        "name": slot["name"], "step": self.step,
                        "kl": round(float(t[1] / t[0].clamp_min(1)), 4), "sel_kl": round(float(t[2] / t[0].clamp_min(1)), 4),
                        "sel_acc": round(float(t[4] / t[3].clamp_min(1)), 4),
                        # tokens per step of a chain and of a tree with two candidates per depth, depths independent
                        "al1": round(1 + float(rate[:7, 0].cumprod(0).sum()), 3),
                        "al2": round(1 + float(rate[:7, 1].cumprod(0).sum()), 3),
                        "hit1": [round(v, 3) for v in rate[:7:2, 0].tolist()],
                        "hit2": [round(v, 3) for v in rate[:7:2, 1].tolist()],
                        "recall16": [round(v, 3) for v in rate[:7:2, 3].tolist()],
                        "grad": round(float(norms[k]), 3), "lr": round(slot["optimizers"][1].param_groups[0]["lr"], 7),
                        "tok_s": round(tokens_seen * self.world / elapsed), "min": round(elapsed / 60, 1),
                    }
                    if self.rank == 0:
                        print(json.dumps(record), flush=True)
                        with open(os.path.join(slot["args"].output, "train_log.jsonl"), "a") as handle:
                            handle.write(json.dumps(record) + "\n")
                    depths[k].zero_()
                totals.zero_()
                if self.rank == 0 and self.step == args.log_every:
                    print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            if self.step % args.save_every == 0 or self.step == stop:
                for slot in self.slots:
                    self._activate(slot)
                    self.save()
        self.args = args


def main() -> None:
    args = build_parser().parse_args()
    slots = json.load(open(args.slots))
    torch.backends.cuda.matmul.allow_tf32 = True
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    for slot in slots:
        os.makedirs(os.path.join(args.output, slot["name"]), exist_ok=True)
    if dist.get_rank() == 0:
        json.dump({"args": vars(args), "slots": slots}, open(os.path.join(args.output, "args.json"), "w"), indent=1)
    trainer = Trainer(args, slots)
    if dist.get_rank() == 0:
        print(f"steps {trainer.total_steps}, items {len(trainer.items)}, taps {trainer.taps}, kv {trainer.kv_union}", flush=True)
    trainer.train()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
