"""FSDP2 trainer for a from-scratch DFlash-2 drafter on NemoChonk-Nano-95B-A7B (frozen, colocated target).

Per rank and micro-step (one packed rollout): target pass (``nemochonk.model``; taps = wide-residual readouts) ->
draft pass over up to ``--num-anchors`` blocks of 16 (causal inside the block, SWA 2048 on the context) -> loss on
the 15 draft rows, weighted ``exp(-(j-1)/gamma)``:

* proposer: forward KL(target T=1 || softmax(target LM head(draft hidden))) over the full vocabulary;
* selector: ``CandidateSelector`` scores of the proposer's top-K candidates with the true predecessor token,
  KL(target restricted to the candidates || softmax(scores)).

An ``--init`` whose config has a ``bigram_selector`` (``nemochonk.init_ubtree``) trains UBTree's selector instead: factors
from the target embedding on top of the codebooks, per-depth scales, and the KL over ``training_kl_support_k``
candidates. With ``--names`` it can share every target pass with a DFlash 2 drafter as a paired control.

The selector is replicated (not FSDP-sharded; it runs a rank-dependent number of times per micro-step) and its
gradients are all-reduced every step. Schedules: ``cosine`` or ``wsd`` (warmup, constant, linear decay over the last
``--decay-ratio`` of ``--max-steps``), so a pilot run can be continued by the full run.

  torchrun --nproc-per-node 7 -m nemochonk.train_dflash2 --init ckpt/init_B --data data/train_packed --output ckpt/B
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from muse import train_ubtree as base
from muse.data.pack import PackedDataset
from nemochonk.target import CAPTURE_READOUT, DEFAULT_TARGET_PATH, load_nemochonk_target

LOG_DEPTHS = (1, 2, 4, 8, 15)
# Per-drafter state; the target, data and anchors are shared (pilot mode trains several drafters per target pass).
SLOT_ATTRS = ("args", "draft", "selector_params", "selector_trainable", "backbone_trainable", "optimizers",
              "schedulers", "config_dict", "top_k", "ubtree")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", nargs="+", required=True, help="DFlash-2 HF checkpoint directory to start from")
    parser.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="pilot mode: one name per --init; the drafters share every target pass, anchor set and batch, and each "
        "writes to <output>/<name>",
    )
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", default=DEFAULT_TARGET_PATH)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--stop-step", type=int, default=0, help="exit after this step (keeps the schedule)")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--lr-selector", type=float, default=0.0, help="default: --lr")
    parser.add_argument("--schedule", choices=["cosine", "wsd"], default="wsd")
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--decay-ratio", type=float, default=0.2)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--gamma", type=float, default=7.0, help="position decay of the loss weights")
    parser.add_argument("--selector-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.0, help="extra CE on the sampled rollout token")
    parser.add_argument("--chunk-blocks", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=32768)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--attention", choices=["flex", "sdpa"], default="flex")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--keep", type=int, default=6)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser


class Trainer(base.Trainer):
    block_causal = True

    def __init__(self, args) -> None:
        self.args = args
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(args.seed + self.rank)
        import random

        random.seed(args.seed + self.rank)
        self.target = load_nemochonk_target(args.target, device=self.device)
        self.datasets = [PackedDataset(path) for path in args.data]
        self.items = [(d, i) for d, ds in enumerate(self.datasets) for i in range(len(ds))]
        steps_per_epoch = len(self.items) // (self.world * args.grad_accum)
        self.total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
        self.slots = []
        shared = None
        for name, init in zip(args.names or [""], args.init):
            self.args = argparse.Namespace(
                **{**vars(args), "init": init, "output": os.path.join(args.output, name) if name else args.output}
            )
            self.step = 0
            self.micro = 0
            self._build_draft()
            layout = (self.block, self.window, tuple(self.layer_ids), self.mask_token_id)
            if shared not in (None, layout):
                raise ValueError(f"{init}: block/window/taps/mask {layout} differ from the first drafter {shared}")
            shared = layout
            self._build_optimizer()
            if args.resume:
                self._load_resume()
            self.slots.append({"name": name, "step": self.step, "micro": self.micro,
                               **{attr: getattr(self, attr) for attr in SLOT_ATTRS}})
        if len({(slot["step"], slot["micro"]) for slot in self.slots}) != 1:
            raise ValueError("pilot drafters resumed at different steps")
        self.args = args
        weights = torch.exp(-torch.arange(self.block - 1, dtype=torch.float32) / args.gamma)
        self.depth_weights = weights.to(self.device)

    def _activate(self, slot: dict) -> None:
        for attr in SLOT_ATTRS:
            setattr(self, attr, slot[attr])

    # -- model -------------------------------------------------------------------------------------
    def _build_draft(self) -> None:
        from specforge.modeling.draft.dflash2 import DFlash2DraftModel
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

        args = self.args
        config = Qwen3Config.from_pretrained(args.init)
        ubtree_meta = config.dflash_config.get("bigram_selector")
        self.ubtree = ubtree_meta is not None
        if self.ubtree:
            from specforge.modeling.draft.ubtree import DFlashHiddenBigramSelector
            from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel

            DFlashHiddenBigramSelector.forward = base._selector_forward
            draft = UBTreeDFlash2DraftModel.from_pretrained(args.init, config=config, dtype=torch.float32)
        else:
            draft = DFlash2DraftModel.from_pretrained(args.init, config=config, dtype=torch.float32)
        draft.config._attn_implementation = "flex_attention" if args.attention == "flex" else "sdpa"
        self.block = int(draft.block_size)
        self.window = draft.sliding_window
        self.layer_ids = list(draft.target_layer_ids)
        self.mask_token_id = int(draft.mask_token_id)
        # The candidates of the selector's KL: the served top-K, or UBTree's wider training support.
        self.top_k = int(ubtree_meta["training_kl_support_k"] if self.ubtree else draft.candidate_selector.top_k)
        if args.activation_checkpointing:
            from torch.utils.checkpoint import checkpoint

            for layer in draft.layers:
                forward = layer.forward

                def wrapped(*a, _forward=forward, **kw):
                    return checkpoint(_forward, *a, use_reentrant=False, **kw)

                layer.forward = wrapped
        draft.to(self.device)
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        self.selector_params = list((draft.bigram_selector if self.ubtree else draft.candidate_selector).parameters())
        for layer in draft.layers:
            fully_shard(layer, mp_policy=policy)
        fully_shard(draft, mp_policy=policy, ignored_params=set(self.selector_params))
        self.draft = draft
        self.config_dict = json.load(open(os.path.join(args.init, "config.json")))

    def _build_optimizer(self) -> None:
        args = self.args
        selector_ids = {id(p) for p in self.selector_params}
        self.selector_trainable = [p for p in self.selector_params if p.requires_grad]
        self.backbone_trainable = [p for p in self.draft.parameters() if p.requires_grad and id(p) not in selector_ids]
        kwargs = dict(betas=(0.9, 0.95), eps=1e-8, fused=True)
        decay = [p for p in self.backbone_trainable if p.ndim >= 2]
        no_decay = [p for p in self.backbone_trainable if p.ndim < 2]
        self.optimizers = [
            torch.optim.AdamW(
                [{"params": self.selector_trainable, "lr": args.lr_selector or args.lr, "weight_decay": 0.0}], **kwargs
            ),
            torch.optim.AdamW(
                [
                    {"params": decay, "lr": args.lr, "weight_decay": args.weight_decay},
                    {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
                ],
                **kwargs,
            ),
        ]
        total = self.total_steps
        warmup = max(1, int(total * args.warmup_ratio))
        decay_start = int(total * (1.0 - args.decay_ratio))

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            if args.schedule == "wsd":
                if step < decay_start:
                    return 1.0
                progress = min(1.0, (step - decay_start) / max(1, total - decay_start))
                return 1.0 - (1.0 - args.min_lr_ratio) * progress
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        self.schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, schedule) for opt in self.optimizers]

    # -- loss --------------------------------------------------------------------------------------
    def _sample_anchors(self, length: int, response_start: int) -> torch.Tensor:
        # A prompt longer than --max-len leaves no response after truncation; anchor on the tail instead (every
        # rank must still run the micro-step for the FSDP collectives).
        return super()._sample_anchors(length, min(response_start, max(1, length - 64)))

    def _chunk(self, tables, hidden, labels, predecessors, valid, teacher_hidden, depth_weight):
        """Additive terms for a chunk of blocks: ``hidden [n, 15, H]`` and aligned per-row tensors. ``tables`` are the
        UBTree selector's token factors, None for the DFlash 2 selector."""
        from specforge.core.ubtree import candidate_restricted_forward_kl

        unary = self.target.raw_logits(hidden).float()  # [n, 15, V]
        with torch.no_grad():
            teacher_logits = self.target.true_logits(teacher_hidden)
            teacher_log = F.log_softmax(teacher_logits, dim=-1)
            teacher = teacher_log.exp()
        log_q = F.log_softmax(unary, dim=-1)
        kl = (teacher * (teacher_log - log_q)).sum(-1)
        weight = valid.float() * depth_weight
        terms_kl = (kl * weight).sum()
        top_logits, candidates = unary.topk(self.top_k, dim=-1)
        if tables is not None:
            scores = self.draft.bigram_selector("score", hidden, predecessors, candidates, top_logits, *tables)
        else:
            scores = self.draft.candidate_selector.score_candidates(
                candidate_ids=candidates,
                unary_logits=top_logits,
                hidden_states=hidden.float(),
                predecessor_ids=predecessors,
            )
        sel_kl = candidate_restricted_forward_kl(teacher_logits.gather(-1, candidates), scores)
        terms_sel = (sel_kl * weight).sum()
        loss = terms_kl + self.args.selector_weight * terms_sel
        if self.args.ce_weight > 0:
            ce = F.cross_entropy(unary.flatten(0, -2), labels.clamp(min=0).flatten(), reduction="none")
            loss = loss + self.args.ce_weight * (ce.view_as(labels) * weight).sum()
        with torch.no_grad():
            v = valid.float()
            accept = torch.minimum(teacher, log_q.exp()).sum(-1)  # sum_x min(p, q): unary acceptance at T=1
            chosen = candidates.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
            stats = torch.stack(
                [
                    weight.sum(),
                    terms_kl.detach(),
                    terms_sel.detach(),
                    ((candidates[..., 0] == labels).float() * v).sum(),
                    ((chosen == labels).float() * v).sum(),
                    ((candidates == labels[..., None]).any(-1).float() * v).sum(),
                    v.sum(),
                ]
            )
            per_depth = torch.stack([(accept * v).sum(0), v.sum(0)])  # [2, 15]
        return loss, stats, per_depth

    def micro_step(self, tokens: np.ndarray, response_start: int):
        return self.draft_step(self.target_step(tokens, response_start))

    def target_step(self, tokens: np.ndarray, response_start: int) -> dict:
        """Anchors and target features of one sequence (shared by every drafter trained on it)."""
        length = len(tokens)
        ids = torch.from_numpy(tokens.astype(np.int64)).to(self.device)
        anchors = self._sample_anchors(length, response_start)
        if anchors.numel() < 2:
            anchors = anchors.repeat(2)[:2]  # every rank must run the FSDP collectives
        with torch.no_grad():
            final_hidden, aux, _ = self.target.forward_features(ids[None], self.layer_ids, CAPTURE_READOUT)
        return {"ids": ids, "anchors": anchors, "final_hidden": final_hidden[0], "aux": aux[0]}

    def draft_step(self, features: dict):
        """Draft pass, loss and backward on precomputed target features; returns (stats, per-depth, anchors)."""
        from specforge.core.chunking import checkpointed_chunk_reduce

        args = self.args
        ids, anchors = features["ids"], features["anchors"]
        final_hidden, aux = features["final_hidden"], features["aux"]
        length = int(ids.numel())
        num = int(anchors.numel())
        ctx_start = max(0, int(anchors[0]) - (self.window - 1)) if self.window else 0
        ctx_end = int(anchors[-1])
        context = aux[ctx_start:ctx_end].unsqueeze(0)
        ctx_len = ctx_end - ctx_start
        block = self.block
        offsets = torch.arange(block, device=self.device)
        noise = torch.full((num, block), self.mask_token_id, dtype=torch.long, device=self.device)
        noise[:, 0] = ids[anchors]
        noise_embedding = self.target.raw_embed(noise).reshape(1, num * block, -1)
        position_ids = torch.cat(
            [torch.arange(ctx_start, ctx_end, device=self.device), (anchors[:, None] + offsets).reshape(-1)]
        ).unsqueeze(0)
        relative = anchors - ctx_start
        builder = base.flex_block_mask if args.attention == "flex" else base.dense_block_mask
        mask = builder(relative, ctx_len, block, self.window, self.device, block_causal=self.block_causal)
        masks = {layer_type: mask for layer_type in set(self.draft.layer_types)}
        kwargs = {"kernel_options": {"BACKEND": "TRITON"}} if args.attention == "flex" else {}
        hidden = self.draft(
            position_ids=position_ids,
            noise_embedding=noise_embedding,
            target_hidden=context,
            attention_mask=masks,
            **kwargs,
        )
        hidden = hidden.reshape(num, block, -1)[:, 1:].contiguous()
        depth = block - 1
        index = anchors[:, None] + 1 + offsets[:depth]
        safe = index.clamp(max=length - 1)
        labels = torch.where(index < length, ids[safe], torch.full_like(safe, -1))
        predecessors = ids[(index - 1).clamp(max=length - 1)]
        valid = index < length
        teacher_hidden = final_hidden[(index - 1).clamp(max=length - 1)]
        depth_weight = self.depth_weights[None, :].expand(num, depth)
        tables = self.draft.bigram_selector("tables", self.target.embed_weight) if self.ubtree else None
        loss, stats, per_depth = checkpointed_chunk_reduce(
            functools.partial(self._chunk, tables),
            hidden,
            labels,
            predecessors,
            valid,
            teacher_hidden,
            depth_weight,
            chunk_size=args.chunk_blocks,
            dim=0,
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
        totals = torch.zeros(count, 7, device=self.device)
        depth_totals = torch.zeros(count, 2, self.block - 1, device=self.device)
        norms = [0.0] * count
        anchors = 0
        start = time.time()
        tokens_seen = 0
        stop = args.stop_step or self.total_steps
        while self.step < min(stop, self.total_steps):
            for _ in range(args.grad_accum):
                dataset_index, item = next(stream)
                tokens, response_start = self.datasets[dataset_index][item]
                tokens = tokens[: args.max_len]
                tokens_seen += len(tokens)
                features = self.target_step(tokens, response_start)
                for k, slot in enumerate(self.slots):
                    self._activate(slot)
                    stats, per_depth, num = self.draft_step(features)
                    totals[k] += stats
                    depth_totals[k] += per_depth
                del features
                self.micro += 1
                anchors += num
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
                dist.all_reduce(depth_totals)
                elapsed = time.time() - start
                for k, slot in enumerate(self.slots):
                    t, depth = totals[k], depth_totals[k]
                    alpha = (depth[0] / depth[1].clamp_min(1)).tolist()
                    expected = 1.0 + float(np.cumprod(alpha).sum())  # chain AL proxy (independent depths)
                    record = {
                        "step": self.step,
                        "kl": round(float(t[1] / t[0].clamp_min(1)), 5),
                        "sel_kl": round(float(t[2] / t[0].clamp_min(1)), 5),
                        "unary_acc": round(float(t[3] / t[6].clamp_min(1)), 4),
                        "sel_acc": round(float(t[4] / t[6].clamp_min(1)), 4),
                        "topk_recall": round(float(t[5] / t[6].clamp_min(1)), 4),
                        "alpha": {d: round(alpha[d - 1], 4) for d in LOG_DEPTHS if d <= len(alpha)},
                        "chain_al_proxy": round(expected, 3),
                        "anchors_per_seq": round(anchors / (args.grad_accum * args.log_every), 1),
                        "grad_norm": round(float(norms[k]), 4),
                        "lr": round(slot["optimizers"][1].param_groups[0]["lr"], 8),
                        "tok_per_s": round(tokens_seen * self.world / elapsed),
                        "elapsed_min": round(elapsed / 60, 1),
                    }
                    if slot["ubtree"]:
                        scales = slot["draft"].bigram_selector.depth_conditioner.scale_values()
                        record["unary_scale"], record["transition_scale"] = (
                            [round(v, 3) for v in x.tolist()[::3]] for x in scales
                        )
                    if self.rank == 0:
                        print(json.dumps({"name": slot["name"], **record} if slot["name"] else record), flush=True)
                        with open(os.path.join(slot["args"].output, "train_log.jsonl"), "a") as handle:
                            handle.write(json.dumps(record) + "\n")
                totals.zero_()
                depth_totals.zero_()
                anchors = 0
            if self.step % args.save_every == 0 or self.step in (self.total_steps, stop):
                for slot in self.slots:
                    self._activate(slot)
                    self.save()
        self.args = args


def main() -> None:
    args = build_parser().parse_args()
    # The target's FP32 router / indexer scores must stay exact FP32 (top-k selections).
    torch.backends.cuda.matmul.allow_tf32 = False
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    if args.names and len(args.names) != len(args.init):
        raise SystemExit("--names needs one name per --init")
    if not args.names and len(args.init) != 1:
        raise SystemExit("several --init checkpoints need --names")
    for name in args.names or [""]:
        os.makedirs(os.path.join(args.output, name), exist_ok=True)
    if dist.get_rank() == 0:
        with open(os.path.join(args.output, "args.json"), "w") as handle:
            json.dump(vars(args), handle, indent=1)
    trainer = Trainer(args)
    if dist.get_rank() == 0:
        print(f"total optimizer steps {trainer.total_steps}, items {len(trainer.items)}", flush=True)
    trainer.train()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
