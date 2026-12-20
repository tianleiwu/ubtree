"""FSDP2 trainer for UBTree on a DFlash-2 backbone with a frozen, colocated Muse Glimmer target.

Each rank holds the frozen text-only target (BF16) and an FSDP2 shard of the draft (FP32 master, BF16
compute). One packed rollout per rank per micro-step:

1. target pass (FA3): residual stream after layers ``target_layer_ids`` (verified serving contract) and
   the final normed hidden states (teacher);
2. draft pass over up to ``--num-anchors`` blocks anchored on generated tokens, with the Muse serving
   attention contract (window per query on context, bidirectional inside the block);
3. loss: forward KL between the target's true distribution (output multiplier + softcap, temperature
   ``--kl-temperature``; optionally filtered like deployment sampling with ``--teacher-top-k/-top-p``)
   and the selector, both renormalized on the proposer's top-``support`` raw-logit candidates, plus
   ``--ce-weight`` x full-vocabulary proposer CE on raw logits.

The UBTree selector is replicated (not FSDP-sharded) and its gradients are all-reduced every step; ranks
take length-grouped sequences so FSDP collectives stay balanced.

  torchrun --nproc-per-node 8 -m muse.train_ubtree --init ckpt/init --data data/train_packed --output ckpt/joint
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from muse.attention import register_muse_fa3
from muse.data.pack import PackedDataset
from muse.sampling import sparse_target_probs
from muse.target import CAPTURE_LAYER_OUTPUT, DEFAULT_TARGET_PATH, load_muse_text_target


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, help="UBTree HF checkpoint directory to start from")
    parser.add_argument("--data", nargs="+", required=True, help="packed dataset directories")
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", default=DEFAULT_TARGET_PATH)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=0, help="optimizer steps (overrides --epochs)")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-selector", type=float, default=6e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--freeze-backbone", action="store_true", help="train only the UBTree selector")
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--support", type=int, default=0, help="KL support (default: config training_kl_support_k)")
    parser.add_argument("--kl-temperature", type=float, default=1.0)
    parser.add_argument(
        "--teacher-top-k",
        type=int,
        default=0,
        help="filter the teacher like deployment sampling (joint top-k/top-p at --kl-temperature); 0 = off",
    )
    parser.add_argument("--teacher-top-p", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.1)
    parser.add_argument("--chunk-blocks", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=32768)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--attention", choices=["flex", "sdpa"], default="flex")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)


# ---------------------------------------------------------------------------------------------------
# Masks (Muse DFlash-2 serving contract: per-query context window, bidirectional within the block;
# ``block_causal`` for drafters served causally inside the block, e.g. Qwen4's).


def flex_block_mask(rel_anchors: torch.Tensor, ctx_len: int, block: int, window, device, block_causal: bool = False):
    from torch.nn.attention.flex_attention import create_block_mask

    num = int(rel_anchors.numel())
    win = int(window) if window else 1 << 30

    def mask_mod(b, h, q_idx, kv_idx):
        q_block = q_idx // block
        q_off = q_idx % block
        anchor = rel_anchors[q_block.clamp(max=num - 1)]
        is_ctx = kv_idx < ctx_len
        ctx = is_ctx & (kv_idx < anchor) & (kv_idx >= anchor + q_off - (win - 1))
        draft = (~is_ctx) & ((kv_idx - ctx_len) // block == q_block)
        if block_causal:
            draft = draft & ((kv_idx - ctx_len) % block <= q_off)
        return ctx | draft

    return create_block_mask(
        mask_mod, B=None, H=None, Q_LEN=num * block, KV_LEN=ctx_len + num * block, device=device
    )


def dense_block_mask(rel_anchors: torch.Tensor, ctx_len: int, block: int, window, device, block_causal: bool = False):
    from muse.replay import draft_attention_mask

    return draft_attention_mask(rel_anchors.to(device), ctx_len, block, window, block_causal=block_causal)


def _selector_forward(self, mode, *args):
    """FSDP2 entry point for the UBTree selector (``self`` is ``DFlashHiddenBigramSelector``).

    ``mode="tables"``: materialize predecessor/successor factor tables for the whole vocabulary from the
    frozen raw target embedding (what inference caches), once per micro-step.
    ``mode="score"``: ``alpha_i * u + lambda_i * (P(h) * phi(a)) . psi(b)`` from table lookups, in FP32.
    """

    if mode == "tables":
        (embedding_weight,) = args
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.tied_token_factorizer.full_tables(embedding_weight)
    hidden, predecessors, candidates, unary_logits, predecessor_table, successor_table = args
    gate = self.hidden_projection(hidden.float())
    state = gate * F.embedding(predecessors, predecessor_table).float()
    successor = F.embedding(candidates, successor_table).float()
    correction = torch.einsum("...r,...kr->...k", state, successor)
    alpha, lam = self.depth_conditioner.scales(dtype=torch.float32, device=hidden.device)
    depth = correction.shape[-2]
    return alpha[:depth, None] * unary_logits.float() + lam[:depth, None] * correction


# ---------------------------------------------------------------------------------------------------


class Trainer:
    # Attention inside a draft block (Muse's DFlash-2 is served bidirectionally).
    block_causal = False

    def __init__(self, args) -> None:
        self.args = args
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(args.seed + self.rank)
        random.seed(args.seed + self.rank)
        self.target = self._load_target()
        self._build_draft()
        self.datasets = [PackedDataset(path) for path in args.data]
        self.items = [(d, i) for d, ds in enumerate(self.datasets) for i in range(len(ds))]
        steps_per_epoch = len(self.items) // (self.world * args.grad_accum)
        self.total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
        self._build_optimizer()
        self.step = 0
        self.micro = 0
        if args.resume:
            self._load_resume()

    # -- model -------------------------------------------------------------------------------------
    def _load_target(self):
        return load_muse_text_target(
            self.args.target, device=self.device, attn_implementation=register_muse_fa3()
        )

    def _load_draft_model(self, path: str):
        from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel

        return UBTreeDFlash2DraftModel.from_pretrained(path, dtype=torch.float32)

    def _build_draft(self) -> None:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        args = self.args
        draft = self._load_draft_model(args.init)
        draft.config._attn_implementation = "flex_attention" if args.attention == "flex" else "sdpa"
        if args.freeze_backbone:
            for name, parameter in draft.named_parameters():
                parameter.requires_grad_(name.startswith("bigram_selector."))
        self.block = int(draft.block_size)
        self.window = draft.sliding_window
        self.layer_ids = list(draft.target_layer_ids)
        self.mask_token_id = int(draft.mask_token_id)
        selector_meta = draft.config.dflash_config["bigram_selector"]
        self.support = int(args.support or selector_meta.get("training_kl_support_k", 256))
        self.candidate_k = int(selector_meta["candidate_k"])
        if args.activation_checkpointing:
            from torch.utils.checkpoint import checkpoint

            for layer in draft.layers:
                forward = layer.forward

                def wrapped(*a, _forward=forward, **kw):
                    return checkpoint(_forward, *a, use_reentrant=False, **kw)

                layer.forward = wrapped
        from specforge.modeling.draft.ubtree import DFlashHiddenBigramSelector

        DFlashHiddenBigramSelector.forward = _selector_forward
        draft.to(self.device)
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        # The selector stays out of FSDP: it is called once per loss chunk and chunk counts differ across
        # ranks, so sharded all-gathers would deadlock. It is replicated in FP32 (FP32 compute keeps
        # alpha*u + lambda*delta from BF16 quantization) and its gradients are all-reduced per step.
        self.selector_params = [p for p in draft.bigram_selector.parameters()]
        for layer in draft.layers:
            fully_shard(layer, mp_policy=policy)
        fully_shard(draft, mp_policy=policy, ignored_params=set(self.selector_params))
        self.draft = draft
        self.config_dict = json.load(open(os.path.join(args.init, "config.json")))

    def _build_optimizer(self) -> None:
        """One AdamW per parameter kind: replicated selector tensors and FSDP (DTensor) backbone shards."""

        args = self.args
        selector_ids = {id(p) for p in self.selector_params}
        self.selector_trainable = [p for p in self.selector_params if p.requires_grad]
        self.backbone_trainable = [
            p for p in self.draft.parameters() if p.requires_grad and id(p) not in selector_ids
        ]
        kwargs = dict(betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay, fused=True)
        self.optimizers = [torch.optim.AdamW([{"params": self.selector_trainable, "lr": args.lr_selector}], **kwargs)]
        if self.backbone_trainable:
            self.optimizers.append(
                torch.optim.AdamW([{"params": self.backbone_trainable, "lr": args.lr_backbone}], **kwargs)
            )
        warmup = max(1, int(self.total_steps * args.warmup_ratio))

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, self.total_steps - warmup))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

        self.schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, schedule) for opt in self.optimizers]

    def _reduce_and_clip(self) -> float:
        """Average replicated selector gradients across ranks, then clip the global gradient norm."""

        grads = [p.grad for p in self.selector_trainable if p.grad is not None]
        if grads and self.world > 1:
            flat = torch.cat([g.reshape(-1) for g in grads])
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            offset = 0
            for g in grads:
                g.copy_(flat[offset : offset + g.numel()].view_as(g))
                offset += g.numel()
        groups = [
            [p for p in self.selector_trainable if p.grad is not None],
            [p for p in self.backbone_trainable if p.grad is not None],
        ]
        squares = torch.zeros((), device=self.device)
        for params in groups:
            if params:
                norm = torch.nn.utils.get_total_norm([p.grad for p in params])
                norm = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
                squares = squares + norm.float() ** 2
        total = squares.sqrt()
        for params in groups:
            if params:
                torch.nn.utils.clip_grads_with_norm_(params, self.args.grad_clip, total)
        return float(total)

    # -- data --------------------------------------------------------------------------------------
    def _iterate(self):
        """Per epoch: shuffle, sort each window of ``world * 64`` items by length and cut it into groups of
        ``world`` similar-length sequences, one micro-step each (rank ``r`` takes item ``r``), then shuffle
        the groups. FSDP collectives make every micro-step as slow as its longest rank, so this keeps
        ranks balanced. Every rank derives the same groups from the shared seed."""

        lengths = [
            min(int(self.datasets[d].lengths[i]), self.args.max_len) for d, i in self.items
        ]
        window = self.world * 64
        epoch = 0
        while True:
            rng = random.Random(self.args.seed + epoch)
            order = list(range(len(self.items)))
            rng.shuffle(order)
            groups = []
            for start in range(0, len(order), window):
                chunk = sorted(order[start : start + window], key=lambda i: lengths[i])
                groups.extend(chunk[g : g + self.world] for g in range(0, len(chunk) - self.world + 1, self.world))
            rng.shuffle(groups)
            for group in groups:
                yield self.items[group[self.rank]]
            epoch += 1

    def _sample_anchors(self, length: int, response_start: int) -> torch.Tensor:
        # Anchor t is a generated token whose successor exists: t in [response_start, length - 2].
        candidates = length - 1 - response_start
        count = min(self.args.num_anchors, candidates)
        picked = torch.randperm(candidates)[:count] + response_start
        return picked.sort().values.to(self.device)

    # -- loss --------------------------------------------------------------------------------------
    def _chunk(self, tables, hidden, labels, predecessors, valid, teacher_hidden):
        selector = self.draft.bigram_selector
        unary = self.target.raw_logits(hidden).float()
        logits, candidates = unary.topk(self.support, dim=-1)
        scores = selector("score", hidden, predecessors, candidates, logits, *tables)
        if self.args.teacher_top_k > 0:
            # Teacher = the sampling distribution verification uses (filtered on the full vocabulary),
            # restricted and renormalized to the proposer's candidates.
            with torch.no_grad():
                ids, probs = sparse_target_probs(
                    self.target.true_logits(teacher_hidden),
                    self.args.kl_temperature,
                    self.args.teacher_top_k,
                    self.args.teacher_top_p,
                )
                teacher = (probs[..., None, :] * (ids[..., None, :] == candidates[..., :, None])).sum(-1)
                teacher = teacher / teacher.sum(-1, keepdim=True).clamp_min(1e-12)
                teacher_log = teacher.clamp_min(torch.finfo(torch.float32).tiny).log()
            kl = (teacher * (teacher_log - F.log_softmax(scores.float(), dim=-1))).sum(-1)
        else:
            with torch.no_grad():
                teacher = self.target.true_logits(teacher_hidden).gather(-1, candidates)
            from specforge.core.ubtree import candidate_restricted_forward_kl

            kl = candidate_restricted_forward_kl(teacher, scores, self.args.kl_temperature)
        weight = valid.float()
        kl_sum = (kl * weight).sum()
        if self.args.freeze_backbone or self.args.ce_weight == 0:
            ce_sum = torch.zeros((), device=hidden.device)
        else:
            ce = F.cross_entropy(unary.flatten(0, -2), labels.clamp(min=0).flatten(), reduction="none")
            ce_sum = (ce.reshape_as(labels) * weight).sum()
        with torch.no_grad():
            chosen = candidates.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
            selector_correct = ((chosen == labels) & valid).float().sum()
            unary_correct = ((candidates[..., 0] == labels) & valid).float().sum()
            in_topk = ((candidates[..., : self.candidate_k] == labels[..., None]).any(-1) & valid)
            recall = in_topk.float().sum()
        return (
            kl_sum + self.args.ce_weight * ce_sum,
            weight.sum(),
            kl_sum.detach(),
            ce_sum.detach(),
            selector_correct,
            unary_correct,
            recall,
        )

    def micro_step(self, tokens: np.ndarray, response_start: int):
        from specforge.core.chunking import checkpointed_chunk_reduce

        args = self.args
        length = len(tokens)
        ids = torch.from_numpy(tokens.astype(np.int64)).to(self.device)
        anchors = self._sample_anchors(length, response_start)
        if anchors.numel() < 2:
            # Every rank must run the draft forward/backward (FSDP collectives), so never skip a sequence.
            anchors = anchors.repeat(2)[:2]
        num = int(anchors.numel())
        with torch.no_grad():
            final_hidden, aux, _ = self.target.forward_features(
                ids[None], self.layer_ids, CAPTURE_LAYER_OUTPUT
            )
        final_hidden, aux = final_hidden[0], aux[0]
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
        builder = flex_block_mask if args.attention == "flex" else dense_block_mask
        mask = builder(relative, ctx_len, block, self.window, self.device, block_causal=self.block_causal)
        masks = {layer_type: mask for layer_type in set(self.draft.layer_types)}
        kwargs = {"kernel_options": {"BACKEND": "TRITON"}} if args.attention == "flex" else {}
        grad_context = torch.no_grad() if args.freeze_backbone else torch.enable_grad()
        with grad_context:
            hidden = self.draft(
                position_ids=position_ids,
                noise_embedding=noise_embedding,
                target_hidden=context,
                attention_mask=masks,
                **kwargs,
            )
        # Contiguous rows keep the 202K-vocab projections on efficient GEMM tiles.
        hidden = hidden.reshape(num, block, -1)[:, 1:].contiguous()
        if args.freeze_backbone:
            # Chunk checkpointing only engages when an input requires grad.
            hidden = hidden.detach().requires_grad_(True)
        depth = block - 1
        index = anchors[:, None] + 1 + offsets[:depth]
        safe = index.clamp(max=length - 1)
        labels = torch.where(index < length, ids[safe], torch.full_like(safe, -1))
        predecessors = ids[(index - 1).clamp(max=length - 1)]
        valid = index < length
        teacher_hidden = final_hidden[(index - 1).clamp(max=length - 1)]
        tables = self.draft.bigram_selector("tables", self.target.embed_weight)
        terms = checkpointed_chunk_reduce(
            functools.partial(self._chunk, tables),
            hidden,
            labels,
            predecessors,
            valid,
            teacher_hidden,
            chunk_size=args.chunk_blocks,
            dim=0,
        )
        loss = terms[0] / terms[1].clamp_min(1)
        (loss / args.grad_accum).backward()
        return [t.detach() for t in terms[1:]] + [torch.tensor(float(num), device=self.device)]

    # -- loop --------------------------------------------------------------------------------------
    def train(self) -> None:
        args = self.args
        stream = self._iterate()
        for _ in range(self.micro):
            next(stream)
        totals = torch.zeros(7, device=self.device)
        start = time.time()
        tokens_seen = 0
        while self.step < self.total_steps:
            for _ in range(args.grad_accum):
                dataset_index, item = next(stream)
                tokens, response_start = self.datasets[dataset_index][item]
                tokens = tokens[: args.max_len]
                tokens_seen += len(tokens)
                result = self.micro_step(tokens, response_start)
                self.micro += 1
                if result is None:
                    continue
                totals += torch.stack(result)
            norm = self._reduce_and_clip()
            for optimizer, scheduler in zip(self.optimizers, self.schedulers):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            self.step += 1
            if self.step % args.log_every == 0:
                dist.all_reduce(totals)
                count = totals[0].clamp_min(1)
                alpha, lam = self.draft.bigram_selector.depth_conditioner.unary_log_scale, self.draft.bigram_selector.depth_conditioner.correction_log_scale
                alpha = alpha.full_tensor() if hasattr(alpha, "full_tensor") else alpha
                lam = lam.full_tensor() if hasattr(lam, "full_tensor") else lam
                elapsed = time.time() - start
                record = {
                    "step": self.step,
                    "kl": round(float(totals[1] / count), 5),
                    "ce": round(float(totals[2] / count), 5),
                    "sel_acc": round(float(totals[3] / count), 4),
                    "unary_acc": round(float(totals[4] / count), 4),
                    "topk_recall": round(float(totals[5] / count), 4),
                    "anchors_per_seq": round(float(totals[6] / (self.world * args.grad_accum * args.log_every)), 1),
                    "grad_norm": round(float(norm), 4),
                    "lr": [round(opt.param_groups[0]["lr"], 8) for opt in self.optimizers],
                    "alpha": [round(v, 3) for v in alpha.detach().float().exp().tolist()[:15:3]],
                    "lambda": [round(v, 3) for v in lam.detach().float().exp().tolist()[:15:3]],
                    "tok_per_s": round(tokens_seen * self.world / elapsed),
                    "elapsed_min": round(elapsed / 60, 1),
                }
                if self.rank == 0:
                    print(json.dumps(record), flush=True)
                    with open(os.path.join(args.output, "train_log.jsonl"), "a") as handle:
                        handle.write(json.dumps(record) + "\n")
                totals.zero_()
            if self.step % args.save_every == 0 or self.step == self.total_steps:
                self.save()

    # -- checkpoints -------------------------------------------------------------------------------
    def save(self) -> None:
        import torch.distributed.checkpoint as dcp
        from safetensors.torch import save_file
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            get_state_dict,
        )

        args = self.args
        export = os.path.join(args.output, f"step_{self.step:07d}")
        state = get_model_state_dict(
            self.draft, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
        )
        if self.rank == 0:
            os.makedirs(export, exist_ok=True)
            tensors = {k: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
            save_file(tensors, os.path.join(export, "model.safetensors"), metadata={"format": "pt"})
            with open(os.path.join(export, "config.json"), "w") as handle:
                json.dump(self.config_dict, handle, indent=2)
        model_state, optim_state = get_state_dict(self.draft, self.optimizers)
        resume_dir = os.path.join(args.output, "resume")
        dcp.save({"model": model_state, "optim": optim_state}, checkpoint_id=resume_dir)
        if self.rank == 0:
            with open(os.path.join(args.output, "resume_state.json"), "w") as handle:
                json.dump(
                    {"step": self.step, "micro": self.micro, "schedulers": [s.state_dict() for s in self.schedulers]},
                    handle,
                )
            exports = sorted(d for d in os.listdir(args.output) if d.startswith("step_"))
            for stale in exports[: -args.keep]:
                shutil.rmtree(os.path.join(args.output, stale), ignore_errors=True)
            print(f"saved {export}", flush=True)
        dist.barrier()

    def _load_resume(self) -> None:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        path = os.path.join(self.args.output, "resume_state.json")
        if not os.path.exists(path):
            return
        meta = json.load(open(path))
        model_state, optim_state = get_state_dict(self.draft, self.optimizers)
        state = {"model": model_state, "optim": optim_state}
        dcp.load(state, checkpoint_id=os.path.join(self.args.output, "resume"))
        set_state_dict(self.draft, self.optimizers, model_state_dict=state["model"], optim_state_dict=state["optim"])
        for scheduler, saved in zip(self.schedulers, meta["schedulers"]):
            scheduler.load_state_dict(saved)
        self.step, self.micro = int(meta["step"]), int(meta["micro"])
        if self.rank == 0:
            print(f"resumed at step {self.step}", flush=True)


def main(trainer_cls=None, args=None) -> None:
    args = args or parse_args()
    trainer_cls = trainer_cls or Trainer
    torch.backends.cuda.matmul.allow_tf32 = True
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    os.makedirs(args.output, exist_ok=True)
    if dist.get_rank() == 0:
        with open(os.path.join(args.output, "args.json"), "w") as handle:
            json.dump(vars(args), handle, indent=1)
    trainer = trainer_cls(args)
    if dist.get_rank() == 0:
        print(f"total optimizer steps {trainer.total_steps}, items {len(trainer.items)}", flush=True)
    trainer.train()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
