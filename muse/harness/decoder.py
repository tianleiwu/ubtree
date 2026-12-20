"""Request loop: prefill, speculative steps, commit, stop handling and timing (BS >= 1)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from muse.harness.speculative import (
    STOP_TOKENS,
    SamplingParams,
    chain_structure,
    make_draft_post,
    make_walk,
    path_from_mask,
    sparse_probs,
)


@dataclass
class Request:
    id: str
    prompt_ids: list
    max_new_tokens: int
    suite: str = ""
    category: str = ""


@dataclass
class Result:
    id: str
    suite: str
    category: str
    prompt_tokens: int
    output_ids: list
    rounds: int
    decode_seconds: float
    prefill_seconds: float
    finish: str


@dataclass
class _State:
    request: Request
    out: list
    anchor: int
    prefill_seconds: float
    rounds: int = 0
    decode_seconds: float = 0.0
    finish: Optional[str] = None


@dataclass
class MethodSpec:
    name: str  # "ar" | "dflash2" | "ubtree"
    budget: int = 0
    width: int = 0
    candidate_k: int = 64
    tail_temperature: float = 1.0  # UBTree T>0 proposal sharpening (lossless for any value)


def _pinned(values, dtype=torch.int64):
    return torch.tensor(values, dtype=dtype, pin_memory=True)


class Decoder:
    stop_tokens = STOP_TOKENS

    def __init__(
        self,
        target_engine,
        method: MethodSpec,
        sampling: SamplingParams,
        *,
        draft_engine=None,
        seed: int = 0,
        compile_posts: bool = True,
    ):
        self.target = target_engine
        self.draft = draft_engine
        self.method = method
        self.sampling = sampling
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.step_log: list = []
        self.max_path = 1 if draft_engine is None else int(draft_engine.block)
        if self.max_path - 1 > target_engine.boundary - 1:
            raise ValueError("TargetEngine(max_depth=...) must cover the draft block")
        walk = make_walk(target_engine.target, sampling, max_depth=self.max_path - 1, compile=compile_posts)

        def post(final, aux, slots, starts, *post_inputs):
            # Walk, then commit the accepted path in both caches without leaving the verify graph.
            on_path, bonus = walk(final, *post_inputs)
            nodes, valid = path_from_mask(on_path, self.max_path)
            target_engine.commit_device(slots, starts, nodes, valid)
            if draft_engine is not None:
                draft_engine.extend_device(slots, starts, aux, nodes)
            return (torch.cat([on_path.long(), bonus[:, None], post_inputs[0]], dim=1),)

        self.target.post = post
        if draft_engine is not None:
            draft_engine.post = make_draft_post(
                method, draft_engine.draft, target_engine.target, sampling, compile=compile_posts
            )
        self._chains: dict = {}

    def _chain(self, batch: int, depth: int):
        """Static chain structure: depths, parents, ancestors, valid (+ the empty AR sampled layout)."""

        key = (batch, depth)
        if key not in self._chains:
            device = self.target.device
            depths, parents, ancestors = chain_structure(batch, depth, device)
            valid = torch.ones_like(depths, dtype=torch.bool)
            empty = (
                torch.zeros_like(valid),
                torch.zeros(depths.shape, device=device),
                torch.zeros((*depths.shape, 1), dtype=torch.long, device=device),
                torch.zeros((*depths.shape, 1), device=device),
            )
            self._chains[key] = (depths, parents, ancestors, valid, empty)
        return self._chains[key]

    def _first_token(self, last_hidden: torch.Tensor) -> int:
        logits = self.target.logits(last_hidden[None, None])
        if self.sampling.greedy:
            return int(logits.argmax(-1).item())
        ids, probs = sparse_probs(logits, self.sampling)
        ids, probs = ids[0, 0].cpu().numpy(), probs[0, 0].double().cpu().numpy()
        return int(ids[self.rng.choice(len(probs), p=probs / probs.sum())])

    def _admit(self, slot: int, request: Request) -> _State:
        self.target.reset(slot)
        if self.draft is not None:
            self.draft.reset(slot)
        torch.cuda.synchronize()
        start = time.perf_counter()
        ids = torch.tensor(request.prompt_ids, dtype=torch.long, device=self.target.device)
        last_hidden, aux = self.target.prefill(slot, ids)
        if self.draft is not None:
            self.draft.extend_context(slot, aux)
        first = self._first_token(last_hidden)
        torch.cuda.synchronize()
        state = _State(request, [first], first, time.perf_counter() - start)
        self._check_stop(state, 1)
        return state

    def _check_stop(self, state: _State, added: int) -> None:
        out = state.out
        for index in range(len(out) - added, len(out)):
            if out[index] in self.stop_tokens:
                del out[index + 1 :]
                state.finish = "stop"
                return
        if len(out) >= state.request.max_new_tokens:
            del out[state.request.max_new_tokens :]
            state.finish = "length"

    # -- one speculative step ---------------------------------------------------------------------------
    def _paths(self, slots, anchors):
        """Propose, verify and walk on the GPU with one host transfer. Returns per-request (path node
        indices, bonus token, tokens) and the verified nodes' target features."""

        name = self.method.name
        batch = len(slots)
        if name == "ar":
            tokens = anchors[:, None]
            depths, parents, ancestors, valid, layout = self._chain(batch, 0)
        elif name == "dflash2":
            outputs = self.draft.propose(slots, anchors)
            depths, parents, ancestors, valid, _ = self._chain(batch, self.draft.block - 1)
            tokens, layout = outputs[1], outputs[2:]
        else:
            outputs = self.draft.propose(slots, anchors)
            tokens, depths, parents, ancestors, valid = outputs[1:6]
            layout = outputs[6:]
        post_inputs = (tokens, parents, valid) if self.sampling.greedy else (tokens, parents, valid, *layout)
        verify = self.target.verify(slots, tokens, depths, ancestors, post_inputs)
        packed = verify.extra[0].cpu().numpy()
        nodes = tokens.shape[1]
        results = [
            (np.nonzero(row[:nodes])[0].tolist(), int(row[nodes]), row[nodes + 1 :]) for row in packed
        ]
        return results, verify.aux

    def step(self, active: dict) -> None:
        slots = sorted(active)
        torch.cuda.synchronize()
        start = time.perf_counter()
        anchors = _pinned([active[s].anchor for s in slots]).to(self.target.device, non_blocking=True)
        results, _ = self._paths(slots, anchors)
        for slot, (path, _, _) in zip(slots, results):
            self.target.advance(slot, len(path))
            if self.draft is not None:
                self.draft.advance(slot, len(path))
        emitted = 0
        for slot, (path, bonus, tokens) in zip(slots, results):
            state = active[slot]
            new_tokens = [int(tokens[n]) for n in path[1:]] + [bonus]
            state.out.extend(new_tokens)
            state.anchor = bonus
            state.rounds += 1
            emitted += len(new_tokens)
            self._check_stop(state, len(new_tokens))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        for slot in slots:
            active[slot].decode_seconds += elapsed
        self.step_log.append((len(slots), elapsed, emitted))

    def run(self, requests: list, concurrency: int, *, progress: bool = False) -> tuple[list, dict]:
        pending = deque(requests)
        active: dict = {}
        free = list(range(concurrency))[::-1]
        results = []
        self.step_log = []
        wall_start = time.perf_counter()
        prefill_seconds = 0.0
        while pending or active:
            while pending and free:
                slot = free.pop()
                state = self._admit(slot, pending.popleft())
                prefill_seconds += state.prefill_seconds
                active[slot] = state
                if state.finish:
                    results.append(self._result(active.pop(slot)))
                    free.append(slot)
            if not active:
                continue
            self.step(active)
            for slot in [s for s, st in active.items() if st.finish]:
                results.append(self._result(active.pop(slot)))
                free.append(slot)
                if progress:
                    r = results[-1]
                    print(f"  done {r.id}: {len(r.output_ids)} tok, AL {(len(r.output_ids) - 1) / max(1, r.rounds):.2f}", flush=True)
        wall = time.perf_counter() - wall_start
        decode = sum(e for _, e, _ in self.step_log)
        tokens = sum(t for _, _, t in self.step_log)
        rounds = sum(n for n, _, _ in self.step_log)
        stats = {
            "requests": len(results),
            "decode_seconds": decode,
            "prefill_seconds": prefill_seconds,
            "wall_seconds": wall,
            "decode_tokens": tokens,
            "rounds": rounds,
            "al": tokens / max(1, rounds),
            "decode_tps": tokens / max(1e-9, decode),
            "wall_tps": sum(len(r.output_ids) for r in results) / max(1e-9, wall),
            "mean_step_ms": 1000 * decode / max(1, len(self.step_log)),
        }
        return results, stats

    @staticmethod
    def _result(state: _State) -> Result:
        request = state.request
        return Result(
            request.id,
            request.suite,
            request.category,
            len(request.prompt_ids),
            state.out,
            state.rounds,
            state.decode_seconds,
            state.prefill_seconds,
            state.finish or "length",
        )
