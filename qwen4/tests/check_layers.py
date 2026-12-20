"""Layer parity of ``qwen4.model`` against HF ``Qwen4ExpTextDecoderLayer`` (same weights and input streams).

Runs the fast prefill path on one real sequence, captures the hyper-connection streams entering each checked
layer and feeds them to the HF reference layer (SDPA, eager MoE, torch GDN, per-query Python QSA indexer).
Use a length above 2051 so QSA layers take the sparse path.

  CUDA_VISIBLE_DEVICES=2 python -m qwen4.tests.check_layers --length 2600 --layers 1 3 4 39
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from qwen4.model import DEFAULT_TARGET_PATH, load_qwen4_text


def hf_config(path: str):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    text = dict(json.load(open(os.path.join(path, "config.json")))["text_config"])
    text["model_type"] = "qwen4_exp_text"
    config = Qwen4ExpTextConfig(**text)
    config._attn_implementation = "sdpa"
    return config


def hf_layer(model, config, layer: int, device):
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    with torch.device("meta"):
        module = M.Qwen4ExpTextDecoderLayer(config, layer)
    state = {}
    prefix = f"layers.{layer}."
    for name, tensor in module.state_dict().items():
        full = prefix + name
        if full in model.w:
            state[name] = model.w[full]
    if module.ple is not None:
        emb = module.ple.ple_embedding
        state["ple.ple_embedding.layer_multipliers"] = M._build_layer_multipliers(
            emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed
        ).to(device)
        state["ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(emb.head_vocab_sizes, device=device)
        state["ple.ple_embedding.ngram_heads_offsets"] = torch.tensor(emb.head_offsets, device=device)
    missing = set(module.state_dict()) - set(state)
    if missing:
        raise ValueError(f"layer {layer}: missing {sorted(missing)}")
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval()


def sample_ids(tokenizer_path: str, length: int) -> torch.Tensor:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    rows = [json.loads(line) for line in open("/home/tlwu/ubtree_muse/eval/prompts.jsonl")]
    text = "\n".join(r["turns"][0] for r in rows if r["suite"] in ("speed_throughput_8k", "lcb_v6"))
    messages = [{"role": "user", "content": text[: length * 6]}]
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, reasoning_effort="high")
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return torch.tensor(list(ids)[-length:], dtype=torch.long)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=DEFAULT_TARGET_PATH)
    parser.add_argument("--length", type=int, default=2600)
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 3, 4, 39])
    parser.add_argument("--ngram-device", default=None)
    args = parser.parse_args()
    device = torch.device("cuda")
    model = load_qwen4_text(args.target, device=device, ngram_device=args.ngram_device)
    config = hf_config(args.target)
    ids = sample_ids(args.target, args.length).to(device)
    length = ids.numel()
    captured = {}

    def hook(layer, streams):
        if layer in args.layers:
            captured[layer] = streams.clone()

    final, _ = model.forward(ids, (), stream_hook=hook)
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    rotary = M.Qwen4ExpTextRotaryEmbedding(config=config).to(device)
    position_ids = torch.arange(length, device=device).view(1, 1, -1).expand(3, 1, -1)
    hf_cos, hf_sin = rotary(captured[args.layers[0]][None], position_ids)
    cos, sin = model.rope.cos_sin(torch.arange(length, device=device), torch.bfloat16)
    rope_err = (hf_cos[0].float() - cos.float()).abs().max().item(), (hf_sin[0].float() - sin.float()).abs().max().item()
    print(f"rope max|diff| cos/sin {rope_err}")
    mask = torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]
    for layer in args.layers:
        streams = captured[layer]
        ours, _ = model.layer_prefill(layer, streams, ids, cos, sin)
        module = hf_layer(model, config, layer, device)
        reference = module(
            streams[None],
            position_embeddings=(hf_cos, hf_sin),
            attention_mask=mask,
            conv_mask=None,
            past_key_values=None,
            ple_input_ids=ids[None],
        )
        reference = reference[0] if isinstance(reference, tuple) else reference
        reference = reference[0]
        delta = (ours.float() - reference.float())
        update_ref = (reference.float() - streams.float())
        rel = delta.norm() / update_ref.norm().clamp_min(1e-6)
        cosine = torch.nn.functional.cosine_similarity(
            (ours.float() - streams.float()).flatten(), update_ref.flatten(), dim=0
        )
        print(
            f"layer {layer:2d} ({config.layer_types[layer]}): max|diff| {delta.abs().max().item():.4g} "
            f"rel(update) {rel.item():.4g} cos(update) {cosine.item():.6f}",
            flush=True,
        )
        del module
        torch.cuda.empty_cache()
    print("final norm", final.float().norm(dim=-1).mean().item())


if __name__ == "__main__":
    main()
