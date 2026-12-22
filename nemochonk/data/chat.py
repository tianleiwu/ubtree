"""NemoChonk chat rendering shared by rollout generation, teacher-forced evaluation and the ONNX benchmark.

Prompts are rendered with the ONNX package's ``chat_template.jinja`` + ``tokenizer.json`` (the encoding the GenAI
benchmark uses; token-identical to vLLM's tekken path on the checked prompts), so every stage sees the same ids:
``<s>[AVAILABLE_TOOLS]..[MODEL_SETTINGS]{"reasoning_effort": ..}[/MODEL_SETTINGS][INST]..[/INST]``.
"""

from __future__ import annotations

import hashlib

PACKAGE = "/data/models/NemoChonk-Nano-95B-7A7B-Preview-ONNX/qmoe_mxfp4_int8_mtp"
BOS, EOS, PAD = 1, 2, 11
EFFORTS = ("low", "high", "max")


def load_tokenizer(package: str = PACKAGE):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=f"{package}/tokenizer.json", bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    tok.chat_template = open(f"{package}/chat_template.jinja").read()
    return tok


def render(tok, messages: list[dict], *, effort: str = "high", tools=None) -> list[int]:
    kwargs = {"reasoning_effort": effort}
    if tools:
        kwargs["tools"] = tools
    ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def final_answer(tok, output_ids: list[int]) -> str:
    """User-facing answer of an assistant turn: the text after ``[/THINK]`` (earlier reasoning is dropped from the
    history of later turns, as in normal chat use)."""
    ids = [t for t in output_ids if t != EOS]
    text = tok.decode(ids, skip_special_tokens=False)
    if "[/THINK]" in text:
        text = text.rsplit("[/THINK]", 1)[1]
    elif text.startswith("[THINK]"):
        return ""  # truncated inside the reasoning
    return text.strip()


def unit_hash(key: str) -> float:
    return int(hashlib.md5(key.encode()).hexdigest()[:12], 16) / float(1 << 48)


def assign_effort(row_id: str, mix=((0.25, "max"), (0.75, "high"), (1.0, "low"))) -> str:
    u = unit_hash("effort/" + row_id)
    return next(effort for bound, effort in mix if u < bound)
