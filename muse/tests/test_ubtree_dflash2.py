import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from muse.init_ubtree import build_config
from specforge.modeling.draft.dflash2 import DFlash2DraftModel
from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel


def _tiny_dflash2_config() -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 97,
        "max_position_embeddings": 4096,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "num_target_layers": 8,
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": 96,
            "target_layer_ids": [1, 3, 5],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4,
        },
        "sliding_window": 6,
        "use_sliding_window": True,
        "max_window_layers": 2,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "initializer_range": 0.02,
    }


def _models():
    torch.manual_seed(0)
    base_dict = _tiny_dflash2_config()
    base = DFlash2DraftModel(Qwen3Config.from_dict(base_dict)).float().eval()
    with torch.no_grad():
        for module in base.modules():
            if hasattr(module, "kernel_projection"):
                module.kernel_projection.weight.normal_(std=0.05)
    config = build_config(base_dict, capture="layer_input", factorizer_width=32, candidate_k=8)
    ubtree = UBTreeDFlash2DraftModel(Qwen3Config.from_dict(config)).float().eval()
    report = ubtree.init_from_dflash2(base)
    return base, ubtree, report


def test_warm_start_copies_backbone_and_drops_dflash2_selector():
    base, ubtree, report = _models()
    assert ubtree.candidate_selector is None
    assert all(key.startswith("bigram_selector.") for key in report["missing"])
    base_state = {k: v for k, v in base.state_dict().items() if not k.startswith("candidate_selector.")}
    ubtree_state = ubtree.state_dict()
    for key, value in base_state.items():
        assert torch.equal(ubtree_state[key], value), key


def test_backbone_forward_matches_dflash2():
    base, ubtree, _ = _models()
    ctx, block = 5, 4
    noise = torch.randn(1, block, 64)
    target_hidden = torch.randn(1, ctx, 3 * 64)
    position_ids = torch.arange(ctx + block).unsqueeze(0)
    mask = torch.ones(1, 1, block, ctx + block, dtype=torch.bool).tril(diagonal=ctx)
    masks = {"sliding_attention": mask}
    with torch.no_grad():
        expected = base(position_ids=position_ids, noise_embedding=noise, target_hidden=target_hidden, attention_mask=masks)
        got = ubtree(position_ids=position_ids, noise_embedding=noise, target_hidden=target_hidden, attention_mask=masks)
    assert torch.equal(expected, got)


def test_selector_starts_near_unary():
    _, ubtree, _ = _models()
    selector = ubtree.bigram_selector
    alpha, lam = selector.depth_scale_values()
    assert torch.allclose(alpha, torch.ones_like(alpha)) and torch.allclose(lam, torch.ones_like(lam))
    hidden = torch.randn(3, 64)
    candidates = torch.randint(0, 97, (3, 8))
    unary = torch.randn(3, 8) * 5
    embed = torch.randn(97, 64)
    with torch.no_grad():
        scores = selector.score_candidates(
            hidden, torch.randint(0, 97, (3,)), candidates, unary_candidate_logits=unary, target_embedding_weight=embed
        )
    assert (scores - unary).abs().max() < 1e-2


def test_codebook_warm_start_reproduces_dflash2_lattice():
    torch.manual_seed(0)
    base_dict = _tiny_dflash2_config()
    base = DFlash2DraftModel(Qwen3Config.from_dict(base_dict)).float().eval()
    with torch.no_grad():
        base.candidate_selector.successor_codebook.normal_(std=0.5)
        base.candidate_selector.predecessor_codebook.normal_(std=0.5)
    config = build_config(
        base_dict, capture="layer_output", factorizer_width=32, candidate_k=4,
        token_factorizer="codebook_plus_target_embedding_mlp",
    )
    ubtree = UBTreeDFlash2DraftModel(Qwen3Config.from_dict(config)).float().eval()
    report = ubtree.init_from_dflash2(base)
    assert len(report["copied_selector"]) == 3
    selector = ubtree.bigram_selector
    hidden = torch.randn(2, 3, 64)
    ids = torch.stack([torch.randperm(97)[:4] for _ in range(6)]).view(2, 3, 4)
    unary = torch.randn(2, 3, 4) * 3
    anchors = torch.randint(0, 97, (2,))
    embed = torch.randn(97, 64)
    with torch.no_grad():
        expected = base.candidate_selector.build_lattice(
            candidate_ids=ids, unary_logits=unary, hidden_states=hidden, anchor_token_ids=anchors
        )
        predecessors = torch.cat([anchors[:, None, None].expand(-1, 1, 4), ids[:, :-1]], dim=1)
        alpha, lam = selector.depth_conditioner.scales(dtype=torch.float32, device=hidden.device)
        for tables in ("live", "cache"):
            if tables == "cache":
                selector.materialize_factor_cache(embed)
                pred = selector.predecessor_factors(predecessors)
                succ = selector.successor_factors(ids)
            else:
                pred = selector.predecessor_factors(predecessors, target_embedding_weight=embed)
                succ = selector.successor_factors(ids, target_embedding_weight=embed)
            states = pred * selector.project_hidden(hidden)[:, :, None]
            got = alpha[:3, None, None] * unary[:, :, None] + lam[:3, None, None] * torch.einsum(
                "adpr,adkr->adpk", states, succ
            )
            assert torch.allclose(got, expected, atol=1e-5), tables
