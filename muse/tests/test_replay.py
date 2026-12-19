import torch

from muse.replay import draft_attention_mask, sequential_walk
from specforge.algorithms.common.dflash_family_model import create_dflash_sdpa_mask


def test_causal_window_mask_matches_specforge_sliding_mask():
    anchors = torch.tensor([3, 5, 9, 10])
    for window in (4, 6, 50):
        expected = create_dflash_sdpa_mask(
            anchors[None], torch.ones(1, 4, dtype=torch.bool), 12, 4, "cpu", sliding_window=window
        )
        got = draft_attention_mask(anchors, 12, 4, window, block_causal=True)
        assert torch.equal(expected, got)


def test_full_mask_matches_specforge_full_mask():
    anchors = torch.tensor([2, 7])
    expected = create_dflash_sdpa_mask(anchors[None], torch.ones(1, 2, dtype=torch.bool), 9, 4, "cpu")
    got = draft_attention_mask(anchors, 9, 4, None, block_causal=False)
    assert torch.equal(expected, got)


def test_sequential_walk_counts_rounds():
    # response starts at 2, length 10 -> 7 generated tokens after the prefill token.
    accept = torch.tensor([2, 0, 0, 1, 0, 0, 0, 0])
    assert sequential_walk(accept, 2, 10) == (7, 4)
