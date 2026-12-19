"""Fused attention pieces for tree verification and DFlash block drafting.

Verification and block drafting split attention into a committed-prefix part that FA3 handles
(``flash_attn_with_kvcache`` over ``[leftpad, P)``) and a small part handled here in one Triton kernel:
the tree/block keys (masked by ancestors, or fully visible for a DFlash block) plus, on sliding-window
layers, the ``BOUNDARY`` oldest window keys whose visibility depends on the query depth (query at depth
``d`` sees window key ``j`` iff ``j >= d``). The kernel merges both parts through their log-sum-exp and can
write the new keys/values into the cache at ``P + n``.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _tree_attn_kernel(
    Q, KN, VN, PO, PLSE, KC, VC, OUT,
    STARTS, SLOTS, DEPTHS, ANC,
    scale,
    s_qb, s_qn, s_qh,
    s_kb, s_kn, s_kh,
    s_vb, s_vn, s_vh,
    s_pob, s_pon, s_poh,
    s_lb, s_lh, s_ln,
    s_cs, s_cl, s_ch,
    s_ob, s_on, s_oh,
    s_db, s_dn,
    s_ab, s_ai, s_aj,
    N, WINDOW_LEFT,
    GROUP: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
    BOUNDARY: tl.constexpr, HAS_ANC: tl.constexpr, HAS_PREFIX: tl.constexpr, WRITE_CACHE: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    kvh = tl.program_id(2)
    M: tl.constexpr = QT * GROUP
    rows = tl.arange(0, M)
    qi = t * QT + rows // GROUP
    head = kvh * GROUP + rows % GROUP
    row_ok = qi < N
    d = tl.arange(0, D)
    start = tl.load(STARTS + b)
    slot = tl.load(SLOTS + b)

    q = tl.load(Q + b * s_qb + qi[:, None] * s_qn + head[:, None] * s_qh + d[None, :], mask=row_ok[:, None], other=0.0)
    n = tl.arange(0, BLOCK_N)
    n_ok = n < N
    kt = tl.load(KN + b * s_kb + n[:, None] * s_kn + kvh * s_kh + d[None, :], mask=n_ok[:, None], other=0.0)
    vt = tl.load(VN + b * s_vb + n[:, None] * s_vn + kvh * s_vh + d[None, :], mask=n_ok[:, None], other=0.0)
    s = tl.dot(q, tl.trans(kt)) * scale
    if HAS_ANC:
        anc = tl.load(
            ANC + b * s_ab + qi[:, None] * s_ai + n[None, :] * s_aj, mask=row_ok[:, None] & n_ok[None, :], other=0
        )
        visible = anc != 0
    else:
        visible = row_ok[:, None] & n_ok[None, :]
    s = tl.where(visible, s, float("-inf"))
    m = tl.max(s, axis=1)
    if BOUNDARY > 0:
        j = tl.arange(0, BOUNDARY)
        pos = start - WINDOW_LEFT + j
        pos_ok = pos >= 0
        depth = tl.load(DEPTHS + b * s_db + qi * s_dn, mask=row_ok, other=0)
        kb = tl.load(KC + slot * s_cs + pos[:, None] * s_cl + kvh * s_ch + d[None, :], mask=pos_ok[:, None], other=0.0)
        vb = tl.load(VC + slot * s_cs + pos[:, None] * s_cl + kvh * s_ch + d[None, :], mask=pos_ok[:, None], other=0.0)
        sb = tl.dot(q, tl.trans(kb)) * scale
        sb = tl.where((j[None, :] >= depth[:, None]) & pos_ok[None, :], sb, float("-inf"))
        m = tl.maximum(m, tl.max(sb, axis=1))
    m = tl.where(row_ok, m, 0.0)
    p = tl.exp(s - m[:, None])
    denom = tl.sum(p, axis=1)
    acc = tl.dot(p.to(vt.dtype), vt)
    if BOUNDARY > 0:
        pb = tl.exp(sb - m[:, None])
        denom += tl.sum(pb, axis=1)
        acc += tl.dot(pb.to(vb.dtype), vb)
    denom = tl.where(row_ok, denom, 1.0)
    tree_lse = m + tl.log(denom)
    out = acc / denom[:, None]
    if HAS_PREFIX:
        has_prefix = start > 0
        plse = tl.load(PLSE + b * s_lb + head * s_lh + qi * s_ln, mask=row_ok & has_prefix, other=float("-inf"))
        po = tl.load(
            PO + b * s_pob + qi[:, None] * s_pon + head[:, None] * s_poh + d[None, :],
            mask=row_ok[:, None] & has_prefix,
            other=0.0,
        ).to(tl.float32)
        top = tl.maximum(plse, tree_lse)
        w_prefix = tl.exp(plse - top)
        w_tree = tl.exp(tree_lse - top)
        out = (po * w_prefix[:, None] + out * w_tree[:, None]) / (w_prefix + w_tree)[:, None]
    tl.store(
        OUT + b * s_ob + qi[:, None] * s_on + head[:, None] * s_oh + d[None, :],
        out.to(OUT.dtype.element_ty),
        mask=row_ok[:, None],
    )
    if WRITE_CACHE:
        mine = n_ok & ((n // QT) == t)
        dst = slot * s_cs + (start + n)[:, None] * s_cl + kvh * s_ch + d[None, :]
        tl.store(KC + dst, kt, mask=mine[:, None])
        tl.store(VC + dst, vt, mask=mine[:, None])


def tree_attention(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    starts: torch.Tensor,
    slots: torch.Tensor,
    *,
    scale: float,
    prefix_out: Optional[torch.Tensor] = None,
    prefix_lse: Optional[torch.Tensor] = None,
    depths: Optional[torch.Tensor] = None,
    ancestors: Optional[torch.Tensor] = None,
    boundary: int = 0,
    window_left: int = 0,
    write_cache: bool = False,
) -> torch.Tensor:
    """``q`` [B, N, H, D]; ``k_new``/``v_new`` [B, N, KVH, D]; caches [slots, L, KVH, D] (one layer).

    ``prefix_out`` [B, N, H, D] / ``prefix_lse`` [B, H, N] come from FA3 over the committed keys the
    caller chose (``prefix`` is treated as empty when ``starts == 0``). ``ancestors`` [B, N, N] masks the
    new keys (``None`` = all visible). With ``boundary > 0`` the window keys at ``start - window_left + j``
    (``j < boundary``) are visible to depth-``d`` queries iff ``j >= d``.
    """

    batch, nodes, heads, dim = q.shape
    if boundary and (boundary < 16 or boundary & (boundary - 1)):
        raise ValueError("boundary must be 0 or a power of two >= 16")
    kv_heads = k_new.shape[2]
    group = heads // kv_heads
    qt = max(1, 16 // group)
    block_n = max(16, triton.next_power_of_2(nodes))
    out = torch.empty_like(q)
    has_prefix = prefix_out is not None
    po = prefix_out if has_prefix else q
    plse = prefix_lse if has_prefix else q.new_empty((1, 1, 1), dtype=torch.float32)
    dep = depths if depths is not None else starts.new_zeros((1, 1))
    anc = ancestors if ancestors is not None else starts.new_zeros((1, 1, 1), dtype=torch.bool)
    grid = (batch, triton.cdiv(nodes, qt), kv_heads)
    _tree_attn_kernel[grid](
        q, k_new, v_new, po, plse, k_cache, v_cache, out,
        starts, slots, dep, anc,
        scale,
        q.stride(0), q.stride(1), q.stride(2),
        k_new.stride(0), k_new.stride(1), k_new.stride(2),
        v_new.stride(0), v_new.stride(1), v_new.stride(2),
        po.stride(0), po.stride(1), po.stride(2),
        plse.stride(0), plse.stride(1), plse.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        dep.stride(0), dep.stride(1),
        anc.stride(0), anc.stride(1), anc.stride(2),
        nodes, window_left,
        GROUP=group, QT=qt, D=dim, BLOCK_N=block_n,
        BOUNDARY=boundary, HAS_ANC=ancestors is not None, HAS_PREFIX=has_prefix, WRITE_CACHE=write_cache,
        num_warps=4,
    )
    return out
