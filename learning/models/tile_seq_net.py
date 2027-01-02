"""TileSeqNet: Universal Sequential Belief Architecture for Rust `encoder.v7 / v8 / v9`.

Supports full backward compatibility from Gen1 (`encoder.v7`) through Gen5 (`encoder.v8` + 7-head
belief feedback) and introduces **Gen6 (`encoder.v9` Universal Sequential Belief Engine)**:
1. Relational Sequence Transformer: adds suit/rank structure + 128x128 pairwise relational geometry
   attention bias (same actor, tile rank delta 0/1/2/3/far, action transition pairs like tedashi->meld
   or tsumogiri->tedashi, and signed time gap) so sequential reading patterns emerge generally without
   hand-coded blogger rules.
2. Opponent-Entity Belief Tracker: 3 dedicated opponent entity tokens (next/across/prev) fed by
   `opp_obs [B, 3, 28]`, attending to the full action script with seat-aware masks and interacting
   bidirectionally with the 27 tile tokens.
3. Differentiable Row-Column Sinkhorn Conservation Layer: enforces exact physical tile conservation
   across `(wall, next, across, prev) x 27 tiles` (column sum = unseen copies u_t; row sum = public
   wall/concealed-hand counts c_k) for sudoku-style mid-to-endgame progressive deduction.
4. Dense Per-Opponent Oracle Heads + Active Structural Risk Coupling:
   - `opp_hand_exp [B, 3, 27]` & `opp_has_tile_logits [B, 3, 27]` (81-cell dense hand reconstruction)
   - `opp_dealin_logits [B, 3, 27]` & `opp_pong_trap_logits [B, 3, 27]` (per-opponent waits & traps)
   - `opp_shanten_logits [B, 3, 4]` & `opp_fan_logits [B, 3, 4]` (0/1/2/3+ shanten & expected fan)
   - Active Belief-Feedback v2 (non-zero initialized gates) + explicit payout-weighted risk logit
     coupling on discard actions (fixes Gen5's stuck `tanh(0)=0.002` shortcut trap).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

V7_NUM_TILES = 27
V7_TILE_DIM = 42
V7_GLOBAL_DIM = 48
V7_SEQ_LEN = 72
V7_SEQ_META_DIM = 7
V7_PAD_TILE = 27
V7_ACTION_SIZE = 637

# Encoder v8: full-action script (discard/pong/kong/win) + room rule conditioning + GPT next-opp head
V8_TILE_DIM = V7_TILE_DIM
V8_GLOBAL_DIM = 56
V8_SEQ_LEN = 128
V8_SEQ_META_DIM = 14
V8_PAD_TILE = 27
V8_NEXT_OPP_CLASSES = 55  # 0..26 opp discard, 27..53 opp pong/kong, 54 opp win

# Encoder v9 (Gen6): +18 explicit public tile reading features, [3, 28] opponent entity obs, +4 seq meta
V9_TILE_DIM = 60
V9_OPP_DIM = 28
V9_GLOBAL_DIM = V8_GLOBAL_DIM
V9_SEQ_LEN = V8_SEQ_LEN
V9_SEQ_META_DIM = 18
V9_PAD_TILE = 27

V9_BELIEF_FB_DIM = 22         # Gen5 belief feedback dim
V10_TILE_BELIEF_FB_DIM = 17   # Gen6 per-tile structured belief feedback dim
V10_GLOB_BELIEF_FB_DIM = 39   # Gen6 global per-opp structured belief feedback dim


class TileSeqOutput(NamedTuple):
    policy_logits: torch.Tensor
    value: torch.Tensor


class TileSeqAuxOutput(NamedTuple):
    policy_logits: torch.Tensor
    value: torch.Tensor
    dealin_logits: torch.Tensor | None
    tile_loc_logits: torch.Tensor | None
    opp_tenpai_logits: torch.Tensor | None
    opp_pure_logits: torch.Tensor | None
    pong_trap_logits: torch.Tensor | None = None
    big_dealin_logits: torch.Tensor | None = None
    next_opp_logits: torch.Tensor | None = None
    opp_qidu_logits: torch.Tensor | None = None
    # Gen6 dense per-opponent & conserved Sinkhorn belief outputs
    opp_hand_exp: torch.Tensor | None = None          # [B, 3, 27] conserved expected concealed counts
    wall_exp: torch.Tensor | None = None              # [B, 27]    conserved expected wall counts
    opp_has_tile_logits: torch.Tensor | None = None   # [B, 3, 27] P(opp r holds >=1 copy of tile t)
    opp_dealin_logits: torch.Tensor | None = None     # [B, 3, 27] P(discard t deals into opp r)
    opp_pong_trap_logits: torch.Tensor | None = None  # [B, 3, 27] P(discard t lets unready opp r pong->tenpai)
    opp_shanten_logits: torch.Tensor | None = None    # [B, 3, 4]  0/1/2/3+ shanten class logits
    opp_fan_logits: torch.Tensor | None = None        # [B, 3, 4]  0/1/2/3+ expected fan when tenpai
    opp_dealin_pay: torch.Tensor | None = None        # [B, 3, 27] conditional discard deal-in payout (pts)


@dataclass(frozen=True)
class TileSeqNetConfig:
    tile_dim: int = V7_TILE_DIM
    global_dim: int = V7_GLOBAL_DIM
    seq_len: int = V7_SEQ_LEN
    seq_meta_dim: int = V7_SEQ_META_DIM
    action_size: int = V7_ACTION_SIZE
    d_model: int = 256
    d_seq: int = 128
    conv_blocks: int = 3
    transformer_layers: int = 3
    seq_layers: int = 2
    num_heads: int = 8
    seq_heads: int = 4
    dropout: float = 0.05
    enable_aux_heads: bool = False
    enable_cross_attn: bool = False
    enable_gen4_aux_heads: bool = False
    enable_next_opp_head: bool = False
    enable_qidu_aux_head: bool = False
    enable_belief_feedback: bool = False
    # Gen6 Universal Sequential Belief Engine extensions (backward-compatible defaults)
    opp_dim: int = 0
    enable_relational_seq: bool = False
    enable_opp_entity: bool = False
    enable_gen6_belief_heads: bool = False
    enable_structural_risk_coupling: bool = False

    @property
    def is_v9(self) -> bool:
        return (
            self.tile_dim == V9_TILE_DIM
            and self.opp_dim == V9_OPP_DIM
            and self.seq_meta_dim == V9_SEQ_META_DIM
        )

    @property
    def is_v8(self) -> bool:
        return (
            (not self.is_v9)
            and self.global_dim == V8_GLOBAL_DIM
            and self.seq_meta_dim == V8_SEQ_META_DIM
        )

    def to_dict(self) -> dict:
        return asdict(self)


class _SuitConvBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.drop(h)
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class _PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n1 = self.norm1(x)
        attn_out, _ = self.attn(n1, n1, n1, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class _RelationalSeqBlock(nn.Module):
    """Pre-LN Transformer block with pairwise relational attention bias `[B, H, L, L]`."""

    def __init__(self, d_seq: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_seq % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_seq // num_heads
        self.norm1 = nn.LayerNorm(d_seq)
        self.qkv = nn.Linear(d_seq, d_seq * 3)
        self.proj = nn.Linear(d_seq, d_seq)
        self.drop = dropout
        self.out_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_seq)
        self.ffn = nn.Sequential(
            nn.Linear(d_seq, d_seq * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_seq * 2, d_seq),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        safe_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        n1 = self.norm1(x)
        qkv = self.qkv(n1).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        # Combine pairwise relational bias with key padding mask (fp32-safe -1e4 mask)
        mask_bias = attn_bias.to(q.dtype)
        pad_k = safe_mask[:, None, None, :]  # [B, 1, 1, L]
        mask_bias = mask_bias.masked_fill(pad_k, -1e4)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask_bias,
            dropout_p=self.drop if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.out_drop(self.proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class _TileHistoryCrossAttention(nn.Module):
    """Flamingo-style `tanh(gate)` Pre-LN Cross-Attention from 27 tile tokens to history events."""

    def __init__(self, d_model: int, d_seq: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_proj = nn.Sequential(
            nn.Linear(d_seq, d_model),
            nn.LayerNorm(d_model),
        )
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.attn_gate = nn.Parameter(torch.zeros(1))
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        tiles: torch.Tensor,
        seq_tokens: torch.Tensor,
        safe_mask: torch.Tensor,
        has_any: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_norm(tiles)
        kv = self.kv_proj(seq_tokens)
        attn_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=safe_mask, need_weights=False)
        active = has_any.view(-1, 1, 1).to(attn_out.dtype)
        tiles = tiles + torch.tanh(self.attn_gate) * (attn_out * active)
        tiles = tiles + torch.tanh(self.ffn_gate) * (self.ffn(self.ffn_norm(tiles)) * active)
        return tiles


class _OpponentSeqCrossAttention(nn.Module):
    """Seat-aware Cross-Attention from 3 opponent entity tokens `[B, 3, D]` to `seq_tokens [B, L, d_seq]`.

    Each opponent token attends across the full action script with learned per-head bias distinguishing
    that opponent's own actions vs discards by other players (capturing negative passed-tile evidence).
    """

    def __init__(self, d_model: int, d_seq: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Sequential(
            nn.Linear(d_seq, d_model),
            nn.LayerNorm(d_model),
        )
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = dropout
        self.out_drop = nn.Dropout(dropout)
        # 3 relation types between opp token r and event j: 0=other_action, 1=opp_r_own_action, 2=other_discard
        self.rel_bias = nn.Embedding(3, num_heads)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        opp_tokens: torch.Tensor,
        seq_tokens: torch.Tensor,
        seq_meta: torch.Tensor,
        safe_mask: torch.Tensor,
        has_any: torch.Tensor,
    ) -> torch.Tensor:
        bsz, _, dim = opp_tokens.shape
        seq_len = seq_tokens.shape[1]
        q = self.q_proj(self.q_norm(opp_tokens)).view(bsz, 3, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(seq_tokens)
        k = self.k_proj(kv).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Build [B, 3, L] seat relation bucket: 1 if event belongs to opp r, 2 if discard by others, else 0
        opp_own = seq_meta[:, :, 1:4].transpose(1, 2) > 0.5            # [B, 3, L]
        is_disc = (seq_meta[:, :, 4] > 0.5).unsqueeze(1).expand(-1, 3, -1)
        rel_idx = torch.where(opp_own, torch.ones_like(opp_own, dtype=torch.long), (is_disc.long() * 2))
        bias = self.rel_bias(rel_idx).permute(0, 3, 1, 2).to(q.dtype)  # [B, H, 3, L]
        bias = bias.masked_fill(safe_mask[:, None, None, :], -1e4)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            dropout_p=self.drop if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 3, dim)
        active = has_any.view(-1, 1, 1).to(attn_out.dtype)
        opp_tokens = opp_tokens + self.out_drop(self.out_proj(attn_out)) * active
        opp_tokens = opp_tokens + self.ffn(self.ffn_norm(opp_tokens))
        return opp_tokens


class _TileOppBidirectionalBlock(nn.Module):
    """Bidirectional Cross-Attention between 27 tile tokens and 3 opponent entity tokens.

    Uses non-zero initialized learnable gates (`0.25`) so Tile<->Opponent information flows
    immediately without falling into Gen5's stuck `tanh(0)` trap.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.t_norm = nn.LayerNorm(d_model)
        self.o_norm = nn.LayerNorm(d_model)
        self.t2o_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.o2t_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.t_gate = nn.Parameter(torch.full((1,), 0.25))
        self.o_gate = nn.Parameter(torch.full((1,), 0.35))
        self.o_ffn_norm = nn.LayerNorm(d_model)
        self.o_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        tile_tokens: torch.Tensor,
        opp_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tn = self.t_norm(tile_tokens)
        on = self.o_norm(opp_tokens)
        t_upd, _ = self.t2o_attn(tn, on, on, need_weights=False)
        o_upd, _ = self.o2t_attn(on, tn, tn, need_weights=False)
        tile_tokens = tile_tokens + torch.tanh(self.t_gate) * t_upd
        opp_tokens = opp_tokens + torch.tanh(self.o_gate) * o_upd
        opp_tokens = opp_tokens + self.o_ffn(self.o_ffn_norm(opp_tokens))
        return tile_tokens, opp_tokens


class _SinkhornConservation(nn.Module):
    """Differentiable Row-Column Sinkhorn Projection over `(wall, next, across, prev) x 27 tiles`.

    Enforces exact public Mahjong tile conservation in fp32:
    - Column sum for every tile t == public unseen copies `u_t = 4 - visible(t)`.
    - Row sum for wall & each active opponent == public remaining wall / concealed hand size `c_k`.
    Produces sudoku-style cascading deduction from midgame through endgame!
    """

    def __init__(self, n_iters: int = 6) -> None:
        super().__init__()
        self.n_iters = int(n_iters)

    def forward(
        self,
        raw_logits: torch.Tensor,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
    ) -> torch.Tensor:
        # Run strictly in fp32 for exact conservation stability under bf16/fp16 AMP
        z = raw_logits.float().clamp(-12.0, 12.0)  # [B, 4, 27]
        bsz = z.shape[0]

        # Exact public unseen copies per tile: tile_obs[:, :, 9] == (4 - visible) * 0.25
        u_t = torch.round(tile_obs[:, :, 9].float() * 4.0).clamp(0.0, 4.0)  # [B, 27]

        # Exact public slot capacities: row 0 = wall, rows 1..3 = relative opps 1..3 concealed sizes.
        # In Blood Battle, already-won players' concealed hands remain hidden until game end, so keeping
        # their public concealed hand size `c_opp` preserves exact mass conservation for wall & active seats.
        c_wall = torch.round(global_obs[:, 5].float() * 108.0).clamp(min=0.0)
        c_opp = torch.round(global_obs[:, 20:23].float() * 14.0).clamp(min=0.0)
        c_k = torch.cat([c_wall.unsqueeze(1), c_opp], dim=1)  # [B, 4]

        # Gracefully balance total row capacity to total unseen tiles (handles opening/synthetic states)
        tot_u = u_t.sum(dim=-1, keepdim=True)  # [B, 1]
        tot_c = c_k.sum(dim=-1, keepdim=True)  # [B, 1]
        scale = torch.where(tot_c > 1e-4, tot_u / tot_c.clamp(min=1e-4), torch.zeros_like(tot_c))
        c_k = c_k * scale

        # Hard physical mask: dead tiles (u_t == 0) and empty/won rows (c_k == 0) are strictly zero
        valid_mask = (c_k > 1e-4).unsqueeze(-1) & (u_t > 1e-4).unsqueeze(1)  # [B, 4, 27]
        m = torch.exp(z) * valid_mask.float()

        # Fallback uniform weight on valid positions if any positive column/row collapsed numerically
        eps = 1e-6
        for _ in range(self.n_iters):
            col_sum = m.sum(dim=1, keepdim=True)
            m = m * (u_t.unsqueeze(1) / col_sum.clamp(min=eps))
            row_sum = m.sum(dim=2, keepdim=True)
            m = m * (c_k.unsqueeze(2) / row_sum.clamp(min=eps))
        # Final column projection so sum_k E[k, t] == u_t strictly
        col_sum = m.sum(dim=1, keepdim=True)
        m = torch.where(
            valid_mask,
            m * (u_t.unsqueeze(1) / col_sum.clamp(min=eps)),
            torch.zeros_like(m),
        )
        return m  # [B, 4, 27] fp32


def _compute_pairwise_seq_rel_indices(
    seq_tiles: torch.Tensor,
    seq_meta: torch.Tensor,
    pad_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `[B, L, L]` pure-geometry relational buckets directly from `(seq_tiles, seq_meta)`.

    Returns `(rel_actor, rel_geom, rel_act_pair, rel_time)` — zero extra shard storage required!
    """
    bsz, seq_len = seq_tiles.shape
    dev = seq_tiles.device
    valid = ~pad_mask  # [B, L]
    pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)  # [B, L, L]

    # 1) Actor relation: 0=pad, 1=same_actor, 2=viewer_involved, 3=diff_opp
    actor = seq_meta[:, :, 0:4].argmax(dim=-1)  # [B, L] in 0..3
    same_actor = actor.unsqueeze(2) == actor.unsqueeze(1)
    viewer_inv = (actor.unsqueeze(2) == 0) | (actor.unsqueeze(1) == 0)
    rel_actor = torch.where(
        same_actor,
        torch.ones_like(pair_valid, dtype=torch.long),
        torch.where(viewer_inv, torch.full_like(pair_valid, 2, dtype=torch.long), torch.full_like(pair_valid, 3, dtype=torch.long)),
    )
    rel_actor = torch.where(pair_valid, rel_actor, torch.zeros_like(rel_actor))

    # 2) Tile geometry: 0=pad, 1=delta0, 2=delta1, 3=delta2, 4=delta3, 5=same_suit_far, 6=diff_suit
    t_safe = seq_tiles.clamp(0, 26)
    suit = torch.div(t_safe, 9, rounding_mode="floor")  # [B, L]
    rank = t_safe % 9                                   # [B, L]
    same_suit = suit.unsqueeze(2) == suit.unsqueeze(1)
    r_diff = (rank.unsqueeze(2) - rank.unsqueeze(1)).abs()
    geom_same = torch.where(
        r_diff == 0,
        torch.ones_like(r_diff),
        torch.where(
            r_diff == 1,
            torch.full_like(r_diff, 2),
            torch.where(
                r_diff == 2,
                torch.full_like(r_diff, 3),
                torch.where(r_diff == 3, torch.full_like(r_diff, 4), torch.full_like(r_diff, 5)),
            ),
        ),
    )
    rel_geom = torch.where(same_suit, geom_same, torch.full_like(r_diff, 6))
    rel_geom = torch.where(pair_valid, rel_geom, torch.zeros_like(rel_geom))

    # 3) Action transition pair (query i attending to key j):
    #    0=pad, 1=tedashi_j->meld_i (reverse pong!), 2=tsumogiri_j->tedashi_i (sudden tedashi!),
    #    3=meld_j->tedashi_i (post-meld discard), 4=disc_j->win_or_meld_i, 5=other
    is_disc = seq_meta[:, :, 4] > 0.5
    is_tsumo = seq_meta[:, :, 11] > 0.5
    is_ted = is_disc & (~is_tsumo)
    is_tsumo_disc = is_disc & is_tsumo
    is_meld = seq_meta[:, :, 5:9].sum(dim=-1) > 0.5
    is_win = seq_meta[:, :, 9:11].sum(dim=-1) > 0.5

    # i = dim 1 (query), j = dim 2 (key)
    pos = torch.arange(seq_len, device=dev)
    j_before_i = pos.unsqueeze(0) < pos.unsqueeze(1)  # [L, L] -> True when key j < query i
    j_before_i_b = j_before_i.unsqueeze(0)

    c_ted_to_meld = j_before_i_b & is_meld.unsqueeze(2) & is_ted.unsqueeze(1)
    c_tsu_to_ted = j_before_i_b & is_ted.unsqueeze(2) & is_tsumo_disc.unsqueeze(1)
    c_meld_to_ted = j_before_i_b & is_ted.unsqueeze(2) & is_meld.unsqueeze(1)
    c_disc_to_claim = j_before_i_b & (is_meld | is_win).unsqueeze(2) & is_disc.unsqueeze(1)

    rel_act = torch.full_like(pair_valid, 5, dtype=torch.long)
    rel_act = torch.where(c_disc_to_claim, torch.full_like(rel_act, 4), rel_act)
    rel_act = torch.where(c_meld_to_ted, torch.full_like(rel_act, 3), rel_act)
    rel_act = torch.where(c_tsu_to_ted, torch.full_like(rel_act, 2), rel_act)
    rel_act = torch.where(c_ted_to_meld, torch.ones_like(rel_act), rel_act)
    rel_act = torch.where(pair_valid, rel_act, torch.zeros_like(rel_act))

    # 4) Signed time-gap bucket (11 buckets: 0=self, 1..5 past gaps, 6..10 future gaps)
    delta = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j: >0 means j is in past
    ad = delta.abs()
    mag = torch.where(
        ad == 0,
        torch.zeros_like(ad),
        torch.where(
            ad == 1,
            torch.ones_like(ad),
            torch.where(
                ad <= 4,
                torch.full_like(ad, 2),
                torch.where(
                    ad <= 12,
                    torch.full_like(ad, 3),
                    torch.where(ad <= 24, torch.full_like(ad, 4), torch.full_like(ad, 5)),
                ),
            ),
        ),
    )
    rel_time_2d = torch.where(delta >= 0, mag, mag + 5)  # 0..10
    rel_time = rel_time_2d.unsqueeze(0).expand(bsz, -1, -1)
    return rel_actor, rel_geom, rel_act, rel_time


class TileSeqNet(nn.Module):
    def __init__(self, config: TileSeqNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or TileSeqNetConfig()
        c = self.config

        # 1. Discard / Full-Action Timeline Encoder (v7/v8 standard OR Gen6 Relational Geometry)
        self.seq_tile_emb = nn.Embedding(V7_NUM_TILES + 1, 64, padding_idx=V7_PAD_TILE)
        if c.enable_relational_seq:
            self.seq_suit_emb = nn.Embedding(4, 32, padding_idx=3)
            self.seq_rank_emb = nn.Embedding(10, 32, padding_idx=9)
            seq_in_dim = 64 + 32 + 32 + c.seq_meta_dim
            self.rel_actor_bias = nn.Embedding(4, c.seq_heads)
            self.rel_geom_bias = nn.Embedding(7, c.seq_heads)
            self.rel_act_bias = nn.Embedding(6, c.seq_heads)
            self.rel_time_bias = nn.Embedding(11, c.seq_heads)
            self.seq_blocks = nn.ModuleList(
                [_RelationalSeqBlock(c.d_seq, c.seq_heads, c.dropout) for _ in range(c.seq_layers)]
            )
        else:
            self.seq_suit_emb = None
            self.seq_rank_emb = None
            seq_in_dim = 64 + c.seq_meta_dim
            self.rel_actor_bias = None
            self.rel_geom_bias = None
            self.rel_act_bias = None
            self.rel_time_bias = None
            self.seq_blocks = nn.ModuleList(
                [_PreLNTransformerBlock(c.d_seq, c.seq_heads, c.dropout) for _ in range(c.seq_layers)]
            )

        self.seq_in = nn.Sequential(
            nn.Linear(seq_in_dim, c.d_seq),
            nn.LayerNorm(c.d_seq),
            nn.GELU(),
        )
        self.seq_pos_emb = nn.Parameter(torch.randn(1, c.seq_len, c.d_seq) * 0.02)
        self.seq_norm = nn.LayerNorm(c.d_seq)
        self.seq_pool_score = nn.Linear(c.d_seq, 1)

        # 2. Global + Sequence context fusion
        self.ctx_proj = nn.Sequential(
            nn.Linear(c.global_dim + c.d_seq, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
        )

        # 3. Tile-centric stream
        self.tile_in = nn.Sequential(
            nn.Linear(c.tile_dim, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
        )
        self.suit_emb = nn.Embedding(3, c.d_model)
        self.rank_emb = nn.Embedding(9, c.d_model)
        self.register_buffer("suit_ids", torch.arange(V7_NUM_TILES) // 9, persistent=False)
        self.register_buffer("rank_ids", torch.arange(V7_NUM_TILES) % 9, persistent=False)

        self.conv_blocks = nn.ModuleList(
            [_SuitConvBlock(c.d_model, c.dropout) for _ in range(c.conv_blocks)]
        )
        self.cross_history = (
            _TileHistoryCrossAttention(c.d_model, c.d_seq, c.num_heads, c.dropout)
            if c.enable_cross_attn
            else None
        )

        # 3b. Gen6 Opponent-Entity Stream (3 dedicated opponent tokens + seat-aware seq attn + Tile<->Opp bi-attn)
        if c.enable_opp_entity:
            opp_in_dim = (c.opp_dim if c.opp_dim > 0 else V9_OPP_DIM) + c.global_dim
            self.opp_in = nn.Sequential(
                nn.Linear(opp_in_dim, c.d_model),
                nn.LayerNorm(c.d_model),
                nn.GELU(),
            )
            self.opp_seat_emb = nn.Embedding(3, c.d_model)
            self.register_buffer("opp_seat_ids", torch.arange(3), persistent=False)
            self.opp_seq_attn = _OpponentSeqCrossAttention(c.d_model, c.d_seq, c.num_heads, c.dropout)
            self.tile_opp_bi = _TileOppBidirectionalBlock(c.d_model, c.num_heads, c.dropout)
            self.opp_norm = nn.LayerNorm(c.d_model)
        else:
            self.opp_in = None
            self.opp_seat_emb = None
            self.opp_seq_attn = None
            self.tile_opp_bi = None
            self.opp_norm = None

        self.tile_blocks = nn.ModuleList(
            [_PreLNTransformerBlock(c.d_model, c.num_heads, c.dropout) for _ in range(c.transformer_layers)]
        )
        self.tile_norm = nn.LayerNorm(c.d_model)

        # 4. Tile-aligned action heads (5 * 27 = 135 tile actions)
        self.discard_head = nn.Linear(c.d_model, 1)
        self.pong_head = nn.Linear(c.d_model, 1)
        self.kong_exposed_head = nn.Linear(c.d_model, 1)
        self.kong_concealed_head = nn.Linear(c.d_model, 1)
        self.kong_added_head = nn.Linear(c.d_model, 1)

        # 5. Global pooled action heads (win/self_win/rob_kong/pass = 4, declare_void = 3, swap_three = 495)
        pooled_dim = c.d_model * 3
        self.pool_proj = nn.Sequential(
            nn.Linear(pooled_dim, c.d_model * 2),
            nn.LayerNorm(c.d_model * 2),
            nn.GELU(),
        )
        self.special_head = nn.Linear(c.d_model * 2, 4)  # indices 54..57
        self.void_head = nn.Linear(c.d_model * 2, 3)     # indices 139..141
        self.swap_head = nn.Linear(c.d_model * 2, 495)   # indices 142..636
        self.value_head = nn.Linear(c.d_model * 2, 1)

        # 6. Optional Oracle auxiliary belief/risk heads
        if c.enable_aux_heads:
            self.aux_dealin_head = nn.Linear(c.d_model, 1)          # [B, 27] P(discard t deals in)
            self.aux_tile_loc_head = nn.Linear(c.d_model, 4)        # [B, 27, 4] (wall, next, across, prev)
            self.aux_opp_tenpai_head = nn.Linear(c.d_model * 2, 3)  # [B, 3] P(opp rel 1..3 is tenpai)
            self.aux_opp_pure_head = nn.Linear(c.d_model * 2, 9)    # [B, 3, 3] P(opp rel 1..3 pure W/T/B)
            if c.enable_gen4_aux_heads:
                self.aux_pong_trap_head = nn.Linear(c.d_model, 1)   # [B, 27] P(unready opp pongs t -> tenpai)
                self.aux_big_dealin_head = nn.Linear(c.d_model, 1)  # [B, 27] P(discard t deals in >=2 fan)
            else:
                self.aux_pong_trap_head = None
                self.aux_big_dealin_head = None
            if c.enable_next_opp_head:
                self.aux_next_opp_discard_head = nn.Linear(c.d_model, 1)  # [B, 27]
                self.aux_next_opp_claim_head = nn.Linear(c.d_model, 1)    # [B, 27]
                self.aux_next_opp_win_head = nn.Linear(c.d_model * 2, 1)  # [B, 1]
            else:
                self.aux_next_opp_discard_head = None
                self.aux_next_opp_claim_head = None
                self.aux_next_opp_win_head = None
            if c.enable_qidu_aux_head:
                self.aux_opp_qidu_head = nn.Linear(c.d_model * 2, 3)      # [B, 3]
            else:
                self.aux_opp_qidu_head = None
        else:
            self.aux_dealin_head = None
            self.aux_tile_loc_head = None
            self.aux_opp_tenpai_head = None
            self.aux_opp_pure_head = None
            self.aux_pong_trap_head = None
            self.aux_big_dealin_head = None
            self.aux_next_opp_discard_head = None
            self.aux_next_opp_claim_head = None
            self.aux_next_opp_win_head = None
            self.aux_opp_qidu_head = None

        # 6b. Gen6 Dense Per-Opponent Heads + Differentiable Sinkhorn Conservation Layer
        if c.enable_aux_heads and c.enable_gen6_belief_heads:
            pair_h = max(64, c.d_model // 2)
            self.pair_tile_proj = nn.Linear(c.d_model, pair_h)
            self.pair_opp_proj = nn.Linear(c.d_model, pair_h)
            self.pair_interact_mlp = nn.Sequential(
                nn.Linear(pair_h * 3, pair_h),
                nn.LayerNorm(pair_h),
                nn.GELU(),
            )
            self.wall_pot_head = nn.Linear(c.d_model, 1)            # [B, 27] -> row 0 potential
            self.opp_pot_head = nn.Linear(pair_h, 1)                # [B, 3, 27] -> rows 1..3 potentials
            self.sinkhorn = _SinkhornConservation(n_iters=6)
            self.opp_has_tile_head = nn.Linear(pair_h + 1, 1)       # [B, 3, 27] (conditioned on conserved exp count!)
            self.opp_dealin_head = nn.Linear(pair_h + 1, 1)         # [B, 3, 27]
            self.opp_dealin_pay_head = nn.Linear(pair_h + 1, 1)     # [B, 3, 27] conditional payout (pts)
            self.opp_pong_trap_head = nn.Linear(pair_h + 1, 1)      # [B, 3, 27]
            opp_feat_dim = c.d_model if c.enable_opp_entity else (c.d_model * 2)
            self.opp_shanten_head = nn.Linear(opp_feat_dim, 4 if c.enable_opp_entity else 12)
            self.opp_fan_head = nn.Linear(opp_feat_dim, 4 if c.enable_opp_entity else 12)
            # Optional entity-powered refinement for tenpai/pure/qidu when opp_entity is active
            if c.enable_opp_entity:
                self.opp_entity_tenpai_head = nn.Linear(c.d_model, 1)
                self.opp_entity_pure_head = nn.Linear(c.d_model, 3)
                self.opp_entity_qidu_head = nn.Linear(c.d_model, 1)
            else:
                self.opp_entity_tenpai_head = None
                self.opp_entity_pure_head = None
                self.opp_entity_qidu_head = None
        else:
            self.pair_tile_proj = None
            self.pair_opp_proj = None
            self.pair_interact_mlp = None
            self.wall_pot_head = None
            self.opp_pot_head = None
            self.sinkhorn = None
            self.opp_has_tile_head = None
            self.opp_dealin_head = None
            self.opp_dealin_pay_head = None
            self.opp_pong_trap_head = None
            self.opp_shanten_head = None
            self.opp_fan_head = None
            self.opp_entity_tenpai_head = None
            self.opp_entity_pure_head = None
            self.opp_entity_qidu_head = None

        # 7. Belief-Feedback Loop: Gen5 (tanh(0)) OR Gen6 (active non-zero gate + payout-weighted risk coupling)
        if c.enable_aux_heads and c.enable_gen6_belief_heads and c.enable_belief_feedback:
            self.belief_tile_mlp = None
            self.belief_tile_gate = None
            self.belief_glob_mlp = None
            self.belief_glob_gate = None
            self.belief_v2_tile_mlp = nn.Sequential(
                nn.Linear(V10_TILE_BELIEF_FB_DIM, c.d_model // 2),
                nn.LayerNorm(c.d_model // 2),
                nn.GELU(),
                nn.Linear(c.d_model // 2, c.d_model),
            )
            # Non-zero init (0.30) fixes Gen5's stuck tanh(0)=0.002 shortcut trap!
            self.belief_v2_tile_gate = nn.Parameter(torch.full((1,), 0.30))
            self.belief_v2_glob_mlp = nn.Sequential(
                nn.Linear(V10_GLOB_BELIEF_FB_DIM, c.d_model),
                nn.LayerNorm(c.d_model),
                nn.GELU(),
                nn.Linear(c.d_model, c.d_model * 2),
            )
            self.belief_v2_glob_gate = nn.Parameter(torch.full((1,), 0.30))
        elif c.enable_aux_heads and c.enable_belief_feedback:
            self.belief_tile_mlp = nn.Sequential(
                nn.Linear(V9_BELIEF_FB_DIM, c.d_model // 2),
                nn.LayerNorm(c.d_model // 2),
                nn.GELU(),
                nn.Linear(c.d_model // 2, c.d_model),
            )
            self.belief_tile_gate = nn.Parameter(torch.zeros(1))
            self.belief_glob_mlp = nn.Sequential(
                nn.Linear(V9_BELIEF_FB_DIM, c.d_model),
                nn.LayerNorm(c.d_model),
                nn.GELU(),
                nn.Linear(c.d_model, c.d_model * 2),
            )
            self.belief_glob_gate = nn.Parameter(torch.zeros(1))
            self.belief_v2_tile_mlp = None
            self.belief_v2_tile_gate = None
            self.belief_v2_glob_mlp = None
            self.belief_v2_glob_gate = None
        else:
            self.belief_tile_mlp = None
            self.belief_tile_gate = None
            self.belief_glob_mlp = None
            self.belief_glob_gate = None
            self.belief_v2_tile_mlp = None
            self.belief_v2_tile_gate = None
            self.belief_v2_glob_mlp = None
            self.belief_v2_glob_gate = None

        # 7b. Explicit Structural Payout-Weighted Risk Coupling on Discard Logits
        if c.enable_aux_heads and c.enable_gen6_belief_heads and c.enable_structural_risk_coupling:
            # softplus(-0.7) ~ 0.40, softplus(-1.4) ~ 0.22 (active from step 1, strictly >= 0)
            self.risk_dealin_scale = nn.Parameter(torch.full((1,), -0.7))
            self.risk_pong_scale = nn.Parameter(torch.full((1,), -1.4))
            self.register_buffer("fan_payout_weights", torch.tensor([0.125, 0.25, 0.50, 1.00]), persistent=False)
        else:
            self.risk_dealin_scale = None
            self.risk_pong_scale = None
            self.register_buffer("fan_payout_weights", torch.tensor([0.125, 0.25, 0.50, 1.00]), persistent=False)

    def _encode_sequence_full(
        self, seq_tiles: torch.Tensor, seq_meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_mask = seq_tiles == V7_PAD_TILE  # [B, L]
        has_any = (~pad_mask).any(dim=1)     # [B]

        emb = self.seq_tile_emb(seq_tiles)
        if self.config.enable_relational_seq:
            assert self.seq_suit_emb is not None and self.seq_rank_emb is not None
            suit_ids = torch.where(pad_mask, torch.full_like(seq_tiles, 3), torch.div(seq_tiles.clamp(0, 26), 9, rounding_mode="floor"))
            rank_ids = torch.where(pad_mask, torch.full_like(seq_tiles, 9), seq_tiles.clamp(0, 26) % 9)
            s_cat = torch.cat([emb, self.seq_suit_emb(suit_ids), self.seq_rank_emb(rank_ids), seq_meta], dim=-1)
        else:
            s_cat = torch.cat([emb, seq_meta], dim=-1)
        s = self.seq_in(s_cat) + self.seq_pos_emb

        safe_mask = pad_mask.clone()
        safe_mask[~has_any, 0] = False

        if self.config.enable_relational_seq:
            assert self.rel_actor_bias is not None and self.rel_geom_bias is not None
            assert self.rel_act_bias is not None and self.rel_time_bias is not None
            r_act, r_geom, r_pair, r_time = _compute_pairwise_seq_rel_indices(seq_tiles, seq_meta, pad_mask)
            # [B, L, L, H] -> [B, H, L, L]
            attn_bias = (
                self.rel_actor_bias(r_act)
                + self.rel_geom_bias(r_geom)
                + self.rel_act_bias(r_pair)
                + self.rel_time_bias(r_time)
            ).permute(0, 3, 1, 2)
            for blk in self.seq_blocks:
                s = blk(s, attn_bias, safe_mask)
        else:
            for blk in self.seq_blocks:
                s = blk(s, key_padding_mask=safe_mask)
        s = self.seq_norm(s)

        scores = self.seq_pool_score(s).squeeze(-1)
        scores = scores.masked_fill(safe_mask, -1e9)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (s * weights).sum(dim=1)
        pooled = pooled * has_any.unsqueeze(-1).to(pooled.dtype)
        return s, pooled, safe_mask, has_any

    def _encode_sequence(self, seq_tiles: torch.Tensor, seq_meta: torch.Tensor) -> torch.Tensor:
        return self._encode_sequence_full(seq_tiles, seq_meta)[1]

    def _encode_backbone(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        opp_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz = tile_obs.shape[0]
        seq_tokens, seq_ctx, safe_mask, has_any = self._encode_sequence_full(seq_tiles, seq_meta)
        ctx = self.ctx_proj(torch.cat([global_obs, seq_ctx], dim=-1))  # [B, d_model]

        # Per-tile tokens + suit/rank + global/seq context injection
        h = self.tile_in(tile_obs)
        h = h + self.suit_emb(self.suit_ids).unsqueeze(0) + self.rank_emb(self.rank_ids).unsqueeze(0)
        h = h + ctx.unsqueeze(1)

        # Suit-shared 1D-CNN: [B, 27, D] -> [B*3, D, 9]
        h_suit = h.view(bsz * 3, 9, self.config.d_model).transpose(1, 2)
        for blk in self.conv_blocks:
            h_suit = blk(h_suit)
        h = h_suit.transpose(1, 2).contiguous().view(bsz, V7_NUM_TILES, self.config.d_model)

        # Optional 27xL Tile-to-History Cross-Attention (Gen3+)
        if self.cross_history is not None:
            h = self.cross_history(h, seq_tokens, safe_mask, has_any)

        # Optional Gen6 Opponent-Entity stream + bidirectional Tile<->Opp cross-attention
        opp_tokens: torch.Tensor | None = None
        if self.opp_in is not None:
            assert self.opp_seat_emb is not None and self.opp_seq_attn is not None
            assert self.tile_opp_bi is not None and self.opp_norm is not None
            if opp_obs is None:
                o_dim = self.config.opp_dim if self.config.opp_dim > 0 else V9_OPP_DIM
                opp_obs = tile_obs.new_zeros((bsz, 3, o_dim))
            g_broad = global_obs.unsqueeze(1).expand(-1, 3, -1)
            opp_tokens = self.opp_in(torch.cat([opp_obs, g_broad], dim=-1))
            opp_tokens = opp_tokens + self.opp_seat_emb(self.opp_seat_ids).unsqueeze(0)
            opp_tokens = self.opp_seq_attn(opp_tokens, seq_tokens, seq_meta, safe_mask, has_any)
            h, opp_tokens = self.tile_opp_bi(h, opp_tokens)
            opp_tokens = self.opp_norm(opp_tokens)

        # Cross-tile Transformer
        for blk in self.tile_blocks:
            h = blk(h)
        h = self.tile_norm(h)

        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values, ctx], dim=-1)
        g = self.pool_proj(pooled)
        return h, g, opp_tokens

    def _policy_and_value(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        risk_discard_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        discard_logits = self.discard_head(h).squeeze(-1)         # [B, 27] -> 0..26
        if risk_discard_shift is not None:
            discard_logits = discard_logits - risk_discard_shift.to(discard_logits.dtype)
        pong_logits = self.pong_head(h).squeeze(-1)               # [B, 27] -> 27..53
        kong_exp_logits = self.kong_exposed_head(h).squeeze(-1)   # [B, 27] -> 58..84
        kong_con_logits = self.kong_concealed_head(h).squeeze(-1) # [B, 27] -> 85..111
        kong_add_logits = self.kong_added_head(h).squeeze(-1)     # [B, 27] -> 112..138

        special_logits = self.special_head(g)                     # [B, 4]  -> 54..57
        void_logits = self.void_head(g)                           # [B, 3]  -> 139..141
        swap_logits = self.swap_head(g)                           # [B, 495]-> 142..636

        policy_logits = torch.cat(
            [
                discard_logits,
                pong_logits,
                special_logits,
                kong_exp_logits,
                kong_con_logits,
                kong_add_logits,
                void_logits,
                swap_logits,
            ],
            dim=-1,
        )
        if legal_mask is not None:
            policy_logits = policy_logits.masked_fill(~legal_mask, -1e9)

        value = self.value_head(g).squeeze(-1)
        return policy_logits, value

    def _compute_aux_logits(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        opp_tokens: torch.Tensor | None,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        if self.aux_dealin_head is None:
            return {}
        bsz = h.shape[0]
        dealin_logits = self.aux_dealin_head(h).squeeze(-1)
        tile_loc_logits = self.aux_tile_loc_head(h)
        opp_tenpai_logits = self.aux_opp_tenpai_head(g)
        opp_pure_logits = self.aux_opp_pure_head(g).view(bsz, 3, 3)
        pong_trap_logits = self.aux_pong_trap_head(h).squeeze(-1) if self.aux_pong_trap_head is not None else None
        big_dealin_logits = self.aux_big_dealin_head(h).squeeze(-1) if self.aux_big_dealin_head is not None else None
        next_opp_logits = (
            torch.cat(
                [
                    self.aux_next_opp_discard_head(h).squeeze(-1),
                    self.aux_next_opp_claim_head(h).squeeze(-1),
                    self.aux_next_opp_win_head(g),
                ],
                dim=-1,
            )
            if self.aux_next_opp_discard_head is not None
            else None
        )
        opp_qidu_logits = self.aux_opp_qidu_head(g) if self.aux_opp_qidu_head is not None else None

        out: dict[str, torch.Tensor | None] = {
            "dealin_logits": dealin_logits,
            "tile_loc_logits": tile_loc_logits,
            "opp_tenpai_logits": opp_tenpai_logits,
            "opp_pure_logits": opp_pure_logits,
            "pong_trap_logits": pong_trap_logits,
            "big_dealin_logits": big_dealin_logits,
            "next_opp_logits": next_opp_logits,
            "opp_qidu_logits": opp_qidu_logits,
            "opp_hand_exp": None,
            "wall_exp": None,
            "opp_has_tile_logits": None,
            "opp_dealin_logits": None,
            "opp_pong_trap_logits": None,
            "opp_shanten_logits": None,
            "opp_fan_logits": None,
            "opp_dealin_pay": None,
        }

        if self.sinkhorn is not None:
            assert self.pair_tile_proj is not None and self.pair_opp_proj is not None
            assert self.pair_interact_mlp is not None and self.wall_pot_head is not None
            assert self.opp_pot_head is not None and self.opp_has_tile_head is not None
            assert self.opp_dealin_head is not None and self.opp_pong_trap_head is not None
            assert self.opp_shanten_head is not None and self.opp_fan_head is not None

            # Public legal risk masks (never mask concealed hand distribution opp_hand_exp!):
            # - Won opponents (global_obs[:, 16:19] > 0.5) cannot win or pong any tile.
            # - Opponent declared void suit (tile_obs[:, :, 27:30] > 0.5) cannot be won or ponged by that opp.
            opp_active = global_obs[:, 16:19].float() < 0.5                                 # [B, 3]
            opp_not_void = (tile_obs[:, :, 27:30].float() < 0.5).transpose(1, 2)            # [B, 3, 27]
            can_win_mask = opp_active.unsqueeze(-1) & opp_not_void                          # [B, 3, 27]
            u_t_int = torch.round(tile_obs[:, :, 9].float() * 4.0)                          # [B, 27]
            opp_sz_ge2 = torch.round(global_obs[:, 20:23].float() * 14.0) >= 2.0            # [B, 3]
            can_pong_mask = can_win_mask & opp_sz_ge2.unsqueeze(-1) & (u_t_int.unsqueeze(1) >= 1.5)

            # Pairwise interaction [B, 3, 27, pair_h]
            if opp_tokens is None:
                o_src = g.view(bsz, 2, self.config.d_model).mean(dim=1, keepdim=True).expand(-1, 3, -1)
            else:
                o_src = opp_tokens
            pt = self.pair_tile_proj(h).unsqueeze(1).expand(-1, 3, -1, -1)   # [B, 3, 27, Ph]
            po = self.pair_opp_proj(o_src).unsqueeze(2).expand(-1, -1, V7_NUM_TILES, -1)
            pair_feat = self.pair_interact_mlp(torch.cat([pt, po, pt * po], dim=-1))  # [B, 3, 27, Ph]

            # Differentiable Sinkhorn conservation over (wall, next, across, prev) x 27
            wall_pot = self.wall_pot_head(h).squeeze(-1).unsqueeze(1)        # [B, 1, 27]
            opp_pot = self.opp_pot_head(pair_feat).squeeze(-1)               # [B, 3, 27]
            raw_pot = torch.cat([wall_pot, opp_pot], dim=1)                  # [B, 4, 27]
            conserved = self.sinkhorn(raw_pot, tile_obs, global_obs)         # [B, 4, 27] fp32

            wall_exp = conserved[:, 0, :]                                    # [B, 27]
            opp_hand_exp = conserved[:, 1:4, :]                              # [B, 3, 27]
            exp_norm = (opp_hand_exp / 4.0).to(pair_feat.dtype).unsqueeze(-1)
            pair_plus = torch.cat([pair_feat, exp_norm], dim=-1)             # [B, 3, 27, Ph+1]

            opp_has_tile_logits = self.opp_has_tile_head(pair_plus).squeeze(-1)   # [B, 3, 27]
            opp_dealin_logits = self.opp_dealin_head(pair_plus).squeeze(-1)       # [B, 3, 27]
            opp_dealin_pay = (
                F.softplus(self.opp_dealin_pay_head(pair_plus).squeeze(-1).float()) + 0.5
                if self.opp_dealin_pay_head is not None
                else None
            )
            opp_pong_trap_logits = self.opp_pong_trap_head(pair_plus).squeeze(-1) # [B, 3, 27]

            # Derive conserved tile_loc_logits directly from Sinkhorn proportions so tile_loc obeys conservation!
            u_t = u_t_int.clamp(min=1e-4)
            loc_probs = (conserved.transpose(1, 2) / u_t.unsqueeze(-1)).clamp(min=1e-6)
            out["tile_loc_logits"] = torch.log(loc_probs).to(h.dtype)

            # Per-opponent shanten & fan heads
            if opp_tokens is not None and self.opp_entity_tenpai_head is not None:
                opp_shanten_logits = self.opp_shanten_head(opp_tokens)       # [B, 3, 4]
                opp_fan_logits = self.opp_fan_head(opp_tokens)               # [B, 3, 4]
                out["opp_tenpai_logits"] = opp_tenpai_logits + self.opp_entity_tenpai_head(opp_tokens).squeeze(-1)
                out["opp_pure_logits"] = opp_pure_logits + self.opp_entity_pure_head(opp_tokens)
                if opp_qidu_logits is not None and self.opp_entity_qidu_head is not None:
                    out["opp_qidu_logits"] = opp_qidu_logits + self.opp_entity_qidu_head(opp_tokens).squeeze(-1)
            else:
                opp_shanten_logits = self.opp_shanten_head(g).view(bsz, 3, 4)
                opp_fan_logits = self.opp_fan_head(g).view(bsz, 3, 4)

            # Strictly mask won seats & opponent void suits before aggregating union dealin / pong_trap risk!
            p_opp_d = torch.sigmoid(opp_dealin_logits.float()) * can_win_mask.float()
            p_union = (1.0 - torch.prod(1.0 - p_opp_d, dim=1)).clamp(1e-5, 1.0 - 1e-5)
            union_logit = torch.logit(p_union).to(dealin_logits.dtype)
            any_can_win = can_win_mask.any(dim=1)
            fused_dealin = 0.5 * dealin_logits + 0.5 * union_logit
            out["dealin_logits"] = torch.where(
                any_can_win, fused_dealin, torch.full_like(fused_dealin, -12.0)
            )

            if pong_trap_logits is not None:
                p_opp_pt = torch.sigmoid(opp_pong_trap_logits.float()) * can_pong_mask.float()
                p_pt_u = (1.0 - torch.prod(1.0 - p_opp_pt, dim=1)).clamp(1e-5, 1.0 - 1e-5)
                any_can_pong = can_pong_mask.any(dim=1)
                fused_pt = 0.5 * pong_trap_logits + 0.5 * torch.logit(p_pt_u).to(pong_trap_logits.dtype)
                out["pong_trap_logits"] = torch.where(
                    any_can_pong, fused_pt, torch.full_like(fused_pt, -12.0)
                )

            out["opp_hand_exp"] = opp_hand_exp
            out["wall_exp"] = wall_exp
            out["opp_has_tile_logits"] = opp_has_tile_logits
            out["opp_dealin_logits"] = opp_dealin_logits
            out["opp_dealin_pay"] = opp_dealin_pay
            out["opp_pong_trap_logits"] = opp_pong_trap_logits
            out["opp_shanten_logits"] = opp_shanten_logits
            out["opp_fan_logits"] = opp_fan_logits

        return out

    def _apply_belief_feedback(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        aux: dict[str, torch.Tensor | None],
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        *,
        direct_drop_prob: float = 0.0,
        disable_belief_feedback: bool = False,
        disable_risk_coupling: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        risk_shift: torch.Tensor | None = None
        if not aux or aux.get("dealin_logits") is None:
            return h, g, risk_shift

        bsz = h.shape[0]
        dt = h.dtype
        dev = h.device

        # Shared public legal risk masks (excludes won seats & opp void suits from risk feedback & logit penalty)
        opp_active = (global_obs[:, 16:19].float() < 0.5)                                   # [B, 3]
        opp_not_void = (tile_obs[:, :, 27:30].float() < 0.5).transpose(1, 2)                # [B, 3, 27]
        can_win_mask = (opp_active.unsqueeze(-1) & opp_not_void).float()                    # [B, 3, 27]
        u_t_int = torch.round(tile_obs[:, :, 9].float() * 4.0)                              # [B, 27]
        opp_sz_ge2 = (torch.round(global_obs[:, 20:23].float() * 14.0) >= 2.0)              # [B, 3]
        can_pong_mask = (
            (opp_active.unsqueeze(-1) & opp_not_void & opp_sz_ge2.unsqueeze(-1) & (u_t_int.unsqueeze(1) >= 1.5))
        ).float()

        # Optional direct-path feature dropout during SL belief-warmup epochs to defeat shortcut learning
        if self.training and direct_drop_prob > 0.0:
            h = F.dropout(h, p=direct_drop_prob, training=True)

        # Gen6 Active Structured Belief Feedback v2 + Structural Payout Risk Coupling
        if (
            not disable_belief_feedback
            and self.belief_v2_tile_mlp is not None
            and aux.get("opp_dealin_logits") is not None
        ):
            with torch.no_grad():
                p_opp_d = torch.sigmoid(aux["opp_dealin_logits"].float()) * can_win_mask      # [B, 3, 27]
                p_opp_pt = torch.sigmoid(aux["opp_pong_trap_logits"].float()) * can_pong_mask # [B, 3, 27]
                p_opp_has = torch.sigmoid(aux["opp_has_tile_logits"].float())                 # [B, 3, 27] (unmasked hand!)
                exp_norm = (aux["opp_hand_exp"].float() / 4.0).clamp(0.0, 1.0)                # [B, 3, 27] (unmasked hand!)
                act_3 = opp_active.float()                                                    # [B, 3]
                p_sh = torch.softmax(aux["opp_shanten_logits"].float(), dim=-1) * act_3.unsqueeze(-1)
                p_fan = torch.softmax(aux["opp_fan_logits"].float(), dim=-1) * act_3.unsqueeze(-1)
                if aux.get("opp_dealin_pay") is not None:
                    pay_scale = (aux["opp_dealin_pay"].float().clamp(0.0, 32.0) / 4.0) * can_win_mask
                    w_dealin = p_opp_d * pay_scale                                            # [B, 3, 27]
                else:
                    fan_w = self.fan_payout_weights.to(dev, dtype=torch.float32)              # [4]
                    exp_payout = (p_fan * fan_w.view(1, 1, 4)).sum(dim=-1)                    # [B, 3]
                    w_dealin = p_opp_d * exp_payout.unsqueeze(-1)                             # [B, 3, 27]
                p_wall = torch.softmax(aux["tile_loc_logits"].float(), dim=-1)[:, :, 0:1]     # [B, 27, 1]
                p_d_union = torch.sigmoid(aux["dealin_logits"].float()).unsqueeze(-1)         # [B, 27, 1]

                tile_fb = torch.cat(
                    [
                        p_opp_d.transpose(1, 2),       # 3
                        w_dealin.transpose(1, 2),      # 3
                        p_opp_pt.transpose(1, 2),      # 3
                        exp_norm.transpose(1, 2),      # 3
                        p_opp_has.transpose(1, 2),     # 3
                        p_wall,                        # 1
                        p_d_union,                     # 1
                    ],
                    dim=-1,
                ).to(dt)  # [B, 27, 17]

                p_pure = (torch.sigmoid(aux["opp_pure_logits"].float()) * act_3.unsqueeze(-1)).reshape(bsz, 9)
                p_qidu = (
                    torch.sigmoid(aux["opp_qidu_logits"].float()) * act_3
                    if aux.get("opp_qidu_logits") is not None
                    else torch.zeros((bsz, 3), device=dev)
                )
                p_tp = torch.sigmoid(aux["opp_tenpai_logits"].float()) * act_3
                glob_fb = torch.cat(
                    [p_sh.reshape(bsz, 12), p_fan.reshape(bsz, 12), p_pure, p_qidu, p_tp],
                    dim=-1,
                ).to(dt)  # [B, 39]

            h = h + torch.tanh(self.belief_v2_tile_gate) * self.belief_v2_tile_mlp(tile_fb)
            g = g + torch.tanh(self.belief_v2_glob_gate) * self.belief_v2_glob_mlp(glob_fb)

        # Legacy Gen5 Belief Feedback (preserved bit-for-bit for Gen5 checkpoints!)
        elif not disable_belief_feedback and self.belief_tile_mlp is not None:
            dealin_l = aux["dealin_logits"]
            loc_l = aux["tile_loc_logits"]
            tenpai_l = aux["opp_tenpai_logits"]
            pure_l = aux["opp_pure_logits"]
            pong_l = aux.get("pong_trap_logits")
            big_l = aux.get("big_dealin_logits")
            qidu_l = aux.get("opp_qidu_logits")
            with torch.no_grad():
                p_dealin = torch.sigmoid(dealin_l).unsqueeze(-1)
                p_big = torch.sigmoid(big_l).unsqueeze(-1) if big_l is not None else torch.zeros((bsz, V7_NUM_TILES, 1), dtype=dt, device=dev)
                p_pong = torch.sigmoid(pong_l).unsqueeze(-1) if pong_l is not None else torch.zeros((bsz, V7_NUM_TILES, 1), dtype=dt, device=dev)
                p_loc = torch.softmax(loc_l, dim=-1)
                tile_probs = torch.cat([p_dealin, p_big, p_pong, p_loc], dim=-1).to(dt)

                p_tenpai = torch.sigmoid(tenpai_l)
                p_pure = torch.sigmoid(pure_l).reshape(bsz, 9)
                p_qidu = torch.sigmoid(qidu_l) if qidu_l is not None else torch.zeros((bsz, 3), dtype=dt, device=dev)
                opp_probs = torch.cat([p_tenpai, p_pure, p_qidu], dim=-1).to(dt)

                opp_broad = opp_probs.unsqueeze(1).expand(-1, V7_NUM_TILES, -1)
                tile_fb = torch.cat([tile_probs, opp_broad], dim=-1)
                glob_fb = torch.cat([tile_probs.max(dim=1).values, opp_probs], dim=-1)

            h = h + torch.tanh(self.belief_tile_gate) * self.belief_tile_mlp(tile_fb)
            g = g + torch.tanh(self.belief_glob_gate) * self.belief_glob_mlp(glob_fb)

        # Explicit Structural Payout-Weighted Risk Coupling on Discard Logits (masked for won/void seats!)
        if (
            not disable_risk_coupling
            and self.risk_dealin_scale is not None
            and aux.get("opp_dealin_logits") is not None
        ):
            with torch.no_grad():
                p_opp_d = torch.sigmoid(aux["opp_dealin_logits"].float()) * can_win_mask
                p_opp_pt = torch.sigmoid(aux["opp_pong_trap_logits"].float()) * can_pong_mask
                if aux.get("opp_dealin_pay") is not None:
                    # Exact additive multi-ron expected payout loss (normalized by 4 pts)
                    pay_scale = (aux["opp_dealin_pay"].float().clamp(0.0, 32.0) / 4.0) * can_win_mask
                    exp_dealin_cost = (p_opp_d * pay_scale).sum(dim=1)              # [B, 27]
                else:
                    p_fan = torch.softmax(aux["opp_fan_logits"].float(), dim=-1)
                    fan_w = self.fan_payout_weights.to(dev, dtype=torch.float32)
                    exp_payout = (p_fan * fan_w.view(1, 1, 4)).sum(dim=-1)          # [B, 3]
                    exp_dealin_cost = (p_opp_d * exp_payout.unsqueeze(-1)).sum(dim=1)  # [B, 27]
                exp_pong_risk = p_opp_pt.max(dim=1).values                          # [B, 27]
            risk_shift = (
                F.softplus(self.risk_dealin_scale) * exp_dealin_cost
                + F.softplus(self.risk_pong_scale) * exp_pong_risk
            )

        return h, g, risk_shift

    def forward(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        opp_obs: torch.Tensor | None = None,
        *,
        direct_drop_prob: float = 0.0,
        disable_belief_feedback: bool = False,
        disable_risk_coupling: bool = False,
    ) -> TileSeqOutput:
        h, g, opp_tokens = self._encode_backbone(tile_obs, global_obs, seq_tiles, seq_meta, opp_obs=opp_obs)
        risk_shift: torch.Tensor | None = None
        if self.belief_tile_mlp is not None or self.belief_v2_tile_mlp is not None or self.risk_dealin_scale is not None:
            aux = self._compute_aux_logits(h, g, opp_tokens, tile_obs, global_obs)
            h, g, risk_shift = self._apply_belief_feedback(
                h,
                g,
                aux,
                tile_obs,
                global_obs,
                direct_drop_prob=direct_drop_prob,
                disable_belief_feedback=disable_belief_feedback,
                disable_risk_coupling=disable_risk_coupling,
            )
        policy_logits, value = self._policy_and_value(h, g, legal_mask=legal_mask, risk_discard_shift=risk_shift)
        return TileSeqOutput(policy_logits=policy_logits, value=value)

    def forward_with_features(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        opp_obs: torch.Tensor | None = None,
    ) -> tuple[TileSeqOutput, torch.Tensor]:
        """Single forward pass returning `(TileSeqOutput, pooled_g [B, 2*d_model])` for Asymmetric Critic."""
        h, g, opp_tokens = self._encode_backbone(tile_obs, global_obs, seq_tiles, seq_meta, opp_obs=opp_obs)
        risk_shift: torch.Tensor | None = None
        if self.belief_tile_mlp is not None or self.belief_v2_tile_mlp is not None or self.risk_dealin_scale is not None:
            aux = self._compute_aux_logits(h, g, opp_tokens, tile_obs, global_obs)
            h, g, risk_shift = self._apply_belief_feedback(h, g, aux, tile_obs, global_obs)
        policy_logits, value = self._policy_and_value(h, g, legal_mask=legal_mask, risk_discard_shift=risk_shift)
        return TileSeqOutput(policy_logits=policy_logits, value=value), g

    def forward_with_features_and_aux(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        opp_obs: torch.Tensor | None = None,
        *,
        direct_drop_prob: float = 0.0,
        disable_belief_feedback: bool = False,
        disable_risk_coupling: bool = False,
    ) -> tuple[TileSeqAuxOutput, torch.Tensor]:
        """Single pass returning `(TileSeqAuxOutput, pooled_g)` for joint Asymmetric Critic + Online Oracle PPO."""
        h, g, opp_tokens = self._encode_backbone(tile_obs, global_obs, seq_tiles, seq_meta, opp_obs=opp_obs)
        aux = self._compute_aux_logits(h, g, opp_tokens, tile_obs, global_obs)
        h_act, g_act, risk_shift = self._apply_belief_feedback(
            h,
            g,
            aux,
            tile_obs,
            global_obs,
            direct_drop_prob=direct_drop_prob,
            disable_belief_feedback=disable_belief_feedback,
            disable_risk_coupling=disable_risk_coupling,
        )
        policy_logits, value = self._policy_and_value(h_act, g_act, legal_mask=legal_mask, risk_discard_shift=risk_shift)
        return (
            TileSeqAuxOutput(
                policy_logits=policy_logits,
                value=value,
                dealin_logits=aux.get("dealin_logits"),
                tile_loc_logits=aux.get("tile_loc_logits"),
                opp_tenpai_logits=aux.get("opp_tenpai_logits"),
                opp_pure_logits=aux.get("opp_pure_logits"),
                pong_trap_logits=aux.get("pong_trap_logits"),
                big_dealin_logits=aux.get("big_dealin_logits"),
                next_opp_logits=aux.get("next_opp_logits"),
                opp_qidu_logits=aux.get("opp_qidu_logits"),
                opp_hand_exp=aux.get("opp_hand_exp"),
                wall_exp=aux.get("wall_exp"),
                opp_has_tile_logits=aux.get("opp_has_tile_logits"),
                opp_dealin_logits=aux.get("opp_dealin_logits"),
                opp_pong_trap_logits=aux.get("opp_pong_trap_logits"),
                opp_shanten_logits=aux.get("opp_shanten_logits"),
                opp_fan_logits=aux.get("opp_fan_logits"),
                opp_dealin_pay=aux.get("opp_dealin_pay"),
            ),
            g_act,
        )

    def forward_with_aux(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        opp_obs: torch.Tensor | None = None,
        *,
        direct_drop_prob: float = 0.0,
        disable_belief_feedback: bool = False,
        disable_risk_coupling: bool = False,
    ) -> TileSeqAuxOutput:
        out, _ = self.forward_with_features_and_aux(
            tile_obs,
            global_obs,
            seq_tiles,
            seq_meta,
            legal_mask=legal_mask,
            opp_obs=opp_obs,
            direct_drop_prob=direct_drop_prob,
            disable_belief_feedback=disable_belief_feedback,
            disable_risk_coupling=disable_risk_coupling,
        )
        return out

    @torch.no_grad()
    def predict_beliefs(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        opp_obs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return calibrated auxiliary belief probabilities (supports Gen2..Gen6)."""
        out = self.forward_with_aux(tile_obs, global_obs, seq_tiles, seq_meta, opp_obs=opp_obs)
        if out.dealin_logits is None:
            raise RuntimeError("TileSeqNet was constructed with enable_aux_heads=False")
        res: dict[str, torch.Tensor] = {
            "dealin_prob": torch.sigmoid(out.dealin_logits),
            "tile_loc_prob": torch.softmax(out.tile_loc_logits, dim=-1),
            "opp_tenpai_prob": torch.sigmoid(out.opp_tenpai_logits),
            "opp_pure_prob": torch.sigmoid(out.opp_pure_logits),
        }
        if out.pong_trap_logits is not None:
            res["pong_trap_prob"] = torch.sigmoid(out.pong_trap_logits)
        if out.big_dealin_logits is not None:
            res["big_dealin_prob"] = torch.sigmoid(out.big_dealin_logits)
        if out.next_opp_logits is not None:
            res["next_opp_prob"] = torch.softmax(out.next_opp_logits, dim=-1)
        if out.opp_qidu_logits is not None:
            res["opp_qidu_prob"] = torch.sigmoid(out.opp_qidu_logits)
        if out.opp_hand_exp is not None:
            res["opp_hand_exp"] = out.opp_hand_exp
            res["wall_exp"] = out.wall_exp
            res["opp_has_tile_prob"] = torch.sigmoid(out.opp_has_tile_logits)
            res["opp_dealin_prob"] = torch.sigmoid(out.opp_dealin_logits)
            res["opp_pong_trap_prob"] = torch.sigmoid(out.opp_pong_trap_logits)
            res["opp_shanten_prob"] = torch.softmax(out.opp_shanten_logits, dim=-1)
            res["opp_fan_prob"] = torch.softmax(out.opp_fan_logits, dim=-1)
            if out.opp_dealin_pay is not None:
                res["opp_dealin_pay"] = out.opp_dealin_pay
        return res


def transplant_weights_into_model(
    model: TileSeqNet,
    src_sd: dict[str, torch.Tensor],
    *,
    allow_reinit_mismatched: bool = False,
) -> dict[str, int]:
    """Transplant matching weights from a prior v7/v8 checkpoint into `model`.

    Supports:
    - Exact same-schema transplantation (Gen2->Gen3, Gen3->Gen4, Gen4->Gen5)
    - Zero-expanded input-column transplantation (`v7 -> v8` and `v8 -> v9`):
      * `tile_in.0.weight`: copies 42 v7/v8 columns, zero-inits 18 new v9 columns.
      * `ctx_proj.0.weight`: handles `v7->v8` global dim expansion OR `d_seq` widening (128->192).
      * `seq_in.0.weight`: handles `v7->v8` meta expansion OR `v8->v9` suit/rank/meta expansion.
      * `seq_pos_emb`: copies matching prefix positions.
    - When `allow_reinit_mismatched=True` (e.g., widening `d_seq 128->192` or switching `seq_blocks`
      from standard MHA to `_RelationalSeqBlock`), keeps freshly initialized weights for shape-changed
      sequence layers while cleanly transplanting the entire 256-dim tile CNN/Transformer/policy backbone!
    """
    dst_sd = model.state_dict()
    copied = 0
    expanded = 0
    new_keys = 0
    reinit_keys = 0
    for k, dst_t in dst_sd.items():
        src_t = src_sd.get(k)
        if src_t is None:
            new_keys += 1
            continue
        if src_t.shape == dst_t.shape:
            dst_sd[k] = src_t.to(dtype=dst_t.dtype, device=dst_t.device).clone()
            copied += 1
            continue
        # Zero-column expansion for v8 -> v9 tile_in [d_model, 42 -> 60]
        if (
            k == "tile_in.0.weight"
            and src_t.ndim == 2
            and dst_t.ndim == 2
            and src_t.shape[0] == dst_t.shape[0]
            and src_t.shape[1] < dst_t.shape[1]
        ):
            w = torch.zeros_like(dst_t)
            w[:, : src_t.shape[1]] = src_t.to(dtype=dst_t.dtype, device=dst_t.device)
            dst_sd[k] = w
            expanded += 1
            continue
        # Zero-column expansion for v7 -> v8 ctx_proj OR d_seq widening (56+128 -> 56+192)
        if (
            k == "ctx_proj.0.weight"
            and src_t.ndim == 2
            and dst_t.ndim == 2
            and src_t.shape[0] == dst_t.shape[0]
        ):
            st = src_t.to(dtype=dst_t.dtype, device=dst_t.device)
            if src_t.shape[1] == V7_GLOBAL_DIM + model.config.d_seq and dst_t.shape[1] == V8_GLOBAL_DIM + model.config.d_seq:
                w = torch.zeros_like(dst_t)
                w[:, :V7_GLOBAL_DIM] = st[:, :V7_GLOBAL_DIM]
                w[:, V8_GLOBAL_DIM:] = st[:, V7_GLOBAL_DIM:]
                dst_sd[k] = w
                expanded += 1
                continue
            if src_t.shape[1] < dst_t.shape[1] and dst_t.shape[1] == model.config.global_dim + model.config.d_seq:
                w = torch.zeros_like(dst_t)
                w[:, : model.config.global_dim] = st[:, : model.config.global_dim]
                old_d_seq = src_t.shape[1] - model.config.global_dim
                if old_d_seq > 0:
                    w[:, model.config.global_dim : model.config.global_dim + old_d_seq] = st[:, model.config.global_dim :]
                dst_sd[k] = w
                expanded += 1
                continue
        if (
            k == "seq_in.0.weight"
            and src_t.ndim == 2
            and dst_t.ndim == 2
            and src_t.shape[0] == dst_t.shape[0]
            and src_t.shape[1] == 64 + V7_SEQ_META_DIM
            and dst_t.shape[1] == 64 + V8_SEQ_META_DIM
        ):
            w = torch.zeros_like(dst_t)
            st = src_t.to(dtype=dst_t.dtype, device=dst_t.device)
            w[:, :68] = st[:, :68]       # 64 tile emb + 4 relative seat
            w[:, 75:78] = st[:, 68:71]   # tsumogiri + after_meld + norm_turn
            dst_sd[k] = w
            expanded += 1
            continue
        if (
            k == "seq_in.0.weight"
            and src_t.ndim == 2
            and dst_t.ndim == 2
            and src_t.shape[0] == dst_t.shape[0]
            and src_t.shape[1] == 64 + V8_SEQ_META_DIM
            and dst_t.shape[1] == 64 + 32 + 32 + V9_SEQ_META_DIM
        ):
            w = torch.zeros_like(dst_t)
            st = src_t.to(dtype=dst_t.dtype, device=dst_t.device)
            w[:, :64] = st[:, :64]                     # 64 tile emb
            w[:, 128 : 128 + V8_SEQ_META_DIM] = st[:, 64:]  # 14 v8 meta cols (suit/rank/4 new meta zero-inited)
            dst_sd[k] = w
            expanded += 1
            continue
        if (
            k == "seq_pos_emb"
            and src_t.ndim == 3
            and dst_t.ndim == 3
            and src_t.shape[2] == dst_t.shape[2]
            and src_t.shape[1] < dst_t.shape[1]
        ):
            w = dst_t.clone()
            w[:, : src_t.shape[1], :] = src_t.to(dtype=dst_t.dtype, device=dst_t.device)
            dst_sd[k] = w
            expanded += 1
            continue
        if allow_reinit_mismatched:
            reinit_keys += 1
            continue
        raise RuntimeError(
            f"Incompatible tensor shape for key '{k}': src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)}"
        )

    model.load_state_dict(dst_sd, strict=True)
    return {"copied": copied, "expanded": expanded, "new_keys": new_keys, "reinit_keys": reinit_keys}
