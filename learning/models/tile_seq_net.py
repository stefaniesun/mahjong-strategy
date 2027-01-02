"""TileSeqNet: Mortal/Suphx-style neural architecture for Rust `encoder.v7`.

Consumes pure table observations + chronological discard timeline directly from `mahjong_rust`:
- `tile_obs`:   [B, 27, 42]  per-tile hand/river/meld/tedashi/void/swap features
- `global_obs`: [B, 48]      phase, wall, scores, dealer, pass-hu, kong flags
- `seq_tiles`:  [B, 72]      chronological discard tile IDs (0..26, 27=PAD)
- `seq_meta`:   [B, 72, 7]   relative seat one-hot (4) + tsumogiri + after_meld + norm_turn
- `legal_mask`: [B, 637]     exact legal action mask

Architecture:
1. Discard-Timeline Encoder: Tile Embedding + meta projection + learnable positional encoding
   -> 2-layer Pre-LN Transformer Encoder -> attention-pooled sequence summary `seq_ctx [B, d_seq]`.
2. Tile-Centric Encoder: `tile_obs` + fused `(global_obs, seq_ctx)` -> Suit-Shared 1D-CNN (3 blocks)
   -> Cross-Tile Pre-LN Transformer (3 layers, 8 heads) -> tile tokens `h [B, 27, d_model]`.
3. Tile-Aligned Action Heads:
   - Discard [0..27], Pong [27..54], Kong Exposed [58..85], Kong Concealed [85..112], Kong Added [112..139]
     all predicted directly from their corresponding tile token `h[:, t, :]`!
   - Global actions (win/self_win/rob_kong/pass/declare_void/swap_three) + Value head from pooled tokens.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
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


V9_BELIEF_FB_DIM = 22  # 7 per-tile probs (dealin, big_dealin, pong_trap, loc4) + 15 opp probs (tenpai3, pure9, qidu3)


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

    @property
    def is_v8(self) -> bool:
        return self.global_dim == V8_GLOBAL_DIM and self.seq_meta_dim == V8_SEQ_META_DIM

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


class _TileHistoryCrossAttention(nn.Module):
    """Flamingo-style `tanh(gate)` Pre-LN Cross-Attention from 27 tile tokens to 72 discard events.

    Gates start at 0.0 so transplanting Gen2 backbone weights preserves exact step-0 equivalence
    while giving non-zero first-step gradients (`d/dg tanh(0) * out = out`).
    """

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


class TileSeqNet(nn.Module):
    def __init__(self, config: TileSeqNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or TileSeqNetConfig()
        c = self.config

        # 1. Discard-timeline encoder
        self.seq_tile_emb = nn.Embedding(V7_NUM_TILES + 1, 64, padding_idx=V7_PAD_TILE)
        self.seq_in = nn.Sequential(
            nn.Linear(64 + c.seq_meta_dim, c.d_seq),
            nn.LayerNorm(c.d_seq),
            nn.GELU(),
        )
        self.seq_pos_emb = nn.Parameter(torch.randn(1, c.seq_len, c.d_seq) * 0.02)
        self.seq_blocks = nn.ModuleList(
            [_PreLNTransformerBlock(c.d_seq, c.seq_heads, c.dropout) for _ in range(c.seq_layers)]
        )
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

        # 6. Optional Oracle auxiliary belief/risk heads (zero impact when disabled)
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
                self.aux_opp_qidu_head = nn.Linear(c.d_model * 2, 3)      # [B, 3] P(opp rel 1..3 >=5 pairs 0-meld)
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

        # 7. Gen5 Explicit Eye-to-Hand Belief-Feedback Loop (Flamingo tanh(0) gated residual)
        if c.enable_aux_heads and c.enable_belief_feedback:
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
        else:
            self.belief_tile_mlp = None
            self.belief_tile_gate = None
            self.belief_glob_mlp = None
            self.belief_glob_gate = None

    def _encode_sequence_full(
        self, seq_tiles: torch.Tensor, seq_meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # seq_tiles: [B, L] int64, 27 = PAD; seq_meta: [B, L, 7] float32
        pad_mask = seq_tiles == V7_PAD_TILE  # [B, L], True where padded
        has_any = (~pad_mask).any(dim=1)     # [B]

        emb = self.seq_tile_emb(seq_tiles)
        s = self.seq_in(torch.cat([emb, seq_meta], dim=-1)) + self.seq_pos_emb

        # Avoid NaN in MHA when an entire row is padded (opening turns with 0 discards)
        safe_mask = pad_mask.clone()
        safe_mask[~has_any, 0] = False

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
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

        # Optional 27x72 Tile-to-History Cross-Attention (Gen3+)
        if self.cross_history is not None:
            h = self.cross_history(h, seq_tokens, safe_mask, has_any)

        # Cross-tile Transformer
        for blk in self.tile_blocks:
            h = blk(h)
        h = self.tile_norm(h)

        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values, ctx], dim=-1)
        g = self.pool_proj(pooled)
        return h, g

    def _policy_and_value(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Tile-aligned logits
        discard_logits = self.discard_head(h).squeeze(-1)         # [B, 27] -> 0..26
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
        self, h: torch.Tensor, g: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if self.aux_dealin_head is None:
            return None, None, None, None, None, None, None, None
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
        return (
            dealin_logits,
            tile_loc_logits,
            opp_tenpai_logits,
            opp_pure_logits,
            pong_trap_logits,
            big_dealin_logits,
            next_opp_logits,
            opp_qidu_logits,
        )

    def _apply_belief_feedback(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        aux_logits: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.belief_tile_mlp is None or aux_logits[0] is None:
            return h, g
        (
            dealin_l,
            loc_l,
            tenpai_l,
            pure_l,
            pong_l,
            big_l,
            _next_l,
            qidu_l,
        ) = aux_logits
        bsz = h.shape[0]
        dt = h.dtype
        dev = h.device
        with torch.no_grad():
            p_dealin = torch.sigmoid(dealin_l).unsqueeze(-1)
            p_big = torch.sigmoid(big_l).unsqueeze(-1) if big_l is not None else torch.zeros((bsz, V7_NUM_TILES, 1), dtype=dt, device=dev)
            p_pong = torch.sigmoid(pong_l).unsqueeze(-1) if pong_l is not None else torch.zeros((bsz, V7_NUM_TILES, 1), dtype=dt, device=dev)
            p_loc = torch.softmax(loc_l, dim=-1)
            tile_probs = torch.cat([p_dealin, p_big, p_pong, p_loc], dim=-1).to(dt)  # [B, 27, 7]

            p_tenpai = torch.sigmoid(tenpai_l)                                        # [B, 3]
            p_pure = torch.sigmoid(pure_l).reshape(bsz, 9)                            # [B, 9]
            p_qidu = torch.sigmoid(qidu_l) if qidu_l is not None else torch.zeros((bsz, 3), dtype=dt, device=dev)
            opp_probs = torch.cat([p_tenpai, p_pure, p_qidu], dim=-1).to(dt)          # [B, 15]

            opp_broad = opp_probs.unsqueeze(1).expand(-1, V7_NUM_TILES, -1)
            tile_fb = torch.cat([tile_probs, opp_broad], dim=-1)                      # [B, 27, 22]
            glob_fb = torch.cat([tile_probs.max(dim=1).values, opp_probs], dim=-1)    # [B, 22]

        h_act = h + torch.tanh(self.belief_tile_gate) * self.belief_tile_mlp(tile_fb)
        g_act = g + torch.tanh(self.belief_glob_gate) * self.belief_glob_mlp(glob_fb)
        return h_act, g_act

    def forward(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> TileSeqOutput:
        h, g = self._encode_backbone(tile_obs, global_obs, seq_tiles, seq_meta)
        if self.belief_tile_mlp is not None:
            aux = self._compute_aux_logits(h, g)
            h, g = self._apply_belief_feedback(h, g, aux)
        policy_logits, value = self._policy_and_value(h, g, legal_mask=legal_mask)
        return TileSeqOutput(policy_logits=policy_logits, value=value)

    def forward_with_features(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[TileSeqOutput, torch.Tensor]:
        """Single forward pass returning `(TileSeqOutput, pooled_g [B, 2*d_model])` for Asymmetric Critic."""
        h, g = self._encode_backbone(tile_obs, global_obs, seq_tiles, seq_meta)
        if self.belief_tile_mlp is not None:
            aux = self._compute_aux_logits(h, g)
            h, g = self._apply_belief_feedback(h, g, aux)
        policy_logits, value = self._policy_and_value(h, g, legal_mask=legal_mask)
        return TileSeqOutput(policy_logits=policy_logits, value=value), g

    def forward_with_features_and_aux(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[TileSeqAuxOutput, torch.Tensor]:
        """Single pass returning `(TileSeqAuxOutput, pooled_g)` for joint Asymmetric Critic + Online Oracle PPO."""
        h, g = self._encode_backbone(tile_obs, global_obs, seq_tiles, seq_meta)
        aux = self._compute_aux_logits(h, g)
        h_act, g_act = self._apply_belief_feedback(h, g, aux)
        policy_logits, value = self._policy_and_value(h_act, g_act, legal_mask=legal_mask)
        return (
            TileSeqAuxOutput(
                policy_logits=policy_logits,
                value=value,
                dealin_logits=aux[0],
                tile_loc_logits=aux[1],
                opp_tenpai_logits=aux[2],
                opp_pure_logits=aux[3],
                pong_trap_logits=aux[4],
                big_dealin_logits=aux[5],
                next_opp_logits=aux[6],
                opp_qidu_logits=aux[7],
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
    ) -> TileSeqAuxOutput:
        out, _ = self.forward_with_features_and_aux(
            tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask
        )
        return out

    @torch.no_grad()
    def predict_beliefs(
        self,
        tile_obs: torch.Tensor,
        global_obs: torch.Tensor,
        seq_tiles: torch.Tensor,
        seq_meta: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return calibrated auxiliary belief probabilities (requires `enable_aux_heads=True`)."""
        out = self.forward_with_aux(tile_obs, global_obs, seq_tiles, seq_meta)
        if out.dealin_logits is None:
            raise RuntimeError("TileSeqNet was constructed with enable_aux_heads=False")
        res = {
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
        return res


def transplant_weights_into_model(
    model: TileSeqNet,
    src_sd: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Transplant matching weights from a prior v7/v8 checkpoint into `model`.

    Supports both exact same-schema transplantation (Gen2->Gen3, Gen3->Gen4) AND
    zero-expanded input-column transplantation (`encoder.v7 -> encoder.v8`):
    - `ctx_proj.0.weight`: copies 48 global + d_seq columns, zero-inits 8 new room-rule columns.
    - `seq_in.0.weight`:   copies 64 tile-emb + 4 seat + 3 tail columns, zero-inits 7 new event-kind columns.
    - `seq_pos_emb`:       copies 0..72 positions, keeps small init on 72..128.
    """
    dst_sd = model.state_dict()
    copied = 0
    expanded = 0
    new_keys = 0
    for k, dst_t in dst_sd.items():
        src_t = src_sd.get(k)
        if src_t is None:
            new_keys += 1
            continue
        if src_t.shape == dst_t.shape:
            dst_sd[k] = src_t.to(dtype=dst_t.dtype, device=dst_t.device).clone()
            copied += 1
            continue
        # Zero-column expansion for v7 -> v8 input projections
        if (
            k == "ctx_proj.0.weight"
            and src_t.ndim == 2
            and dst_t.ndim == 2
            and src_t.shape[0] == dst_t.shape[0]
            and src_t.shape[1] == V7_GLOBAL_DIM + model.config.d_seq
            and dst_t.shape[1] == V8_GLOBAL_DIM + model.config.d_seq
        ):
            w = torch.zeros_like(dst_t)
            st = src_t.to(dtype=dst_t.dtype, device=dst_t.device)
            w[:, :V7_GLOBAL_DIM] = st[:, :V7_GLOBAL_DIM]
            w[:, V8_GLOBAL_DIM:] = st[:, V7_GLOBAL_DIM:]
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
        raise RuntimeError(
            f"Incompatible tensor shape for key '{k}': src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)}"
        )

    model.load_state_dict(dst_sd, strict=True)
    return {"copied": copied, "expanded": expanded, "new_keys": new_keys}
