"""Unit tests & zero-leakage checks for `policies.exact_endgame_arbiter`."""
from __future__ import annotations

from dataclasses import dataclass

from policies.exact_endgame_arbiter import (
    EndgameArbiterConfig,
    arbitrate_with_exact_endgame,
)


@dataclass
class _FakeShape:
    post_shanten: int | None
    keeps_ting: bool
    useful_live_count: int = 0


@dataclass
class _FakeCand:
    action_id: int
    action: dict
    hand_shape: _FakeShape
    extensions: dict
    legal: bool = True

    @property
    def kind(self) -> str:
        return self.action["kind"]


def test_arbiter_rescues_dead_wait_high_cost_to_exact_zero_risk():
    """At wall == 0 (Haidi) or 0 exact wall outs, arbiter replaces a risky tenpai discard
    with a proven 0.0% deal-in same-shanten tenpai discard."""
    c_5b = _FakeCand(
        action_id=22,
        action={"kind": "discard", "tile": "5B"},
        hand_shape=_FakeShape(post_shanten=0, keeps_ting=True),
        extensions={"useful_tiles": ["4B", "6B"]},
    )
    c_6b = _FakeCand(
        action_id=23,
        action={"kind": "discard", "tile": "6B"},
        hand_shape=_FakeShape(post_shanten=0, keeps_ting=True),
        extensions={"useful_tiles": ["4B"]},
    )
    dealin_p = [0.0] * 27
    dealin_c = [0.0] * 27
    dealin_p[22] = 0.3238
    dealin_c[22] = 0.6475
    endgame = {
        "status": "complete",
        "weighted_dealin_prob": dealin_p,
        "expected_dealin_cost": dealin_c,
        "expected_wall_copies": [0.0] * 27,
        "pong_into_tenpai_prob": [0.0] * 27,
    }
    chosen, reason, detail = arbitrate_with_exact_endgame(
        lead_action_id=22,
        action_probs={"22": 0.90, "23": 0.05},
        candidates=[c_5b, c_6b],
        endgame=endgame,
        wall_count=0,
    )
    assert chosen == 23
    assert reason == "exact_zero_out_safety"
    assert detail["alt_cost"] == 0.0


def test_arbiter_rescues_lethal_big_dealin_when_wall_out_sacrifice_is_small():
    """At wall == 6, if lead discard has 1.80 pts expected deal-in loss while a same-shanten
    0.0% safe discard loses only 0.20 expected wall outs, arbiter switches cleanly."""
    c_lead = _FakeCand(
        action_id=11,  # 3T
        action={"kind": "discard", "tile": "3T"},
        hand_shape=_FakeShape(post_shanten=0, keeps_ting=True),
        extensions={"useful_tiles": ["7T"]},
    )
    c_safe = _FakeCand(
        action_id=17,  # 9T
        action={"kind": "discard", "tile": "9T"},
        hand_shape=_FakeShape(post_shanten=0, keeps_ting=True),
        extensions={"useful_tiles": ["6T"]},
    )
    dealin_p = [0.0] * 27
    dealin_c = [0.0] * 27
    exp_wall = [0.0] * 27
    dealin_p[11] = 0.55
    dealin_c[11] = 2.20  # 2-fan flush deal-in!
    exp_wall[15] = 0.80  # 7T
    exp_wall[14] = 0.60  # 6T (only 0.20 copy less!)
    endgame = {
        "status": "complete",
        "weighted_dealin_prob": dealin_p,
        "expected_dealin_cost": dealin_c,
        "expected_wall_copies": exp_wall,
        "pong_into_tenpai_prob": [0.0] * 27,
    }
    chosen, reason, detail = arbitrate_with_exact_endgame(
        lead_action_id=11,
        action_probs={"11": 0.85, "17": 0.15},
        candidates=[c_lead, c_safe],
        endgame=endgame,
        wall_count=6,
    )
    assert chosen == 17
    assert reason == "exact_lethal_dealin_rescue"
    assert detail["net_ev_gain"] > 1.5


def test_arbiter_avoids_pong_trap_against_proven_unready_opponent():
    """Avoid feeding a pong into tenpai (0.80) when a same-shanten 0% pong-trap discard exists."""
    c_trap = _FakeCand(
        action_id=26,  # 9B
        action={"kind": "discard", "tile": "9B"},
        hand_shape=_FakeShape(post_shanten=0, keeps_ting=True),
        extensions={"useful_tiles": ["5B"]},
    )
    c_safe = _FakeCand(
        action_id=23,  # 6B
        action={"kind": "discard", "tile": "6B"},
        hand_shape=_FakeShape(post_shanten=0, keeps_ting=True),
        extensions={"useful_tiles": ["5B"]},
    )
    pong_p = [0.0] * 27
    pong_p[26] = 0.82
    exp_wall = [0.0] * 27
    exp_wall[22] = 0.50
    endgame = {
        "status": "complete",
        "weighted_dealin_prob": [0.0] * 27,
        "expected_dealin_cost": [0.0] * 27,
        "expected_wall_copies": exp_wall,
        "pong_into_tenpai_prob": pong_p,
    }
    chosen, reason, _ = arbitrate_with_exact_endgame(
        lead_action_id=26,
        action_probs={"26": 0.90, "23": 0.10},
        candidates=[c_trap, c_safe],
        endgame=endgame,
        wall_count=8,
    )
    assert chosen == 23
    assert reason == "exact_avoid_pong_trap"


def test_arbiter_vetoes_added_kong_under_high_rob_kong_risk():
    c_kong = _FakeCand(
        action_id=116,
        action={"kind": "kong", "tile": "5W", "kong_kind": "added"},
        hand_shape=_FakeShape(post_shanten=None, keeps_ting=False),
        extensions={},
    )
    c_disc = _FakeCand(
        action_id=17,
        action={"kind": "discard", "tile": "9T"},
        hand_shape=_FakeShape(post_shanten=0, keeps_ting=True),
        extensions={"useful_tiles": ["7T"]},
    )
    endgame = {
        "status": "complete",
        "expected_dealin_cost": [0.0] * 27,
        "kong_lookahead": {"added:5W": {"rob_kong_prob": 0.60}},
    }
    chosen, reason, _ = arbitrate_with_exact_endgame(
        lead_action_id=116,
        action_probs={"116": 0.70, "17": 0.30},
        candidates=[c_kong, c_disc],
        endgame=endgame,
        wall_count=6,
    )
    assert chosen == 17
    assert reason == "exact_rob_kong_veto"
