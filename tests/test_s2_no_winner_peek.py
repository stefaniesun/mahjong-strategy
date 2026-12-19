"""用真实对局检验:任何视角都看不到胡牌者扣着的手牌,牌面守恒,信念标签与可见信息一致。"""
from assistant.driver import run_game
from engine.tiles import tile_to_str
from state.adapters.from_engine import from_engine
from state.protocol import ObservationStatus
from state.tile_belief import _oracle_tile_locations
from state.visibility import hidden_hand_tiles

GAMES = range(301, 316)


def _unknown_total(protocol_state) -> int:
    pool = protocol_state.statistics.unknown_pool_breakdown.value
    return pool["wall"] + sum(pool["opponents"].values())


def test_no_perspective_sees_winner_hands_and_counts_are_conserved():
    stats = {"after_win": 0}

    def hook(game, recorder, player, decision):
        state = game.state
        if state.phase != "play":
            return
        for perspective in range(4):
            protocol_state = from_engine(state, player_id=perspective)
            for view in protocol_state.facts.players.value:
                if view["player_id"] != perspective:
                    assert view["concealed_hand"].status is ObservationStatus.UNKNOWN
            assert sum(protocol_state.facts.seen_counts.value) + _unknown_total(protocol_state) == 108
            # 标签内部会校验"可见 + 藏着 = 4 张",与可见信息口径不一致就会抛错
            _oracle_tile_locations(state, protocol_state)
        if any(state.won):
            stats["after_win"] += 1

    for seed in GAMES:
        run_game(seed, on_decision=hook)
    assert stats["after_win"] > 50


def test_protocol_state_does_not_change_when_winner_hidden_tiles_are_shuffled():
    captured = []

    def hook(game, recorder, player, decision):
        if game.state.phase == "play" and sum(game.state.won) >= 1 and not captured:
            captured.append((game, player))

    for seed in GAMES:
        run_game(seed, on_decision=hook)
        if captured:
            break
    game, player = captured[0]
    state = game.state
    before = [from_engine(state, player_id=p).to_dict() for p in range(4) if not state.won[p]]

    for seat in range(4):
        if not state.won[seat]:
            continue
        # 暗手牌换成同样张数的别的牌;自摸亮出的那张保持不变
        hidden = hidden_hand_tiles(state, seat)
        shown = list(state.hands[seat].tiles())
        for tile in hidden:
            shown.remove(tile)
        state.hands[seat].counts = [0] * 27
        for tile in shown:
            state.hands[seat].add(tile)
        for i in range(len(hidden)):
            state.hands[seat].counts[(i * 5 + 3) % 27] += 1

    after = [from_engine(state, player_id=p).to_dict() for p in range(4) if not state.won[p]]
    assert before == after


def test_engine_win_records_match_publicly_observed_winning_tiles():
    kinds = set()
    for seed in GAMES:
        game, recorder = run_game(seed)
        for public in recorder.wins:
            record = game.state.win_records[public.seat]
            kinds.add(record.kind)
            assert public.tile == (None if record.tile is None else tile_to_str(record.tile))
            assert record.kind == ("self_draw" if public.self_draw else "rob_kong" if public.robbing_kong else "discard")
            assert record.from_player == public.from_seat
    assert {"discard", "self_draw"} <= kinds


def test_pending_robbed_kong_tile_is_not_double_counted():
    """抢杠胡后仍有其他家待响应时: 被抢的补杠牌已亮出并计入 revealed_win_hands,
    但引擎在 pending 期间仍把它暂存在杠者手里, 暗手牌统计必须把它排除, 否则 5W 会被算成 5 张。"""
    from collections import Counter

    from engine.hand import Hand
    from engine.meld import Meld, MeldKind
    from engine.state import GameState, PendingRobKong, WinRecord
    from engine.tiles import full_wall, parse_tile

    five = parse_tile("5W")
    p0_hand = Hand.from_strings(
        ["1T", "2T", "3T", "4T", "5T", "6T", "7T", "8T", "9T", "1B", "5W"]
    )
    p0_hand.melds.append(Meld(MeldKind.PONG, (five, five, five), exposed=True, from_player=3))
    p1_hand = Hand.from_strings(
        ["2B", "3B", "4B", "5B", "6B", "7B", "8B", "9B", "1W", "2W", "3W", "4W", "6W"]
    )
    taken = Counter()
    for hand in (p0_hand, p1_hand):
        for tile in hand.tiles():
            taken[tile.index] += 1
        for meld in hand.melds:
            for tile in meld.tiles:
                taken[tile.index] += 1
    rest = []
    for tile in full_wall():
        if taken[tile.index] > 0:
            taken[tile.index] -= 1
        else:
            rest.append(tile)
    state = GameState(
        hands=[p0_hand, p1_hand, Hand.from_tiles(rest[:13]), Hand.from_tiles(rest[13:26])],
        wall=rest[26:],
        dealer=2,
        current_player=2,
        phase="play",
        won=[False, True, False, False],
        win_order=[1],
        win_records=[None, WinRecord(tile=five, kind="rob_kong", from_player=0), None, None],
        pending_rob_kong=PendingRobKong(kong_player=0, tile=five, winners=[2], robbers=[1]),
    )

    assert five not in hidden_hand_tiles(state, 0)

    protocol_state = from_engine(state, player_id=2)
    locations = _oracle_tile_locations(state, protocol_state)
    index = five.index
    assert sum(locations["counts"][index]) == 0
    assert protocol_state.facts.seen_counts.value[index] == 4

