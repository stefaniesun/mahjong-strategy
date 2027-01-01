import pytest

from engine.actions import Action, ActionKind
from engine.config import RuleConfig
from engine.game import Game
from engine.gang import GangKind
from engine.hand import Hand
from engine.settlement import record_kong_payment
from engine.state import GameState, PendingDiscard, WinRecord


from engine.meld import Meld, MeldKind
from engine.tiles import Suit, parse_tile




def choose_first_legal(game: Game, player: int, kind: ActionKind | None = None) -> Action:
    actions = game.legal_actions(player)
    if kind is None:
        return actions[0]
    return next(action for action in actions if action.kind is kind)


def complete_opening(game: Game) -> None:
    for player in range(4):
        game.step(player, choose_first_legal(game, player, ActionKind.SWAP_THREE))
    assert game.state is not None
    assert game.state.phase == "declare_void"
    for player in range(4):
        game.step(player, Action(ActionKind.DECLARE_VOID, suit=Suit.WAN))
    assert game.state.phase == "play"


def test_state_serializes_full_loop_fields():
    game = Game(seed=11)
    state = game.reset()

    data = state.to_dict()

    assert data["phase"] == "swap_three"
    assert data["rivers"] == [[], [], [], []]
    assert data["swap_direction"] in {-1, 1, 2}
    assert data["pending_discard"] is None
    assert data["gang_records"] == []
    assert data["next_gang_id"] == 1
    assert data["last_transferable_gang_id"] is None
    assert data["after_kong_discard_player"] is None
    assert data["current_draw_after_kong"] is False
    assert data["current_draw_last_wall"] is False
    assert data["pending_discard_after_kong"] is False
    assert data["pending_discard_last_wall"] is False
    assert data["finished"] is False

    assert data["next_dealer"] is None



def test_play_legal_actions_include_discard_and_self_win_when_available():
    game = Game(seed=1)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.hands[0] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W 9W".split())


    actions = game.legal_actions(0)

    assert any(action.kind is ActionKind.DISCARD for action in actions)
    assert Action(ActionKind.SELF_WIN) in actions


def test_opening_step_applies_all_swaps_and_void_declarations():
    game = Game(seed=2)
    state = game.reset()
    original_tiles = [hand.size for hand in state.hands]

    complete_opening(game)

    assert [hand.size for hand in state.hands] == original_tiles
    assert state.phase == "play"
    assert state.current_player == state.dealer
    assert state.void_suits == [Suit.WAN, Suit.WAN, Suit.WAN, Suit.WAN]


def test_swap_three_downstream_dice_10_player_0_receives_player_1_tiles():
    game = Game(seed=1)
    state = game.reset()
    assert state.dice == (5, 5)
    assert state.swap_direction == 1

    choices = []
    for player in range(4):
        action = choose_first_legal(game, player, ActionKind.SWAP_THREE)
        choices.append(action.tiles)
        game.step(player, action)

    for tile in choices[1]:
        assert state.hands[0].count(tile) > 0


def _pass_all_discard_responses(game: Game) -> None:
    state = game.state
    assert state is not None
    while state.pending_discard is not None:
        responder = next(
            player
            for player in range(4)
            if Action(ActionKind.PASS) in game.legal_actions(player)
        )
        game.step(responder, Action(ActionKind.PASS))


def test_discard_removes_tile_and_pass_draws_next_player():

    game = Game(seed=3)
    state = game.reset()
    complete_opening(game)
    player = state.current_player
    tile = state.hands[player].tiles()[0]
    before_wall = len(state.wall)

    game.step(player, Action(ActionKind.DISCARD, tile=tile))
    assert state.pending_discard is not None
    assert state.rivers[player][-1] == tile
    assert state.hands[player].count(tile) == 0 or tile not in state.hands[player].tiles()

    _pass_all_discard_responses(game)

    assert state.pending_discard is None
    assert state.current_player == 1
    assert len(state.wall) == before_wall - 1
    assert state.hands[1].size == 14


def test_self_draw_win_settles_and_marks_winner():
    game = Game(seed=4)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W 9W".split())

    game.step(0, Action(ActionKind.SELF_WIN))


    assert state.won[0] is True
    assert state.win_order == [0]
    assert sum(state.scores) == 0


def test_discard_win_response_settles_and_marks_winner():
    game = Game(seed=5)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())


    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    assert 1 in state.pending_winners
    game.step(1, Action(ActionKind.WIN))

    assert state.won[1] is True
    assert state.win_order == [1]
    assert sum(state.scores) == 0
    assert state.pending_discard is None


def test_discard_win_continues_from_winner_next_active_player():
    game = Game(seed=5)
    state = game.reset()
    state.phase = "play"
    state.current_player = 2
    state.void_suits = [None, None, None, None]
    state.hands[2] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[0] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    before_wall = len(state.wall)

    game.step(2, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    assert state.pending_winners == [0]
    game.step(0, Action(ActionKind.WIN))

    assert state.won[0] is True
    assert state.current_player == 1
    assert len(state.wall) == before_wall - 1
    assert state.hands[1].size == 14



def test_pass_on_discard_win_sets_pass_lock_and_fan():
    game = Game(seed=6)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    state.hands[2] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    game.step(1, Action(ActionKind.PASS))

    assert state.passed_hu_lock[1] is True
    assert state.passed_fan[1] == 2
    assert 2 in state.pending_winners



def test_passing_discard_win_keeps_lower_priority_pong_response_open():
    game = Game(seed=61)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("4W")
    state.hands[0] = Hand.from_strings(
        "4W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B 2B 3B 4B".split()
    )
    state.hands[1] = Hand.from_strings(
        "1W 1W 2W 3W 1T 2T 3T 4T 5T 6T 1B 2B 3B".split()
    )
    state.hands[2] = Hand.from_strings(
        "4W 4W 5W 6W 7W 1T 2T 3T 4T 5T 6T 7T 8T".split()
    )

    game.step(0, Action(ActionKind.DISCARD, tile=tile))
    assert state.pending_winners == [1]
    assert game.legal_actions(2) == []

    game.step(1, Action(ActionKind.PASS))

    assert state.pending_discard is not None
    assert Action(ActionKind.PONG, tile=tile) in game.legal_actions(2)


def test_discarder_cannot_pass_before_other_players_respond():
    game = Game(seed=62)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("5W")
    state.hands[0] = Hand.from_strings(
        "5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B 2B 3B 4B".split()
    )
    state.hands[1] = Hand.from_strings(
        "5W 5W 1W 2W 3W 4W 6W 7W 8W 1T 2T 3T 4T".split()
    )

    game.step(0, Action(ActionKind.DISCARD, tile=tile))
    before = state.to_dict()

    assert Action(ActionKind.PASS) not in game.legal_actions(0)
    with pytest.raises(ValueError, match="illegal action"):
        game.step(0, Action(ActionKind.PASS))
    assert state.to_dict() == before
    assert Action(ActionKind.PONG, tile=tile) in game.legal_actions(1)


def test_pass_lock_filters_same_or_lower_fan_discard_win():

    game = Game(seed=7)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.passed_hu_lock[1] = True
    state.passed_fan[1] = 2
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))

    assert 1 not in state.pending_winners
    assert Action(ActionKind.WIN) not in game.legal_actions(1)


def test_pass_lock_allows_bigger_fan_discard_win():
    game = Game(seed=8)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.passed_hu_lock[1] = True
    state.passed_fan[1] = 1
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))

    assert 1 in state.pending_winners
    assert Action(ActionKind.WIN) in game.legal_actions(1)


def test_pass_lock_clears_when_player_draws():
    game = Game(seed=9)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.passed_hu_lock[1] = True
    state.passed_fan[1] = 2
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    _pass_all_discard_responses(game)

    assert state.current_player == 1
    assert state.passed_hu_lock[1] is False
    assert state.passed_fan[1] == 0


def test_after_kong_discard_win_adds_after_kong_fan():
    game = Game(seed=10)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.current_draw_after_kong = True

    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    game.step(1, Action(ActionKind.WIN))

    assert state.scores == [-8, 8, 0, 0]
    assert state.after_kong_discard_player is None


def test_paid_kong_after_discard_win_transfers_full_kong_money():
    game = Game(seed=12)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    record = record_kong_payment(state.scores, gang_id=1, kong_player=0, kind=GangKind.CONCEALED)
    state.gang_records.append(record)
    state.last_transferable_gang_id = 1
    state.after_kong_discard_player = 0
    state.current_draw_after_kong = True

    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    game.step(1, Action(ActionKind.WIN))

    assert state.scores == [-8, 12, -2, -2]
    assert state.gang_records[0].transferred_to == (1,)
    assert state.gang_records[0].transfer_count == 1


@pytest.mark.parametrize("immediate", [True, False])
def test_only_paid_added_kong_transfers_after_discard_win(immediate):
    game = Game(seed=13)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    record = record_kong_payment(state.scores, gang_id=1, kong_player=0, kind=GangKind.ADDED, immediate=immediate)
    state.gang_records.append(record)
    state.last_transferable_gang_id = 1
    state.after_kong_discard_player = 0
    state.current_draw_after_kong = True
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    game.step(1, Action(ActionKind.WIN))

    assert state.scores == ([-8, 10, -1, -1] if immediate else [-8, 8, 0, 0])
    assert state.gang_records[0].transferred_to == ((1,) if immediate else ())



def test_after_kong_multi_win_gets_copied_kong_transfer():
    game = Game(seed=14)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    record = record_kong_payment(state.scores, gang_id=1, kong_player=0, kind=GangKind.CONCEALED)
    state.gang_records.append(record)
    state.last_transferable_gang_id = 1
    state.after_kong_discard_player = 0
    state.current_draw_after_kong = True

    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    state.hands[2] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    game.step(1, Action(ActionKind.WIN))
    game.step(2, Action(ActionKind.WIN))

    assert state.scores == [-22, 12, 12, -2]
    assert state.gang_records[0].transferred_to == (1, 2)
    assert state.gang_records[0].transfer_count == 2
    assert state.after_kong_discard_player is None


def test_discard_response_can_pong_and_take_turn():
    game = Game(seed=15)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("5W")
    state.hands[0] = Hand.from_strings("5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B 2B 3B 4B".split())
    state.hands[1] = Hand.from_strings("5W 5W 1W 2W 3W 4W 6W 7W 8W 1T 2T 3T 4T".split())

    game.step(0, Action(ActionKind.DISCARD, tile=tile))

    assert Action(ActionKind.PONG, tile=tile) in game.legal_actions(1)

    game.step(1, Action(ActionKind.PONG, tile=tile))

    assert state.pending_discard is None
    assert state.current_player == 1
    assert state.rivers[0] == []
    assert state.hands[1].count(tile) == 0
    assert state.hands[1].melds[-1].kind is MeldKind.PONG
    assert state.hands[1].melds[-1].tiles == (tile, tile, tile)
    assert state.hands[1].melds[-1].from_player == 0


def test_discard_response_can_exposed_kong_settle_and_draw_replacement():
    game = Game(seed=16)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("5W")
    replacement = parse_tile("9B")
    state.wall = [parse_tile("8B"), replacement]
    state.hands[0] = Hand.from_strings("5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B 2B 3B 4B".split())

    state.hands[1] = Hand.from_strings("5W 5W 5W 1W 2W 3W 4W 6W 7W 8W 1T 2T 3T".split())

    game.step(0, Action(ActionKind.DISCARD, tile=tile))

    assert Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.EXPOSED) in game.legal_actions(1)

    game.step(1, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.EXPOSED))

    assert state.scores == [-2, 2, 0, 0]
    assert state.current_player == 1
    assert state.pending_discard is None
    assert state.rivers[0] == []
    assert state.hands[1].count(tile) == 0
    assert state.hands[1].count(replacement) == 1
    assert state.hands[1].melds[-1].kind is MeldKind.KONG
    assert state.gang_records[-1].gang_type is GangKind.EXPOSED
    assert state.last_transferable_gang_id == state.gang_records[-1].gang_id
    assert state.after_kong_discard_player == 1


def test_current_player_can_concealed_kong_settle_and_draw_replacement():
    game = Game(seed=17)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("5W")
    replacement = parse_tile("9B")
    state.wall = [parse_tile("8B"), replacement]
    state.hands[0] = Hand.from_strings("5W 5W 5W 5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())


    assert Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.CONCEALED) in game.legal_actions(0)

    game.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.CONCEALED))

    assert state.scores == [6, -2, -2, -2]
    assert state.current_player == 0
    assert state.hands[0].count(tile) == 0
    assert state.hands[0].count(replacement) == 1
    assert state.hands[0].melds[-1].kind is MeldKind.KONG
    assert state.hands[0].melds[-1].exposed is False
    assert state.gang_records[-1].gang_type is GangKind.CONCEALED
    assert state.after_kong_discard_player == 0


def test_delayed_added_kong_without_payment_and_draw_replacement():
    game = Game(seed=18)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("5W")
    replacement = parse_tile("9B")
    state.wall = [parse_tile("8B"), replacement]
    state.hands[0] = Hand.from_strings("5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())
    state.last_drawn[0] = parse_tile("1B")

    state.hands[0].melds.append(Meld(MeldKind.PONG, (tile, tile, tile), exposed=True, from_player=2))

    assert Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.ADDED) in game.legal_actions(0)

    game.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.ADDED))

    assert state.scores == [0, 0, 0, 0]
    assert state.current_player == 0
    assert state.hands[0].count(tile) == 0
    assert state.hands[0].count(replacement) == 1
    assert state.hands[0].melds[-1].kind is MeldKind.KONG
    assert state.hands[0].melds[-1].tiles == (tile, tile, tile, tile)
    assert state.gang_records[-1].gang_type is GangKind.ADDED
    assert state.gang_records[-1].total_amount == 0
    assert state.after_kong_discard_player == 0


def test_immediate_added_kong_then_replacement_win_with_one_player_out():
    # Reconstruct the scoring window from the seed 275883247 report.
    game = Game(seed=275883247, config=RuleConfig(max_fan=3))
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.won[2] = True
    state.win_order = [2]
    state.scores = [0, 1, 1, -2]
    tile = parse_tile("9W")
    state.hands[0] = Hand.from_strings("1W 2W 3W 4W 5W 6W 6W 7W 8W 2W 9W".split())
    state.hands[0].melds.append(Meld(MeldKind.PONG, (tile,) * 3, exposed=True, from_player=1))
    state.last_drawn[0] = tile
    state.wall = [parse_tile("8B"), parse_tile("2W")]
    game.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.ADDED))
    assert state.gang_records[-1].payments == ((1, 1), (3, 1))
    assert state.scores == [2, 0, 1, -3]
    assert state.last_drawn[0] == parse_tile("2W")
    game.step(0, Action(ActionKind.SELF_WIN))
    assert state.scores == [20, -9, 1, -12]


def test_kong_is_not_legal_without_replacement_tile():
    game = Game(seed=19)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("5W")
    state.wall = []
    state.hands[0] = Hand.from_strings("5W 5W 5W 5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())

    assert Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.CONCEALED) not in game.legal_actions(0)


def test_added_kong_can_be_robbed_and_kong_is_cancelled():
    game = Game(seed=20)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("9W")
    state.last_drawn[0] = tile
    state.wall = [parse_tile("8B"), parse_tile("9B")]
    state.hands[0] = Hand.from_strings("9W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())

    state.hands[0].melds.append(Meld(MeldKind.PONG, (tile, tile, tile), exposed=True, from_player=2))
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.ADDED))

    assert Action(ActionKind.ROB_KONG_WIN) in game.legal_actions(1)

    game.step(1, Action(ActionKind.ROB_KONG_WIN))

    assert state.scores == [-8, 8, 0, 0]
    assert state.won[1] is True
    # 被抢的牌离开杠者手牌,杠者剩 10 张暗牌 + 一组碰 = 13 张
    assert state.hands[0].count(tile) == 0
    assert sum(state.hands[0].counts) == 10
    assert state.hands[0].melds[-1].kind is MeldKind.PONG
    assert state.gang_records == []
    assert state.pending_rob_kong is None
    assert state.current_player == 2


def test_added_kong_robbed_by_one_and_passed_by_another_is_still_cancelled():
    game = Game(seed=20)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("9W")
    state.wall = [parse_tile("8B"), parse_tile("9B"), parse_tile("7B")]
    state.hands[0] = Hand.from_strings("9W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())
    state.hands[0].melds.append(Meld(MeldKind.PONG, (tile, tile, tile), exposed=True, from_player=2))
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    state.hands[2] = Hand.from_strings("7W 8W 2B 2B 2B 3B 3B 3B 4B 4B 4B 5T 5T".split())

    game.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.ADDED))
    assert state.pending_rob_kong is not None
    assert state.pending_rob_kong.winners == [1, 2]

    game.step(1, Action(ActionKind.ROB_KONG_WIN))
    game.step(2, Action(ActionKind.PASS))

    assert state.won == [False, True, False, False]
    assert state.hands[0].count(tile) == 0
    assert sum(state.hands[0].counts) == 10
    assert state.hands[0].melds[-1].kind is MeldKind.PONG
    assert state.gang_records == []
    assert state.pending_rob_kong is None
    # 杠被抢,轮到杠者下家(1 已胡,跳到 2)摸牌
    assert state.current_player == 2
    assert sum(state.hands[2].counts) == 14
    assert len(state.wall) == 2


@pytest.mark.parametrize("immediate", [True, False])
def test_added_kong_completes_when_all_robbers_pass(immediate):
    from assistant.recorder import PublicRecorder

    game = Game(seed=20)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("9W")
    state.last_drawn[0] = tile if immediate else parse_tile("1B")
    state.wall = [parse_tile("8B"), parse_tile("9B")]
    state.hands[0] = Hand.from_strings("9W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())
    state.hands[0].melds.append(Meld(MeldKind.PONG, (tile, tile, tile), exposed=True, from_player=2))
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    recorder = PublicRecorder(game)
    recorder.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.ADDED))
    assert not state.gang_records and not recorder.kong_income
    recorder.step(1, Action(ActionKind.PASS))
    assert state.scores == ([3, -1, -1, -1] if immediate else [0] * 4)
    assert recorder.kong_income[(0, "9W")] == (3 if immediate else 0)

    assert state.won == [False, False, False, False]
    assert state.hands[0].melds[-1].kind is MeldKind.KONG
    assert len(state.gang_records) == 1
    # 补杠后摸了一张岭上牌:10 张旧暗牌 + 1 张岭上牌
    assert sum(state.hands[0].counts) == 11
    assert state.current_player == 0


def test_rob_kong_pass_lock_uses_robbing_kong_fan_context():
    game = Game(seed=63)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.passed_hu_lock[1] = True
    state.passed_fan[1] = 2
    tile = parse_tile("9W")
    state.wall = [parse_tile("8B"), parse_tile("9B")]
    state.hands[0] = Hand.from_strings(
        "9W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split()
    )
    state.hands[0].melds.append(
        Meld(
            MeldKind.PONG,
            (tile, tile, tile),
            exposed=True,
            from_player=2,
        )
    )
    state.hands[1] = Hand.from_strings(
        "1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split()
    )

    game.step(
        0,
        Action(
            ActionKind.KONG,
            tile=tile,
            kong_kind=GangKind.ADDED,
        ),
    )

    assert state.pending_rob_kong is not None
    assert Action(ActionKind.ROB_KONG_WIN) in game.legal_actions(1)


def test_wall_exhaustion_settles_drawn_game_and_keeps_dealer_when_no_winner():

    game = Game(seed=21, dealer=2)
    state = GameState(
        hands=[
            Hand.from_strings("1B 2B 3B 4W 5W 6W 7W 8W 9W 2T 3T 4T 5T".split()),
            Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split()),
            Hand.from_strings("1W 2W 3W 4W 5W 6W 7W 8W 1T 2T 3T 4T 5T".split()),
            Hand.from_strings("1W 2W 3W 4W 5W 6W 7W 8W 1T 2T 3T 4T 5T".split()),
        ],
        wall=[],
        dealer=2,
        current_player=0,
        phase="play",
        void_suits=[Suit.BING, None, None, None],
    )
    state.gang_records.append(record_kong_payment(state.scores, gang_id=1, kong_player=0, kind=GangKind.CONCEALED))
    game.state = state

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("5T")))
    _pass_all_discard_responses(game)

    assert state.finished is True
    assert state.phase == "finished"
    assert state.next_dealer == 2
    assert state.scores == [-4, 12, -4, -4]
    assert state.gang_records[0].refunded is True


def test_first_win_multi_discard_makes_discarder_next_dealer():
    game = Game(seed=22, dealer=3)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    state.hands[2] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    state.hands[3] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    game.step(1, Action(ActionKind.WIN))
    game.step(2, Action(ActionKind.WIN))
    game.step(3, Action(ActionKind.WIN))

    assert state.finished is True
    assert state.win_order == [1, 2, 3]
    assert state.next_dealer == 0















def test_win_records_keep_winning_tile_and_source():
    # 点炮胡:记录放炮者和胡牌张
    game = Game(seed=5)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.hands[0] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    game.step(1, Action(ActionKind.WIN))
    assert state.win_records[1] == WinRecord(tile=parse_tile("9W"), kind="discard", from_player=0)
    assert state.win_records[0] is None

    # 自摸:胡牌张是刚摸到的那张
    game = Game(seed=4)
    state = game.reset()
    state.phase = "play"
    state.current_player = 3
    state.void_suits = [None, None, None, None]
    state.hands[0] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    state.hands[3] = Hand.from_strings("2T 3T 4T 5T 6T 7T 8T 9T 1B 2B 3B 5B 6B".split())
    state.wall = [parse_tile("7B"), parse_tile("8B"), parse_tile("9W")]
    game.step(3, Action(ActionKind.DISCARD, tile=parse_tile("2T")))
    _pass_all_discard_responses(game)
    assert state.last_drawn[0] == parse_tile("9W")
    game.step(0, Action(ActionKind.SELF_WIN))
    assert state.win_records[0] == WinRecord(tile=parse_tile("9W"), kind="self_draw", from_player=None)


def test_self_win_without_a_draw_has_unknown_winning_tile():
    game = Game(seed=4)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W 9W".split())

    game.step(0, Action(ActionKind.SELF_WIN))

    assert state.win_records[0] == WinRecord(tile=None, kind="self_draw", from_player=None)


def test_rob_kong_win_record_and_pong_clears_last_drawn():
    game = Game(seed=20)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    tile = parse_tile("9W")
    state.wall = [parse_tile("8B"), parse_tile("9B")]
    state.hands[0] = Hand.from_strings("9W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())
    state.hands[0].melds.append(Meld(MeldKind.PONG, (tile, tile, tile), exposed=True, from_player=2))
    state.hands[1] = Hand.from_strings("1W 1W 2W 2W 3T 3T 4T 4T 5B 5B 6B 6B 9W".split())
    state.last_drawn[0] = tile

    game.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.ADDED))
    game.step(1, Action(ActionKind.ROB_KONG_WIN))

    assert state.win_records[1] == WinRecord(tile=tile, kind="rob_kong", from_player=0)
    assert state.last_drawn[2] == parse_tile("9B")


def test_concealed_kong_after_someone_won_is_not_charged_to_the_winner():
    game = Game(seed=17)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [None, None, None, None]
    state.won[1] = True
    state.win_order = [1]
    tile = parse_tile("5W")
    state.wall = [parse_tile("8B"), parse_tile("9B")]
    state.hands[0] = Hand.from_strings("5W 5W 5W 5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())

    game.step(0, Action(ActionKind.KONG, tile=tile, kong_kind=GangKind.CONCEALED))

    assert state.scores == [4, 0, -2, -2]
    assert state.gang_records[-1].payments == ((2, 2), (3, 2))


def test_multi_ron_counter_clockwise_order_and_front_win_back_pass():
    """When P1 discards and both P2 and P0 can win, P2 acts first; if P2 wins and P0 passes,
    pending_discard clears cleanly without pong/kong fallthrough and P3 draws next."""
    game = Game(seed=31)
    state = game.reset()
    state.phase = "play"
    state.current_player = 1
    state.void_suits = [None, None, None, None]
    state.wall = [parse_tile("1B"), parse_tile("2B"), parse_tile("3B")]
    state.hands[1] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
    state.hands[2] = Hand.from_strings("1W 2W 3W 4W 5W 6W 1T 2T 3T 4B 4B 7W 8W".split())
    state.hands[0] = Hand.from_strings("1W 2W 3W 4W 5W 6W 1T 2T 3T 5B 5B 7W 8W".split())
    state.hands[3] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 9W 9W 1T 2T".split())  # holds 2x 9W!

    game.step(1, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    assert state.pending_winners == [2, 0]

    # P2 wins first -> P0 still gets to choose WIN or PASS while seeing P2 already won
    game.step(2, Action(ActionKind.WIN))
    assert state.won[2] is True
    assert state.pending_discard_winners_done == [2]
    assert state.pending_winners == [0]

    # P0 chooses PASS -> must close immediately (P3 must NOT be offered pong on 9W!) and P3 draws next
    game.step(0, Action(ActionKind.PASS))
    assert state.pending_discard is None
    assert state.passed_hu_lock[0] is True
    assert state.current_player == 3
    assert state.last_drawn[3] == parse_tile("3B")


def test_multi_ron_reconsider_after_later_seat_wins_both_win_and_insist_pass():
    """Offline Sichuan '见胡可跟': P3 discards -> P0 passes first -> P2 wins -> P0 gets ONE
    reconsideration chance to either follow-up WIN (一炮双响) or insist PASS without looping."""
    def _setup():
        game = Game(seed=32)
        state = game.reset()
        state.phase = "play"
        state.current_player = 3
        state.void_suits = [None, None, None, None]
        state.wall = [parse_tile("1B"), parse_tile("2B"), parse_tile("3B")]
        state.hands[3] = Hand.from_strings("5W 6W 7W 8W 9W 1T 2T 3T 4T 5T 6T 7T 8T 9T".split())
        state.hands[0] = Hand.from_strings("1W 2W 3W 4W 5W 6W 1T 2T 3T 5B 5B 7W 8W".split())
        state.hands[2] = Hand.from_strings("1W 2W 3W 4W 5W 6W 1T 2T 3T 4B 4B 7W 8W".split())
        state.hands[1] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 9W 9W 1T 2T".split())
        return game, state

    # Branch A: P0 passes -> P2 wins -> P0 reconsiders and joins 一炮双响!
    g1, s1 = _setup()
    g1.step(3, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    assert s1.pending_winners == [0, 2]
    g1.step(0, Action(ActionKind.PASS))
    assert s1.pending_winners == [2]
    assert s1.passed_hu_lock[0] is True

    g1.step(2, Action(ActionKind.WIN))
    assert s1.won[2] is True
    assert s1.pending_winners == [0]
    assert s1.reconsidered_winners == [0]
    assert s1.pending_discard_winners_done == [2]
    assert s1.passed_hu_lock[0] is False  # temporarily unlocked for one-time reconsider

    g1.step(0, Action(ActionKind.WIN))
    assert s1.won[0] is True
    assert s1.win_order == [2, 0]
    assert s1.first_win_multi_discarder == 3
    assert s1.pending_discard is None
    assert s1.current_player == 1  # next active seat after last winner (0)

    # Branch B: P0 passes -> P2 wins -> P0 insists PASS -> closes cleanly, no loop, P3 draws!
    g2, s2 = _setup()
    g2.step(3, Action(ActionKind.DISCARD, tile=parse_tile("9W")))
    g2.step(0, Action(ActionKind.PASS))
    g2.step(2, Action(ActionKind.WIN))
    assert s2.pending_winners == [0] and s2.reconsidered_winners == [0]

    g2.step(0, Action(ActionKind.PASS))
    assert s2.won[0] is False
    assert s2.passed_hu_lock[0] is True
    assert s2.pending_discard is None
    assert s2.first_win_multi_discarder is None  # only 1 actual winner!
    assert s2.current_player == 3  # next active seat after last winner (2)

