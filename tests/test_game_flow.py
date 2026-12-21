from engine.actions import Action, ActionKind, legal_swap_actions, swap_direction_from_dice_sum
from engine.game import Game
from engine.hand import Hand
from engine.tiles import Suit, parse_tile


def test_swap_direction_table():
    assert swap_direction_from_dice_sum(2) == 1
    assert swap_direction_from_dice_sum(3) == 2
    assert swap_direction_from_dice_sum(4) == -1
    assert swap_direction_from_dice_sum(11) == 2
    assert swap_direction_from_dice_sum(12) == -1


def test_legal_swap_actions_are_three_same_suit():
    hand = Hand.from_strings(["1W", "2W", "3W", "4T", "5T", "6B"])

    actions = legal_swap_actions(hand)

    assert Action(ActionKind.SWAP_THREE, tiles=(parse_tile("1W"), parse_tile("2W"), parse_tile("3W"))) in actions
    assert all(len({tile.suit for tile in action.tiles}) == 1 for action in actions)
    assert all(len(action.tiles) == 3 for action in actions)


def test_game_reset_is_deterministic_and_deals_correct_counts():
    g1 = Game(seed=123)
    g2 = Game(seed=123)

    s1 = g1.reset()
    s2 = g2.reset()

    assert [h.tiles() for h in s1.hands] == [h.tiles() for h in s2.hands]
    assert s1.hands[0].size == 14
    assert [s1.hands[i].size for i in range(1, 4)] == [13, 13, 13]
    assert len(s1.wall) == 55

    assert s1.phase == "swap_three"


def test_declare_void_actions():
    game = Game(seed=1)
    state = game.reset()
    state.phase = "declare_void"

    actions = game.legal_actions(0)

    assert set(actions) == {
        Action(ActionKind.DECLARE_VOID, suit=Suit.WAN),
        Action(ActionKind.DECLARE_VOID, suit=Suit.TIAO),
        Action(ActionKind.DECLARE_VOID, suit=Suit.BING),
    }


def test_self_win_strictly_forbidden_right_after_pong():
    """防止 RL 钻漏洞: 过胡 -> 碰 -> 原地假自摸必须被 S1 引擎与 S2 协议同时禁止。"""
    from state.adapters.from_engine import from_engine
    from state.legality import legal_actions as s2_legal_actions

    game = Game(seed=7, dealer=0)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.current_player = 0
    # 玩家 0 打 4T; 玩家 1 听 4T/8T 对倒(手里有 4T×2, 8T×2 + 3组面子 = 13张)
    state.hands[0] = Hand.from_strings(
        ["4T", "1W", "2W", "3W", "5W", "6W", "7W", "1T", "2T", "3T", "7T", "8T", "9T", "9W"]
    )
    state.hands[1] = Hand.from_strings(
        ["4T", "4T", "8T", "8T", "1W", "2W", "3W", "5W", "6W", "7W", "1T", "2T", "3T"]
    )
    state.last_drawn[0] = parse_tile("9W")

    game.step(0, Action(ActionKind.DISCARD, tile=parse_tile("4T")))
    # 玩家 1 先过胡
    assert Action(ActionKind.WIN) in game.legal_actions(1)
    game.step(1, Action(ActionKind.PASS))
    # 再碰 4T
    assert Action(ActionKind.PONG, tile=parse_tile("4T")) in game.legal_actions(1)
    game.step(1, Action(ActionKind.PONG, tile=parse_tile("4T")))

    # 碰后手里虽满足 can_win 结构(4T碰 + 8T对 + 3顺), 但未摸牌, 严禁 SELF_WIN!
    legal_after_pong = game.legal_actions(1)
    assert Action(ActionKind.SELF_WIN) not in legal_after_pong
    s2 = from_engine(state, 1)
    assert all(a["kind"] != "self_win" for a in s2_legal_actions(s2))


def test_dealer_opening_tenhou_still_legal():
    """庄家首轮 14 张起手天胡(开局尚无弃牌与副露)仍合法。"""
    game = Game(seed=9, dealer=0)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.current_player = 0
    state.hands[0] = Hand.from_strings(
        ["1W", "2W", "3W", "4W", "5W", "6W", "7W", "8W", "9W", "1T", "2T", "3T", "5T", "5T"]
    )
    state.last_drawn[0] = None

    assert Action(ActionKind.SELF_WIN) in game.legal_actions(0)
