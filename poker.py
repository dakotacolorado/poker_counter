#!/usr/bin/env python3
"""
Texas Hold'em Card Counter & Probability Advisor
Usage: python poker.py
"""

import random
import itertools
from collections import Counter

RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
SUITS = ['h', 'd', 'c', 's']
RANK_VALUES = {r: i for i, r in enumerate(RANKS)}
SUIT_IDX    = {s: i for i, s in enumerate(SUITS)}
SUIT_SYMBOLS = {'h': '♥', 'd': '♦', 'c': '♣', 's': '♠'}

# Pre-computed 5-card index combos for 7-card hands — avoids rebuilding the generator each call
_COMBO_7_5 = tuple(itertools.combinations(range(7), 5))

HAND_NAMES = [
    "High Card", "One Pair", "Two Pair", "Three of a Kind",
    "Straight", "Flush", "Full House", "Four of a Kind", "Straight Flush"
]


def make_deck():
    return [r + s for r in RANKS for s in SUITS]


def parse_card(s):
    s = s.strip().upper()
    if len(s) < 2:
        return None
    rank = s[0]
    suit = s[1].lower()
    if rank not in RANK_VALUES or suit not in SUITS:
        return None
    return rank + suit


def fmt(cards):
    return "  ".join(f"{c[0]}{SUIT_SYMBOLS[c[1]]}" for c in cards)


def score_5(cards):
    ranks = sorted([RANK_VALUES[c[0]] for c in cards], reverse=True)
    suits = [c[1] for c in cards]

    is_flush = len(set(suits)) == 1
    is_straight = len(set(ranks)) == 5 and ranks[0] - ranks[4] == 4

    # Wheel: A-2-3-4-5 (ace plays low)
    if set(ranks) == {12, 0, 1, 2, 3}:
        is_straight = True
        ranks = [3, 2, 1, 0, -1]

    rc = Counter(ranks)
    counts = sorted(rc.values(), reverse=True)
    by_freq = sorted(rc.keys(), key=lambda r: (rc[r], r), reverse=True)

    if is_straight and is_flush:  return (8, ranks)
    if counts[0] == 4:            return (7, by_freq)
    if counts[:2] == [3, 2]:      return (6, by_freq)
    if is_flush:                  return (5, ranks)
    if is_straight:               return (4, ranks)
    if counts[0] == 3:            return (3, by_freq)
    if counts[:2] == [2, 2]:      return (2, by_freq)
    if counts[0] == 2:            return (1, by_freq)
    return (0, ranks)


def evaluate_hand(cards):
    if len(cards) < 5:
        return None
    return max(score_5(combo) for combo in itertools.combinations(cards, 5))


def _score_5t(c):
    """Score 5 cards given as (rank_int, suit_int) tuples — hot path, no object allocation."""
    r0,r1,r2,r3,r4 = c[0][0],c[1][0],c[2][0],c[3][0],c[4][0]
    s0 = c[0][1]
    is_flush = c[1][1]==s0 and c[2][1]==s0 and c[3][1]==s0 and c[4][1]==s0
    r = sorted((r0,r1,r2,r3,r4), reverse=True)
    is_straight = len({r0,r1,r2,r3,r4}) == 5 and r[0]-r[4] == 4
    # Wheel: A-2-3-4-5 sorted desc = [12,3,2,1,0]
    if r[0]==12 and r[1]==3 and r[2]==2 and r[3]==1 and r[4]==0:
        is_straight = True
        r = [3,2,1,0,-1]
    rc = {}
    for x in r:
        rc[x] = rc.get(x, 0) + 1
    cv = sorted(rc.values(), reverse=True)
    ck = sorted(rc, key=lambda x: (rc[x], x), reverse=True)
    if is_straight and is_flush: return (8, r)
    if cv[0]==4:                 return (7, ck)
    if cv[0]==3 and cv[1]==2:   return (6, ck)
    if is_flush:                 return (5, r)
    if is_straight:              return (4, r)
    if cv[0]==3:                 return (3, ck)
    if cv[0]==2 and cv[1]==2:   return (2, ck)
    if cv[0]==2:                 return (1, ck)
    return (0, r)


def _eval_t(cards_t):
    """Best 5-card score from 7 pre-converted (rank_int, suit_int) tuples."""
    return max(_score_5t([cards_t[i] for i in combo]) for combo in _COMBO_7_5)


def run_simulation(hole, board, n_opponents, n_sim=10000):
    """Single-pass Monte Carlo: win/tie/equity + player and opponent hand distributions."""
    deck = make_deck()
    known = set(hole + board)
    remaining = [c for c in deck if c not in known]
    needed = 5 - len(board)

    # Pre-convert once — avoids repeated dict lookups and string indexing in the hot loop
    def to_t(cards): return [(RANK_VALUES[c[0]], SUIT_IDX[c[1]]) for c in cards]
    hole_t    = to_t(hole)
    board_t   = to_t(board)
    remain_t  = to_t(remaining)

    wins = ties = 0
    my_counts  = Counter()
    opp_counts = Counter()

    for _ in range(n_sim):
        draw      = random.sample(remain_t, needed + n_opponents * 2)
        full_board = board_t + draw[:needed]
        player_7  = hole_t + full_board

        my_score = _eval_t(player_7)
        my_counts[my_score[0]] += 1

        opp_scores = []
        for i in range(n_opponents):
            opp_7     = draw[needed + i * 2: needed + i * 2 + 2] + full_board
            opp_score = _eval_t(opp_7)
            opp_scores.append(opp_score)
            opp_counts[opp_score[0]] += 1

        opp_best = max(opp_scores)
        if my_score > opp_best:    wins += 1
        elif my_score == opp_best: ties += 1

    win_pct  = wins / n_sim * 100
    tie_pct  = ties / n_sim * 100
    equity   = (wins + ties * 0.5) / n_sim * 100
    my_probs  = {r: c / n_sim * 100 for r, c in my_counts.items()}
    opp_probs = {r: c / (n_sim * n_opponents) * 100 for r, c in opp_counts.items()}
    return win_pct, tie_pct, equity, my_probs, opp_probs


def count_outs(hole, board):
    """Cards remaining that improve current hand rank (post-flop only)."""
    if len(board) < 3 or len(board) >= 5:
        return 0

    deck = make_deck()
    known = set(hole + board)
    remaining = [c for c in deck if c not in known]

    current = evaluate_hand(hole + board)
    current_rank = current[0] if current else -1

    return sum(
        1 for c in remaining
        if evaluate_hand(hole + board + [c])[0] > current_rank
    )



def advice(equity):
    if equity >= 70: return "RAISE / BET STRONG",    "Strong favorite"
    if equity >= 55: return "RAISE / CALL",           "Moderate favorite"
    if equity >= 40: return "CALL — check pot odds",  "Roughly even"
    if equity >= 25: return "CALL only w/ good odds", "Underdog — need pot odds"
    return                  "FOLD",                   "Significant underdog"


def deck_summary(used_cards):
    remaining = 52 - len(used_cards)
    suit_remaining = {s: sum(1 for r in RANKS if r + s not in used_cards) for s in SUITS}
    return remaining, suit_remaining


def show_status(hole, board, n_opponents, stage, used_cards):
    sep = "=" * 58
    print(f"\n{sep}")
    print(f"  Stage     : {stage}")
    print(f"  Your Hand : {fmt(hole)}")
    if board:
        print(f"  Board     : {fmt(board)}")

    remaining_count, suit_remaining = deck_summary(used_cards)
    print(f"  Deck left : {remaining_count}/52  "
          f"[{SUIT_SYMBOLS['h']}{suit_remaining['h']} "
          f"{SUIT_SYMBOLS['d']}{suit_remaining['d']} "
          f"{SUIT_SYMBOLS['c']}{suit_remaining['c']} "
          f"{SUIT_SYMBOLS['s']}{suit_remaining['s']}]")

    print(f"\n  Simulating 10,000 hands vs {n_opponents} opponent(s)...", flush=True)
    win_pct, tie_pct, equity, my_probs, opp_probs = run_simulation(hole, board, n_opponents)

    score = evaluate_hand(hole + board)
    current_rank = score[0] if score else None
    if score:
        print(f"  Best Hand : {HAND_NAMES[score[0]]}")
    else:
        print(f"  Best Hand : (awaiting community cards)")

    # Player hand odds (top 5)
    top5 = sorted(my_probs.items(), key=lambda x: x[1], reverse=True)[:5]
    max_pct = top5[0][1] if top5 else 1
    print(f"\n  Your Hand Odds (top 5):")
    for rank, pct in top5:
        filled = int(pct / max_pct * 20)
        bar = "#" * filled + "-" * (20 - filled)
        marker = "  << current" if rank == current_rank else ""
        print(f"  {HAND_NAMES[rank]:<16} {bar}  {pct:5.1f}%{marker}")

    # Opponent hand odds (top 5)
    opp_top5 = sorted(opp_probs.items(), key=lambda x: x[1], reverse=True)[:5]
    opp_max = opp_top5[0][1] if opp_top5 else 1
    print(f"\n  Opponent Hand Odds (top 5):")
    for rank, pct in opp_top5:
        filled = int(pct / opp_max * 20)
        bar = "#" * filled + "-" * (20 - filled)
        print(f"  {HAND_NAMES[rank]:<16} {bar}  {pct:5.1f}%")

    # Outs (post-flop and post-turn only)
    if 3 <= len(board) < 5:
        n_outs = count_outs(hole, board)
        cards_to_come = 5 - len(board)
        rule_pct = n_outs * (4 if cards_to_come == 2 else 2)
        print(f"\n  Outs      : {n_outs}  (~{rule_pct}% to improve — rule of {4 if cards_to_come == 2 else 2})")

    print(f"\n  Win       : {win_pct:5.1f}%")
    print(f"  Tie       : {tie_pct:5.1f}%")
    print(f"  Equity    : {equity:5.1f}%")

    action, reason = advice(equity)
    bar_len = int(equity / 100 * 30)
    bar = "#" * bar_len + "-" * (30 - bar_len)
    print(f"\n  [{bar}] {equity:.1f}%")
    print(f"\n  >>> {action}")
    print(f"      ({reason})")
    print(sep)


def input_cards(prompt, count, used_cards):
    while True:
        print(f"\n{prompt}  [{count} card(s)]")
        print(f"  Ranks: 2 3 4 5 6 7 8 9 T J Q K A    Suits: h d c s")
        raw = input("  > ").strip()
        if not raw:
            continue

        parts = raw.split()
        cards = [parse_card(p) for p in parts]

        if len(cards) != count:
            print(f"  [!] Need exactly {count} card(s).")
            continue
        if None in cards:
            bad = [parts[i] for i, c in enumerate(cards) if c is None]
            print(f"  [!] Invalid card(s): {' '.join(bad)} — check rank and suit.")
            continue

        dups_used = [c for c in cards if c in used_cards]
        dups_self = [c for i, c in enumerate(cards) if c in cards[:i]]
        dupes = set(dups_used + dups_self)
        if dupes:
            print(f"  [!] Already seen: {' '.join(dupes)}")
            continue

        return cards


def main():
    sep = "=" * 58
    print(f"\n{sep}")
    print("    TEXAS HOLD'EM CARD COUNTER & PROBABILITY ADVISOR")
    print(f"{sep}")
    print("  Enter cards as rank+suit.  T = 10.  Examples:")
    print("    Ah = Ace of Hearts    Td = Ten of Diamonds")
    print("    2s = 2 of Spades      Kc = King of Clubs")

    while True:
        print("\n--- NEW HAND ---")
        used = set()

        # Number of opponents
        while True:
            try:
                n = int(input("\nNumber of opponents at the table (1-8): ").strip())
                if 1 <= n <= 8:
                    break
                print("  [!] Enter a number between 1 and 8.")
            except ValueError:
                print("  [!] Enter a valid number.")

        # --- Pre-Flop ---
        hole = input_cards("Your hole cards:", 2, used)
        used.update(hole)
        show_status(hole, [], n, "Pre-Flop", used)

        # --- Flop ---
        input("\nPress Enter when the FLOP is revealed...")
        flop = input_cards("Flop (3 community cards):", 3, used)
        used.update(flop)
        show_status(hole, flop, n, "Flop", used)

        # --- Turn ---
        input("\nPress Enter when the TURN is revealed...")
        turn = input_cards("Turn (1 card):", 1, used)
        used.update(turn)
        show_status(hole, flop + turn, n, "Turn", used)

        # --- River ---
        input("\nPress Enter when the RIVER is revealed...")
        river = input_cards("River (1 card):", 1, used)
        used.update(river)
        show_status(hole, flop + turn + river, n, "River (Final)", used)

        print("\n--- Hand Complete ---")
        print(f"  Cards seen this hand: {fmt(sorted(used, key=lambda c: (RANK_VALUES[c[0]], c[1])))}")

        if input("\nPlay another hand? (y/n): ").strip().lower() != 'y':
            print(f"\nGood luck at the tables!\n")
            break


if __name__ == "__main__":
    main()
