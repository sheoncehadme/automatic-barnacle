# play_full_hand_v2.py
"""
Improved full-hand simulation: Emphasizes the initial deal and shows state clearly.
Run: python play_full_hand_v2.py
"""

import random
from env.pitch_env import PitchEnv
from env.card import Card, Suit
from env.utils import get_point_value

def print_hand(player_id: int, hand: list[Card]):
    if not hand:
        return f"P{player_id}: (empty)"
    sorted_hand = sorted(hand, key=lambda c: (c.suit.value if c.suit else 'Z', c.rank))
    return f"P{player_id}: {' '.join(str(c) for c in sorted_hand)}  ({len(hand)} cards)"

def print_trick(trick: list[tuple[int, Card]]):
    if not trick:
        return "(empty trick)"
    return " → ".join(f"P{p}:{c}" for p, c in trick)

def main():
    random.seed(42)  # reproducible for debugging
    env = PitchEnv(render_mode="human")

    print("=== NEW HAND ===")
    obs, info = env.reset()
    print("Environment reset complete — FIRST DEAL performed\n")

    # ── Show the very important initial deal ──
    print("=== INITIAL DEAL (9 cards each, 18 in kitty) ===")
    for i in range(4):
        print(print_hand(i, env.hands[i]))
    print(f"Kitty (undealt): {len(env.kitty)} cards\n")

    # ───────────────────────────────────────────────
    # Bidding Phase
    # ───────────────────────────────────────────────
    print("=== BIDDING PHASE ===")
    current_player = 0  # left of dealer (fixed assumption: dealer = P3)
    count = 0 #there should never be more than 4 players bidding
    while env.phase == "bidding" and count < 4:
        legal = env.legal_bids(current_player)
        # Simple random policy: sometimes bid higher, often pass
        possible_bids = [b for b in legal if b > env.high_bid]
        if possible_bids and random.random() < 0.4:
            bid = random.choice(possible_bids)
        else:
            bid = 0  # pass

        print(f"P{current_player} → bid {bid}  (current high: {env.high_bid})")
        env.make_bid(current_player, bid)

        current_player = (current_player + 1) % 4
        count += 1

    print(f"\nBidding ends → High bid = {env.high_bid} by P{env.high_bidder}")
    # For testing: high bidder picks trump randomly
    env.trump_suit = random.choice(list(Suit))
    print(f"Trump suit chosen (random): {env.trump_suit.value}\n")
    env.advance_phase()  # runs bidding

    # ───────────────────────────────────────────────
    # Discard → Kitty
    # ───────────────────────────────────────────────
    print("=== DISCARD PHASE (non-bidder only) ===")
    env.advance_phase()  # runs discard
    print("Hands after discard:")
    for i in range(4):
        print(print_hand(i, env.hands[i]))

    print("=== REFILL TO SIX PHASE ===")
    env.advance_phase() #runs refill_to_six
    print("Hands after refill")
    for i in range(4):
        print(print_hand(i, env.hands[i]))

    print("\n=== KITTY PHASE (high bidder only) ===")
    env.advance_phase()  # runs kitty
    print("Hands after kitty:")
    for i in range(4):
        print(print_hand(i, env.hands[i]))
    print(f"Kitty leftovers: {len(env.kitty)} non-trump cards\n")

    # ───────────────────────────────────────────────
    # Play Phase — Full tricks
    # ───────────────────────────────────────────────
    print("=== TRICK-TAKING PHASE ===")
    env.current_player = env.high_bidder  # leader
    trick_num = 0

    while env.phase == "play":
        # Count how many players are still in (not out) and have cards
        active_players_with_cards = [
            p for p in range(4)
            if p not in env.out_players and len(env.hands[p]) > 0
        ]

        if not active_players_with_cards:
            print("No more active players with cards → ending play phase")
            env.phase = "end"
            break

        trick_num += 1
        print(f"\n--- Trick {trick_num} --- Leader: P{env.current_player}")

        env.current_trick = []
        trick_start_player = env.current_player
        plays_this_trick = 0

        # Try to complete one full trick (up to 4 plays)
        for _ in range(4):
            player = env.current_player

            if player in env.out_players:
                print(f"  P{player} is out — skipped")
            else:
                legal_cards = env.legal_plays(player)
                if not legal_cards:
                    print(f"  P{player} cannot follow or trump — now OUT")
                    env.out_players.add(player)
                else:
                    # Random legal play
                    card = random.choice(legal_cards)
                    print(f"  P{player} plays {card}")
                    env.play_card(player, card)
                    plays_this_trick += 1

            env.current_player = (env.current_player + 1) % 4

            # Early exit if we looped back to leader without full trick
            if env.current_player == trick_start_player:
                break

        if env.current_trick:
            winner = env.determine_trick_winner()
            print(f"  Winner: P{winner}   Trick: {print_trick(env.current_trick)}")
            win_team = env.teams[winner]
            env.tricks_won[win_team].extend([c for _, c in env.current_trick])
        else:
            print("  No cards played this trick")

        # Optional safety: if no plays happened in a full rotation → end
        if plays_this_trick == 0:
            print("No legal plays possible in full rotation → forcing end of hand")
            env.phase = "end"
            break

    # ───────────────────────────────────────────────
    # Scoring & Summary
    # ───────────────────────────────────────────────
    print("\n=== HAND COMPLETE ===")
    env.score_hand()

    print("\nCaptured points cards per team:")
    for team in [0, 1]:
        pts = sum(get_point_value(c, env.trump_suit) for c in env.tricks_won[team])
        print(f"Team {team}: {pts} points from {len(env.tricks_won[team])} cards")

    print(f"\nCumulative team scores: Team 0 = {env.cumulative_team_points[0]} | Team 1 = {env.cumulative_team_points[1]}")
    print(f"Game over? {env.done}")

if __name__ == "__main__":
    main()