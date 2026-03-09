# env/pitch_env.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
from typing import List, Dict, Tuple, Optional
from .card import Card, Suit, create_deck, card_to_index, RANKS
from .utils import (
    is_trump, get_off_jack_suit, trump_rank_value,
    get_point_value, sort_trump_cards
)

class PitchEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def potential(self, state):
        # Assume state includes:
        # - current trick cards
        # - who led
        # - cards played so far in trick
        # - your remaining hand strength
        
        if state.current_trick_has_ended():
            winner_team = state.trick_winner_team()
            if winner_team == my_team:
                return +1.0   # small positive for winning a trick
            else:
                return -0.8   # small negative for opponent winning
        return 0.0

    def __init__(self, render_mode=None):
        super().__init__()
        self.num_players = 4
        self.teams = {0: 0, 1: 1, 2: 0, 3: 1}  # player → team
        self.render_mode = render_mode
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.deck = create_deck()
        self.hands: List[List[Card]] = [[] for _ in range(4)]
        self.kitty: List[Card] = []
        self.deal()

        self.bids = [0] * 4          # actual bid values (0 = pass)
        self.high_bid = 0
        self.high_bidder: Optional[int] = None
        self.trump_suit: Optional[Suit] = None

        self.phase = "bidding"
        self.current_player = 0      # left of dealer; assume dealer = 3 for simplicity
        self.trick_number = 0
        self.current_trick: List[Tuple[int, Card]] = []  # (player, card)
        self.lead_suit: Optional[Suit] = None
        self.out_players: set[int] = set()

        self.tricks_won = {0: [], 1: []}  # team → list of won cards
        self.played_two: Optional[int] = None  # team that played 2 of trump

        self.cumulative_team_points = {0: 0, 1: 0}  # persistent across hands if multi-hand game
        self.done = False

        return self._get_obs(self.current_player), {}

    def deal(self):
        random.shuffle(self.deck)
        for i in range(36):
            self.hands[i % 4].append(self.deck.pop())
        self.kitty = self.deck[:]
        self.deck = []

    # ───────────────────────────────────────────────
    #   BIDDING PHASE
    # ───────────────────────────────────────────────

    def legal_bids(self, player: int) -> List[int]:
        if self.high_bid == 0 and player == 3:  # last bidder, no bid yet
            return list(range(4, 10))  # must bid ≥4
        min_bid = self.high_bid + 1 if self.high_bid > 0 else 1
        return list(range(min_bid, 10)) + [0]  # 0 = pass

    def make_bid(self, player: int, bid: int):
        if bid not in self.legal_bids(player):
            raise ValueError(f"Illegal bid {bid} for player {player}")
        self.bids[player] = bid
        if bid > self.high_bid:
            self.high_bid = bid
            self.high_bidder = player

    # ───────────────────────────────────────────────
    #   DISCARD → KITTY PHASE
    # ───────────────────────────────────────────────

    def discard_to_trump(self, player: int):
        hand = self.hands[player]
        trumps = [c for c in hand if is_trump(c, self.trump_suit)]
        non_trumps = [c for c in hand if not is_trump(c, self.trump_suit)]

        # Discard all non-trump
        for c in non_trumps:
            print(f"Player {player} discards non-trump: {c}")

        # Keep only trumps, burn excess >6 (lowest first)
        if len(trumps) > 6:
            sorted_trumps = sort_trump_cards(trumps, self.trump_suit)
            keep = sorted_trumps[:6]
            burn = sorted_trumps[6:]
            for c in burn:
                print(f"Player {player} burns trump: {c}")
            trumps = keep

        self.hands[player] = trumps

    def refill_to_six(self, player: int):
        kitty_size = len(self.kitty)
        if kitty_size == 0:
            print("Kitty is empty — nothing to take")
            return
        hand = self.hands[player]
        num_cards = len(hand)
        num_to_deal = 6 - num_cards

        if num_to_deal > 0:
            #deal up to 6
            taken = self.kitty[:num_to_deal]
            print(f"PLayer {player} took {num_to_deal}")
            print(taken)
            for card in taken:
                self.kitty.remove(card)
                self.hands[player].append(card)

    def kitty_phase(self):
        if self.high_bidder is None:
            raise ValueError("No high bidder")

        player = self.high_bidder
        hand = self.hands[player]

        # Take all trumps from kitty
        kitty_trumps = [c for c in self.kitty if is_trump(c, self.trump_suit)]
        for c in kitty_trumps:
            hand.append(c)
            print(f"High bidder takes from kitty: {c}")

        self.kitty = []

        # Burn excess >6 (lowest first)
        if len(hand) > 6:
            sorted_hand = sort_trump_cards(hand, self.trump_suit)
            keep = sorted_hand[:6]
            burn = sorted_hand[6:]
            for c in burn:
                print(f"High bidder burns: {c}")
            self.hands[player] = keep
        else:
            self.hands[player] = hand

    # ───────────────────────────────────────────────
    #   PLAY PHASE (Tricks)
    # ───────────────────────────────────────────────

    def legal_plays(self, player: int) -> List[Card]:
    # Returns the legal cards player can play this trick. Enforces strict trump priority:
    # - Must follow suit if possible
    # - If cannot follow suit, must play trump if they have any
    # - Never allows non-trump when trump is in hand (no sloughing non-trump)
    # - If cannot follow and no trump → player goes out (no play)
        
        if player in self.out_players:
            return []

        hand = self.hands[player]

        # Leading the trick → any card is legal (including non-trump)
        if not self.current_trick:
            return hand[:]   # ← player can lead with non-trump

        lead_suit = self.lead_suit
        if lead_suit is None:
            # Should not happen if trick started properly
            return hand[:]

        # Check what the player holds
        follow_suit_cards = [c for c in hand if c.suit == lead_suit and not c.is_joker]
        trump_cards = [c for c in hand if is_trump(c, self.trump_suit)]

        has_follow = bool(follow_suit_cards)
        has_trump = bool(trump_cards)

        if has_follow:
            # Must follow suit — cannot play trump or off-suit here
            return follow_suit_cards

        elif has_trump:
            # Cannot follow suit → must play trump (no sloughing allowed)
            return trump_cards

        else:
            # Cannot follow suit and no trump left → player is out for the hand
            self.out_players.add(player)
            return []

    def play_card(self, player: int, card: Card):
        if card not in self.legal_plays(player):
            raise ValueError(f"Illegal play {card} for player {player}")

        self.current_trick.append((player, card))
        self.hands[player].remove(card)

        if len(self.current_trick) == 1:
            self.lead_suit = card.suit if not card.is_joker else None

        # Special: track who played 2 of trump
        if card.rank == '2' and is_trump(card, self.trump_suit):
            self.played_two = self.teams[player]

    def determine_trick_winner(self) -> int:
        if not self.current_trick:
            raise ValueError("No cards in trick")

        def trick_value(item):
            player, card = item
            if is_trump(card, self.trump_suit):
                return (2, trump_rank_value(card, self.trump_suit), player)
            else:
                if card.suit == self.lead_suit:
                    return (1, -RANKS.index(card.rank), player)  # higher rank better
                return (0, 0, player)

        winner_tuple = max(self.current_trick, key=trick_value)
        winner = winner_tuple[0]
        return winner

    def score_hand(self):
        team_points = {0: 0, 1: 0}

        for team, cards in self.tricks_won.items():
            for card in cards:
                pts = get_point_value(card, self.trump_suit)
                team_points[team] += pts

        # 2 of trump goes to team that played it, not trick winner
        if self.played_two is not None:
            team_points[self.played_two] += 1  # already counted above, but ensure

        bid_team = self.teams[self.high_bidder]
        bid_amount = self.high_bid

        if bid_amount == 10 and team_points[bid_team] == 10:
            # Shoot the moon
            team_points[bid_team] = 20
            team_points[1 - bid_team] = 0
        elif team_points[bid_team] >= bid_amount:
            # Made bid
            pass  # points already added
        else:
            # Set → lose bid amount
            team_points[bid_team] = -bid_amount

        # Update cumulative
        for t in [0,1]:
            self.cumulative_team_points[t] += team_points[t]

        print(f"Hand score → Team 0: {team_points[0]} | Team 1: {team_points[1]}")
        print(f"Cumulative → Team 0: {self.cumulative_team_points[0]} | Team 1: {self.cumulative_team_points[1]}")

        if any(s >= 34 for s in self.cumulative_team_points.values()):
            self.done = True

    # ───────────────────────────────────────────────
    #   Step / Gameplay Loop Helpers
    # ───────────────────────────────────────────────

    def advance_phase(self):
        if self.phase == "bidding" and self.high_bidder is not None:
            self.phase = "discard"
            self.current_player = (self.high_bidder + 1) % 4
        elif self.phase == "discard":
            # Run discard for all non-high-bidder
            print("In discard phase")
            for p in range(4):
                self.discard_to_trump(p)
            self.phase = "refill_to_six"
        elif self.phase == "refill_to_six":
            for p in range(4):
                self.refill_to_six(p)
            self.phase = "kitty"
        elif self.phase == "kitty":
            self.kitty_phase()
            self.phase = "play"
            self.current_player = self.high_bidder
        elif self.phase == "play":
            if all(len(h) == 0 for h in self.hands if self.teams[h] != self.out_players):
                self.score_hand()
                self.phase = "end"

    def _get_obs(self, player: int) -> np.ndarray:
        # Placeholder — improve later
        vec = np.zeros(60)
        # hand, known cards, bid info, phase encoding...
        return vec.astype(np.float32)

    def render(self, mode="human"):
        print(f"Phase: {self.phase} | Trump: {self.trump_suit.value if self.trump_suit else '?'}")
        print(f"High bid: {self.high_bid} by player {self.high_bidder}")
        for i in range(4):
            print(f"P{i} ({len(self.hands[i])} cards): {' '.join(str(c) for c in sorted(self.hands[i], key=str))}")