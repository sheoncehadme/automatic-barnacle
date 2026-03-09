from dataclasses import dataclass
from enum import Enum
import random

class Suit(Enum):
    SPADES = 'S'
    HEARTS = 'H'
    DIAMONDS = 'D'
    CLUBS = 'C'

@dataclass(frozen=True, order=True)
class Card:
    suit: Suit | None
    rank: str           # 'A','K','Q','J','10','9',...,'2' or 'JH','JL'
    is_joker: bool = False

    def __str__(self):
        if self.is_joker:
            return self.rank
        return f"{self.rank}{self.suit.value}"

    def __repr__(self):
        return self.__str__()

RANKS = ['A','K','Q','J','10','9','8','7','6','5','4','3','2']

def create_deck():
    deck = [Card(s, r) for s in Suit for r in RANKS]
    deck.extend([Card(None, 'JH', True), Card(None, 'JL', True)])
    random.shuffle(deck)
    return deck

# ───────────────────────────────────────────────
# Put these AFTER create_deck() is defined
ALL_CARDS = create_deck()          # for indexing if needed

def card_to_index(card: Card) -> int:
    if card.is_joker:
        return 52 if card.rank == 'JH' else 53
    suit_idx = {'S':0, 'H':1, 'D':2, 'C':3}[card.suit.value]
    rank_idx = RANKS.index(card.rank)
    return suit_idx * 13 + rank_idx