from .card import RANKS, Card, Suit

def get_trump_order(trump_suit: Suit):
    """Returns list of cards in descending trump power"""
    off_suit = {Suit.SPADES: Suit.CLUBS, Suit.CLUBS: Suit.SPADES,
                Suit.HEARTS: Suit.DIAMONDS, Suit.DIAMONDS: Suit.HEARTS}[trump_suit]
    order = [
        Card(trump_suit, 'A'),   # Right Jack
        Card(trump_suit, 'K'),
        Card(trump_suit, 'Q'),
        Card(trump_suit, 'J'),   # Right Jack
        Card(off_suit, 'J'),     # Off-Jack
        Card(None, 'JH', True),
        Card(None, 'JL', True),
        *[Card(trump_suit, r) for r in ['10','9','8','7','6','5','4','3','2']]
    ]
    return order

def card_power(card: Card, trump_suit: Suit):
    if card.is_joker:
        return 6 if card.rank == 'JH' else 7
    if card.suit == trump_suit:
        if card.rank == 'A': return 1
        if card.rank == 'K': return 2
        if card.rank == 'Q': return 3
        if card.rank == 'J': return 4
        if card.rank == '10': return 8
        # etc. — map to index in trump_order
    return 100 + RANKS.index(card.rank)  # non-trump fallback

def get_points(card: Card, trump_suit: Suit):
    if card.suit != trump_suit and not card.is_joker:
        return 0
    if card.rank in ['A', 'J', '10'] or card.is_joker:
        return 1
    if card.rank == '3':
        return 3
    if card.rank == '2':
        return 1  # special: goes to team that *played* it
    return 0

def is_trump(card: Card, trump_suit: Suit) -> bool:
    if card.is_joker:
        return True
    if card.suit == trump_suit:
        return True
    return False

def get_off_jack_suit(trump_suit: Suit) -> Suit:
    return {
        Suit.SPADES: Suit.CLUBS,
        Suit.CLUBS: Suit.SPADES,
        Suit.HEARTS: Suit.DIAMONDS,
        Suit.DIAMONDS: Suit.HEARTS
    }[trump_suit]

def trump_rank_value(card: Card, trump_suit: Suit) -> int:
    if not is_trump(card, trump_suit):
        return -1  # not trump
    if card.is_joker:
        return 100 if card.rank == 'JH' else 99   # JH > JL
    if card.rank == 'A':   return 16
    if card.rank == 'K':   return 15
    if card.rank == 'Q':   return 14
    if card.rank == 'J' and card.suit == trump_suit: return 13  # Right Jack
    if card.rank == 'J':   return 12  # Off Jack
    try:
        return 11 - RANKS.index(card.rank)  # 10→11, 9→12, ..., 2→19 (lower)
    except:
        return -1

def get_point_value(card: Card, trump_suit: Suit) -> int:
    if not is_trump(card, trump_suit):
        return 0
    if card.rank in ['A', 'J', '10'] or card.is_joker:
        return 1
    if card.rank == '3':
        return 3
    if card.rank == '2':
        return 1
    return 0

def sort_trump_cards(cards: list[Card], trump_suit: Suit) -> list[Card]:
    return sorted(cards, key=lambda c: trump_rank_value(c, trump_suit), reverse=True)