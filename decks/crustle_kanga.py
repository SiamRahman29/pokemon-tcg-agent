"""Crustle + Mega Kangaskhan ex: the Crustle list we meet most on the ladder.

Read from our own ladder replays (subs 59960798 / 59960790, Dec 2026, ~680
rating): played in 16 of our 44 Crustle matches by 7 teams, who won 12 of them.
`rule:crustle` was tuned for `crustle_v1`; on this list it scores Kangaskhan,
Crushing Hammer, Xerosic's Machinations, Hilda, Lillie's Determination, Boss's
Orders, Pokegear and Switch through its generic fallback.
"""

from __future__ import annotations

try:
    from .base import Deck
except ImportError:  # pragma: no cover
    from base import Deck  # noqa: F401


DECKLIST: dict[int, int] = {
    1: 1,    # Basic {G} Energy
    11: 4,   # Mist Energy
    14: 4,   # Spiky Energy
    18: 4,   # Grow Grass Energy
    344: 3,  # Dwebble
    345: 3,  # Crustle
    756: 4,  # Mega Kangaskhan ex
    1086: 4, # Buddy-Buddy Poffin
    1120: 4, # Crushing Hammer
    1122: 4, # Pokégear 3.0
    1123: 4, # Switch
    1147: 4, # Jumbo Ice Cream
    1159: 1, # Hero’s Cape
    1182: 2, # Boss’s Orders
    1197: 4, # Xerosic’s Machinations
    1225: 4, # Hilda
    1227: 4, # Lillie's Determination
    1264: 2, # Battle Cage
}

DECK = Deck(DECKLIST)
assert DECK.size == 60, DECK.size
