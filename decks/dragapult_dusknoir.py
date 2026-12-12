"""Dragapult ex / Dusknoir: the user's pick (2026-12-12), from an averaged real-life list.

Source: an averaged decklist of the Dragapult Dusknoir archetype in the real 2026-27
Standard TEF-PBL format (Worlds 2026: Dragapult ex won, 3 of the top 4). Counts are
the averages rounded to 60 by largest remainder, with one change: the averages carry
Jamming Tower and Risky Ruins at 0.47 each (lists run one or the other), so Risky
Ruins gives its slot to a second Budew (0.40, the next remainder).
Printings map to the pool's single id per card (Duskull line SFA, Budew PRE).
"""
from __future__ import annotations

try:
    from .base import Deck
except ImportError:
    from base import Deck  # noqa: F401

DECKLIST: dict[int, int] = {
    119: 4,    # Dreepy
    120: 4,    # Drakloak
    121: 3,    # Dragapult ex
    131: 2,    # Duskull
    132: 2,    # Dusclops
    133: 1,    # Dusknoir
    235: 2,    # Budew
    112: 1,    # Munkidori
    1071: 1,   # Meowth ex
    140: 1,    # Fezandipiti ex
    1227: 4,   # Lillie's Determination
    1086: 4,   # Buddy-Buddy Poffin
    1152: 4,   # Poké Pad
    1121: 4,   # Ultra Ball
    1182: 3,   # Boss's Orders
    1097: 2,   # Night Stretcher
    1198: 2,   # Crispin
    1120: 1,   # Crushing Hammer
    1079: 1,   # Rare Candy
    1080: 1,   # Unfair Stamp
    1413: 1,   # Special Red Card
    1240: 1,   # Rosa's Encouragement
    1231: 1,   # Dawn
    1256: 1,   # Team Rocket's Watchtower
    1246: 1,   # Jamming Tower
    2: 3,      # Basic {R} Energy
    5: 3,      # Basic {P} Energy
    7: 2,      # Basic {D} Energy
}

DECK = Deck(DECKLIST)
assert DECK.size == 60, DECK.size
