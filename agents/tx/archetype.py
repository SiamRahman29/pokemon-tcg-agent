"""Name the opponent's archetype from the public cards it has shown this match.

A Playground episode is a whole best-of-3 match, and the agent object lives for
the episode. The observation resets every game (`current.round` 1-3,
`players[i].win` the match score) and carries nothing from earlier games, so
`MatchMemory` keeps every opponent card seen so far. In games 2 and 3 the
archetype is then known from the first decision.

`Identifier` is naive Bayes over card presence:
P(A | seen) is proportional to P(A) * prod over seen cards c of P(c in deck | A).
The table comes from the Playground census, `scripts/build_archetype_table.py`.
It returns an index into `ARCHETYPES` once the posterior is at least
`threshold`. Otherwise, or when the best guess is "other", it returns None.

Only public zones are read: the opponent's active and bench Pokemon with their
attached cards and pre-evolutions, its discard, and a stadium it owns. The
observation gives the opponent's hand and prizes as nulls.

`ARCHETYPES` is part of the feature contract: the encoder writes a one-hot over
it into the global token, so its order must never change for a trained model.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

# Census labels (`census_report.label`); the order is the feature order.
ARCHETYPES: tuple[str, ...] = (
    "Dragapult ex",
    "Mega Excadrill ex (Metagross)",
    "Teal Mask Ogerpon ex",
    "Mega Lucario ex",
    "Mega Lopunny ex (Dudunsparce)",
    "Alakazam",
    "Slowking",
    "Ethan's Typhlosion",
    "N’s Zoroark ex",
    "Marnie's Grimmsnarl ex",
    "Crustle",
    "Archaludon ex",
    "Iono’s Bellibolt ex",
    "Mega Abomasnow ex",
    "Hydrapple ex",
    "Banette",
)
OTHER = "other"
TABLE = Path(__file__).with_name("archetype_table.json")


def opponent_cards(obs: dict[str, Any]) -> set[int]:
    """Card ids the opponent has shown in this observation."""
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) != 2:
        return set()
    opp = 1 - cur["yourIndex"]
    ps = players[opp]
    seen: set[int] = set()

    def add(card: Any) -> None:
        if isinstance(card, dict) and "id" in card and card.get("playerIndex", opp) == opp:
            seen.add(int(card["id"]))

    for c in list(ps.get("active") or []) + list(ps.get("bench") or []):
        add(c)
        if isinstance(c, dict):
            for extra in (c.get("energyCards") or []) + (c.get("tools") or []) + (c.get("preEvolution") or []):
                add(extra)
    for c in ps.get("discard") or []:
        add(c)
    for c in cur.get("stadium") or []:
        add(c)
    return seen


class Identifier:
    """Naive-Bayes archetype classifier over the cards seen."""

    def __init__(self, table: dict[str, Any] | None = None, threshold: float = 0.9):
        if table is None:
            table = json.loads(TABLE.read_text(encoding="utf-8"))
        if tuple(table["archetypes"]) != ARCHETYPES:
            raise ValueError("archetype table was built for a different ARCHETYPES list")
        self.classes: list[str] = list(table["archetypes"]) + [OTHER]
        self.log_prior = [math.log(table["prior"][c]) for c in self.classes]
        self.log_absent = [math.log(table["default"][c]) for c in self.classes]
        self.log_p: list[dict[int, float]] = [
            {int(k): math.log(v) for k, v in table["presence"][c].items()} for c in self.classes]
        self.threshold = threshold

    def posterior(self, seen: set[int]) -> list[float]:
        scores = [self.log_prior[k] + sum(self.log_p[k].get(c, self.log_absent[k]) for c in seen)
                  for k in range(len(self.classes))]
        top = max(scores)
        weights = [math.exp(s - top) for s in scores]
        total = sum(weights)
        return [w / total for w in weights]

    def identify(self, seen: set[int]) -> int | None:
        """Index into ARCHETYPES, or None when unsure or the best guess is `other`."""
        if not seen:
            return None
        post = self.posterior(seen)
        k = max(range(len(post)), key=post.__getitem__)
        if post[k] < self.threshold or k >= len(ARCHETYPES):
            return None
        return k


class MatchMemory:
    """Opponent cards seen this match, carried across the games of a best-of-3.

    Call `new_match()` at the deck handshake (Kaggle sends it once per episode;
    the local harness once per game). A `prior` archetype index, used in
    training to stand in for what game 1 revealed, fixes the answer outright.
    """

    def __init__(self, identifier: Identifier, prior: int | None = None):
        self.identifier = identifier
        self.new_match(prior)

    def new_match(self, prior: int | None = None) -> None:
        self.seen: set[int] = set()
        self.prior = prior
        self.known: int | None = prior
        self.round = 0

    def observe(self, obs: dict[str, Any]) -> int | None:
        """Add this observation's public opponent cards; return the archetype index."""
        cur = obs.get("current") or {}
        rnd = cur.get("round") or 0
        if rnd < self.round:          # a new match began without a handshake
            self.new_match()
        self.round = rnd
        before = len(self.seen)
        self.seen |= opponent_cards(obs)
        if self.prior is None and len(self.seen) != before:
            self.known = self.identifier.identify(self.seen)
        return self.known


_IDENTIFIER: Identifier | None = None


def default_identifier() -> Identifier:
    """The shared Identifier for the packaged table (loaded once per process)."""
    global _IDENTIFIER
    if _IDENTIFIER is None:
        _IDENTIFIER = Identifier()
    return _IDENTIFIER


def archetype_of_deck(deck: list[int]) -> int | None:
    """The archetype a full 60-card list belongs to (every card counts as seen)."""
    return default_identifier().identify(set(int(c) for c in deck))
