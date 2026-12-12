"""Arena/Kaggle agent that plays an exported Transformer `.npz` greedily."""

from __future__ import annotations

from typing import Any

from tx.deck import DeckProfile
from tx.features import Encoder
from tx.numpy_policy import NumpyTransformer, decide


class TxAgent:
    """Plays the deck its model was trained for; refuses any other deck.

    A model whose contract lists `opponent_archetypes` also gets the opponent's
    archetype, from a `MatchMemory` that lives as long as this agent: on Kaggle
    that is one best-of-3 episode, so games 2 and 3 start with what game 1
    showed. The deck handshake starts a new match.
    """

    def __init__(self, deck: list[int], model_path: str,
                 cards: dict[int, dict[str, Any]]):
        self.model = NumpyTransformer(model_path)
        p = self.model.header["profile"]
        profile = DeckProfile(
            name=p["name"], counts={int(k): v for k, v in p["counts"].items()},
            ids=tuple(sorted(int(k) for k in p["counts"])), attack_ids=tuple(p["attack_ids"]),
            attacks={int(k): (d, tuple(c)) for k, (d, c) in p["attacks"].items()},
            energy_type=p["energy_type"])
        profile.check_deck(deck)
        self.enc = Encoder.for_contract(profile, cards, self.model.header.get("contract") or {})
        if self.enc.contract_id != self.model.header["contract_id"]:
            raise ValueError("model contract does not match this source tree")
        self.deck = list(deck)
        self.memory = None
        if self.enc.archetypes:
            from tx.archetype import ARCHETYPES, MatchMemory, default_identifier
            if self.enc.archetypes != ARCHETYPES:
                raise ValueError("model archetype list does not match tx.archetype.ARCHETYPES")
            self.memory = MatchMemory(default_identifier())

    def __call__(self, obs: dict[str, Any]) -> list[int]:
        sel = obs.get("select")
        if sel is None:
            if self.memory is not None:
                self.memory.new_match()
            return list(self.deck)
        archetype = self.memory.observe(obs) if self.memory is not None else None
        if not sel.get("option") or sel.get("maxCount", 0) == 0:
            return []
        return decide(self.model, obs, self.enc, archetype)
