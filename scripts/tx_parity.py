"""Score every decision of some replay files with Transformer models; save, or compare to a save.

Guards changes to `agents/tx` encoding: record before, change, compare. Each
model is run with the profile in its own header (as `TxAgent` does), and the
deck module of that profile must still build the model's contract id, which
is what `tx_eval`/`ppo_session` rely on. A position the encoder refuses is
recorded as an error, so a fix that makes it encodable shows up as a count.

    python -X utf8 scripts/tx_parity.py save  ref.json replays/sample --model a.npz --model b.npz
    python -X utf8 scripts/tx_parity.py check ref.json replays/sample --model a.npz --model b.npz \
        [--deck teal_mask_ogerpon_pg]   # also: this deck's profile encodes every position

2026-12-04: widening the attack one-hot (8 -> up to 24) and folding benches past
5 left run 1's distilled and cycle-60 models bit-identical on two Playground matches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "agents", "scripts", ""):
    sys.path.insert(0, str(ROOT / sub) if sub else str(ROOT))

from ptcg.env import sdk  # noqa: E402

sdk.load()
from bc_parity import decisions  # noqa: E402
from tx import deck as txdeck  # noqa: E402
from tx.deck import DeckProfile  # noqa: E402
from tx.features import Encoder  # noqa: E402
from tx.numpy_policy import NumpyTransformer, scores_for  # noqa: E402


def encoder_for(model: NumpyTransformer, cards) -> Encoder:
    p = model.header["profile"]
    profile = DeckProfile(
        name=p["name"], counts={int(k): v for k, v in p["counts"].items()},
        ids=tuple(sorted(int(k) for k in p["counts"])), attack_ids=tuple(p["attack_ids"]),
        attacks={int(k): (d, tuple(c)) for k, (d, c) in p["attacks"].items()},
        energy_type=p["energy_type"])
    return Encoder(profile, cards)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("save", "check"))
    ap.add_argument("ref")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--deck", action="append", default=[])
    args = ap.parse_args()
    cards, _ = txdeck.engine_tables()
    positions = list(decisions(args.dirs))
    out: dict[str, dict] = {}
    rc = 0
    for path in args.model:
        model = NumpyTransformer(path)
        enc = encoder_for(model, cards)
        same = txdeck.for_deck_module(model.header["profile"]["name"]).profile_id == enc.profile.profile_id
        ok = enc.contract_id == model.header["contract_id"]
        print(f"{Path(path).name}: header contract {'ok' if ok else 'MISMATCH'}, "
              f"deck module profile {'same' if same else 'DIFFERENT'}")
        rc |= not (ok and same)
        res = {}
        for key, obs in positions:
            try:
                tok = enc.tokenize(obs)
                _, scores, value = scores_for(model, obs, (), enc)
                res[key] = dict(tokens=hashlib.sha1(tok.tobytes()).hexdigest(), scores=scores, value=value)
            except ValueError as exc:
                res[key] = dict(error=str(exc))
        out[path] = res
    for name in args.deck:
        enc = Encoder(txdeck.for_deck_module(name), cards)
        bad = 0
        for key, obs in positions:
            try:
                enc.tokenize(obs)
            except ValueError as exc:
                bad += 1
                print(f"  {name} {key}: {exc}")
        print(f"deck {name}: {len(enc.profile.attack_ids)} attack slots, "
              f"{len(positions) - bad}/{len(positions)} positions encode")
        rc |= bool(bad)
    if args.mode == "save":
        Path(args.ref).write_text(json.dumps(out))
        for path, res in out.items():
            print(f"saved {Path(path).name}: {len(res)} decisions, "
                  f"{sum('error' in r for r in res.values())} refused")
        return rc
    ref = json.loads(Path(args.ref).read_text())
    for path, res in out.items():
        old = ref[path]
        same_tok = diff = fixed = broke = 0
        for key, r in old.items():
            new = res[key]
            if "error" in r:
                fixed += "error" not in new
                continue
            if "error" in new:
                broke += 1
                continue
            same_tok += r["tokens"] == new["tokens"]
            diff = max(diff, float(np.max(np.abs(np.asarray(r["scores"]) - new["scores"]))) if r["scores"] else 0.0,
                       abs(r["value"] - new["value"]))
        n = sum("error" not in r for r in old.values())
        print(f"{Path(path).name}: tokens identical {same_tok}/{n}, max |diff| {diff}, "
              f"newly encodable {fixed}, newly refused {broke}")
        rc |= same_tok != n or diff > 1e-6 or broke > 0
    return rc


if __name__ == "__main__":
    sys.exit(main())
