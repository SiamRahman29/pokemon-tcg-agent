"""p104: how much of one real update's held-out KL comes from the value loss?
Runs tx.ppo.update (the real learner step, 128 x 1024 decisions, LR 1.5e-5,
Adam state from the cycle-280 learner) on half of the cycle-280 rollout three
ways: full loss, policy+entropy only, value+distribution only.

    python scripts/p104_kl_split.py ROLL   (ROLL as in p103, plus learn/out/ppo0/state/model.pt)

Dec 17, Dragapult cycle 280: held-out KL full .0011, policy-only .0015, value-only .0003."""
import sys, copy, json, time
from pathlib import Path
import numpy as np
ROOT = Path.home() / "Kaggle/pokemon-tcg-agent"
for sub in ("src", "agents", "scripts"):
    sys.path.insert(0, str(ROOT / sub))
import torch
import tx.ppo as P
from ppo_session import behaviour_model

R = Path(sys.argv[1])
data = P.merge([dict(np.load(R / f"col{j}/out/ppo0/rollout/part{j}.npz")) for j in (0, 1)])
payload = torch.load(R / "learn/out/ppo0/state/model.pt", map_location="cpu", weights_only=True)
base = behaviour_model(R / "col0/out/ppo0/rollout/behaviour.npz", "cpu")
orig = P.clipped_loss

def value_only(*a, **k):
    loss, m = orig(*a, **k)
    cfg = a[-1]
    return cfg["value_coefficient"] * m["value_loss"], m

for mode in ("full", "policy", "value"):
    m = copy.deepcopy(base)
    cfg = dict(P.DEFAULTS, learning_rate=1.5e-5, kl_from_start=True)
    if mode == "policy":
        cfg["value_coefficient"] = 0.0
    P.clipped_loss = value_only if mode == "value" else orig
    o = torch.optim.AdamW(m.parameters(), lr=1.5e-5, weight_decay=cfg["weight_decay"])
    o.load_state_dict(payload["optimizer_state"])
    t = time.time()
    rep = P.update(m, o, data, cfg, threads=8, device="cpu")
    print(json.dumps(dict(mode=mode, kl=rep["heldout_global_approximate_kl"],
                          delta_l2=rep["parameter_delta_l2"], seconds=round(time.time() - t),
                          **{k: round(v, 4) for k, v in rep["mean_metrics"].items()})), flush=True)
