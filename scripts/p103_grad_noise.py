"""p103: gradient agreement between two disjoint halves of one real PPO rollout.

    python scripts/p103_grad_noise.py ROLL OUT [threads] [gae_lambda]

ROLL holds colJ/out/ppo0/rollout/partJ.{npz,json} + behaviour.npz (the 4
collector kernels' outputs). Report: scripts/p103_grad_noise_report.py OUT.
Dec 17, Dragapult cycle 279: policy cos .10 at 131k decisions, .06 at 276k;
value cos ~.75-.78; lambda 0.8 lifts policy cos at 65k from .045 to .245.

For each half (parts 0-1 vs 2-3: disjoint games) accumulate the PPO gradient
at the behaviour policy (ratio = 1) over random decisions, and snapshot the
running mean gradient at several sizes. Policy (policy + entropy) and value
(value + distribution) gradients are kept apart. Diagnosis only.
"""
import sys, time, json
from pathlib import Path
import numpy as np
ROOT = Path.home() / "Kaggle/pokemon-tcg-agent"
for sub in ("src", "agents", "scripts"):
    sys.path.insert(0, str(ROOT / sub))
import torch
import torch.nn.functional as F
from tx.ppo import DEFAULTS, merge, compute_gae, joint_stats, batch, clipped_loss, distribution_targets
from ppo_session import behaviour_model

R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 8)
cfg = dict(DEFAULTS)
if len(sys.argv) > 4:
    cfg["gae_lambda"] = float(sys.argv[4])
SIZES = [1024, 4096, 16384, 65536, 131072]
model = behaviour_model(R / "col0/out/ppo0/rollout/behaviour.npz", "cpu")
model.float().train()
params = [p for p in model.parameters() if p.requires_grad]

def flat():
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])

timing = {}
for half, parts in (("A", (0, 1)), ("B", (2, 3))):
    data = merge([dict(np.load(R / f"col{j}/out/ppo0/rollout/part{j}.npz")) for j in parts])
    adv, ret = compute_gae(data["old_value"], data["reward"], data["done"], data["episode"],
                           data["step"], cfg["gamma"], cfg["gae_lambda"])
    adv = (adv - adv.mean()) / adv.std()
    n = len(adv)
    longest = np.maximum.reduceat(data["size"], data["d_ptr"][:-1])
    order = np.random.default_rng(7).permutation(n)
    sums = {"pol": torch.zeros(sum(p.numel() for p in params)), "val": None}
    sums["val"] = torch.zeros_like(sums["pol"])
    done = 0; t0 = time.time(); tf = tb = 0.0
    targets = sorted(set([s for s in SIZES if s < n] + [n]))
    for start in range(0, n, 1024):
        idx = order[start:start + 1024]
        idx = idx[np.argsort(longest[idx], kind="stable")]
        for c in range(0, len(idx), 128):
            rows = idx[c:c + 128]
            a = time.time()
            *stats, vlog = joint_stats(model, batch(data, rows, "cpu"), 1.0, distribution=True)
            ten = [torch.as_tensor(x[rows], dtype=torch.float32) for x in
                   (data["old_logp"], data["old_value"], adv, ret)]
            _, m = clipped_loss(*stats, *ten, cfg)
            dist = -(distribution_targets(ten[-1]) * F.log_softmax(vlog, -1)).sum(-1).mean()
            lp = (m["policy_loss"] - cfg["entropy_coefficient"] * m["entropy"]) * len(rows)
            lv = cfg["value_coefficient"] * (m["value_loss"] + dist) * len(rows)
            tf += time.time() - a; a = time.time()
            for p in params: p.grad = None
            lp.backward(retain_graph=True); sums["pol"] += flat()
            for p in params: p.grad = None
            lv.backward(); sums["val"] += flat()
            tb += time.time() - a
        done += len(idx)
        for s in targets:
            if done >= s and not (OUT / f"{half}_{s}.pt").exists():
                torch.save({k: v / done for k, v in sums.items()} | {"n": done}, OUT / f"{half}_{s}.pt")
                print(half, s, f"{time.time() - t0:.0f}s", flush=True)
    timing[half] = dict(decisions=n, games=int(len(np.unique(data["episode"]))), forward_s=tf, backward_s=tb)
    print(json.dumps(timing[half]), flush=True)
    (OUT / f"{half}_n.txt").write_text(str(n))
    del data
json.dump(timing, open(OUT / "timing.json", "w"))
