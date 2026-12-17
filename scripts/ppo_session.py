"""One PPO session: run cycles until the time budget, then save state to resume.

A cycle: freeze the current policy as `.npz`; play `--games` sampled games
across `--workers` processes against the weighted opponent pool, recording
the learner's decisions; run one clipped-PPO pass (agents/tx/ppo.py); save.

State lives in `<output>/state/` and is complete after every cycle:
  ppo_state.json   cycle, learning rate, opponent pool and recent results
  model.pt         weights + optimizer state
  snapshots/*.npz  frozen opponents (snapshot 0 is the distilled model)
  history.jsonl    one line per cycle; evaluations too
  candidates/      checkpoints whose evaluation beat the distilled model

Start a chain from a distilled checkpoint (`--init`), or resume from the
newest `ppo_state.json` found under `--resume` (Kaggle: /kaggle/input, the
previous session's output). On a fresh start the learning rate is first
calibrated toward the held-out KL target, as upstream does.

Opponent weighting: see `allocate`. Mix v1 (runs 1-3, frozen 2026-11-24):
`self` gets a fixed 20% of games; every other opponent gets weight
0.2 + (1 - recent score), recent = mean over its last 3 cycles (0.5 when
unseen). Mix v2 (runs 4+, or --mix v2): self-play plus at most 4 snapshots
share 20%; the arena opponents split the rest by ladder prior x loss rate.
A frozen snapshot joins every `--snapshot-every` cycles. Not upstream: if the mean held-out KL of the last
3 cycles leaves [0.5x, 2x] the target, the LR is rescaled toward it (bounded
0.5x-2x per step), since a long chain cannot be recalibrated by hand.

Roles. `session` (default) runs whole cycles in one notebook. A cycle can
also be split across notebooks (scripts/ppo_chain.py --parallel): K
`collect` runs each play shard j of the cycle's game plan from the same state
and write `rollout/part{j}.npz` + `.json`; one `learn` run then finds the
state and all K parts under --resume, checks every part was played for this
cycle and this model.pt, merges them and does the same learning step.

    python -X utf8 scripts/ppo_session.py --init out/tx_model/model.pt \\
        --output out/ppo0 --max-hours 11
    python -X utf8 scripts/ppo_session.py --resume /kaggle/input --output out/ppo0
    python -X utf8 scripts/ppo_session.py --role collect --shard 0 --shards 4 \\
        --resume /kaggle/input --output out/ppo0
    python -X utf8 scripts/ppo_session.py --role learn --resume /kaggle/input --output out/ppo0
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "agents", "scripts"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

SELF_SHARE = 0.20
RECENT = 3
# Mix v2 (see allocate): runs 4+ and any state switched with --mix v2.
OWN_SHARE = 0.20      # live self-play + snapshots together
SNAP_KEEP = 4         # snapshots played per cycle
LOSS_FLOOR = 0.1      # an opponent we always beat still gets prior x 0.1
MIRROR_PRIOR = 4.0    # the hero deck's own BC teacher
# The hero deck, teacher and opponents come from scripts/run_config.py. A
# fresh start (--init) records the run's name and deck in ppo_state.json, and
# every later session, worker and eval reads them from there, so a chain needs
# --run only on its seed. A state without them is run 1's.


def base_pool(run) -> list[dict]:
    teacher = "v5s2" if run.name == "run1" else "teacher"
    return ([dict(name=teacher, kind="arena", spec=run.teacher_spec, deck=run.deck)]
            + [dict(name=n, kind="arena", spec=sp, deck=d) for n, sp, d, _ in run.opponents])


def run_of(state: dict) -> str:
    return state.get("run", "run1")


def repool(state: dict, name: str) -> None:
    """Train against run `name`'s opponents (same hero deck): the arena entries
    are rebuilt from run_config; self and the snapshots stay, and recent scores
    are kept for opponents still in the pool with the same spec. A chain passes
    it to every learner, so the pool follows run_config (population models
    appearing as they are frozen); a no-op when nothing changed."""
    import run_config
    run = run_config.get(name)
    if run.deck != state.get("deck", run.deck):
        raise SystemExit(f"--repool {name}: it plays {run.deck}, this chain {state['deck']}")
    own = [o for o in state["pool"] if o["kind"] == "self"]
    snaps = [o for o in state["pool"] if o["kind"] == "snapshot"]
    pool = own + base_pool(run) + snaps
    if state.get("run") == run.name and pool == state["pool"]:
        return
    old = {o["name"]: o.get("spec") for o in state["pool"]}
    # A changed spec under the same name (a population model refreshed in
    # place) is a new opponent: its old scores no longer apply.
    state["recent"] = {k: v for k, v in state["recent"].items()
                       if any(o["name"] == k and o.get("spec") == old.get(k) for o in pool)}
    print(f"repooled from {state.get('run')} to {run.name}: {len(pool)} opponents "
          f"({sorted(set(o['name'] for o in pool) - set(old))} new)", flush=True)
    state["pool"], state["run"] = pool, run.name


def deck_of(state: dict) -> str:
    return state.get("deck", "grimmsnarl")


# ---- rollout worker (separate process) --------------------------------------

# Share of rollout games that stand in for game 2 or 3 of a best-of-3, where the
# agent remembers the opponent's archetype from the first decision. A match
# always has a game 2 and goes to game 3 about half the time: (1 + 0.5) / 2.5.
# Only used by models whose contract reads the archetype.
PRIOR_SHARE = 0.6

def collect_part(job: dict) -> dict:
    """Play this worker's games; write packed rollout arrays to `job['out']`."""
    from ptcg.env import harness, sdk

    sdk.load()
    from arena import build_agent, resolve_deck
    from tx.deck import engine_tables, for_deck_module
    from tx.features import Encoder
    from tx.numpy_policy import NumpyTransformer
    from tx.ppo import Sampler, pack_episodes, play_batched

    cards, _ = engine_tables()
    if job.get("backend", "numpy") == "native":
        from tx.native import NativeTransformer as Policy
    else:
        Policy = NumpyTransformer
    learner = Policy(job["model"])
    enc = Encoder.for_contract(for_deck_module(job["deck"]), cards,
                               learner.header.get("contract") or {})
    if enc.contract_id != learner.header["contract_id"]:
        raise ValueError("learner model contract does not match this source tree")
    _, my_deck = resolve_deck(job["deck"])
    rng = np.random.default_rng(job["seed"])
    memory_for = None
    if enc.archetypes:
        from tx.archetype import ARCHETYPES, MatchMemory, archetype_of_deck, default_identifier
        if enc.archetypes != ARCHETYPES:
            raise ValueError("learner archetype list does not match tx.archetype.ARCHETYPES")
        ident = default_identifier()
        deck_arch: dict[str, int | None] = {}

        def memory_for(key: str, deck: list[int], known: bool):
            if key not in deck_arch:
                deck_arch[key] = archetype_of_deck(deck)
            return MatchMemory(ident, prior=deck_arch[key] if known else None)
    frozen: dict[str, NumpyTransformer] = {}
    pool = {o["name"]: o for o in job["pool"]}
    episodes: list[dict] = []
    results: dict[str, list[float]] = {}
    errors = 0
    concurrency = job.get("concurrency", 1)
    meta: dict[int, tuple] = {}

    def setups():
        # Built lazily, right before each game, so the RNG draws keep their
        # order. A setup failure (an agent that will not build) stops the worker.
        for g, (name, seat) in enumerate(job["games"]):
            meta[g] = (name, seat, *setup(name, seat))
            yield g

    def setup(name, seat):
        opp = pool[name]
        if name == "self" or opp["kind"] == "snapshot":
            opp_key, opp_deck = "self", list(my_deck)
        else:
            deck_name, opp_deck = resolve_deck(opp["deck"])
            opp_key = opp["deck"]
        known = bool(memory_for) and rng.random() < PRIOR_SHARE
        # Each side remembers the other's deck (both are in the same game of the match).
        mine = memory_for(opp_key, opp_deck, known) if memory_for else None
        theirs = memory_for("self", my_deck, known) if memory_for else None
        me = Sampler(learner, enc, my_deck, rng, job["temperature"], memory=mine)
        if name == "self":
            them = Sampler(learner, enc, my_deck, rng, job["temperature"], memory=theirs)
        elif opp["kind"] == "snapshot":
            if name not in frozen:
                frozen[name] = Policy(job["snapshot_dir"] + "/" + opp["file"], enc)
            them = Sampler(frozen[name], enc, my_deck, rng, job["temperature"], record=False,
                           memory=theirs)
        else:
            _, them = build_agent(opp["spec"], list(opp_deck), deck_name)
        d0, d1 = (list(my_deck), list(opp_deck)) if seat == 0 else (list(opp_deck), list(my_deck))
        a0, a1 = (me, them) if seat == 0 else (them, me)
        return me, them, a0, a1, d0, d1

    def played():
        """(g, winner or None, error) per game, sequentially or `concurrency` at a time."""
        if concurrency > 1:
            yield from play_batched(((g, *meta[g][4:]) for g in setups()), concurrency)
            return
        for g in setups():
            try:
                yield g, harness.play_game(*meta[g][4:]).winner, None
            except Exception as e:  # noqa: BLE001 -- one failed game must not sink the cycle
                yield g, None, e

    for g, winner, err in played():
        name, seat, me, them, *_ = meta.pop(g)
        if err is not None:
            errors += 1
            print(f"worker {job['worker']} game vs {name}: {type(err).__name__}: {err}", flush=True)
            continue
        learners = [(seat, me)] + ([(1 - seat, them)] if name == "self" else [])
        for s, agent in learners:
            if agent.decisions:
                reward = 0.0 if winner == 2 else (1.0 if winner == s else -1.0)
                episodes.append(dict(episode=job["episode_base"] + 2 * g + s, reward=reward,
                                     decisions=agent.decisions))
        if name != "self":
            results.setdefault(name, []).append(0.5 if winner == 2 else float(winner == seat))
    packed = pack_episodes(episodes)
    np.savez(job["out"], **packed)
    return dict(worker=job["worker"], games=len(job["games"]) - errors, errors=errors,
                episodes=len(episodes), decisions=int(len(packed["old_logp"])), results=results)


# ---- session ----------------------------------------------------------------

def _split(weights: dict[str, float], n: int) -> dict[str, int]:
    """n games in proportion to weights, rounded by largest remainder."""
    names = list(weights)
    w = np.asarray([weights[k] for k in names], dtype=float)
    raw = w / w.sum() * n
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[i] += 1
    return {k: int(c) for k, c in zip(names, counts)}


def _score(state: dict, name: str) -> float:
    recent = state["recent"].get(name, [])[-RECENT:]
    return float(np.mean(recent)) if recent else 0.5


def _priors(state: dict) -> dict[str, float]:
    """Mix v2 prior per opponent: the run's teacher-game weight (set from the
    ladder census), but 1 for rule bots, which are not ladder decks."""
    import run_config
    run = run_config.get(run_of(state))
    pri = {n: (1.0 if sp.startswith("rule:") else float(w)) for n, sp, _, w in run.opponents}
    pri["teacher"] = pri["v5s2"] = MIRROR_PRIOR
    return pri


def allocate(state: dict, games: int) -> dict[str, int]:
    """Games per opponent for this cycle.

    v1 (runs 1-3): `self` a fixed 20%, every other opponent (snapshots
    included) weight 0.2 + (1 - recent score). Snapshots pile up: by run 3's
    cycle 236, self + 24 snapshots took 68% of the games.

    v2 (state["mix"] == "v2"): our own policy gets OWN_SHARE in all, half live
    self-play and half split over at most SNAP_KEEP snapshots (the newest two
    and the hardest by recent score). The rest goes to the arena opponents by
    prior x (LOSS_FLOOR + 1 - recent score): ladder share times loss rate."""
    if state.get("mix") != "v2":
        others = [o for o in state["pool"] if o["name"] != "self"]
        rest = games - int(round(games * SELF_SHARE))
        alloc = _split({o["name"]: 0.2 + (1.0 - _score(state, o["name"])) for o in others}, rest)
        alloc["self"] = games - rest
        return alloc
    snaps = [o["name"] for o in state["pool"] if o["kind"] == "snapshot"]
    arena = [o["name"] for o in state["pool"] if o["kind"] == "arena"]
    keep = snaps[-2:]
    for name in sorted(snaps[:-2], key=lambda s: _score(state, s)):
        if len(keep) >= SNAP_KEEP:
            break
        keep.append(name)
    own = int(round(games * OWN_SHARE))
    n_snap = own // 2 if keep else 0
    pri = _priors(state)
    alloc = {name: 0 for name in snaps}
    alloc.update(_split({k: 1.0 for k in keep}, n_snap) if keep else {})
    alloc.update(_split({k: pri.get(k, 3.0) * (LOSS_FLOOR + 1.0 - _score(state, k))
                         for k in arena}, games - own))
    alloc["self"] = own - n_snap
    return alloc


def collect(state: dict, model_npz: Path, sdir: Path, games: int, workers: int,
            temperature: float, tmp: Path, shard: int = 0,
            shards: int = 1, concurrency: int = 1,
            backend: str = "numpy") -> tuple[dict, list[dict]]:
    """Play this shard's share of the cycle's games. The full plan (allocation
    and order) depends only on the state, so `shards` notebooks given the same
    state split one cycle between them with no overlap."""
    from tx.ppo import merge

    alloc = allocate(state, games)
    plan = [(name, (i % 2)) for name, n in alloc.items() for i in range(n)]
    rng = np.random.default_rng(1000 + state["cycle"])
    rng.shuffle(plan)
    plan = plan[shard::shards]
    if shard:
        rng = np.random.default_rng([1000 + state["cycle"], shard])
    jobs = []
    for w in range(workers):
        unit = shard * workers + w
        jobs.append(dict(worker=unit, games=plan[w::workers], model=str(model_npz),
                         deck=deck_of(state),
                         pool=state["pool"], snapshot_dir=str(sdir), temperature=temperature,
                         seed=int(rng.integers(2**31)), out=str(tmp / f"part{w}.npz"),
                         concurrency=concurrency, backend=backend,
                         episode_base=state["cycle"] * 100_000_000 + unit * 1_000_000))
    with get_context("spawn").Pool(workers) as pool:
        parts = pool.map(collect_part, jobs)
    data = merge([dict(np.load(j["out"])) for j in jobs])
    for j in jobs:
        Path(j["out"]).unlink()
    return data, parts


def load_model(path: Path):
    import torch

    from tx.model import ARCHITECTURE, ObservationTransformer

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["architecture"] != ARCHITECTURE:
        raise SystemExit("architecture mismatch")
    model = ObservationTransformer(payload["contract"]["width"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, payload


def _to_cpu(obj):
    """Copy every tensor in a nested optimizer state to the CPU (a GPU learner's
    checkpoint must load on the CPU collectors)."""
    if hasattr(obj, "cpu") and callable(obj.cpu):
        return obj.cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def save_state(out: Path, state: dict, model, optimizer, payload: dict) -> None:
    import torch

    sd = out / "state"
    tmp = sd / "model.pt.tmp"
    torch.save(dict({k: payload[k] for k in ("contract", "contract_id", "architecture", "profile",
                                             "profile_id", "teacher_model_md5")},
                    format="scio-tx-checkpoint-v1", stage="ppo", cycle=state["cycle"],
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    optimizer_state=_to_cpu(optimizer.state_dict())), tmp)
    tmp.replace(sd / "model.pt")
    (sd / "ppo_state.json").write_text(json.dumps(state, indent=1) + "\n")


def find_state(root: Path) -> Path | None:
    hits = sorted(root.rglob("ppo_state.json"),
                  key=lambda p: json.loads(p.read_text())["cycle"])
    return hits[-1].parent if hits else None


def find_checkpoint(root: Path) -> Path:
    import torch

    for p in sorted(root.rglob("model.pt")):
        if torch.load(p, map_location="cpu", weights_only=True).get("format") == "scio-tx-checkpoint-v1":
            return p
    raise SystemExit(f"no distilled checkpoint under {root}")


def evaluate(out: Path, model_npz: Path, distilled_npz: Path, cycle: int, workers: int,
             scale: float = 1.0, run: str = "run1") -> dict:
    """Greedy evaluation in `workers` parallel shards via scripts/tx_eval.py."""
    edir = out / "evals" / f"cycle{cycle:04d}"
    env = dict(os.environ, PTCG_RUN=run)
    procs = [subprocess.Popen(
        [sys.executable, "-X", "utf8", str(ROOT / "scripts/tx_eval.py"), "--model", str(model_npz),
         "--distilled", str(distilled_npz), "--shard", str(i), "--shards", str(workers),
         "--scale", str(scale),
         "--out", str(edir / f"s{i}")], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        env=env)
        for i in range(workers)]
    for p in procs:
        p.wait()
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/tx_eval.py"),
                        "--summarize", str(edir)], capture_output=True, text=True, env=env)
    print(r.stdout, flush=True)
    rows = json.loads((edir / "summary.json").read_text())
    return {row["opponent"]: row for row in rows}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rollouts(root: Path, state: dict, model_sha: str,
                  overlap: bool = False) -> tuple[dict, list[dict], float, Path | None]:
    """Merge every collector's part under `root`; refuse a mismatched or missing one.

    Normally every part must have been played by this state's model. With
    `overlap`, parts played one cycle earlier are also accepted (the chain
    collects cycle c+1's games while cycle c's learner runs); all parts must
    then share one model, and the returned path is the behaviour model they
    saved, for the audit. On-policy parts return None there."""
    from tx.ppo import merge

    metas = [json.loads(f.read_text()) for f in sorted(root.rglob("rollout/part*.json"))]
    if not metas:
        raise SystemExit(f"no rollout parts under {root}")
    shards = metas[0]["shards"]
    got = sorted(m["shard"] for m in metas)
    if got != list(range(shards)):
        raise SystemExit(f"rollout shards {got}, expected 0..{shards - 1}")
    behaviour = None
    lagged = overlap and state["calibrated"] and all(
        m["cycle"] == state["cycle"] - 1 for m in metas)
    for m in metas:
        if lagged:
            if m["model_sha"] != metas[0]["model_sha"] or not m.get("behaviour_sha"):
                raise SystemExit(f"lagged rollout shard {m['shard']} has another model "
                                 f"or no saved behaviour model")
        elif m["cycle"] != state["cycle"] or m["model_sha"] != model_sha:
            raise SystemExit(f"rollout shard {m['shard']} was played for cycle {m['cycle']} "
                             f"model {m['model_sha'][:12]}, state is cycle {state['cycle']} "
                             f"model {model_sha[:12]}")
    if lagged:
        behaviour = next(root.rglob("rollout/behaviour.npz"))
        if file_sha(behaviour) != metas[0]["behaviour_sha"]:
            raise SystemExit("saved behaviour model does not match its rollout metadata")
    data = merge([dict(np.load(f)) for f in sorted(root.rglob("rollout/part*.npz"))])
    parts = [p for m in metas for p in m["parts"]]
    return data, parts, max(m["seconds"] for m in metas), behaviour


def behaviour_model(path: Path, device: str):
    """The torch model for an exported `.npz` (the policy that played lagged rollouts)."""
    import torch

    from tx.model import ObservationTransformer

    with np.load(path, allow_pickle=False) as z:
        tensors = {k: torch.from_numpy(z[k].astype(np.float32)) for k in z.files
                   if k != "__header__"}
    m = ObservationTransformer()
    m.load_state_dict(tensors, strict=True)
    return m.to(device).eval()


def step(a, state: dict, model, optimizer, payload: dict, config: dict, data: dict,
         parts: list[dict], t_collect: float, out: Path, history,
         behaviour: Path | None = None) -> bool:
    """One cycle's learning half: audit, (calibrate or) update, snapshot,
    evaluate, save. Returns False when the cycle only calibrated the LR.
    `behaviour`: the model that played lagged rollouts (audited against it,
    and the update's KL is then measured from the update's start)."""
    import torch

    from tx.ppo import audit_behavior, export_npz, update

    sd = out / "state"
    snap_dir = sd / "snapshots"
    live = out / "tmp" / "live.npz"
    live.parent.mkdir(parents=True, exist_ok=True)
    c0 = time.time()
    auditor = behaviour_model(behaviour, a.device) if behaviour is not None else model
    audit = audit_behavior(auditor, data, config["temperature"], sample=2000, seed=state["cycle"],
                           device=a.device)
    if behaviour is not None:
        del auditor
        config = dict(config, kl_from_start=True)
    if max(audit["max_abs_errors"].values()) > 1e-3:
        raise SystemExit(f"behaviour audit failed: {audit}")
    if not state["calibrated"]:
        trials = []
        for rate in a.rates:
            m = copy.deepcopy(model)
            o = torch.optim.AdamW(m.parameters(), lr=rate, weight_decay=config["weight_decay"])
            if "optimizer_state" in payload:
                o.load_state_dict(optimizer.state_dict())
            rep = update(m, o, data, dict(config, learning_rate=rate), a.threads, a.device)
            trials.append(dict(learning_rate=rate, kl=rep["heldout_global_approximate_kl"]))
            print(json.dumps(dict(calibration=trials[-1])), flush=True)
        best = min(trials, key=lambda t: abs(t["kl"] - config["kl_target"]))
        state.update(learning_rate=best["learning_rate"], calibrated=True)
        history.write(json.dumps(dict(cycle=state["cycle"], calibration=trials,
                                      selected=best)) + "\n")
        history.flush()
        # Upstream: trial weights are never deployed; the next cycle
        # collects a fresh rollout at the selected rate.
        save_state(out, state, model, optimizer, payload)
        return False
    rep = update(model, optimizer, data, dict(config, learning_rate=state["learning_rate"]),
                 a.threads, a.device)
    state["cycle"] += 1
    for part in parts:
        for name, rs in part["results"].items():
            state["recent"].setdefault(name, []).append(float(np.mean(rs)))
            state["recent"][name] = state["recent"][name][-RECENT:]
    kls = [rep["heldout_global_approximate_kl"]] + state.get("recent_kl", [])
    state["recent_kl"] = kls[:3]
    if len(state["recent_kl"]) == 3:
        mean_kl = float(np.mean(state["recent_kl"]))
        if not 0.5 * config["kl_target"] <= mean_kl <= 2 * config["kl_target"]:
            factor = float(np.clip(config["kl_target"] / max(mean_kl, 1e-9), 0.5, 2.0))
            state["learning_rate"] *= factor
            state["recent_kl"] = []
            print(f"LR rescaled x{factor:.2f} -> {state['learning_rate']:.2e}", flush=True)
    line = dict(cycle=state["cycle"], device=a.device, seconds_collect=round(t_collect),
                rollout_lag=int(behaviour is not None),
                seconds_learn=round(time.time() - c0),
                games=sum(p["games"] for p in parts), errors=sum(p["errors"] for p in parts),
                decisions=int(len(data["old_logp"])), audit=audit["max_abs_errors"],
                scores={n: round(float(np.mean(v)), 3) for n, v in state["recent"].items()},
                allocation=allocate(state, a.games), **{k: rep[k] for k in (
                    "heldout_global_approximate_kl", "learning_rate", "parameter_delta_l2",
                    "mean_metrics")})
    from tx.ppo import DEFAULTS
    changed = {k: config[k] for k in ("gae_lambda", "entropy_coefficient", "updates", "batch_size")
               if config[k] != DEFAULTS[k]}
    if changed:
        line["overrides"] = changed
    if state["cycle"] % a.snapshot_every == 0:
        name = f"snap{state['cycle']:04d}"
        export_npz(model, dict(payload, stage="ppo", cycle=state["cycle"]),
                   snap_dir / f"{name}.npz")
        state["pool"].append(dict(name=name, kind="snapshot", file=f"{name}.npz"))
        line["snapshot"] = name
    save_state(out, state, model, optimizer, payload)
    if state["cycle"] % a.eval_every == 0 and a.no_eval:
        # A GPU learner skips the CPU-bound games; the checkpoint is kept for
        # an evaluation elsewhere (the common arena).
        ckpt = sd / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        export_npz(model, dict(payload, stage="ppo", cycle=state["cycle"]),
                   ckpt / f"cycle{state['cycle']:04d}.npz")
        line["checkpoint"] = True
    elif state["cycle"] % a.eval_every == 0:
        export_npz(model, dict(payload, stage="ppo", cycle=state["cycle"]), live)
        ev = evaluate(out, live, snap_dir / "snap0000.npz", state["cycle"], a.workers,
                      run=run_of(state), scale=a.eval_scale)
        line["eval"] = {k: dict(score=round(v["score"], 3), lo=round(v["lo"], 3),
                                games=v["games"]) for k, v in ev.items()}
        d = ev.get("distilled")
        if d and d["lo"] > 0.5:
            cand = sd / "candidates"
            cand.mkdir(exist_ok=True)
            shutil.copy(live, cand / f"cycle{state['cycle']:04d}.npz")
            line["candidate"] = True
    line["seconds_total"] = round(time.time() - c0 + t_collect)
    history.write(json.dumps(line) + "\n")
    history.flush()
    print(json.dumps({k: v for k, v in line.items() if k not in ("allocation", "mean_metrics")}),
          flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["session", "collect", "learn"], default="session",
                    help="session: collect and learn in a loop (one notebook); collect: play "
                         "shard --shard of --shards of one cycle's games; learn: merge the "
                         "collectors' rollouts found under --resume and run one update")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--init", type=Path, help="distilled model.pt, or a dir to search")
    ap.add_argument("--run", default=None,
                    help="run_config entry for a fresh start (default: PTCG_RUN or run1); "
                         "a resumed chain keeps the run in its state")
    ap.add_argument("--resume", type=Path, help="dir to search for a previous session's state")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--max-cycles", type=int, default=10_000)
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policy-backend", choices=("native", "numpy"), default="native",
                    help="collectors' Transformer forward pass: tx.native (C++, built on "
                         "first use with g++) or NumPy")
    ap.add_argument("--concurrency", type=int, default=6,
                    help="games each worker plays at once, encoding them together "
                         "(1 = one at a time through the harness). 120 games on one "
                         "worker: 80 s at 1, 62-63 s at 3-10, 60 s at 16")
    ap.add_argument("--threads", type=int, default=4, help="torch threads for the update")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="device for the PPO update (learner and session roles)")
    ap.add_argument("--no-eval", action="store_true",
                    help="at evaluation cycles save state/checkpoints/cycleNNNN.npz instead "
                         "of playing the evaluation (GPU learners)")
    ap.add_argument("--overlap", action="store_true",
                    help="learn: also accept rollouts played one cycle earlier (an overlapped "
                         "chain); they are audited against the model that played them")
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--repool", metavar="RUN",
                    help="resumed chain: switch to run RUN's opponent pool (same deck); "
                         "keeps self, snapshots and their scores")
    ap.add_argument("--mix", choices=("v1", "v2"),
                    help="opponent mix (see allocate); recorded in the state. "
                         "Default: v2 for a fresh run 4+, else what the state has")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-scale", type=float, default=1.0,
                    help="scale evaluation match counts (smoke tests)")
    ap.add_argument("--rates", type=float, nargs="+", default=[1.5e-5, 3e-5, 6e-5, 1.2e-4],
                    help="learning rates tried by the first-cycle calibration")
    ap.add_argument("--updates", type=int, help="override PPO updates per cycle (smoke tests)")
    ap.add_argument("--batch-size", type=int, help="override PPO batch size (smoke tests)")
    ap.add_argument("--gae-lambda", type=float,
                    help="override GAE lambda (default 0.99; p103: 0.8 cut policy-gradient noise ~7x)")
    ap.add_argument("--entropy-coefficient", type=float,
                    help="override the entropy bonus (default 0.01)")
    a = ap.parse_args()

    import torch

    from tx.ppo import DEFAULTS, export_npz

    t0 = time.time()
    out = a.output
    sd = out / "state"
    snap_dir = sd / "snapshots"
    prev = find_state(a.resume) if a.resume and a.resume.exists() else None

    if a.role == "collect":
        # Read the state in place (inputs are read-only); write only rollout/.
        if prev is None:
            raise SystemExit(f"no state under {a.resume}")
        state = json.loads((prev / "ppo_state.json").read_text())
        model, payload = load_model(prev / "model.pt")
        tmp = out / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        live = tmp / "live.npz"
        export_npz(model, dict(payload, stage="ppo", cycle=state["cycle"]), live)
        config = dict(DEFAULTS)
        data, parts = collect(state, live, prev / "snapshots", a.games, a.workers,
                              config["temperature"], tmp, a.shard, a.shards, a.concurrency,
                              a.policy_backend)
        rd = out / "rollout"
        rd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rd / f"part{a.shard}.npz", **data)
        # The exact weights that played, so a learner one cycle ahead (an
        # overlapped chain) can audit these rollouts against them.
        shutil.copy(live, rd / "behaviour.npz")
        meta = dict(cycle=state["cycle"], shard=a.shard, shards=a.shards,
                    model_sha=file_sha(prev / "model.pt"), parts=parts,
                    behaviour_sha=file_sha(rd / "behaviour.npz"),
                    seconds=round(time.time() - t0),
                    games=sum(p["games"] for p in parts),
                    decisions=int(len(data["old_logp"])))
        (rd / f"part{a.shard}.json").write_text(json.dumps(meta) + "\n")
        shutil.rmtree(tmp, ignore_errors=True)
        print(json.dumps({k: v for k, v in meta.items() if k != "parts"}), flush=True)
        return 0

    if prev is not None:
        model_sha = file_sha(prev / "model.pt")
        shutil.copytree(prev, sd, dirs_exist_ok=True)
        state = json.loads((sd / "ppo_state.json").read_text())
        model, payload = load_model(sd / "model.pt")
        print(f"resumed at cycle {state['cycle']} from {prev}", flush=True)
    else:
        if a.role == "learn":
            raise SystemExit(f"no state under {a.resume}")
        if a.init is None:
            raise SystemExit("no previous state found; pass --init")
        init = a.init if a.init.suffix == ".pt" else find_checkpoint(a.init)
        model, payload = load_model(init)
        snap_dir.mkdir(parents=True, exist_ok=True)
        export_npz(model, payload, snap_dir / "snap0000.npz")
        import run_config
        run = run_config.get(a.run)
        if payload["profile"]["name"] != run.deck:
            raise SystemExit(f"{init} was distilled for {payload['profile']['name']}, "
                             f"but run {run.name} plays {run.deck}")
        state = dict(cycle=0, learning_rate=None, calibrated=False, recent={},
                     run=run.name, deck=run.deck,
                     mix="v1" if run.name in ("run1", "run2", "run3") else "v2",
                     pool=[dict(name="self", kind="self")] + base_pool(run)
                     + [dict(name="snap0000", kind="snapshot", file="snap0000.npz")],
                     init_checkpoint=str(init))
        (sd / "history.jsonl").touch()
        print(f"fresh start from {init}", flush=True)
    if a.mix:
        # Saved with this cycle's state, so the next cycle's collectors use it.
        state["mix"] = a.mix
    if a.repool and prev is not None:
        repool(state, a.repool)
    config = dict(DEFAULTS)
    if a.updates:
        config["updates"] = a.updates
    if a.batch_size:
        config["batch_size"] = a.batch_size
    if a.gae_lambda is not None:
        config["gae_lambda"] = a.gae_lambda
    if a.entropy_coefficient is not None:
        config["entropy_coefficient"] = a.entropy_coefficient
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no GPU is visible")
    model.to(a.device)
    if a.device == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}", flush=True)
    # Built after the move so its state lives on the device too
    # (load_state_dict casts the saved state to the parameters' device).
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    if "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    if prev is None:
        save_state(out, state, model, optimizer, payload)  # a 0-cycle run seeds a chain
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    history = (sd / "history.jsonl").open("a")

    if a.role == "learn":
        data, parts, t_collect, behaviour = load_rollouts(a.resume, state, model_sha, a.overlap)
        step(a, state, model, optimizer, payload, config, data, parts, t_collect, out, history,
             behaviour)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"learn done: cycle {state['cycle']}, {(time.time() - t0) / 60:.1f} min",
              flush=True)
        return 0

    live = tmp / "live.npz"
    last_cycle_s = None
    done_here = 0
    while done_here < a.max_cycles:
        elapsed = time.time() - t0
        need = (last_cycle_s or 3600) * 1.25
        if elapsed + need > a.max_hours * 3600:
            print(f"stopping: {elapsed / 3600:.2f} h used, next cycle needs ~{need / 3600:.2f} h",
                  flush=True)
            break
        c0 = time.time()
        export_npz(model, dict(payload, stage="ppo", cycle=state["cycle"]), live)
        data, parts = collect(state, live, snap_dir, a.games, a.workers,
                              config["temperature"], tmp, concurrency=a.concurrency,
                              backend=a.policy_backend)
        t_collect = time.time() - c0
        updated = step(a, state, model, optimizer, payload, config, data, parts, t_collect,
                       out, history)
        del data
        last_cycle_s = time.time() - c0
        done_here += int(updated)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"session done: cycle {state['cycle']}, {done_here} cycles this session, "
          f"{(time.time() - t0) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
