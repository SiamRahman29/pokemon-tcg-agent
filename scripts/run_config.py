"""One definition per pipeline run: the hero deck, its BC teacher, and the opponent pool.

`teacher_games.py`, `tx_eval.py` and `ppo_session.py` used to keep their own
hand-copied pool and a hard-coded `grimmsnarl`. They now read the run named by
`--run` (or the PTCG_RUN environment variable), so a new run is a new entry here
and run 1 stays reproducible.

    PTCG_RUN=run2 python -X utf8 scripts/teacher_games.py --mix wide ...

An opponent is (name, arena spec, deck module, weight). `weight` is the number
of games per teacher-game cycle (`--mix wide`); the PPO pool and the eval play
every opponent regardless and use their own weighting.
"""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field

# The 8 rule bots that run cleanly on the Playground engine (run 1's pool).
RULE_BOTS = [
    ("v10", "rule:v10,noS", "lucario_v10"),
    ("crustle", "rule:crustle", "crustle_v1"),
    ("alakazam", "rule:alakazam5", "alakazam5"),
    ("archaludon", "rule:archaludon", "archaludon_ex"),
    ("dragapult", "rule:dragapult", "dragapult_ex"),
    ("iono", "rule:iono", "iono"),
    ("abomasnow", "rule:abomasnow", "mega_abomasnow_ex"),
    ("lucario", "rule:lucario", "mega_lucario_ex"),
]

# Run 1 shipped the BC agent with three of its rules off; `wall` stayed on.
RULES_OFF = "noChip,noSpread,noSrc"
# Run 2 plays the net alone: every rule that is on by default is off.
PURE_NET = "noChip,noSpread,noSrc,noWall"


@dataclass(frozen=True)
class Run:
    name: str
    deck: str                   # hero deck module in decks/
    teacher_net: str            # BC net that plays the hero deck in teacher games
    teacher_flags: str
    opponents: list[tuple[str, str, str, int]] = field(default_factory=list)
    mirror_weight: int = 8      # mirror games per teacher-game cycle
    tag: str = ""               # teacher's archive name; default teacher_<run>

    @property
    def teacher_tag(self) -> str:
        return self.tag or f"teacher_{self.name}"

    @property
    def teacher_spec(self) -> str:
        return f"bc:{self.teacher_tag},net={self.teacher_net},{self.teacher_flags}"


def _run1() -> Run:
    return Run(name="run1", deck="grimmsnarl", teacher_net="out/policy_v5_s2.npz",
               teacher_flags=RULES_OFF, tag="v5s2_grimmsnarl",
               opponents=[(n, s, d, 3) for n, s, d in RULE_BOTS])


# Run 2 (2026-12-04): Teal Mask Ogerpon ex. The meta decks are the strongest
# proven lists of the census's top five non-Ogerpon archetypes (Nov 20 - Dec 3,
# `census_decklist.py --pick best`), piloted by the all-seats BC net. Their
# teacher-game weights split 24 games of a 64-game cycle by last-7-days share
# (Dragapult 33%, Excadrill 21%, Lucario 9%, Alakazam 6%, Lopunny 4%); the rule
# bots keep 3 each; the mirror is 16 = 25%, as in run 1.
PILOT_NET = "out/policy_pg_all.npz"
META = [
    ("meta_dragapult", "dragapult_pg", 11),
    ("meta_excadrill", "mega_excadrill_pg", 7),
    ("meta_lucario", "mega_lucario_pg", 3),
    ("meta_alakazam", "alakazam_pg", 2),
    ("meta_lopunny", "mega_lopunny_pg", 1),
]


def _run2() -> Run:
    # The teacher net is whichever BC net wins the Step 5 arena on Ogerpon;
    # PTCG_TEACHER_NET overrides it for that arena and for reruns.
    teacher = os.environ.get("PTCG_TEACHER_NET", "out/policy_pg_teacher.npz")
    meta = [(n, f"bc:{n},net={PILOT_NET},{PURE_NET}", d, w) for n, d, w in META]
    return Run(name="run2", deck="teal_mask_ogerpon_pg", teacher_net=teacher,
               teacher_flags=PURE_NET,
               opponents=[(n, s, d, 3) for n, s, d in RULE_BOTS] + meta,
               mirror_weight=16)


# Run 3 (2026-12-12): Dragapult ex, the census list (`dragapult_pg`). The PPO
# pool adds our two strongest models on other decks, PPO-trained Ogerpon (run 2
# c60) and Grimmsnarl (run 1 c60), and a BC Ogerpon pilot on the Ogerpon-only
# net. Teacher-game weights follow the last week of the census (Dragapult is
# the mirror; Ogerpon 25%, Excadrill 17%, Lucario 14%, Alakazam 8%, Lopunny 6%).
# The hero's contract reads the opponent's archetype (tx.archetype).
OGER_NET = "out/policy_pg_oger.npz"
META3 = [
    ("meta_excadrill", f"bc:meta_excadrill,net={PILOT_NET},{PURE_NET}", "mega_excadrill_pg", 6),
    ("meta_ogerpon", f"bc:meta_ogerpon,net={OGER_NET},{PURE_NET}", "teal_mask_ogerpon_pg", 6),
    ("meta_lucario", f"bc:meta_lucario,net={PILOT_NET},{PURE_NET}", "mega_lucario_pg", 4),
    ("meta_alakazam", f"bc:meta_alakazam,net={PILOT_NET},{PURE_NET}", "alakazam_pg", 2),
    ("meta_lopunny", f"bc:meta_lopunny,net={PILOT_NET},{PURE_NET}", "mega_lopunny_pg", 2),
    ("tx_ogerpon", "tx:out/arena_models/run2_c0060.npz", "teal_mask_ogerpon_pg", 4),
    ("tx_grimmsnarl", "tx:out/arena_models/run1_c0060.npz", "grimmsnarl", 2),
]


def _run3() -> Run:
    teacher = os.environ.get("PTCG_TEACHER_NET", "out/policy_pg_draga.npz")
    return Run(name="run3", deck="dragapult_pg", teacher_net=teacher,
               teacher_flags=PURE_NET,
               opponents=[(n, s, d, 3) for n, s, d in RULE_BOTS] + META3,
               mirror_weight=16)


# Runs 4 and 5 (2026-12-15): strong Lucario and Excadrill agents, to play in the
# arena and the PPO pool as real ladder opponents (the meta_* pilots above are
# the all-decks BC net, no PPO). Each hero's teacher is a BC net trained only on
# that deck's top players (`bc-luca-v1`, `bc-exca-v1`, the bc-draga-v1 recipe).
# The other meta decks get their deck-specific BC net where one exists, and the
# pool adds our Dragapult (run 3 c220) beside the run-1 and run-2 models.
LUCA_NET = "out/policy_pg_luca.npz"
EXCA_NET = "out/policy_pg_exca.npz"
DRAGA_NET = "out/policy_pg_draga.npz"


def _meta45() -> dict[str, tuple[str, str, str, int]]:
    return {o[0]: o for o in [
        ("meta_dragapult", f"bc:meta_dragapult,net={DRAGA_NET},{PURE_NET}", "dragapult_pg", 4),
        ("meta_excadrill", f"bc:meta_excadrill,net={EXCA_NET},{PURE_NET}", "mega_excadrill_pg", 6),
        ("meta_ogerpon", f"bc:meta_ogerpon,net={OGER_NET},{PURE_NET}", "teal_mask_ogerpon_pg", 6),
        ("meta_lucario", f"bc:meta_lucario,net={LUCA_NET},{PURE_NET}", "mega_lucario_pg", 4),
        ("meta_alakazam", f"bc:meta_alakazam,net={PILOT_NET},{PURE_NET}", "alakazam_pg", 2),
        ("meta_lopunny", f"bc:meta_lopunny,net={PILOT_NET},{PURE_NET}", "mega_lopunny_pg", 2),
        ("tx_dragapult", "tx:out/arena_models/run3_c0220.npz", "dragapult_pg", 6),
        ("tx_ogerpon", "tx:out/arena_models/run2_c0060.npz", "teal_mask_ogerpon_pg", 4),
        ("tx_grimmsnarl", "tx:out/arena_models/run1_c0060.npz", "grimmsnarl", 2),
    ]}


def _hero_run(name: str, deck: str, env_net: str, net: str, mirror: str) -> Run:
    # The mirror is the teacher itself (mirror_weight), so the hero deck's own
    # BC pilot is left out of the opponent list.
    meta = [o for k, o in _meta45().items() if k != mirror]
    return Run(name=name, deck=deck, teacher_net=os.environ.get(env_net, net),
               teacher_flags=PURE_NET,
               opponents=[(n, s, d, 3) for n, s, d in RULE_BOTS] + meta,
               mirror_weight=16)


# Runs 4-5 were seeded on the _meta45 pool; from the population turns on
# (2026-12-15) they train on the Dec 15 pool like the rest (via --repool).
def _run4() -> Run:
    return _hero_run_dec15("run4", "mega_lucario_pg", LUCA_NET)


def _run5() -> Run:
    return _hero_run_dec15("run5", "mega_excadrill_pg", EXCA_NET)


# Runs 6 and 7 (2026-12-15): Hydrapple and Banette, the rising decks of the
# Dec 8-14 census (Hydrapple 22% of the 1400+ band, winning 56.5%; Banette
# 3% -> 7%). Lists: `census_decklist.py --pick best` over Dec 8-14. Teachers
# are BC nets on the Dec 4-14 corpus (`pds-pg-v2`); the earlier corpus ends
# Dec 3, before either deck was played. Weights follow the Dec 8-14 shares:
# Lucario 29, Dragapult 22, Ogerpon 22, Alakazam 6, Excadrill 6 (falling),
# Banette 5, Hydrapple 5 (rising), Lopunny 2.
HYDRA_NET = "out/policy_pg_hydra.npz"
BANETTE_NET = "out/policy_pg_banette.npz"


# The population (2026-12-15, user: build every opponent deck up first, PPO in
# turns). scripts/population.py freezes each deck's checkpoint at the end of its
# turn as out/arena_models/pop_<tag>.npz and repacks; the entry appears in every
# pool once the file exists (here and in the code dataset), and its deck's BC
# pilot drops to half weight. Chains pick changes up through --repool.
# Dragapult joins from round 2 (run 9, user 2026-12-16: the decks strengthen
# each other); its frozen turn replaces run 3's c220 as tx_dragapult.
POP = {"lucario": "mega_lucario_pg", "excadrill": "mega_excadrill_pg",
       "hydrapple": "hydrapple_pg", "banette": "banette_pg", "ogerpon": "teal_mask_ogerpon_pg",
       "dragapult": "dragapult_pg", "crustle": "crustle_kanga"}
POP_WEIGHT = {"lucario": 6, "excadrill": 2, "hydrapple": 4, "banette": 3, "ogerpon": 4,
              "dragapult": 6, "crustle": 4}
_ROOT = Path(__file__).resolve().parents[1]


def _meta_dec15() -> dict[str, tuple[str, str, str, int]]:
    m = _meta45()
    reweight = {"meta_lucario": 6, "meta_dragapult": 4, "tx_dragapult": 6, "meta_ogerpon": 4,
                "tx_ogerpon": 4, "meta_alakazam": 2, "meta_excadrill": 2, "meta_lopunny": 1,
                "tx_grimmsnarl": 1}
    m = {k: (n, s, d, reweight.get(k, w)) for k, (n, s, d, w) in m.items()}
    # The new decks' BC pilots join once their nets exist (bc-hydra-v1 and
    # bc-banette-v1 are trained after this pool goes live).
    # Crustle (user, 2026-12-18): ~10% of the opponents our submissions meet at
    # ~680, and we win ~40% of those games, but it is almost absent from the top
    # census. The all-seats BC pilot on the Crustle + Mega Kangaskhan ex list
    # scores .58/.56 against Dragapult/Lucario r1, the ladder players' level
    # (out/arena/crustle_test); the public Crustle bot scores .47-.53.
    for name, net, deck, w in (("meta_hydrapple", HYDRA_NET, "hydrapple_pg", 4),
                               ("meta_banette", BANETTE_NET, "banette_pg", 3),
                               ("meta_crustle", PILOT_NET, "crustle_kanga", 4)):
        if (_ROOT / net).exists():
            m[name] = (name, f"bc:{name},net={net},{PURE_NET}", deck, w)
    for tag, deck in POP.items():
        path = f"out/arena_models/pop_{tag}.npz"
        if not (_ROOT / path).exists():
            continue
        m[f"tx_{tag}"] = (f"tx_{tag}", f"tx:{path}", deck, POP_WEIGHT[tag])
        # The deck's previous frozen version stays at half weight (user,
        # 2026-12-17), so a deck cannot forget how to beat an older version
        # while chasing the newest one (version cycling).
        prev = f"out/arena_models/pop_{tag}_prev.npz"
        if (_ROOT / prev).exists():
            m[f"tx_{tag}_prev"] = (f"tx_{tag}_prev", f"tx:{prev}", deck,
                                   max(1, POP_WEIGHT[tag] // 2))
        bc = f"meta_{tag}"
        if bc in m:
            n, s, d, w = m[bc]
            m[bc] = (n, s, d, max(1, w // 2))
    return m


def _hero_run_dec15(name: str, deck: str, net: str) -> Run:
    # Every opponent on the hero's own deck leaves the list: the mirror is the
    # teacher (mirror_weight), self-play and the chain's own snapshots.
    # The rule bots left these pools on 2026-12-17 (user). Crustle, Abomasnow,
    # Archaludon and Iono are under 2.3% of the Dec 8-14 ladder each, and the
    # Lucario, Dragapult and Alakazam bots play decks our models and BC pilots
    # cover better (Dragapult c241-280: .57-.73 against those bots, .35-.40
    # against tx_lucario). They took ~11% of Dragapult's games; the mix gives
    # those games to the remaining opponents by ladder share x loss rate.
    meta = [o for o in _meta_dec15().values() if o[2] != deck]
    return Run(name=name, deck=deck, teacher_net=os.environ.get("PTCG_TEACHER_NET", net),
               teacher_flags=PURE_NET, opponents=meta, mirror_weight=16)


def _run6() -> Run:
    return _hero_run_dec15("run6", "hydrapple_pg", HYDRA_NET)


def _run7() -> Run:
    return _hero_run_dec15("run7", "banette_pg", BANETTE_NET)


# Run 8 (2026-12-15): the Ogerpon refresh. Run 2's chain (cycle 60, trained
# against rule bots and the all-decks BC pilots) resumes with
# `ppo_session.py --repool run8 --mix v2` against the Dec 15 pool. Its own BC
# pilot and run 2's model (the chain's own past) leave the opponent list.
def _run8() -> Run:
    return _hero_run_dec15("run8", "teal_mask_ogerpon_pg", "out/policy_pg_teacher.npz")


# Run 9 (2026-12-16): Dragapult in the population turns from round 2. Run 3's
# chain (cycle 236, plateaued against the Dec 4 pool) resumes with
# `--repool run9 --mix v2` against the population; the mirror stays its BC
# teacher, and its own past (run 3 c220) leaves the opponent list.
def _run9() -> Run:
    return _hero_run_dec15("run9", "dragapult_pg", DRAGA_NET)


# The fixed panel (user, 2026-12-17): Dragapult checkpoints are scored against
# opponents that never change, weighted by ladder share (census Dec 8-14), so
# version cycling shows as a pool score that rises while the panel score does
# not. Members: each deck's round-1 model (copied to panel_<tag>_r1.npz when
# it froze), run 3's c220 for the mirror, and BC pilots for the decks with no
# model of ours. ckpt_eval prints the weighted score.
PANEL_WEIGHT = {"lucario": 29, "dragapult": 22, "ogerpon": 22, "alakazam": 6, "excadrill": 6,
                "banette": 5, "hydrapple": 5, "lopunny": 2}


def _panel9() -> Run:
    W = PANEL_WEIGHT
    opp = [("p_dragapult", "tx:out/arena_models/run3_c0220.npz", "dragapult_pg", W["dragapult"]),
           ("p_alakazam", f"bc:meta_alakazam,net={PILOT_NET},{PURE_NET}", "alakazam_pg",
            W["alakazam"]),
           ("p_lopunny", f"bc:meta_lopunny,net={PILOT_NET},{PURE_NET}", "mega_lopunny_pg",
            W["lopunny"])]
    for tag in ("lucario", "ogerpon", "excadrill", "hydrapple", "banette"):
        path = f"out/arena_models/panel_{tag}_r1.npz"
        if (_ROOT / path).exists():
            opp.append((f"p_{tag}", f"tx:{path}", POP[tag], W[tag]))
    return Run(name="panel9", deck="dragapult_pg", teacher_net=DRAGA_NET,
               teacher_flags=PURE_NET, opponents=opp, mirror_weight=16)


# Run 10 (2026-12-18): Crustle + Mega Kangaskhan ex (decks/crustle_kanga.py),
# the mid-ladder wall. The top-ladder corpus holds a handful of Crustle games
# and our own replays ~110, so there is no Crustle BC net: the teacher is the
# all-seats pilot, which already plays the list at the ladder players' level
# (user: straight to distillation and PPO, no fine-tune on the ~110 games).
def _run10() -> Run:
    return _hero_run_dec15("run10", "crustle_kanga", PILOT_NET)


RUNS = {"run1": _run1, "run2": _run2, "run3": _run3, "run4": _run4, "run5": _run5,
        "run6": _run6, "run7": _run7, "run8": _run8, "run9": _run9, "run10": _run10, "panel9": _panel9}


def get(name: str | None = None) -> Run:
    """The run named here, else by PTCG_RUN, else run1 (the historical default)."""
    name = name or os.environ.get("PTCG_RUN") or "run1"
    if name not in RUNS:
        raise SystemExit(f"unknown run {name!r}; known: {sorted(RUNS)}")
    return RUNS[name]()
