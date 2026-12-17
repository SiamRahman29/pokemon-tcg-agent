#!/bin/sh
# Verification side run (2026-12-17): a PPO arm played and learned on this
# machine, next to the Kaggle chain, so a learner change is proven on one deck
# before any population turn uses it. Starts from out/side/seed_c280 (run 9's
# Dragapult state at cycle 280, its pool pointed at the frozen copies in
# out/side/frozen_c280, so round-2 freezes cannot change the opponents).
# Resumable: rerun the same command after a restart.
#
#   scripts/side_run.sh NAME TARGET_CYCLE [ppo_session.py flags...]
#   scripts/side_run.sh side1 320 --gae-lambda 0.8
#
# Checkpoints land in out/kaggle_out/NAME-par/clocal/ppo0/state/checkpoints,
# where ckpt_eval.py --prefix NAME finds them.
set -e
cd "$(dirname "$0")/.."
NAME=${1:?name}; TARGET=${2:?target cycle}; shift 2
OUT=out/kaggle_out/$NAME-par/clocal/ppo0
if [ -f "$OUT/state/ppo_state.json" ]; then
    RES=out/side/$NAME-resume
    rm -rf "$RES"; mkdir -p "$RES"; cp -r "$OUT/state" "$RES/"
else
    RES=out/side/seed_c280
fi
CUR=$(.venv/bin/python -c "import json,sys;print(json.load(open(sys.argv[1]+'/state/ppo_state.json'))['cycle'])" "$RES")
LEFT=$((TARGET - CUR))
[ "$LEFT" -gt 0 ] || { echo "$NAME already at cycle $CUR >= $TARGET"; exit 0; }
echo "$NAME: cycle $CUR -> $TARGET from $RES, flags: $*"
exec .venv/bin/python -u -X utf8 scripts/ppo_session.py --role session --resume "$RES" \
    --output "$OUT" --no-eval --max-cycles "$LEFT" --max-hours 48 "$@"
