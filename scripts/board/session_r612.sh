#!/usr/bin/env bash
# One timed session of the final table: the seed-0 engines rebuilt at 612 MHz (rebuild_r612.sh), plus two
# earlier controls (B built at boost clocks, l QAT built later with the inherited cache), in cap mode
# with the Nov 5 canary first. A thin wrapper: it only makes the engine list and calls run_session.sh.
#
#   bash scripts/board/session_r612.sh --session FS2               # name order
#   bash scripts/board/session_r612.sh --session FS3 --reverse
#   bash scripts/board/session_r612.sh --session FS4 --rotate 8
#   bash scripts/board/session_r612.sh --session FS2 --list        # print the order and the estimate only
# Every other option goes to run_session.sh unchanged. Last line: "SESSION <id> COMPLETE".
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CANARY="$ROOT/engines/yolo26m_576x1024_fp16.engine"
BASE="$ROOT/engines/yolo26m_vd30s0_r612_576x1024_fp16.engine"
CONTROLS=("$ROOT/engines/yolo26m_vd30s0_576x1024_fp16.engine" "$ROOT/engines/yolo26l_vd30s0_qat_576x1024_qdq-cls_int8.engine")
EXPECT_NEW=14
case "${1:-}" in -h|--help) sed -n 2,10p "$0"; exit 0;; esac

NEW=()
while IFS= read -r f; do [[ "$(basename "$f")" =~ ^yolo26[nslm]_vd[0-9]+s0_ ]] && NEW+=("$f"); done < <(
  ls "$ROOT"/engines/*_vd*_r612_*_fp16.engine "$ROOT"/engines/*_vd*_r612_*_int8.engine 2>/dev/null | sort)
[ ${#NEW[@]} -eq "$EXPECT_NEW" ] || { echo "found ${#NEW[@]} seed-0 r612 engines, expected $EXPECT_NEW: run rebuild_r612.sh first (or it failed)"; printf '  %s\n' "${NEW[@]+"${NEW[@]}"}"; exit 1; }
for f in "${CONTROLS[@]}" "$CANARY" "$BASE"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done

LIST=()
while IFS= read -r f; do LIST+=("$f"); done < <(printf '%s\n' "${NEW[@]}" "${CONTROLS[@]}" | sort)
exec bash "$ROOT/scripts/board/run_session.sh" --clock-max 625 --canary "$CANARY" --baseline "$BASE" "$@" "${LIST[@]}"
