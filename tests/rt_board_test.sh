#!/usr/bin/env bash
# Board test for bllm::rt (include/bllm/rt.h), run on the board after building rt_compare.
#
# For each model: every output of every listed graph compared byte for byte with libdnn
# (plus, for two graphs, one reading the other's outputs, and for one graph, its outputs fed
# back as inputs); then each engine timed in its own process, alternating; a soak of ours
# over every listed graph; and a run that exits with everything still loaded, leaving the
# release to the module's exit handler. Timing runs and memory probes take a lock, so that
# nothing else using the same lock runs on the BPU meanwhile.
#
#   tests/rt_board_test.sh "model.hbm:graph[,graph2]" ...
#
# Environment:
#   BLLM_RT_BUILD     build directory holding rt_compare   (default: build)
#   BLLM_RT_PLUGIN    libbllm_cpu_ops.so for libdnn's CPU nodes (needed to match graphs with
#                     MatMul nodes exactly; ours uses the same kernel)
#   BLLM_RT_LOCK      lock file timing and probes take     (default: /tmp/bpu-timing.lock)
#   BLLM_RT_TMP       where reference outputs go           (default: $TMPDIR or /tmp)
#   BLLM_RT_SEPARATE  1: libdnn in a child process, 0: both runtimes in one process
#                     (default: 1 for files over 1 GiB, so a large model is never held twice)
#   BLLM_RT_PINGPONG  steps for the feed-back test          (default: 3; 0 skips)
#   BLLM_RT_TIME      timed runs per engine and round       (default: 30; 0 skips)
#   BLLM_RT_SOAK      soak runs per graph                   (default: 200; 0 skips)
#   BLLM_RT_FAIL      1: also provoke load and run failures (rt_compare --fail; takes all
#                     free BPU memory for a moment, and writes half the model to BLLM_RT_TMP)
set -uo pipefail

BUILD="${BLLM_RT_BUILD:-build}"
LOCK="${BLLM_RT_LOCK:-/tmp/bpu-timing.lock}"
TMP="${BLLM_RT_TMP:-${TMPDIR:-/tmp}}"
PING="${BLLM_RT_PINGPONG:-3}"
TIME="${BLLM_RT_TIME:-30}"
SOAK="${BLLM_RT_SOAK:-200}"
RT="$BUILD/rt_compare"
[ -x "$RT" ] || { echo "no $RT: build the rt_compare target first" >&2; exit 2; }
[ $# -gt 0 ] || { echo "usage: $0 model.hbm:graph[,graph2] ..." >&2; exit 2; }

base=(--tmp "$TMP")
[ -n "${BLLM_RT_PLUGIN:-}" ] && base+=(--plugin "$BLLM_RT_PLUGIN")

# The vendor runtime logs its version banner on every start; keep it out of the report.
quiet() { grep -v -e 'log level' -e 'UCP version' -e 'BPU_MONITOR' -e 'HBRT)' || true; }

fail=0
for spec in "$@"; do
  model="${spec%%:*}"
  graphs="${spec#*:}"
  echo "=== $model ($graphs)"
  common=("${base[@]}")
  separate="${BLLM_RT_SEPARATE:-}"
  [ -z "$separate" ] && { [ "$(stat -c %s "$model")" -gt 1073741824 ] && separate=1 || separate=0; }
  [ "$separate" = "1" ] && common+=(--separate)
  # Loading with too little BPU memory left ends in the kernel's allocation failure path,
  # which is not safe: check first that the copies this model needs fit, plus 1 GiB.
  copies=2
  [ "$separate" = "1" ] && copies=1
  if ! flock "$LOCK" "$RT" "$model" - --fits "$copies" 2>&1 | quiet; then
    echo "=== SKIPPED $model: not enough free BPU memory"
    fail=1
    continue
  fi
  "$RT" "$model" "$graphs" --check "${common[@]}" 2>&1 | quiet
  [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  IFS=, read -r -a list <<< "$graphs"
  if [ "${#list[@]}" = "2" ]; then
    "$RT" "$model" "$graphs" --chain "${common[@]}" 2>&1 | quiet
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
  if [ "$PING" != "0" ]; then
    "$RT" "$model" "${list[0]}" --pingpong "$PING" "${common[@]}" 2>&1 | quiet
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
  if [ "$TIME" != "0" ]; then
    for g in "${list[@]}"; do
      # libdnn as bllm drives it (a task released while the next one runs), then ours, twice
      for engine in dnn own own dnn; do
        extra=()
        [ "$engine" = "dnn" ] && extra=(--hold)
        flock "$LOCK" "$RT" "$model" "$g" --time "$TIME" --engine "$engine" "${extra[@]}" "${common[@]}" 2>&1 \
          | quiet | grep '^\[time\]'
      done
    done
  fi
  if [ "$SOAK" != "0" ]; then
    flock "$LOCK" "$RT" "$model" "$graphs" --soak "$SOAK" "${common[@]}" 2>&1 | quiet | grep '^\[soak\]'
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
  "$RT" "$model" "$graphs" --leak "${common[@]}" 2>&1 | quiet | grep '^\[leak\]'
  [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  if [ "${BLLM_RT_FAIL:-0}" = "1" ]; then
    flock "$LOCK" "$RT" "$model" "${list[0]}" --fail "${common[@]}" 2>&1 | quiet | grep '^\[fail\]'
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
done
[ "$fail" = "0" ] && echo "=== all bit-identical, all checks passed" || echo "=== DIFFERENCES or errors above"
exit "$fail"
