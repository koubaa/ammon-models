# TEMP: run every tree's benches on this runner, in the order of one row of a
# 10-row Williams design for five trees (over all ten rows each tree holds each
# position twice and follows each other tree twice); shard s runs rows 4(s-1)..
# onwards, mod 10. The first <forced> rounds pin every tree to the same settle: 32
# for Inkling, 64 for TinyStories and SmolLM2 (their default on both harnesses).
# One last round runs each tree's own default harness.
# usage: rounds.sh <cargo feature> <forced rounds>   (after trees.sh)
set -eu
feature=$1
forced=$2
orders="0 1 4 2 3|1 2 0 3 4|2 3 1 4 0|3 4 2 0 1|4 0 3 1 2|3 2 4 1 0|4 3 0 2 1|0 4 1 3 2|1 0 2 4 3|2 1 3 0 4"
names="pre32 main goldy-379 goldy-now goldy-394"
mkdir -p /tmp/ab-fail
: > /tmp/ab.txt
failed=0
r=0
while [ "$r" -le "$forced" ]; do
  mode=forced
  [ "$r" -lt "$forced" ] || mode=default
  idx=$(( (4 * (${SHARD:-1} - 1) + r) % 10 + 1 ))
  order=$(echo "$orders" | cut -d'|' -f"$idx")
  for k in $order; do
    v=$(echo "$names" | cut -d' ' -f$((k + 1)))
    for p in inkling-goldy llama3-goldy smollm2-goldy; do
      if [ "$mode" = forced ]; then
        settle=64
        [ "$p" = inkling-goldy ] && settle=32
        set -- env AMMON_BENCH_SETTLE_STEPS="$settle"
      else
        set -- env -u AMMON_BENCH_SETTLE_STEPS
      fi
      start=$(date +%s)
      if ! (cd "/tmp/ab/$v/ammon-models" && "$@" cargo test --release -p "$p" --features "$feature" --test bench \
        -- --ignored --nocapture --test-threads=1) > /tmp/run.txt 2>&1; then
        cp /tmp/run.txt "/tmp/ab-fail/r$r-$v-$p.txt"
        echo "::error::bench failed: round=$r mode=$mode tree=$v package=$p"
        cat /tmp/run.txt
        failed=1
      fi
      secs=$(( $(date +%s) - start ))
      grep -oE '(BENCH|per token:).*' /tmp/run.txt \
        | sed "s/^/AB round=$r mode=$mode tree=$v package=$p wall=${secs}s /" | tee -a /tmp/ab.txt
    done
  done
  r=$((r + 1))
done
{
  echo "### $feature A/B shard ${SHARD:-0}"
  echo '```'
  cat /tmp/ab-trees.txt /tmp/ab.txt
  echo '```'
} >> "$GITHUB_STEP_SUMMARY"
exit "$failed"
