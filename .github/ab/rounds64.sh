# TEMP: TinyStories and SmolLM2 only, at their settle of 64, for main and the three
# newer Goldy trees, in a 4x4 Williams square order (each tree follows each other
# tree once per four rounds), starting at the shard's row.
# usage: rounds64.sh <cargo feature> <rounds>   (after TREES="..." trees.sh)
set -eu
feature=$1
rounds=$2
orders="main goldy-379 goldy-394 goldy-now|goldy-379 goldy-now main goldy-394|goldy-now goldy-394 goldy-379 main|goldy-394 main goldy-now goldy-379"
mkdir -p /tmp/ab-fail
: > /tmp/ab.txt
failed=0
r=0
while [ "$r" -lt "$rounds" ]; do
  idx=$(( (r + ${SHARD:-0}) % 4 + 1 ))
  order=$(echo "$orders" | cut -d'|' -f"$idx")
  for v in $order; do
    for p in llama3-goldy smollm2-goldy; do
      start=$(date +%s)
      if ! (cd "/tmp/ab/$v/ammon-models" && AMMON_BENCH_SETTLE_STEPS=64 cargo test --release -p "$p" --features "$feature" --test bench \
        -- --ignored --nocapture --test-threads=1) > /tmp/run.txt 2>&1; then
        cp /tmp/run.txt "/tmp/ab-fail/r$r-$v-$p.txt"
        echo "::error::bench failed: round=$r tree=$v package=$p"
        cat /tmp/run.txt
        failed=1
      fi
      secs=$(( $(date +%s) - start ))
      grep -oE 'BENCH.*' /tmp/run.txt \
        | sed "s/^/AB round=$r mode=settle64 tree=$v package=$p wall=${secs}s /" | tee -a /tmp/ab.txt
    done
  done
  r=$((r + 1))
done
{
  echo "### $feature settle-64 A/B shard ${SHARD:-0}"
  echo '```'
  cat /tmp/ab-trees.txt /tmp/ab.txt
  echo '```'
} >> "$GITHUB_STEP_SUMMARY"
exit "$failed"
