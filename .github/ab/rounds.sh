# TEMP: run every harness variant on this runner, rotating the order each round.
# usage: rounds.sh <cargo feature> <rounds>
set -eu
feature=$1
rounds=$2
orders="pre32 main new|main new pre32|new pre32 main"
: > /tmp/ab.txt
r=0
while [ "$r" -lt "$rounds" ]; do
  idx=$(( (r + ${SHARD:-0}) % 3 + 1 ))
  order=$(echo "$orders" | cut -d'|' -f"$idx")
  for v in $order; do
    t=bench
    [ "$v" = new ] || t=bench_$v
    for p in inkling-goldy llama3-goldy smollm2-goldy; do
      start=$(date +%s)
      if ! cargo test --release -p "$p" --features "$feature" --test "$t" \
        -- --ignored --nocapture --test-threads=1 > /tmp/run.txt 2>&1; then
        cat /tmp/run.txt
        exit 1
      fi
      secs=$(( $(date +%s) - start ))
      grep -o 'BENCH.*' /tmp/run.txt | sed "s/^/AB round=$r variant=$v wall=${secs}s /" | tee -a /tmp/ab.txt
    done
  done
  r=$((r + 1))
done
{
  echo "### $feature A/B shard ${SHARD:-0}"
  echo '```'
  cat /tmp/ab.txt
  echo '```'
} >> "$GITHUB_STEP_SUMMARY"
