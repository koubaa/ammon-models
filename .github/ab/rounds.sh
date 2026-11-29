# TEMP: run every tree's benches on this runner, rotating the order each round.
# usage: rounds.sh <cargo feature> <rounds>   (after trees.sh)
set -eu
feature=$1
rounds=$2
here=$(pwd)
orders="pre32 main new|main new pre32|new pre32 main"
: > /tmp/ab.txt
r=0
while [ "$r" -lt "$rounds" ]; do
  idx=$(( (r + ${SHARD:-0}) % 3 + 1 ))
  order=$(echo "$orders" | cut -d'|' -f"$idx")
  for v in $order; do
    dir=$here
    [ "$v" = new ] || dir=/tmp/ab/$v/ammon-models
    for p in inkling-goldy llama3-goldy smollm2-goldy; do
      start=$(date +%s)
      if ! (cd "$dir" && cargo test --release -p "$p" --features "$feature" --test bench \
        -- --ignored --nocapture --test-threads=1) > /tmp/run.txt 2>&1; then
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
