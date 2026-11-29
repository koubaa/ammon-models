# TEMP: micro decode against the settle length, rotating the order each round.
# usage: settle.sh <cargo feature> <rounds>
set -eu
feature=$1
rounds=$2
configs="new:32 new:256 new:1024 main:32 main:256"
: > /tmp/ab.txt
r=0
while [ "$r" -lt "$rounds" ]; do
  shift_by=$(( (r + ${SHARD:-0}) % 5 ))
  order=$(echo $configs | tr ' ' '\n' | awk -v s="$shift_by" '{a[NR]=$0} END {for (i = 0; i < NR; i++) print a[(i + s) % NR + 1]}')
  for c in $order; do
    v=${c%%:*}
    settle=${c##*:}
    t=bench
    [ "$v" = new ] || t=bench_$v
    if ! AMMON_BENCH_SETTLE_STEPS=$settle cargo test --release -p inkling-goldy --features "$feature" --test "$t" \
      -- --ignored --nocapture --test-threads=1 bench_micro > /tmp/run.txt 2>&1; then
      cat /tmp/run.txt
      exit 1
    fi
    grep -o 'BENCH micro .*' /tmp/run.txt | sed "s/^/AB round=$r variant=$v@$settle /" | tee -a /tmp/ab.txt
  done
  r=$((r + 1))
done
{
  echo "### $feature settle sweep shard ${SHARD:-0}"
  echo '```'
  cat /tmp/ab.txt
  echo '```'
} >> "$GITHUB_STEP_SUMMARY"
