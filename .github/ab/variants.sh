# TEMP: write the pre-#32 and main bench harnesses next to this branch's.
set -eu
for model in inkling llama3 smollm2; do
  git show 4f2d3217:models/$model/tests/bench.rs > models/$model/tests/bench_pre32.rs
  git show ba7a020c:models/$model/tests/bench.rs > models/$model/tests/bench_main.rs
done
