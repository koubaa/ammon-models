# TEMP: per-step micro decode times over a long window, with GPU power samples.
# usage: trace.sh <cargo feature>
set -eu
feature=$1
python3 - <<'EOF'
src = open("models/inkling/tests/bench.rs").read()
line = "    let mut times: Vec<f64> = (0..timed_steps).map(|_| step(&mut model)).collect();\n"
assert line in src
trace = (
    "    let epoch_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();\n"
    + line
    + "    println!(\"TRACE start_unix_ms={epoch_ms}\");\n"
    + "    for (i, t) in times.iter().enumerate() {\n"
    + "        println!(\"STEP {i} {:.3}\", t * 1e3);\n"
    + "    }\n"
)
open("models/inkling/tests/bench_trace.rs", "w").write(src.replace(line, trace))
EOF
cargo test --release -p inkling-goldy --features "$feature" --test bench_trace --no-run
: > /tmp/trace.txt
for run in 1 2; do
  sudo powermetrics --samplers gpu_power -i 100 > /tmp/pm_$run.txt 2>&1 &
  pm=$!
  AMMON_BENCH_SETTLE_STEPS=0 AMMON_BENCH_TIMED_STEPS=2048 cargo test --release -p inkling-goldy \
    --features "$feature" --test bench_trace -- --ignored --nocapture --test-threads=1 bench_micro > /tmp/run.txt 2>&1 \
    || { cat /tmp/run.txt; exit 1; }
  sudo kill -INT $pm || true
  wait $pm || true
  grep -E '^(TRACE|STEP|BENCH micro )' /tmp/run.txt | sed "s/^/run=$run /" >> /tmp/trace.txt
done
head -c 3000 /tmp/pm_1.txt
grep -E 'BENCH micro ' /tmp/trace.txt
