//! Steady-state decode timing for stories15M. Ignored by default; run with
//! `cargo test --release --features vulkan --test bench -- --ignored --nocapture`.
//!
//! Each step feeds the previous argmax and cycles positions `0..seq_len`, so the
//! attention length averages over the whole context. Timing starts once no
//! specialization or fusion compile is outstanding. `host_cpu` is the stepping
//! thread's CPU time per token, so it separates submit cost from waiting on the
//! device.

#![cfg(feature = "gpu")]

use ammon::sample_argmax;
use llama3_goldy::checkpoint::Checkpoint;
use llama3_goldy::model::Model;
use std::path::Path;
use std::time::{Duration, Instant};

/// Nanoseconds this thread has spent on a CPU (`CLOCK_THREAD_CPUTIME_ID`).
#[cfg(unix)]
fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid writable `timespec` for `clock_gettime`.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if rc == 0 {
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    } else {
        0
    }
}

#[cfg(not(unix))]
fn thread_cpu_ns() -> u64 {
    0
}

fn format_gpu_overlap(
    before: goldy::ContextGpuTiming,
    after: goldy::ContextGpuTiming,
    wall_secs: f64,
    steps: u32,
) -> String {
    let cbs = after
        .completed_command_buffers
        .saturating_sub(before.completed_command_buffers);
    if cbs == 0 || steps == 0 || wall_secs <= 0.0 {
        return "gpu_busy n/a".into();
    }
    let busy_ns = after.busy_ns.saturating_sub(before.busy_ns);
    let busy_secs = (busy_ns as f64 / 1e9).min(wall_secs);
    let busy_ms = busy_secs * 1e3 / f64::from(steps);
    let idle_pct = ((wall_secs - busy_secs).max(0.0) / wall_secs) * 100.0;
    let cbs_per_tok = cbs as f64 / f64::from(steps);
    format!("gpu_busy {busy_ms:.2} ms gpu_idle {idle_pct:.1}% gpu_cbs/token {cbs_per_tok:.1}")
}

#[test]
#[ignore]
fn bench_stories15m() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/stories15M.bin");
    let ckpt = Checkpoint::read_path(&path).expect("fetch assets with tools/fetch_assets.py");
    let mut model = Model::load(&ckpt).expect("load model on GPU");
    let seq = ckpt.config.max_seq_len() as u32;
    let mut token = 1u32;
    let mut pos = 0u32;
    let mut step = |model: &mut Model| {
        let t = Instant::now();
        let logits = model.step_view(token, pos).unwrap();
        token = sample_argmax(&logits) as u32;
        drop(logits);
        pos = (pos + 1) % seq;
        if pos == 0 {
            token = 1;
        }
        t.elapsed().as_secs_f64()
    };

    step(&mut model);
    let settle_steps = std::env::var("AMMON_BENCH_SETTLE_STEPS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    let warm = Instant::now();
    let mut warm_steps = 1u32;
    while warm.elapsed() < Duration::from_secs(300) {
        step(&mut model);
        warm_steps += 1;
        let pending = model.compiles_pending();
        if !pending && warm_steps >= 2 * seq {
            break;
        }
        if pending && warm.elapsed() >= Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    let drain = Instant::now();
    loop {
        for _ in 0..settle_steps {
            step(&mut model);
        }
        if !model.compiles_pending() || drain.elapsed() >= Duration::from_secs(300) {
            break;
        }
        while drain.elapsed() < Duration::from_secs(300) {
            if !model.compiles_pending() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
            step(&mut model);
        }
    }
    assert!(
        !model.compiles_pending(),
        "compiles still pending after warmup and settle"
    );
    let timed_steps = std::env::var("AMMON_BENCH_SETTLE_TIMED_STEPS")
        .ok()
        .or_else(|| std::env::var("AMMON_BENCH_TIMED_STEPS").ok())
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(seq);
    model.wait_until_idle().unwrap();
    let before = model.replay_stats();
    let gpu_before = model.gpu_timing();
    let cpu_before = thread_cpu_ns();
    let wall_start = Instant::now();
    let mut times: Vec<f64> = (0..timed_steps).map(|_| step(&mut model)).collect();
    model.wait_until_idle().unwrap();
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let host_ms = (thread_cpu_ns() - cpu_before) as f64 / 1e6 / f64::from(timed_steps);
    let gpu_after = model.gpu_timing();
    let gpu_summary = format_gpu_overlap(gpu_before, gpu_after, wall_secs, timed_steps);
    let after = model.replay_stats();
    let records = after.records - before.records;
    assert_eq!(
        records, 0,
        "steady-state window recorded {records} times (not amortized)"
    );
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let median = times[times.len() / 2];
    let p10 = times[times.len() / 10];
    let p90 = times[(times.len() * 9) / 10];
    println!(
        "BENCH stories15M lp_threads={} warm_steps={warm_steps} settle_steps={settle_steps} timed_steps={timed_steps} \
         executed_nodes/token={} fused_regions={} records={records} clean_submits/token={:.1} \
         median {:.2} ms ({:.1} tok/s) mean {:.2} ms ({:.1} tok/s) p10 {:.2} ms p90 {:.2} ms min {:.2} ms host_cpu {host_ms:.2} ms {gpu_summary}",
        std::env::var("LP_NUM_THREADS").unwrap_or_else(|_| "default".into()),
        model.executed_node_count(),
        model.fusion_report().regions.len(),
        (after.clean_submits - before.clean_submits) as f64 / f64::from(timed_steps),
        median * 1e3,
        1.0 / median,
        mean * 1e3,
        1.0 / mean,
        p10 * 1e3,
        p90 * 1e3,
        times[0] * 1e3,
    );
}
