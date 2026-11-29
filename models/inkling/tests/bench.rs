//! Steady-state replay timing. Ignored by default; run with
//! `cargo test --release --features <backend> --test bench -- --ignored --nocapture --test-threads=1`.
//!
//! Each step cycles positions `0..seq`, so attention length averages over the window.
//! Timing starts once no scheme has a fusion or specialization compile outstanding and
//! a settle window has run back to back after that. Warm-up blocks on outstanding
//! compiles (`Scheme::wait_for_compiles`) instead of stepping past them, so it takes
//! the same number of steps on every machine.
//! `INKLING_FUSION_REPORT=<visit>` prints the token scheme's fusion regions
//! (visits share that scheme) when `visit` is in range, and
//! `INKLING_HOLD_SECS=<n>` keeps stepping for `n` seconds after warm-up (for `perf -p`),
//! touching `/tmp/inkling_steady` when it starts. `host_cpu` is the stepping thread's CPU
//! time per token, so it separates submit cost from waiting on the device.

#![cfg(feature = "gpu")]

use ammon::gpu::create_runtime;
use inkling_goldy::layer::DecodeLayerScalars;
use inkling_goldy::model::{read_golden, ForwardSpec, TextModel};
use inkling_goldy::tape::LoopSchedule;
use std::time::{Duration, Instant};

fn micro_spec() -> ForwardSpec {
    ForwardSpec {
        schedule: LoopSchedule {
            layers: 12,
            block: 6,
            loop_start: 12,
            loop_end: 12,
            passes: 0,
        },
        hidden: 64,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 32,
        d_rel: 8,
        rel_extent: 16,
        window: 8,
        conv_kernel: 4,
        experts: 8,
        top_k: 2,
        intermediate: 64,
        gate_rank: 1,
        vocab: 250,
        seq: 8,
        scalars: DecodeLayerScalars {
            rms_eps: 1e-5,
            qk_clip: 0.15,
            rel_clip: 0.35,
            route_scale: 8.0,
            gate_cap: 0.05,
            up_cap: 0.05,
            log_alpha: 0.1,
            log_floor: 4.0,
        },
        logit_cap: 0.05,
    }
}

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

/// Warm-up steps after which a compile still outstanding fails the bench.
const MAX_WARM_STEPS: u32 = 4096;

/// Step until no compile is outstanding, then `settle_steps` more, again if one started.
///
/// While a compile is outstanding the bench blocks on it rather than stepping, so the
/// step count depends on the schemes and not on how fast the machine compiles. The
/// settle steps run back to back. Returns the steps taken outside the settle windows.
fn warm_up(
    model: &mut TextModel,
    min_steps: u32,
    settle_steps: u32,
    mut step: impl FnMut(&mut TextModel),
    pending: impl Fn(&TextModel) -> bool,
) -> u32 {
    let mut steps = 0u32;
    loop {
        loop {
            step(model);
            steps += 1;
            if !pending(model) && steps >= min_steps {
                break;
            }
            assert!(
                steps < MAX_WARM_STEPS,
                "compiles still pending after {steps} warm-up steps"
            );
            model.wait_for_compiles();
        }
        for _ in 0..settle_steps {
            step(model);
        }
        if !pending(model) {
            return steps;
        }
    }
}

fn run(name: &str, spec: ForwardSpec, weights: &[u8]) {
    let device = create_runtime().expect("runtime");
    let ctx = device.create_context().unwrap();
    let mut model = TextModel::new(&device, spec, weights).unwrap();
    model.bind(&ctx).unwrap();
    let seq = spec.seq;
    let mut pos = 0u32;
    let mut step = |model: &mut TextModel| {
        let t = Instant::now();
        let logits = model.step_view(1 + pos % 7, pos).unwrap();
        std::hint::black_box(&*logits);
        drop(logits);
        pos = (pos + 1) % seq;
        t.elapsed().as_secs_f64()
    };
    let settle_steps = std::env::var("AMMON_BENCH_SETTLE_STEPS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or((4 * seq).max(32));
    let warm_steps = warm_up(
        &mut model,
        2 * seq,
        settle_steps,
        |model| {
            step(model);
        },
        |model| model.replay_census().unwrap().2,
    );
    let (schemes, nodes, _) = model.replay_census().unwrap();
    if let Ok(which) = std::env::var("INKLING_FUSION_REPORT") {
        let index: usize = which.parse().unwrap();
        if let Some((report, executed)) = model.visit_fusion(index) {
            println!("token scheme (visit {index}) executes {executed} nodes");
            for region in &report.regions {
                let labels: Vec<String> = region.labels.iter().map(|l| l.to_string()).collect();
                println!(
                    "  region {:?} {:?} n={} [{}] schedule={:?} cost={:?}",
                    region.status,
                    region.tier,
                    region.nodes.len(),
                    labels.join(", "),
                    region.schedule,
                    region.cost
                );
            }
            for rejected in &report.rejected {
                println!("  rejected {rejected:?}");
            }
        }
    }
    if let Some(hold) = std::env::var("INKLING_HOLD_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    {
        std::fs::write("/tmp/inkling_steady", b"1").unwrap();
        let until = Instant::now() + Duration::from_secs(hold);
        let mut n = 0u64;
        while Instant::now() < until {
            step(&mut model);
            n += 1;
        }
        println!("held {n} steps");
    }
    let timed_steps = std::env::var("AMMON_BENCH_TIMED_STEPS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(if name == "micro" { 128 } else { 64 });
    ctx.wait_until_idle().unwrap();
    let before = model.replay_totals().unwrap();
    let gpu_before = ctx.gpu_timing();
    let cpu_before = thread_cpu_ns();
    let wall_start = Instant::now();
    let mut times: Vec<f64> = (0..timed_steps).map(|_| step(&mut model)).collect();
    ctx.wait_until_idle().unwrap();
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let host_ms = (thread_cpu_ns() - cpu_before) as f64 / 1e6 / f64::from(timed_steps);
    let gpu_after = ctx.gpu_timing();
    let gpu_summary = format_gpu_overlap(gpu_before, gpu_after, wall_secs, timed_steps);
    let after = model.replay_totals().unwrap();
    let records = after[0] - before[0];
    let topology_records = after[1] - before[1];
    assert_eq!(
        records, 0,
        "steady-state window recorded {records} times (not amortized)"
    );
    assert_eq!(
        topology_records, 0,
        "steady-state window re-recorded topology {topology_records} times"
    );
    let per = |i: usize| (after[i] - before[i]) as f64 / f64::from(timed_steps);
    println!(
        "per token: records {:.1} topology_records {:.1} clean_submits {:.1} resubmit_hits {:.1} evictions {:.1}",
        per(0),
        per(1),
        per(2),
        per(3),
        per(4)
    );
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let median = times[times.len() / 2];
    let p10 = times[times.len() / 10];
    let p90 = times[(times.len() * 9) / 10];
    println!(
        "BENCH {name} lp_threads={} warm_steps={warm_steps} settle_steps={settle_steps} timed_steps={timed_steps} \
         submits/token={schemes} executed_nodes/token={nodes} records={records} \
         median {:.2} ms ({:.2} tok/s) mean {:.2} ms ({:.2} tok/s) p10 {:.2} ms p90 {:.2} ms min {:.2} ms host_cpu {host_ms:.2} ms {gpu_summary}",
        std::env::var("LP_NUM_THREADS").unwrap_or_else(|_| "default".into()),
        median * 1e3,
        1.0 / median,
        mean * 1e3,
        1.0 / mean,
        p10 * 1e3,
        p90 * 1e3,
        times[0] * 1e3,
    );

    const PREFILL_PIPELINE_DEPTH: usize = 3;
    let prefill_warm_steps = warm_up(
        &mut model,
        2 * seq,
        settle_steps,
        |model| {
            model.advance(1 + pos % 7, pos).unwrap();
            pos = (pos + 1) % seq;
        },
        |model| model.prefill_replay_census().unwrap().2,
    );
    let (prefill_schemes, prefill_nodes, _) = model.prefill_replay_census().unwrap();
    ctx.wait_until_idle().unwrap();
    let prefill_before = model.prefill_replay_totals().unwrap();
    let prefill_gpu_before = ctx.gpu_timing();
    let prefill_cpu_before = thread_cpu_ns();
    let prefill_wall = Instant::now();
    let mut prefill_times = Vec::with_capacity(timed_steps as usize);
    for _ in 0..timed_steps {
        let t = Instant::now();
        model.advance(1 + pos % 7, pos).unwrap();
        pos = (pos + 1) % seq;
        prefill_times.push(t.elapsed().as_secs_f64());
    }
    ctx.wait_until_idle().unwrap();
    let prefill_elapsed = prefill_wall.elapsed().as_secs_f64();
    let prefill_host_ms =
        (thread_cpu_ns() - prefill_cpu_before) as f64 / 1e6 / f64::from(timed_steps);
    let prefill_gpu_after = ctx.gpu_timing();
    let prefill_gpu_summary = format_gpu_overlap(
        prefill_gpu_before,
        prefill_gpu_after,
        prefill_elapsed,
        timed_steps,
    );
    let prefill_after = model.prefill_replay_totals().unwrap();
    let prefill_records = prefill_after[0] - prefill_before[0];
    let prefill_topology = prefill_after[1] - prefill_before[1];
    assert_eq!(
        prefill_records, 0,
        "prefill steady-state window recorded {prefill_records} times"
    );
    assert_eq!(
        prefill_topology, 0,
        "prefill steady-state window re-recorded topology {prefill_topology} times"
    );
    let steady_start = PREFILL_PIPELINE_DEPTH.min(prefill_times.len().saturating_sub(1));
    let mut paced_times = prefill_times[steady_start..].to_vec();
    paced_times.sort_by(f64::total_cmp);
    let prefill_mean = prefill_elapsed / f64::from(timed_steps);
    let prefill_median = paced_times[paced_times.len() / 2];
    let prefill_p10 = paced_times[paced_times.len() / 10];
    let prefill_p90 = paced_times[(paced_times.len() * 9) / 10];
    println!(
        "BENCH {name}_prefill lp_threads={} warm_steps={prefill_warm_steps} settle_steps={settle_steps} timed_steps={timed_steps} \
         submits/token={prefill_schemes} executed_nodes/token={prefill_nodes} records={prefill_records} \
         median {:.2} ms ({:.2} tok/s) mean {:.2} ms ({:.2} tok/s) p10 {:.2} ms p90 {:.2} ms min {:.2} ms host_cpu {prefill_host_ms:.2} ms {prefill_gpu_summary}",
        std::env::var("LP_NUM_THREADS").unwrap_or_else(|_| "default".into()),
        prefill_median * 1e3,
        1.0 / prefill_median,
        prefill_mean * 1e3,
        1.0 / prefill_mean,
        prefill_p10 * 1e3,
        prefill_p90 * 1e3,
        paced_times[0] * 1e3,
    );
}

#[test]
#[ignore]
fn bench_micro() {
    run(
        "micro",
        micro_spec(),
        include_bytes!("data/micro_model.safetensors"),
    );
}

#[test]
#[ignore]
fn bench_mini() {
    let (spec, _, _) = read_golden(include_bytes!("data/mini_forward.bin")).unwrap();
    run("mini", spec, include_bytes!("data/mini_model.safetensors"));
}

#[cfg(unix)]
#[test]
fn thread_cpu_timer_advances_under_host_work() {
    let start = thread_cpu_ns();
    let mut acc = 1u64;
    let wall = Instant::now();
    while wall.elapsed() < Duration::from_millis(5) {
        for i in 1..10_000u64 {
            acc = std::hint::black_box(acc.wrapping_mul(6364136223846793005).wrapping_add(i));
        }
    }
    std::hint::black_box(acc);
    let end = thread_cpu_ns();
    assert!(
        end > start && start > 0,
        "CLOCK_THREAD_CPUTIME_ID did not advance: start={start}ns end={end}ns"
    );
}
