//! One Inkling 2 Mini forward: embeddings, 48 visits, final norm, and the LM head.
//!
//! The schedule in [`crate::tape`] is the only tape owner. A boundary layer
//! writes its input into the tape row [`blocks_before`] already names; this
//! module does not append a second copy. Later passes copy the message-key
//! rows out of the previous pass, mix them with that pass's exit state, then
//! restore the pre-loop hidden state.

use crate::layer::{
    DecodeLayerScalars, DecodeLayerWeights, SharedLayerModules, WeightSlabBuilder, WeightSlice,
};
use crate::names::{load_decode_layer, DecodeLayerSpec};
use crate::tape::{blocks_before, message_key_start, LoopSchedule};
use ammon::{
    configure_inference_scheme, DecodeLayerState, DecodeLayerStateSpec, Embedding, LogitsView,
    Softcap, DEPTH_RMS_EPS,
};
use anyhow::{bail, Context, Result};
use goldy::{
    Buffer, BufferKind, Context as GoldyContext, GoldyError, MemoryExchange, Runtime, Scheme,
    Tensor, TensorDType, TensorShape, TensorView,
};
use safetensors::{Dtype, SafeTensors};
use std::sync::Arc;

/// Widths and loop grid for one random-init Mini forward.
#[derive(Clone, Copy, Debug)]
pub struct ForwardSpec {
    pub schedule: LoopSchedule,
    pub hidden: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub window: u32,
    pub conv_kernel: u32,
    pub experts: u32,
    pub top_k: u32,
    pub intermediate: u32,
    pub gate_rank: u32,
    pub vocab: u32,
    pub seq: u32,
    pub scalars: DecodeLayerScalars,
    pub logit_cap: f32,
}

struct Visit {
    layer: u32,
    pass: u32,
}

/// Maximum prefill tokens queued ahead of the GPU in [`TextModel::advance`].
///
/// Triple buffering keeps two full tokens queued behind the active one so the
/// GPU never idles between prompt tokens, and stays well inside Metal's
/// 64-command-buffer queue cap. The prefill deposit keeps this many staging
/// backings and writes them in turn, so the retained slot for each records in
/// the first tokens and later tokens replay with `records == 0`, however fast
/// the GPU retires them.
const PREFILL_PIPELINE_DEPTH: usize = 3;

/// Device buffers the recorded schemes read. Several fields are never named
/// after `record` returns; dropping them would make the next submit stale.
#[allow(dead_code)]
struct Graph {
    ctx: GoldyContext,
    step: Buffer,
    prefill_pacing: goldy::FrameOrchestrator,
    prefill_deposit: goldy::DepositTransaction,
    /// Embed, every visit, and the loop copies for prompt tokens (`advance`).
    prefill_token: Scheme,
    deposit: goldy::DepositTransaction,
    /// Embed, every visit, the loop copies, and the LM head. One submit per token.
    token: Scheme,
    logits_sink: goldy::HostSink,
    states: Vec<DecodeLayerState>,
    h: Tensor,
    h2: Tensor,
    h_snap: Tensor,
    exit: Tensor,
    tape: Tensor,
    msg_keys: Tensor,
    messages_buf: Tensor,
    logits: Tensor,
}

/// Device weights and one recorded token of the Mini schedule.
pub struct TextModel {
    graph: Option<Graph>,
    modules: SharedLayerModules,
    layer_configs: Vec<(DecodeLayerSpec, DecodeLayerScalars)>,
    weights: Vec<DecodeLayerWeights>,
    spec: ForwardSpec,
    runtime: Runtime,
    weight_slab: Arc<Tensor>,
    embed_table: WeightSlice,
    embed_norm_w: WeightSlice,
    final_query: WeightSlice,
    final_norm_w: WeightSlice,
    message_query: Option<WeightSlice>,
    lm_head_w: WeightSlice,
    embedder: Embedding,
    softcap: Softcap,
}

impl ammon::AutoregressiveModel for TextModel {
    fn vocab_size(&self) -> usize {
        self.spec.vocab as usize
    }

    fn max_seq_len(&self) -> u32 {
        self.spec.seq
    }

    fn step(&mut self, token: u32, pos: u32) -> Result<Vec<f32>> {
        TextModel::step(self, token, pos)
    }

    fn step_view(&mut self, token: u32, pos: u32) -> Result<LogitsView> {
        TextModel::step_view(self, token, pos)
    }

    fn advance(&mut self, token: u32, pos: u32) -> Result<()> {
        TextModel::advance(self, token, pos)
    }
}

impl TextModel {
    pub fn new(runtime: &Runtime, spec: ForwardSpec, weights: &[u8]) -> Result<Self> {
        if spec.schedule.visits() == 0 || spec.seq == 0 {
            bail!("forward needs a schedule and a sequence");
        }
        let even = spec.schedule.loop_start % 2 == 0
            && spec.schedule.n_loop() % 2 == 0
            && (spec.schedule.layers - spec.schedule.loop_end) % 2 == 0;
        if !even {
            bail!("each visit segment must be even so hidden returns to the same buffer");
        }
        let file = SafeTensors::deserialize(weights).context("model safetensors")?;
        let hidden = spec.hidden;
        let mut builder = WeightSlabBuilder::default();

        let embed_raw = take_f32(&file, "model.embed_tokens.weight")?;
        if embed_raw.0.len() != 2
            || embed_raw.0[1] != hidden as usize
            || embed_raw.0[0] < spec.vocab as usize
        {
            bail!("embed table {:?} is not [>=vocab, {hidden}]", embed_raw.0);
        }
        let embed_table = builder.push(&embed_raw.1, &[embed_raw.0[0] as u32, hidden])?;
        let embed_norm_w = builder.push(
            &take(
                &file,
                "model.embed_tokens.embed_norm.weight",
                &[hidden as usize],
            )?,
            &[hidden],
        )?;
        let final_norm_w = builder.push(
            &take(&file, "model.norm.weight", &[hidden as usize])?,
            &[hidden],
        )?;
        let lm_head_w = builder.push(
            &take(
                &file,
                "lm_head.weight",
                &[spec.vocab as usize, hidden as usize],
            )?,
            &[spec.vocab, hidden],
        )?;
        let final_query = pack_query(&mut builder, &file, "model.final_input.query", 1, hidden)?;
        let message_query = if spec.schedule.n_loop() == 0 {
            None
        } else {
            Some(pack_query(
                &mut builder,
                &file,
                "model.message_input.query",
                spec.schedule.n_loop() * 4,
                hidden,
            )?)
        };

        let mut layer_configs = Vec::with_capacity(spec.schedule.layers as usize);
        let mut packed_layers = Vec::with_capacity(spec.schedule.layers as usize);
        for layer in 0..spec.schedule.layers {
            let full = spec.schedule.is_full(layer);
            let in_loop = layer >= spec.schedule.loop_start && layer < spec.schedule.loop_end;
            let layer_spec = DecodeLayerSpec {
                full,
                dynamic_conv: full,
                layer_index: layer,
                boundary: spec.schedule.is_boundary(layer),
                messages: in_loop,
                hidden,
                q_heads: spec.q_heads,
                kv_heads: spec.kv_heads,
                head_dim: spec.head_dim,
                d_rel: spec.d_rel,
                rel_extent: if full { spec.rel_extent } else { spec.window },
                conv_kernel: spec.conv_kernel,
                post_kernel: spec.conv_kernel,
                experts: spec.experts,
                top_k: spec.top_k,
                intermediate: spec.intermediate,
                gate_rank: spec.gate_rank,
                window: if full { 0 } else { spec.window },
            };
            let mut scalars = spec.scalars;
            if !full {
                scalars.log_alpha = 0.0;
            }
            let host = load_decode_layer(weights, &format!("model.layers.{layer}."), layer_spec)
                .with_context(|| format!("layer {layer}"))?;
            packed_layers.push(DecodeLayerWeights::pack(&mut builder, layer_spec, &host)?);
            layer_configs.push((layer_spec, scalars));
        }

        let modules = SharedLayerModules::new(runtime, &layer_configs)?;
        let weight_slab = builder.finish(runtime)?;
        let layer_weights = packed_layers
            .into_iter()
            .map(|slices| DecodeLayerWeights::from_packed(Arc::clone(&weight_slab), slices))
            .collect();

        Ok(Self {
            graph: None,
            modules,
            layer_configs,
            weights: layer_weights,
            spec,
            runtime: runtime.clone(),
            weight_slab,
            embed_table,
            embed_norm_w,
            final_query,
            final_norm_w,
            message_query,
            lm_head_w,
            embedder: Embedding::new(runtime)?,
            softcap: Softcap::new(runtime, spec.vocab, spec.logit_cap)?,
        })
    }

    pub fn spec(&self) -> ForwardSpec {
        self.spec
    }

    /// Record every visit once. Later tokens replay these schemes.
    pub fn bind(&mut self, ctx: &GoldyContext) -> Result<()> {
        if self.graph.is_some() {
            return Ok(());
        }
        self.graph = Some(self.record(ctx)?);
        Ok(())
    }

    /// Submits per token, executed dispatch nodes per token, and whether a
    /// background fusion or specialization compile is still outstanding.
    ///
    /// One scheme records the whole token, and the logits read is that submit.
    pub fn replay_census(&self) -> Option<(usize, usize, bool)> {
        let graph = self.graph.as_ref()?;
        let pending = graph.token.compiles_pending() || graph.prefill_token.compiles_pending();
        Some((1, graph.token.executed_node_count(), pending))
    }

    /// Submits per prefill token, executed dispatch nodes per prefill token, and
    /// whether background compiles are still outstanding on `prefill_token`.
    pub fn prefill_replay_census(&self) -> Option<(usize, usize, bool)> {
        let scheme = &self.graph.as_ref()?.prefill_token;
        Some((1, scheme.executed_node_count(), scheme.compiles_pending()))
    }

    /// Block until every background compile on the token and prefill schemes has
    /// finished; see [`Scheme::wait_for_compiles`]. Later steps swap them in.
    pub fn wait_for_compiles(&mut self) {
        if let Some(graph) = self.graph.as_mut() {
            graph.token.wait_for_compiles();
            graph.prefill_token.wait_for_compiles();
        }
    }

    /// Replay counters for the token scheme: records, topology records, clean
    /// submits, resubmit hits and retained evictions.
    pub fn replay_totals(&self) -> Option<[u64; 5]> {
        Self::scheme_replay_totals(&self.graph.as_ref()?.token)
    }

    /// Replay counters for the prefill scheme (`advance`).
    pub fn prefill_replay_totals(&self) -> Option<[u64; 5]> {
        Self::scheme_replay_totals(&self.graph.as_ref()?.prefill_token)
    }

    fn scheme_replay_totals(scheme: &Scheme) -> Option<[u64; 5]> {
        let stats = scheme.replay_stats();
        #[cfg(not(feature = "metal"))]
        let resubmit_hits = stats.resubmit_hits;
        #[cfg(feature = "metal")]
        let resubmit_hits = 0;
        Some([
            stats.records,
            stats.topology_records,
            stats.clean_submits,
            resubmit_hits,
            stats.retained_evictions,
        ])
    }

    /// Fusion report of the token scheme when `index` is a visit in the schedule.
    ///
    /// Visits are groups inside that one scheme, so the report is the whole token,
    /// not a single visit.
    pub fn visit_fusion(&self, index: usize) -> Option<(goldy::FusionReport, usize)> {
        if index >= self.spec.schedule.visits() as usize {
            return None;
        }
        let scheme = &self.graph.as_ref()?.token;
        Some((scheme.fusion_report(), scheme.executed_node_count()))
    }

    /// Submit one prefill token without computing logits or copying to a host sink.
    pub fn advance(&mut self, token: u32, position: u32) -> Result<()> {
        let graph = self
            .graph
            .as_mut()
            .context("bind the forward before stepping")?;
        let frame = graph
            .prefill_pacing
            .begin_frame()
            .context("pace prefill token")?;
        let submitted = (|| -> Result<goldy::Submission> {
            graph.states[0]
                .deposit_position(&graph.prefill_deposit, token, position)
                .context("deposit prefill token")?;
            graph.prefill_token.submit().context("prefill token")
        })();
        match submitted {
            Ok(sub) => {
                graph
                    .prefill_pacing
                    .end_frame_standalone(frame, &sub)
                    .context("end prefill token")?;
                Ok(())
            }
            Err(err) => {
                graph.prefill_pacing.abort_frame(frame);
                Err(err)
            }
        }
    }

    /// Run one token and return a zero-copy mapped view over its `[vocab]` logits.
    pub fn step_view(&mut self, token: u32, position: u32) -> Result<LogitsView> {
        let graph = self
            .graph
            .as_mut()
            .context("bind the forward before stepping")?;
        let _ = graph.prefill_pacing.reclaim();
        graph.states[0]
            .deposit_position(&graph.deposit, token, position)
            .context("deposit token")?;
        let mut sub = graph.token.submit().context("token")?;
        let logits = (&mut sub >> &graph.logits_sink)
            .take::<f32>()
            .context("logits")?;
        Ok(LogitsView::Host(logits))
    }

    /// Run one token. `position` is the absolute position, also the KV slot.
    pub fn step(&mut self, token: u32, position: u32) -> Result<Vec<f32>> {
        Ok(self.step_view(token, position)?.into_vec())
    }

    /// Retention counters for the one recorded token scheme.
    pub fn replay_stats(&self) -> goldy::ReplayStats {
        self.graph
            .as_ref()
            .map(|graph| graph.token.replay_stats())
            .unwrap_or_default()
    }

    /// Retention counters for the recorded prefill scheme.
    pub fn prefill_replay_stats(&self) -> goldy::ReplayStats {
        self.graph
            .as_ref()
            .map(|graph| graph.prefill_token.replay_stats())
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    fn record_backbone(
        &self,
        token: &mut Scheme,
        order: &[Visit],
        states: &[DecodeLayerState],
        step: &Buffer,
        h: &Tensor,
        h2: &Tensor,
        h_snap: &Tensor,
        exit: &Tensor,
        tape: &Tensor,
        msg_keys: &Tensor,
        messages_buf: &Tensor,
        n_keys: u32,
        key_start: u32,
    ) -> Result<()> {
        let spec = self.spec;
        let hidden = spec.hidden;
        let schedule = spec.schedule;
        let n_loop = schedule.n_loop();
        let slab = self.weight_slab.as_ref();
        let modules = &self.modules;
        let embedder = &self.embedder;
        let embed_table = self.embed_table.view(slab);
        let embed_norm_w = self.embed_norm_w.view(slab);
        let norm = modules.norm();
        token.group("embed", |scheme| {
            let embed_raw =
                scheme.temporary_tensor(TensorShape::vector(hidden), TensorDType::F32)?;
            embedder.record(scheme, embed_table, step, embed_raw)?;
            norm.record(scheme, embed_raw, embed_norm_w, h.view())?;
            Ok(())
        })?;

        let mut src_is_h = true;
        let mut visit_at = 0usize;
        let record_visit =
            |token: &mut Scheme, index: usize, visit: &Visit, src_is_h: bool| -> Result<bool> {
                let n_blocks = blocks_before(schedule, visit.layer, visit.pass);
                let (src, dst) = if src_is_h {
                    (h.view(), h2.view())
                } else {
                    (h2.view(), h.view())
                };
                let messages = if visit.pass > 0 {
                    Some(message_views(
                        messages_buf,
                        visit.layer - schedule.loop_start,
                        hidden,
                    )?)
                } else {
                    None
                };
                let (layer_spec, _) = self.layer_configs[visit.layer as usize];
                let weights = &self.weights[visit.layer as usize];
                let state = &states[index];
                token.group(format!("visit-{index}"), |scheme| {
                    modules.record_layer(
                        scheme,
                        layer_spec,
                        src,
                        tape.view(),
                        n_blocks,
                        messages,
                        weights,
                        state,
                        step,
                        dst,
                    )
                })?;
                Ok(!src_is_h)
            };
        for layer in 0..schedule.loop_start {
            let visit = &order[visit_at];
            debug_assert_eq!(visit.layer, layer);
            src_is_h = record_visit(token, visit_at, visit, src_is_h)?;
            visit_at += 1;
        }
        let ops = modules.ops();
        token.group("snap", |scheme| {
            ops.recorder(scheme)
                .copy("snap_hidden", h.view(), h_snap.view())
        })?;
        let depth = modules.depth();
        let scale = modules.scale();
        for pass in 0..schedule.passes {
            if pass > 0 {
                token.group(format!("keys-{pass}"), |scheme| {
                    for slot in 0..n_keys {
                        let src = tape
                            .view()
                            .narrow(0, key_start + slot, 1)?
                            .reshape(&[hidden])?;
                        depth.store_row(scheme, src, msg_keys.view(), slot)?;
                    }
                    Ok(())
                })?;
                if let Some(message_query_slice) = self.message_query.as_ref() {
                    let message_query = message_query_slice.view(slab);
                    token.group(format!("messages-{pass}"), |scheme| {
                        // Every loop layer's four message queries read the same keys and
                        // partial, so one mix covers them all.
                        if n_loop == 0 {
                            return Ok(());
                        }
                        depth.mix(
                            scheme,
                            msg_keys.view(),
                            exit.view(),
                            message_query,
                            messages_buf
                                .view()
                                .narrow(0, 0, n_loop)?
                                .reshape(&[n_loop * 4, hidden])?,
                            n_keys,
                            DEPTH_RMS_EPS,
                            scale,
                        )
                    })?;
                }
                token.group(format!("restore-{pass}"), |scheme| {
                    ops.recorder(scheme)
                        .copy("restore_hidden", h_snap.view(), h.view())
                })?;
            }
            for _layer in schedule.loop_start..schedule.loop_end {
                let visit = &order[visit_at];
                src_is_h = record_visit(token, visit_at, visit, src_is_h)?;
                visit_at += 1;
            }
            token.group(format!("exit-{pass}"), |scheme| {
                ops.recorder(scheme)
                    .copy("pass_exit", h.view(), exit.view())
            })?;
        }
        for layer in schedule.loop_end..schedule.layers {
            let visit = &order[visit_at];
            debug_assert_eq!(visit.layer, layer);
            src_is_h = record_visit(token, visit_at, visit, src_is_h)?;
            visit_at += 1;
        }
        let _ = src_is_h;
        if visit_at != order.len() {
            bail!("recorded {visit_at} visits, schedule has {}", order.len());
        }
        Ok(())
    }

    fn record(&self, ctx: &GoldyContext) -> Result<Graph> {
        let spec = self.spec;
        let hidden = spec.hidden;
        let schedule = spec.schedule;
        let order = visit_order(schedule);
        if order.len() != schedule.visits() as usize {
            bail!("visit list {} != {}", order.len(), schedule.visits());
        }
        let (n_keys, key_start) = if schedule.n_loop() == 0 {
            (0, 0)
        } else {
            let end_len = blocks_before(schedule, schedule.loop_end, 0);
            let key_start = message_key_start(schedule);
            if end_len < key_start {
                bail!("message key slice starts past the loop tape");
            }
            (end_len - key_start, key_start)
        };
        let tape_rows = blocks_before(schedule, schedule.layers, 0).max(1);
        let cap = spec.seq.max(spec.window);
        let runtime = &self.runtime;
        let h = zeros(runtime, &[hidden])?;
        let h2 = zeros(runtime, &[hidden])?;
        let h_snap = zeros(runtime, &[hidden])?;
        let exit = zeros(runtime, &[hidden])?;
        let tape = zeros(runtime, &[tape_rows, hidden])?;
        let msg_keys = zeros(runtime, &[n_keys.max(1), hidden])?;
        let n_loop = schedule.n_loop();
        let messages_buf = zeros(runtime, &[n_loop.max(1), 4, hidden])?;
        let logits = zeros(runtime, &[spec.vocab])?;

        let state_specs: Vec<DecodeLayerStateSpec> = order
            .iter()
            .map(|visit| {
                let window = if schedule.is_full(visit.layer) {
                    0
                } else {
                    spec.window
                };
                DecodeLayerStateSpec {
                    window,
                    capacity: cap,
                    kv_heads: spec.kv_heads,
                    head_dim: spec.head_dim,
                    q_heads: spec.q_heads,
                    kernel: spec.conv_kernel,
                    post_conv_hidden: Some(hidden),
                }
            })
            .collect();
        let states = DecodeLayerState::allocate_packed(runtime, &state_specs)?;

        let step = runtime.acquire_buffer_with_data(
            &[ammon::kernels::DecodeStep {
                token: 0,
                position: 0,
            }],
            BufferKind::Scattered,
        )?;
        let exchange = MemoryExchange::new(ctx);

        let mut prefill_token = Scheme::new(ctx);
        configure_inference_scheme(&mut prefill_token);
        prefill_token.set_automatic_fusion(true);
        let prefill_deposit = exchange.bind_deposit_with_depth(
            &mut prefill_token,
            ammon::kernels::DecodeStep::deposit_target(&step),
            PREFILL_PIPELINE_DEPTH,
        )?;
        self.record_backbone(
            &mut prefill_token,
            &order,
            &states,
            &step,
            &h,
            &h2,
            &h_snap,
            &exit,
            &tape,
            &msg_keys,
            &messages_buf,
            n_keys,
            key_start,
        )?;

        let mut token = Scheme::new(ctx);
        configure_inference_scheme(&mut token);
        token.set_automatic_fusion(true);
        let deposit = exchange.bind_deposit(
            &mut token,
            ammon::kernels::DecodeStep::deposit_target(&step),
        )?;
        self.record_backbone(
            &mut token,
            &order,
            &states,
            &step,
            &h,
            &h2,
            &h_snap,
            &exit,
            &tape,
            &msg_keys,
            &messages_buf,
            n_keys,
            key_start,
        )?;

        let slab = self.weight_slab.as_ref();
        let modules = &self.modules;
        let norm = modules.norm();
        let depth = modules.depth();
        let scale = modules.scale();
        let n_final = blocks_before(schedule, schedule.layers, 0);
        let final_query = self.final_query.view(slab);
        let final_norm_w = self.final_norm_w.view(slab);
        let lm_head_w = self.lm_head_w.view(slab);
        let head = modules.linear();
        let softcap = &self.softcap;
        token.group("finish", |scheme| {
            let f = TensorDType::F32;
            let final_mix = scheme.temporary_tensor(TensorShape::matrix(1, hidden), f)?;
            let final_hidden = scheme.temporary_tensor(TensorShape::vector(hidden), f)?;
            let pre_logits = scheme.temporary_tensor(TensorShape::vector(spec.vocab), f)?;
            depth.mix(
                scheme,
                tape.view(),
                h.view(),
                final_query,
                final_mix,
                n_final,
                DEPTH_RMS_EPS,
                scale,
            )?;
            norm.record(
                scheme,
                final_mix.reshape(&[hidden])?,
                final_norm_w,
                final_hidden,
            )?;
            head.record(scheme, lm_head_w, final_hidden, pre_logits)?;
            softcap.record(scheme, pre_logits, logits.view())?;
            Ok(())
        })?;
        let logits_sink = exchange
            .bind_host_sink(&mut token, logits.buffer())
            .context("logits sink")?;

        Ok(Graph {
            ctx: ctx.clone(),
            step,
            prefill_pacing: goldy::FrameOrchestrator::new(ctx, PREFILL_PIPELINE_DEPTH),
            prefill_deposit,
            prefill_token,
            deposit,
            token,
            logits_sink,
            states,
            h,
            h2,
            h_snap,
            exit,
            tape,
            msg_keys,
            messages_buf,
            logits,
        })
    }
}

fn visit_order(schedule: LoopSchedule) -> Vec<Visit> {
    let mut order = Vec::new();
    for layer in 0..schedule.loop_start {
        order.push(Visit { layer, pass: 0 });
    }
    for pass in 0..schedule.passes {
        for layer in schedule.loop_start..schedule.loop_end {
            order.push(Visit { layer, pass });
        }
    }
    for layer in schedule.loop_end..schedule.layers {
        order.push(Visit { layer, pass: 0 });
    }
    order
}

fn message_views(
    messages: &Tensor,
    local: u32,
    hidden: u32,
) -> Result<[TensorView<'_>; 4], GoldyError> {
    let row = messages.view().narrow(0, local, 1)?.reshape(&[4, hidden])?;
    Ok([
        row.narrow(0, 0, 1)?.reshape(&[hidden])?,
        row.narrow(0, 1, 1)?.reshape(&[hidden])?,
        row.narrow(0, 2, 1)?.reshape(&[hidden])?,
        row.narrow(0, 3, 1)?.reshape(&[hidden])?,
    ])
}

fn zeros(runtime: &Runtime, dims: &[u32]) -> Result<Tensor> {
    Ok(Tensor::zeros(
        runtime,
        TensorShape::from_dims(dims)?,
        TensorDType::F32,
    )?)
}

fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn take_f32(file: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = file
        .tensor(name)
        .map_err(|err| anyhow::anyhow!("missing `{name}`: {err}"))?;
    if view.dtype() != Dtype::F32 {
        bail!("`{name}` is {:?}, expected F32", view.dtype());
    }
    Ok((view.shape().to_vec(), bytes_f32(view.data())))
}

fn take(file: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view = file
        .tensor(name)
        .map_err(|err| anyhow::anyhow!("missing `{name}` ({shape:?}): {err}"))?;
    if view.dtype() != Dtype::F32 {
        bail!("`{name}` is {:?}, expected F32", view.dtype());
    }
    if view.shape() != shape {
        bail!("`{name}` has shape {:?}, expected {shape:?}", view.shape());
    }
    Ok(bytes_f32(view.data()))
}

fn pack_query(
    builder: &mut WeightSlabBuilder,
    file: &SafeTensors<'_>,
    name: &str,
    rows: u32,
    hidden: u32,
) -> Result<WeightSlice> {
    let view = file
        .tensor(name)
        .map_err(|err| anyhow::anyhow!("missing `{name}`: {err}"))?;
    if view.dtype() != Dtype::F32 {
        bail!("`{name}` is {:?}, expected F32", view.dtype());
    }
    let data = bytes_f32(view.data());
    let shape = view.shape();
    let n = (rows as usize) * (hidden as usize);
    let ok = data.len() == n
        && (shape == [rows as usize, hidden as usize]
            || shape == [n]
            || shape == [(rows / 4) as usize, 4, hidden as usize]
            || (rows == 1 && (shape == [hidden as usize] || shape == [1, hidden as usize])));
    if !ok {
        bail!("`{name}` has shape {shape:?}, expected [{rows}, {hidden}]");
    }
    builder.push(&data, &[rows, hidden])
}

/// Read a flat or nested config object.
///
/// Each field is the last `"name": number` in the text, so a nested
/// `text_config` overrides a top-level copy. Hugging Face aliases
/// (`hidden_size`, `num_hidden_layers`, `num_attention_heads`,
/// `num_key_value_heads`, `intermediate_size`, `num_local_experts`,
/// `num_experts_per_tok`, `vocab_size`, `max_position_embeddings`,
/// `sliding_window`, `rms_norm_eps`) are accepted beside the short names.
pub fn spec_from_config(text: &str) -> Result<ForwardSpec> {
    let number = |names: &[&str]| -> Result<f64> {
        let mut found = None;
        for name in names {
            let mut rest = text;
            let needle = format!("\"{name}\"");
            while let Some(at) = rest.find(&needle) {
                let after = &rest[at + needle.len()..];
                let after = after.trim_start();
                let Some(after) = after.strip_prefix(':') else {
                    rest = &rest[at + needle.len()..];
                    continue;
                };
                let after = after.trim_start();
                let end = after
                    .find(|ch: char| {
                        !(ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E'))
                    })
                    .unwrap_or(after.len());
                if let Ok(value) = after[..end].parse::<f64>() {
                    found = Some(value);
                }
                rest = &rest[at + needle.len()..];
            }
        }
        found.with_context(|| format!("config is missing {}", names[0]))
    };
    let whole = |names: &[&str]| -> Result<u32> {
        let value = number(names)?;
        if value < 0.0 || value.fract() != 0.0 {
            bail!("config {} is not a whole number ({value})", names[0]);
        }
        Ok(value as u32)
    };
    Ok(ForwardSpec {
        schedule: LoopSchedule {
            layers: whole(&["num_hidden_layers", "layers"])?,
            block: whole(&["block"])?,
            loop_start: whole(&["loop_start"])?,
            loop_end: whole(&["loop_end"])?,
            passes: whole(&["passes"])?,
        },
        hidden: whole(&["hidden_size", "hidden"])?,
        q_heads: whole(&["num_attention_heads", "q_heads"])?,
        kv_heads: whole(&["num_key_value_heads", "kv_heads"])?,
        head_dim: whole(&["head_dim"])?,
        d_rel: whole(&["d_rel"])?,
        rel_extent: whole(&["rel_extent"])?,
        window: whole(&["sliding_window", "window"])?,
        conv_kernel: whole(&["conv_kernel"])?,
        experts: whole(&["num_local_experts", "experts"])?,
        top_k: whole(&["num_experts_per_tok", "top_k"])?,
        intermediate: whole(&["intermediate_size", "intermediate"])?,
        gate_rank: whole(&["gate_rank"])?,
        vocab: whole(&["vocab_size", "vocab"])?,
        seq: whole(&["max_position_embeddings", "seq"])?,
        scalars: DecodeLayerScalars {
            rms_eps: number(&["rms_norm_eps", "rms_eps"])? as f32,
            qk_clip: number(&["qk_clip"])? as f32,
            rel_clip: number(&["rel_clip"])? as f32,
            route_scale: number(&["route_scale"])? as f32,
            gate_cap: number(&["gate_cap"])? as f32,
            up_cap: number(&["up_cap"])? as f32,
            log_alpha: number(&["log_alpha"])? as f32,
            log_floor: number(&["log_floor"])? as f32,
        },
        logit_cap: number(&["logit_cap"])? as f32,
    })
}

/// Header, prompt tokens, and teacher-forced logits from `mini_forward.bin`.
pub fn read_golden(bytes: &[u8]) -> Result<(ForwardSpec, Vec<u32>, Vec<f32>)> {
    let mut at = 0usize;
    let u32_at = |at: &mut usize| -> Result<u32> {
        let bytes = bytes
            .get(*at..*at + 4)
            .context("golden truncated")?
            .try_into()
            .unwrap();
        *at += 4;
        Ok(u32::from_le_bytes(bytes))
    };
    let f32_at = |at: &mut usize| -> Result<f32> {
        let bytes = bytes
            .get(*at..*at + 4)
            .context("golden truncated")?
            .try_into()
            .unwrap();
        *at += 4;
        Ok(f32::from_le_bytes(bytes))
    };
    let magic = u32_at(&mut at)?;
    if magic != 0x494E_4B4D {
        bail!("golden magic {magic:#x}");
    }
    let version = u32_at(&mut at)?;
    if version != 1 {
        bail!("golden version {version}");
    }
    let hidden = u32_at(&mut at)?;
    let layers = u32_at(&mut at)?;
    let block = u32_at(&mut at)?;
    let loop_start = u32_at(&mut at)?;
    let loop_end = u32_at(&mut at)?;
    let passes = u32_at(&mut at)?;
    let mut spec = ForwardSpec {
        schedule: LoopSchedule {
            layers,
            block,
            loop_start,
            loop_end,
            passes,
        },
        hidden,
        q_heads: u32_at(&mut at)?,
        kv_heads: u32_at(&mut at)?,
        head_dim: u32_at(&mut at)?,
        d_rel: u32_at(&mut at)?,
        rel_extent: u32_at(&mut at)?,
        window: u32_at(&mut at)?,
        conv_kernel: u32_at(&mut at)?,
        experts: u32_at(&mut at)?,
        top_k: u32_at(&mut at)?,
        intermediate: u32_at(&mut at)?,
        gate_rank: u32_at(&mut at)?,
        vocab: u32_at(&mut at)?,
        seq: u32_at(&mut at)?,
        scalars: DecodeLayerScalars {
            rms_eps: f32_at(&mut at)?,
            qk_clip: f32_at(&mut at)?,
            rel_clip: f32_at(&mut at)?,
            route_scale: f32_at(&mut at)?,
            gate_cap: f32_at(&mut at)?,
            up_cap: f32_at(&mut at)?,
            log_alpha: 0.0,
            log_floor: 0.0,
        },
        logit_cap: f32_at(&mut at)?,
    };
    spec.scalars.log_alpha = f32_at(&mut at)?;
    spec.scalars.log_floor = f32_at(&mut at)?;
    let mut tokens = Vec::with_capacity(spec.seq as usize);
    for _ in 0..spec.seq {
        tokens.push(u32_at(&mut at)?);
    }
    let mut logits = Vec::with_capacity((spec.seq * spec.vocab) as usize);
    for _ in 0..spec.seq * spec.vocab {
        logits.push(f32_at(&mut at)?);
    }
    if at != bytes.len() {
        bail!("golden has {} trailing bytes", bytes.len() - at);
    }
    Ok((spec, tokens, logits))
}

#[cfg(test)]
mod tests {
    use super::spec_from_config;

    #[test]
    fn config_prefers_the_nested_copy() {
        let text = r#"{
            "hidden_size": 1,
            "text_config": {
                "num_hidden_layers": 12, "block": 6, "loop_start": 12, "loop_end": 12, "passes": 0,
                "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 32, "d_rel": 8, "rel_extent": 16, "sliding_window": 8,
                "conv_kernel": 4, "num_local_experts": 8, "num_experts_per_tok": 2,
                "intermediate_size": 64, "gate_rank": 1, "vocab_size": 250,
                "max_position_embeddings": 8, "rms_norm_eps": 1e-5, "qk_clip": 0.15,
                "rel_clip": 0.35, "route_scale": 8, "gate_cap": 0.05, "up_cap": 0.05,
                "log_alpha": 0.1, "log_floor": 4, "logit_cap": 0.05
            }
        }"#;
        let spec = spec_from_config(text).unwrap();
        assert_eq!(spec.hidden, 64);
        assert_eq!(spec.schedule.layers, 12);
        assert_eq!(spec.vocab, 250);
        assert!((spec.scalars.rms_eps - 1e-5).abs() < 1e-8);
    }
}
