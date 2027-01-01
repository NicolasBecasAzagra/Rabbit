// SPDX-License-Identifier: GPL-2.0-only
//! The forward pass with integer activations, for one token or for a batch.
//!
//! The activation that goes into a matrix is quantized once and shared by the
//! products that read it (the query, key and value; the gate and the up
//! projection), and the product of a `Q8B32` matrix with it is the integer
//! kernel of [`crate::q8int`]. A matrix of another type takes the `f32` path.
//!
//! A batch is several tokens that go through every layer together: each weight
//! is read once for all of them, and the attention of a token sees the keys of
//! the tokens before it, those of the batch included. A product gives the same
//! bits for a token whatever the batch holds, so a prompt read in batches ends
//! in the same logits as the same prompt read one token at a time.

use super::{
    add_bias, norm_heads, project, quantized_layout, shared_rows_strided, DType, Error, Layer,
    MatmulClock, Pool, Result, Session, Tensor,
};
use crate::attn;
use crate::fattn;
use crate::fattn_tiled;
use crate::math::{rms_norm, rope_angles_scaled, rope_with};
use crate::matvec;
use crate::q8int::{self, Activation};
use crate::vexp::{self, softmax};

/// Most tokens of a batch.
pub(super) const MAX_BATCH: usize = 256;

/// The parts of the forward pass the profile times separately.
#[derive(Clone, Copy)]
pub(super) enum Phase {
    Embed,
    Norm,
    Quantize,
    ProductsQkv,
    ProductO,
    ProductsGateUp,
    ProductDown,
    ProductOutput,
    RopeCache,
    AttentionScores,
    AttentionSoftmax,
    AttentionValues,
    Silu,
    Residual,
    Transpose,
}

const PHASE_NAMES: [&str; 15] = [
    "embed",
    "norm",
    "quantize",
    "products_qkv",
    "product_o",
    "products_gate_up",
    "product_down",
    "product_output",
    "rope_cache",
    "attention_scores",
    "attention_softmax",
    "attention_values",
    "silu",
    "residual",
    "transpose",
];

/// Time spent in each [`Phase`], when the profile is on.
struct Clock {
    nanos: [u128; PHASE_NAMES.len()],
    /// Nanoseconds of transposing since the last lap, which that lap takes out
    /// of its own phase.
    transposed: u128,
    mark: std::time::Instant,
}

/// The buffers of a batch, allocated once with the session.
pub(super) struct Scratch {
    /// Most tokens of a batch.
    pub(super) batch: usize,
    act_hidden: Vec<Activation>,
    act_attn: Vec<Activation>,
    act_ffn: Vec<Activation>,
    /// The products as `[row][token]`, before they are put in token order.
    tmp: Vec<f32>,
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    /// Sine and cosine of the rotary angles of each token of the batch, as
    /// `[token][frequency]`, for every layer of one pass.
    rope_sin: Vec<f32>,
    rope_cos: Vec<f32>,
    /// `None` unless the model asked for a profile.
    clock: Option<Clock>,
    /// Where the prompt being read starts and how long it is, so that each
    /// token knows how many rows `llama.cpp` would have had in its batch (zero
    /// length outside [`Model::prefill`]: one row).
    pub(super) prompt: (usize, usize),
    /// The buffers of the tiled attention.
    tile: fattn_tiled::Work,
}

/// Charge the time since the last lap, or since the start of the pass, to
/// `phase`. Nothing happens when the profile is off.
fn lap(clock: &mut Option<Clock>, phase: Phase) {
    if let Some(clock) = clock {
        let now = std::time::Instant::now();
        let elapsed = now.duration_since(clock.mark).as_nanos();
        let transposed = std::mem::take(&mut clock.transposed);
        clock.nanos[Phase::Transpose as usize] += transposed;
        clock.nanos[phase as usize] += elapsed.saturating_sub(transposed);
        clock.mark = now;
    }
}

/// Where the transposes of a projection add their time, when the profile is on.
fn transposed(clock: &mut Option<Clock>) -> Option<&mut u128> {
    clock.as_mut().map(|clock| &mut clock.transposed)
}

/// Start timing a pass.
fn start(clock: &mut Option<Clock>) {
    if let Some(clock) = clock {
        clock.mark = std::time::Instant::now();
    }
}

impl Scratch {
    /// The milliseconds of each phase since the last call, and zero them.
    pub(super) fn take_profile(&mut self) -> Option<Vec<(&'static str, f64)>> {
        let clock = self.clock.as_mut()?;
        let report = PHASE_NAMES
            .iter()
            .zip(clock.nanos.iter_mut())
            .map(|(name, nanos)| (*name, std::mem::take(nanos) as f64 / 1.0e6))
            .collect();
        Some(report)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        batch: usize,
        hidden: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn: usize,
        vocab: usize,
        head_dim: usize,
        profile: bool,
    ) -> Result<Self> {
        let slots = |columns: usize| -> Result<Vec<Activation>> {
            (0..batch).map(|_| Activation::new(columns)).collect()
        };
        let widest = hidden.max(q_dim).max(kv_dim).max(ffn);
        Ok(Self {
            batch,
            act_hidden: slots(hidden)?,
            act_attn: slots(q_dim)?,
            act_ffn: slots(ffn)?,
            tmp: vec![0.0; (widest * batch).max(vocab)],
            x: vec![0.0; batch * hidden],
            norm: vec![0.0; batch * hidden],
            q: vec![0.0; batch * q_dim],
            k: vec![0.0; batch * kv_dim],
            v: vec![0.0; batch * kv_dim],
            attn: vec![0.0; batch * q_dim],
            projected: vec![0.0; batch * hidden],
            gate: vec![0.0; batch * ffn],
            up: vec![0.0; batch * ffn],
            rope_sin: vec![0.0; batch * (head_dim / 2)],
            rope_cos: vec![0.0; batch * (head_dim / 2)],
            clock: profile.then(|| Clock {
                nanos: [0; PHASE_NAMES.len()],
                transposed: 0,
                mark: std::time::Instant::now(),
            }),
            prompt: (0, 0),
            tile: fattn_tiled::Work::default(),
        })
    }
}

/// Print the hash of a tensor of the first two layers, as `llama_trace.cpp` does
/// for the tensor of the same name in `llama.cpp`: FNV-1a 64 over the little
/// endian bytes of the whole tensor and of each of its first six tokens.
#[cfg(feature = "trace")]
fn trace(name: &str, layer: usize, data: &[f32], tokens: usize) {
    fn fnv(values: &[f32]) -> u64 {
        let mut hash = 1469598103934665603u64;
        for value in values {
            for byte in value.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(1099511628211);
            }
        }
        hash
    }
    if layer < 2 && tokens > 0 {
        let rows: Vec<String> = data
            .chunks(data.len() / tokens)
            .take(6)
            .map(|row| format!("{:016x}", fnv(row)))
            .collect();
        eprintln!("ROWS name={name}-{layer} {}", rows.join(" "));
        eprintln!(
            "TRACE name={name}-{layer} hash={:016x} v={},{},{},{}",
            fnv(data),
            data[0],
            data[1],
            data[2],
            data[3]
        );
    }
}

#[cfg(not(feature = "trace"))]
#[inline(always)]
fn trace(_name: &str, _layer: usize, _data: &[f32], _tokens: usize) {}

/// Multiply `matrix` by `count` vectors of `inputs` (token order), writing
/// `count` vectors of `out` (token order), and return the multiply accumulates.
///
/// A `Q8B32` matrix is multiplied with the quantized `acts`; any other matrix
/// takes the `f32` product for each vector. The time of the final transpose is
/// added to `transposed` when it is given.
#[allow(clippy::too_many_arguments)]
fn project_tokens(
    matrix: &Tensor<'_>,
    acts: &[Activation],
    inputs: &[f32],
    count: usize,
    pool: &mut Option<Pool>,
    tmp: &mut [f32],
    out: &mut [f32],
    transposed: Option<&mut u128>,
) -> Result<u64> {
    let rows = matrix.shape().first().copied().unwrap_or(0);
    let columns = matrix.shape().last().copied().unwrap_or(0);
    if rows == 0 || columns == 0 || inputs.len() != count * columns || out.len() != count * rows {
        return Err(Error::new(format!(
            "model: projection of {} has a shape that disagrees with its buffers",
            matrix.name
        )));
    }
    if matrix.dtype() != DType::Q8B32 || matrix.float_kernel {
        let mut macs = 0;
        for (input, out) in inputs.chunks_exact(columns).zip(out.chunks_exact_mut(rows)) {
            macs += project(matrix, input, pool, out)?;
        }
        return Ok(macs);
    }
    let acts = &acts[..count];
    if pool.is_none() {
        if let Some((weights, rows_in_mapping)) = matrix.contiguous_quantized() {
            if rows_in_mapping == rows {
                // One thread and every row in the mapping: the kernel writes the
                // products in token order and no pass has to put them there.
                q8int::matmul_transposed(weights, rows, columns, acts, out)?;
                return Ok(matvec::macs(rows, columns) * count as u64);
            }
        }
    }
    let tmp = &mut tmp[..rows * count];
    let mut mapped = 0;
    if let Some((weights, rows_in_mapping)) = matrix.contiguous_quantized() {
        let row_bytes = quantized_layout(DType::Q8B32, columns)?.0;
        shared_rows_strided(
            pool,
            &mut tmp[..rows_in_mapping * count],
            count,
            columns,
            |first, chunk| {
                let rows = chunk.len() / count;
                let weights = &weights[first * row_bytes..][..rows * row_bytes];
                q8int::matmul(weights, rows, columns, acts, chunk)
            },
        )?;
        mapped = rows_in_mapping;
    }
    if mapped < rows {
        // The rows that are not whole in the mapping are copied out one by one.
        let row_bytes = quantized_layout(DType::Q8B32, columns)?.0;
        let mut row_data = vec![0u8; row_bytes];
        for row in mapped..rows {
            matrix
                .mapping
                .copy_bytes(matrix.file_offset + row * row_bytes, &mut row_data)?;
            q8int::matmul(
                &row_data,
                1,
                columns,
                acts,
                &mut tmp[row * count..(row + 1) * count],
            )?;
        }
    }
    let started = transposed.is_some().then(std::time::Instant::now);
    transpose(tmp, out, rows, count);
    if let (Some(started), Some(transposed)) = (started, transposed) {
        *transposed += started.elapsed().as_nanos();
    }
    Ok(matvec::macs(rows, columns) * count as u64)
}

/// Rows of the products that are put in token order together: the writes of
/// one token then cover eight consecutive floats, half a cache line, instead of
/// one float in a line that the next row has to find again.
const TRANSPOSE_ROWS: usize = 8;

/// `out[token * rows + row] = tmp[row * count + token]` for every pair.
fn transpose(tmp: &[f32], out: &mut [f32], rows: usize, count: usize) {
    let mut row = 0;
    while row + TRANSPOSE_ROWS <= rows {
        for token in 0..count {
            let target = &mut out[token * rows + row..][..TRANSPOSE_ROWS];
            for (offset, slot) in target.iter_mut().enumerate() {
                *slot = tmp[(row + offset) * count + token];
            }
        }
        row += TRANSPOSE_ROWS;
    }
    for row in row..rows {
        for token in 0..count {
            out[token * rows + row] = tmp[row * count + token];
        }
    }
}

/// Quantize each of the `count` vectors of `values`, `columns` wide.
fn quantize_all(acts: &mut [Activation], values: &[f32], columns: usize) -> Result<()> {
    for (act, value) in acts.iter_mut().zip(values.chunks_exact(columns)) {
        act.quantize(value)?;
    }
    Ok(())
}

impl Session<'_> {
    /// Run `tokens` through the decoder together. Their logits are not kept,
    /// except those of the last one when `keep_logits` is set.
    pub(super) fn forward_batch(&mut self, tokens: &[u32], keep_logits: bool) -> Result<()> {
        let Some(mut scratch) = self.int.take() else {
            return Err(Error::new("model: the session has no integer scratch"));
        };
        let result = self.forward_batch_with(&mut scratch, tokens, keep_logits);
        self.int = Some(scratch);
        result
    }

    fn forward_batch_with(
        &mut self,
        s: &mut Scratch,
        tokens: &[u32],
        keep_logits: bool,
    ) -> Result<()> {
        let model = self.model;
        let dims = model.dims;
        let count = tokens.len();
        if count == 0 || count > s.batch {
            return Err(Error::new(format!(
                "model: a batch of {count} tokens does not fit {}",
                s.batch
            )));
        }
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= dims.vocab) {
            return Err(Error::new(format!(
                "model: token {token} is outside the vocabulary"
            )));
        }
        let first = self.position;
        let end = first
            .checked_add(count)
            .ok_or_else(|| Error::new("model: context position overflow"))?;
        if end > self.capacity {
            return Err(Error::new("model: context exceeds the key value cache"));
        }
        let hidden = dims.hidden;
        let kv_dim = dims.kv_heads * dims.head_dim;
        let ffn = dims.ffn;
        let cache_stride = self.capacity * kv_dim;
        let mut clock = MatmulClock::new();
        start(&mut s.clock);

        for (token, x) in tokens.iter().zip(s.x.chunks_exact_mut(hidden)) {
            model.embed.read_row(*token as usize, x)?;
        }
        lap(&mut s.clock, Phase::Embed);

        // The angles depend on the position only: one table serves the heads
        // of every layer.
        let half = dims.head_dim / 2;
        if dims.head_dim == 0 || dims.head_dim % 2 != 0 {
            return Err(Error::new(
                "math: RoPE needs an even, non-zero head dimension",
            ));
        }
        for token in 0..count {
            rope_angles_scaled(
                first + token,
                dims.rope_theta,
                dims.head_dim,
                &model.rope_factors,
                &mut s.rope_sin[token * half..(token + 1) * half],
                &mut s.rope_cos[token * half..(token + 1) * half],
            );
        }
        lap(&mut s.clock, Phase::RopeCache);

        for (index, layer) in model.layers.iter().enumerate() {
            self.attention_block(s, layer, index, first, count, cache_stride, &mut clock)?;

            layer.post_norm.read_vector(&mut self.norm_weight)?;
            norm_all(
                &s.x,
                &self.norm_weight,
                dims.eps,
                &mut s.norm,
                hidden,
                count,
            )?;
            lap(&mut s.clock, Phase::Norm);
            trace("ffn_norm", index, &s.norm[..count * hidden], count);
            quantize_all(&mut s.act_hidden, &s.norm[..count * hidden], hidden)?;
            lap(&mut s.clock, Phase::Quantize);
            clock.run(|| {
                project_tokens(
                    &layer.gate_proj,
                    &s.act_hidden,
                    &s.norm[..count * hidden],
                    count,
                    &mut self.pool,
                    &mut s.tmp,
                    &mut s.gate[..count * ffn],
                    transposed(&mut s.clock),
                )
            })?;
            clock.run(|| {
                project_tokens(
                    &layer.up_proj,
                    &s.act_hidden,
                    &s.norm[..count * hidden],
                    count,
                    &mut self.pool,
                    &mut s.tmp,
                    &mut s.up[..count * ffn],
                    transposed(&mut s.clock),
                )
            })?;
            lap(&mut s.clock, Phase::ProductsGateUp);
            trace("ffn_gate", index, &s.gate[..count * ffn], count);
            trace("ffn_up", index, &s.up[..count * ffn], count);
            // The activation of `llama.cpp` for its AVX2 build, the bits of
            // `ggml_vec_swiglu_f32`, on the scalar model or the vector kernel.
            vexp::silu_mul(&mut s.gate[..count * ffn], &s.up[..count * ffn]);
            lap(&mut s.clock, Phase::Silu);
            trace("ffn_swiglu", index, &s.gate[..count * ffn], count);
            quantize_all(&mut s.act_ffn, &s.gate[..count * ffn], ffn)?;
            lap(&mut s.clock, Phase::Quantize);
            clock.run(|| {
                project_tokens(
                    &layer.down_proj,
                    &s.act_ffn,
                    &s.gate[..count * ffn],
                    count,
                    &mut self.pool,
                    &mut s.tmp,
                    &mut s.projected[..count * hidden],
                    transposed(&mut s.clock),
                )
            })?;
            lap(&mut s.clock, Phase::ProductDown);
            trace("ffn_out", index, &s.projected[..count * hidden], count);
            for (slot, value) in s.x[..count * hidden].iter_mut().zip(&s.projected) {
                *slot += value;
            }
            trace("l_out", index, &s.x[..count * hidden], count);
            lap(&mut s.clock, Phase::Residual);
        }

        if keep_logits {
            // Only the last token has logits.
            let last = (count - 1) * hidden;
            model.final_norm.read_vector(&mut self.norm_weight)?;
            rms_norm(
                &s.x[last..last + hidden],
                &self.norm_weight,
                dims.eps,
                &mut s.norm[..hidden],
            )?;
            lap(&mut s.clock, Phase::Norm);
            quantize_all(&mut s.act_hidden[..1], &s.norm[..hidden], hidden)?;
            lap(&mut s.clock, Phase::Quantize);
            clock.run(|| {
                project_tokens(
                    &model.output,
                    &s.act_hidden,
                    &s.norm[..hidden],
                    1,
                    &mut self.pool,
                    &mut s.tmp,
                    &mut self.logits,
                    transposed(&mut s.clock),
                )
            })?;
            lap(&mut s.clock, Phase::ProductOutput);
        }
        self.matmul_macs = self.matmul_macs.saturating_add(clock.macs);
        self.matmul_nanos = self.matmul_nanos.saturating_add(clock.nanos);
        self.position = end;
        Ok(())
    }

    /// The attention half of a layer for a batch: norm, the three projections,
    /// rotary embedding, the key value cache, the attention itself and the
    /// output projection, added to the residual.
    #[allow(clippy::too_many_arguments)]
    fn attention_block(
        &mut self,
        s: &mut Scratch,
        layer: &Layer<'_>,
        index: usize,
        first: usize,
        count: usize,
        cache_stride: usize,
        clock: &mut MatmulClock,
    ) -> Result<()> {
        let dims = self.model.dims;
        let hidden = dims.hidden;
        let q_dim = dims.q_heads * dims.head_dim;
        let kv_dim = dims.kv_heads * dims.head_dim;

        layer.input_norm.read_vector(&mut self.norm_weight)?;
        norm_all(
            &s.x,
            &self.norm_weight,
            dims.eps,
            &mut s.norm,
            hidden,
            count,
        )?;
        lap(&mut s.clock, Phase::Norm);
        trace("attn_norm", index, &s.norm[..count * hidden], count);
        quantize_all(&mut s.act_hidden, &s.norm[..count * hidden], hidden)?;
        lap(&mut s.clock, Phase::Quantize);
        let inputs = &s.norm[..count * hidden];
        clock.run(|| {
            project_tokens(
                &layer.q_proj,
                &s.act_hidden,
                inputs,
                count,
                &mut self.pool,
                &mut s.tmp,
                &mut s.q[..count * q_dim],
                transposed(&mut s.clock),
            )
        })?;
        clock.run(|| {
            project_tokens(
                &layer.k_proj,
                &s.act_hidden,
                inputs,
                count,
                &mut self.pool,
                &mut s.tmp,
                &mut s.k[..count * kv_dim],
                transposed(&mut s.clock),
            )
        })?;
        clock.run(|| {
            project_tokens(
                &layer.v_proj,
                &s.act_hidden,
                inputs,
                count,
                &mut self.pool,
                &mut s.tmp,
                &mut s.v[..count * kv_dim],
                transposed(&mut s.clock),
            )
        })?;
        if let Some([q, k, v]) = &layer.bias {
            add_bias(&mut s.q[..count * q_dim], q);
            add_bias(&mut s.k[..count * kv_dim], k);
            add_bias(&mut s.v[..count * kv_dim], v);
        }
        lap(&mut s.clock, Phase::ProductsQkv);

        let layer_base = index * cache_stride;
        // The attention of `llama.cpp`, bit for bit, where the head size allows it.
        let exact_attention = fattn::supports(dims.head_dim);
        for token in 0..count {
            let position = first + token;
            let q = &mut s.q[token * q_dim..(token + 1) * q_dim];
            let k = &mut s.k[token * kv_dim..(token + 1) * kv_dim];
            if let Some(weight) = &layer.q_norm {
                norm_heads(weight, q, dims, &mut self.norm_weight, &mut self.norm)?;
            }
            if let Some(weight) = &layer.k_norm {
                norm_heads(weight, k, dims, &mut self.norm_weight, &mut self.norm)?;
            }
            let half = dims.head_dim / 2;
            let sin = &s.rope_sin[token * half..(token + 1) * half];
            let cos = &s.rope_cos[token * half..(token + 1) * half];
            for head in q.chunks_exact_mut(dims.head_dim) {
                rope_with(head, sin, cos, dims.rope_interleaved);
            }
            for head in k.chunks_exact_mut(dims.head_dim) {
                rope_with(head, sin, cos, dims.rope_interleaved);
            }
            let base = layer_base + position * kv_dim;
            self.keys[base..base + kv_dim].copy_from_slice(k);
            self.values[base..base + kv_dim]
                .copy_from_slice(&s.v[token * kv_dim..(token + 1) * kv_dim]);
            if exact_attention {
                // The cache of `llama.cpp` holds binary16: what is read back
                // is the value rounded to it.
                fattn::round_f16(&mut self.keys[base..base + kv_dim]);
                fattn::round_f16(&mut self.values[base..base + kv_dim]);
            }
        }

        lap(&mut s.clock, Phase::RopeCache);
        trace("Qcur", index, &s.q[..count * q_dim], count);
        trace("Kcur", index, &s.k[..count * kv_dim], count);
        trace("Vcur", index, &s.v[..count * kv_dim], count);
        let scale = 1.0 / (dims.head_dim as f32).sqrt();
        let group = dims.group_size();
        let mut token = 0;
        while token < count {
            if exact_attention {
                // `llama.cpp` reads a prompt in batches of 512 rows, and a
                // batch of 64 rows or more takes the tiled kernel.
                let (start, length) = s.prompt;
                let relative = (first + token).saturating_sub(start);
                let batch_start = relative / fattn_tiled::BATCH * fattn_tiled::BATCH;
                let rows = length.saturating_sub(batch_start).min(fattn_tiled::BATCH);
                if length != 0 && first + token >= start && rows >= fattn_tiled::USE_FROM {
                    let run = (count - token).min(batch_start + fattn_tiled::BATCH - relative);
                    for head in 0..dims.q_heads {
                        let kv_start = (head / group) * dims.head_dim;
                        let q_start = head * dims.head_dim;
                        fattn_tiled::rows(
                            &s.q[token * q_dim + q_start..],
                            q_dim,
                            run,
                            first + token,
                            &self.keys[layer_base..],
                            &self.values[layer_base..],
                            kv_start,
                            kv_dim,
                            dims.head_dim,
                            scale,
                            &mut s.attn[token * q_dim + q_start..],
                            q_dim,
                            &mut s.tile,
                        );
                        lap(&mut s.clock, Phase::AttentionScores);
                    }
                    token += run;
                    continue;
                }
            }
            let positions = first + token + 1;
            let attn = &mut s.attn[token * q_dim..(token + 1) * q_dim];
            attn.fill(0.0);
            if exact_attention {
                for head in 0..dims.q_heads {
                    let kv_start = (head / group) * dims.head_dim;
                    let q_start = head * dims.head_dim;
                    fattn::row(
                        &s.q[token * q_dim + q_start..][..dims.head_dim],
                        &self.keys[layer_base..],
                        &self.values[layer_base..],
                        kv_start,
                        kv_dim,
                        positions,
                        scale,
                        &mut attn[q_start..q_start + dims.head_dim],
                    );
                    lap(&mut s.clock, Phase::AttentionScores);
                }
                token += 1;
                continue;
            }
            for head in 0..dims.q_heads {
                let kv_start = (head / group) * dims.head_dim;
                let q_start = head * dims.head_dim;
                let q = &s.q[token * q_dim + q_start..][..dims.head_dim];
                attn::scores(
                    q,
                    &self.keys[layer_base..],
                    kv_start,
                    kv_dim,
                    scale,
                    &mut self.scores[..positions],
                );
                lap(&mut s.clock, Phase::AttentionScores);
                softmax(&mut self.scores[..positions])?;
                lap(&mut s.clock, Phase::AttentionSoftmax);
                attn::weighted(
                    &self.scores[..positions],
                    &self.values[layer_base..],
                    kv_start,
                    kv_dim,
                    &mut attn[q_start..q_start + dims.head_dim],
                );
                lap(&mut s.clock, Phase::AttentionValues);
            }
            token += 1;
        }

        trace("kqv_out", index, &s.attn[..count * q_dim], count);
        quantize_all(&mut s.act_attn, &s.attn[..count * q_dim], q_dim)?;
        lap(&mut s.clock, Phase::Quantize);
        clock.run(|| {
            project_tokens(
                &layer.o_proj,
                &s.act_attn,
                &s.attn[..count * q_dim],
                count,
                &mut self.pool,
                &mut s.tmp,
                &mut s.projected[..count * hidden],
                transposed(&mut s.clock),
            )
        })?;
        lap(&mut s.clock, Phase::ProductO);
        trace("attn_out", index, &s.projected[..count * hidden], count);
        for (slot, value) in s.x[..count * hidden].iter_mut().zip(&s.projected) {
            *slot += value;
        }
        trace("ffn_inp", index, &s.x[..count * hidden], count);
        lap(&mut s.clock, Phase::Residual);
        Ok(())
    }
}

/// RMSNorm each of the `count` vectors of `x` into `out`.
fn norm_all(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
    hidden: usize,
    count: usize,
) -> Result<()> {
    for token in 0..count {
        let range = token * hidden..(token + 1) * hidden;
        rms_norm(&x[range.clone()], weight, eps, &mut out[range])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::transpose;

    #[test]
    fn the_blocked_transpose_is_the_plain_one() {
        for rows in [1usize, 7, 8, 9, 16, 23, 64] {
            for count in [1usize, 3, 4, 16] {
                let tmp: Vec<f32> = (0..rows * count).map(|i| i as f32 * 0.5 - 7.0).collect();
                let mut blocked = vec![f32::NAN; rows * count];
                transpose(&tmp, &mut blocked, rows, count);
                for row in 0..rows {
                    for token in 0..count {
                        assert_eq!(
                            blocked[token * rows + row].to_bits(),
                            tmp[row * count + token].to_bits(),
                            "rows {rows}, count {count}"
                        );
                    }
                }
            }
        }
    }
}
