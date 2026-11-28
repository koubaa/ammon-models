//! Host packing of a Hugging Face Llama checkpoint onto weight slabs.
//!
//! Matrices keep the checkpoint's element type (BF16 for SmolLM2) and are packed
//! as stored; Ammon's blocks read BF16 weights on the device. Norm gains are
//! widened to f32 (exact), which Ammon's RMSNorm reads. Matrices are packed in
//! checkpoint order, then the gains, onto slabs of at most [`SLAB_BYTES`], so every slab binds
//! within Vulkan's storage-buffer range on lavapipe (128 MiB). A tensor never
//! straddles two slabs.
//!
//! Hugging Face Llama rotates each head's halves (`rotate_half`); the attention
//! block is configured with [`ammon::RopeLayout::SplitHalves`], so Q and K rows
//! stay in checkpoint order.

use crate::config::Config;
use crate::layer::LayerSpec;
use ammon::checkpoint::MappedCheckpoint;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

/// Largest slab: 128 MiB.
pub const SLAB_BYTES: u64 = 128 << 20;

/// How a tensor's elements are stored on its slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    F32,
    Bf16,
}

impl Element {
    pub fn bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    #[cfg(feature = "gpu")]
    fn dtype(self) -> goldy::TensorDType {
        match self {
            Self::F32 => goldy::TensorDType::F32,
            Self::Bf16 => goldy::TensorDType::BF16,
        }
    }
}

/// Where one tensor lives: a slab, an offset into it counted in the tensor's
/// own elements, and its shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightSlice {
    pub slab: usize,
    pub offset: u64,
    pub element: Element,
    pub dims: Vec<u32>,
}

impl WeightSlice {
    pub fn numel(&self) -> u64 {
        self.dims.iter().map(|&d| u64::from(d)).product()
    }

    #[cfg(feature = "gpu")]
    pub fn view<'a>(&self, slabs: &'a [goldy::Tensor]) -> Result<goldy::TensorView<'a>> {
        let slab = slabs
            .get(self.slab)
            .with_context(|| format!("weight slab {} is not uploaded", self.slab))?;
        let shape = goldy::TensorShape::from_dims(&self.dims)?;
        Ok(goldy::TensorView::packed_at(
            slab.buffer(),
            self.element.dtype(),
            self.offset,
            shape,
        )?)
    }
}

/// Packs tensors onto slabs of at most `limit` bytes each, every tensor aligned
/// to its element size.
pub struct SlabBuilder {
    limit: u64,
    slabs: Vec<Vec<u8>>,
}

impl SlabBuilder {
    pub fn new(limit: u64) -> Self {
        Self {
            limit,
            slabs: Vec::new(),
        }
    }

    pub fn push(&mut self, bytes: &[u8], element: Element, dims: &[u32]) -> Result<WeightSlice> {
        let size = element.bytes();
        let numel: u64 = dims.iter().map(|&d| u64::from(d)).product();
        ensure!(
            numel * size == bytes.len() as u64,
            "tensor {dims:?} needs {} bytes, got {}",
            numel * size,
            bytes.len()
        );
        ensure!(
            bytes.len() as u64 <= self.limit,
            "tensor {dims:?} ({} bytes) exceeds the {}-byte slab",
            bytes.len(),
            self.limit
        );
        let start = |slab: &Vec<u8>| (slab.len() as u64).next_multiple_of(size);
        let fits = self
            .slabs
            .last()
            .is_some_and(|slab| start(slab) + bytes.len() as u64 <= self.limit);
        if !fits {
            self.slabs.push(Vec::new());
        }
        let slab = self.slabs.len() - 1;
        let current = &mut self.slabs[slab];
        let at = start(current);
        current.resize(at as usize, 0);
        current.extend_from_slice(bytes);
        Ok(WeightSlice {
            slab,
            offset: at / size,
            element,
            dims: dims.to_vec(),
        })
    }

    /// Each slab's bytes, padded to whole 32-bit words.
    pub fn finish(self) -> Vec<Vec<u8>> {
        self.slabs
            .into_iter()
            .map(|mut slab| {
                slab.resize(slab.len().next_multiple_of(4), 0);
                slab
            })
            .collect()
    }
}

/// Every tensor's slice. `lm_head` is `embed` when the embeddings are tied.
#[derive(Clone, Debug)]
pub struct WeightMap {
    pub embed: WeightSlice,
    pub layers: Vec<LayerSpec>,
    pub final_norm: WeightSlice,
    pub lm_head: WeightSlice,
}

/// A packed checkpoint, ready to upload.
pub struct HostWeights {
    pub config: Config,
    pub slabs: Vec<Vec<u8>>,
    pub map: WeightMap,
}

impl HostWeights {
    /// `config.json` and `model.safetensors` from `dir`.
    pub fn read_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let config = Config::read_path(dir.join("config.json"))?;
        let path = dir.join("model.safetensors");
        let checkpoint = MappedCheckpoint::open(&path)
            .with_context(|| format!("open checkpoint {}", path.display()))?;
        Self::pack(config, &checkpoint, SLAB_BYTES)
    }

    pub fn pack(config: Config, checkpoint: &MappedCheckpoint, limit: u64) -> Result<Self> {
        config.validate()?;
        let mut builder = SlabBuilder::new(limit);
        let (hidden, inter, kv) = (config.hidden, config.intermediate, config.kv_dim());
        let check = |name: &str, dims: &[u32]| -> Result<()> {
            let tensor = checkpoint.get(name)?;
            let want: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
            if tensor.shape != want {
                bail!("`{name}` is {:?}, expected {dims:?}", tensor.shape);
            }
            Ok(())
        };
        let mut matrix = |name: &str, dims: &[u32]| -> Result<WeightSlice> {
            check(name, dims)?;
            let tensor = checkpoint.get(name)?;
            let element = match tensor.dtype.as_str() {
                "F32" => Element::F32,
                "BF16" => Element::Bf16,
                other => bail!("`{name}` is {other}; matrices are F32 or BF16"),
            };
            builder.push(checkpoint.bytes(tensor), element, dims)
        };
        let mut gains = Vec::new();
        let mut gain = |name: &str| -> Result<usize> {
            gains.push((name.to_string(), read_f32(checkpoint, name)?));
            Ok(gains.len() - 1)
        };

        let embed = matrix("model.embed_tokens.weight", &[config.vocab, hidden])?;
        let mut layers = Vec::with_capacity(config.layers as usize);
        let mut norms = Vec::with_capacity(config.layers as usize);
        for layer in 0..config.layers {
            let name = |suffix: &str| format!("model.layers.{layer}.{suffix}");
            norms.push((
                gain(&name("input_layernorm.weight"))?,
                gain(&name("post_attention_layernorm.weight"))?,
            ));
            layers.push([
                matrix(&name("self_attn.q_proj.weight"), &[hidden, hidden])?,
                matrix(&name("self_attn.k_proj.weight"), &[kv, hidden])?,
                matrix(&name("self_attn.v_proj.weight"), &[kv, hidden])?,
                matrix(&name("self_attn.o_proj.weight"), &[hidden, hidden])?,
                matrix(&name("mlp.gate_proj.weight"), &[inter, hidden])?,
                matrix(&name("mlp.up_proj.weight"), &[inter, hidden])?,
                matrix(&name("mlp.down_proj.weight"), &[hidden, inter])?,
            ]);
        }
        let final_gain = gain("model.norm.weight")?;
        let lm_head = if config.tie_word_embeddings {
            embed.clone()
        } else {
            matrix("lm_head.weight", &[config.vocab, hidden])?
        };

        let mut packed = Vec::with_capacity(gains.len());
        for (name, values) in &gains {
            ensure!(
                values.len() == hidden as usize,
                "`{name}` has {} values, expected {hidden}",
                values.len()
            );
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            packed.push(builder.push(&bytes, Element::F32, &[hidden])?);
        }
        let layers = layers
            .into_iter()
            .zip(norms)
            .map(
                |([query, key, value, output, gate, up, down], (attn, mlp))| LayerSpec {
                    attn_norm: packed[attn].clone(),
                    query,
                    key,
                    value,
                    output,
                    mlp_norm: packed[mlp].clone(),
                    gate,
                    up,
                    down,
                },
            )
            .collect();
        Ok(Self {
            config,
            slabs: builder.finish(),
            map: WeightMap {
                embed,
                layers,
                final_norm: packed[final_gain].clone(),
                lm_head,
            },
        })
    }
}

/// One tensor's values as f32. A BF16 value is the high half of an f32, so
/// widening it is exact.
fn read_f32(checkpoint: &MappedCheckpoint, name: &str) -> Result<Vec<f32>> {
    let tensor = checkpoint.get(name)?;
    let bytes = checkpoint.bytes(tensor);
    match tensor.dtype.as_str() {
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect()),
        other => bail!("`{name}` is {other}; only F32 and BF16 widen to f32"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slabs_split_without_straddling() {
        let mut builder = SlabBuilder::new(20);
        let a = builder.push(&[1; 12], Element::Bf16, &[2, 3]).unwrap();
        let b = builder.push(&[2; 8], Element::F32, &[2]).unwrap();
        let c = builder.push(&[3; 4], Element::Bf16, &[2]).unwrap();
        assert!(builder.push(&[0; 24], Element::F32, &[6]).is_err());
        assert_eq!((a.slab, a.offset), (0, 0));
        assert_eq!((b.slab, b.offset), (0, 3));
        assert_eq!((c.slab, c.offset), (1, 0));
        let slabs = builder.finish();
        assert_eq!(slabs.len(), 2);
        assert_eq!(slabs[0].len(), 20);
        assert_eq!(slabs[1], [3, 3, 3, 3]);
    }

    #[test]
    fn a_tensor_starts_on_its_element_size() {
        let mut builder = SlabBuilder::new(64);
        let a = builder.push(&[1; 6], Element::Bf16, &[3]).unwrap();
        let b = builder.push(&[2; 4], Element::F32, &[1]).unwrap();
        let c = builder.push(&[3; 2], Element::Bf16, &[1]).unwrap();
        assert_eq!((a.offset, b.offset, c.offset), (0, 2, 6));
        let slabs = builder.finish();
        assert_eq!(slabs[0], [1, 1, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 3, 3, 0, 0]);
    }
}
