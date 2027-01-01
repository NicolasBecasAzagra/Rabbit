// SPDX-License-Identifier: GPL-2.0-only
//! The model configuration.
//!
//! `config.json` is the source of every dimension and of the generation
//! parameters a `safetensors` file cannot carry. The shape of the tensor
//! directory still has to agree with it, and the model code rejects a file that
//! disagrees, but the config is authoritative: a new checkpoint is a new config
//! and a new set of tensors, not a new binary.
//!
//! RoPE is accepted in both spellings: the flat `rope_theta` and
//! `rope_interleaved` fields this model ships, and the nested
//! `rope_parameters` object some transformers versions emit. The nested value
//! wins when both are present. `prompt_ids` and `expected_tokens` are optional:
//! the synthetic model writes its own prompt, and a reference run can carry the
//! golden tokens, so neither is compiled into the runtime.
//!
//! When the file is absent the reference model defaults are used. Every value
//! records whether it came from the file or from a default, so the serial log
//! can say where each one came from instead of hiding a fallback.
//!
//! A GGUF model carries its own config in its metadata. `config.json` is then
//! optional and adds only `prompt_ids` and `expected_tokens`
//! ([`Config::with_run_fields`]).
//!
//! The scanner is the flat object reader in [`crate::json`]. Unknown fields,
//! such as `torch_dtype` or `max_position_embeddings`, are skipped: they do not
//! change the arithmetic this runtime performs.
//!
//! The runtime derives the head dimension as `hidden_size / num_attention_heads`.
//! A `head_dim` field is read only to check it: a value that differs is
//! refused, never followed. The architecture comes from `model_type` and from
//! the first entry of `architectures`; the two have to agree when both are
//! present, an unknown name is refused, and a config that names neither is a
//! Llama. A config also has to leave out what the runtime does not implement:
//! `attention_bias` (a Qwen2 always has it) and a `rope_scaling` other than the plain one,
//! and for a Qwen2 or a Qwen3 a sliding window and interleaved RoPE, are refused instead of skipped, because
//! skipping them would run a different model than the one the file describes.

use crate::error::{Error, Result};
use crate::json::Scanner;

/// Default hidden size, from the reference SmolLM2-135M configuration.
pub const DEFAULT_HIDDEN_SIZE: usize = 576;
/// Default decoder layer count.
pub const DEFAULT_NUM_HIDDEN_LAYERS: usize = 30;
/// Default query head count.
pub const DEFAULT_NUM_ATTENTION_HEADS: usize = 9;
/// Default key value head count.
pub const DEFAULT_NUM_KEY_VALUE_HEADS: usize = 3;
/// Default feed forward width.
pub const DEFAULT_INTERMEDIATE_SIZE: usize = 1536;
/// Default RMSNorm epsilon.
pub const DEFAULT_RMS_NORM_EPS: f32 = 1e-5;
/// Default RoPE theta.
pub const DEFAULT_ROPE_THETA: f32 = 100_000.0;
/// Default vocabulary size.
pub const DEFAULT_VOCAB_SIZE: usize = 49_152;
/// Default end of sequence token, the reference model value.
pub const DEFAULT_EOS_TOKEN_ID: u32 = 0;

/// The decoder layout a config describes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Architecture {
    /// The Llama layout: no norm on the query and key heads.
    #[default]
    Llama,
    /// The Qwen2 and Qwen2.5 layout: a bias on the query, key and value
    /// projections, and RoPE of the two halves.
    Qwen2,
    /// The Qwen3 layout: an RMSNorm over every query and key head, before RoPE.
    Qwen3,
}

impl Architecture {
    /// Name of the architecture, for messages.
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
        }
    }

    /// The architecture a `model_type` value names.
    fn from_model_type(value: &str) -> Result<Self> {
        match value {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            _ => Err(Error::new(format!(
                "config: unsupported model_type \"{value}\""
            ))),
        }
    }

    /// The architecture an `architectures` entry names.
    fn from_class_name(value: &str) -> Result<Self> {
        match value {
            "LlamaForCausalLM" => Ok(Self::Llama),
            "Qwen2ForCausalLM" => Ok(Self::Qwen2),
            "Qwen3ForCausalLM" => Ok(Self::Qwen3),
            _ => Err(Error::new(format!(
                "config: unsupported architectures entry \"{value}\""
            ))),
        }
    }
}

/// Where one configuration value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The value was present in `config.json`.
    Config,
    /// The file was absent or did not carry the field.
    Default,
    /// The value was read or derived from a GGUF model file.
    Gguf,
}

impl Source {
    /// Short label for the serial log.
    pub fn label(self) -> &'static str {
        match self {
            Self::Config => "config",
            Self::Default => "default",
            Self::Gguf => "gguf",
        }
    }
}

/// One field the runtime reports in the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    /// `hidden_size`.
    HiddenSize,
    /// `num_hidden_layers`.
    NumHiddenLayers,
    /// `num_attention_heads`.
    NumAttentionHeads,
    /// `num_key_value_heads`.
    NumKeyValueHeads,
    /// `intermediate_size`.
    IntermediateSize,
    /// `rms_norm_eps`.
    RmsNormEps,
    /// `rope_theta`.
    RopeTheta,
    /// `vocab_size`.
    VocabSize,
    /// `tie_word_embeddings`.
    TieWordEmbeddings,
    /// `eos_token_id`.
    EosTokenId,
    /// `rope_interleaved`.
    RopeInterleaved,
    /// `prompt_ids`.
    PromptIds,
    /// `expected_tokens`.
    ExpectedTokens,
}

impl Field {
    /// Every field, in log order.
    pub const ALL: [Self; 13] = [
        Self::HiddenSize,
        Self::NumHiddenLayers,
        Self::NumAttentionHeads,
        Self::NumKeyValueHeads,
        Self::IntermediateSize,
        Self::RmsNormEps,
        Self::RopeTheta,
        Self::VocabSize,
        Self::TieWordEmbeddings,
        Self::EosTokenId,
        Self::RopeInterleaved,
        Self::PromptIds,
        Self::ExpectedTokens,
    ];

    /// Name of the field as `config.json` spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::HiddenSize => "hidden_size",
            Self::NumHiddenLayers => "num_hidden_layers",
            Self::NumAttentionHeads => "num_attention_heads",
            Self::NumKeyValueHeads => "num_key_value_heads",
            Self::IntermediateSize => "intermediate_size",
            Self::RmsNormEps => "rms_norm_eps",
            Self::RopeTheta => "rope_theta",
            Self::VocabSize => "vocab_size",
            Self::TieWordEmbeddings => "tie_word_embeddings",
            Self::EosTokenId => "eos_token_id",
            Self::RopeInterleaved => "rope_interleaved",
            Self::PromptIds => "prompt_ids",
            Self::ExpectedTokens => "expected_tokens",
        }
    }
}

/// Every dimension and generation parameter the runtime reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Hidden size.
    pub hidden_size: usize,
    /// Decoder layers.
    pub num_hidden_layers: usize,
    /// Query heads.
    pub num_attention_heads: usize,
    /// Key value heads.
    pub num_key_value_heads: usize,
    /// Feed forward width.
    pub intermediate_size: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE theta.
    pub rope_theta: f32,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// `true` when the output projection reuses the embedding matrix.
    pub tie_word_embeddings: bool,
    /// Token that ends generation, the first one when the file lists several.
    pub eos_token_id: u32,
    /// `true` for interleaved RoPE pairs, `false` for `(i, i + d/2)`.
    pub rope_interleaved: bool,
    /// The decoder layout. A config that names none is a Llama.
    pub architecture: Architecture,
    /// The width of a head when it is not `hidden_size / num_attention_heads`:
    /// a Qwen3 may declare another (Qwen3-0.6B has 16 heads of 128 over 1024).
    /// [`Config::head_dim`] is the width to use.
    pub head_dim: Option<usize>,
    /// Prompt ids, when the model config carries them.
    ///
    /// The synthetic model writes its own prompt here, so one binary can run
    /// both the small development model and the real checkpoint. When the file
    /// omits the field the runtime falls back to the baked reference prompt.
    pub prompt_ids: Option<Vec<u32>>,
    /// Tokens the reference implementation produces, when known.
    ///
    /// The runtime compares against them and fails a mismatch; the value comes
    /// from `reference.json` through the config, never from the binary.
    pub expected_tokens: Option<Vec<u32>>,
    /// Tokens to generate when the command line does not say, for a guest that
    /// gets no argument.
    pub new_tokens: Option<usize>,
    /// Threads that share each matrix product. One when the file says nothing.
    pub threads: Option<usize>,
    /// Integer activations for the `Q8B32` matrices. Off when the file says nothing.
    /// On `x86_64` without AVX2 it is ignored, and the `f32` path runs.
    pub int8: Option<bool>,
    /// Tokens of the prompt that go through a layer together, with `int8`.
    pub batch: Option<usize>,
    /// Print the time of each part of the integer forward pass.
    pub profile: Option<bool>,
    /// The shape of the Q8_0 kernel for four tokens or more: 0 is two rows by
    /// four tokens (the default), 1 to 3 are four rows by two, three and one
    /// token with the scales converted together. Every shape has the same bits;
    /// it is for the measurement that picks one.
    pub q8_shape: Option<usize>,
    /// Run batches of the integer product on the AVX-512 kernel (`q8int::set_avx512`).
    pub avx512: Option<bool>,
    /// `false` skips the pin of the weights, so the first token pays for the
    /// faults of the pages it touches: the first token of a cold start. On when
    /// the file says nothing.
    pub pin: Option<bool>,
    /// `false` leaves the weights on 4 KiB pages, with no `MADV_HUGEPAGE`
    /// advice on the mapping. On when the file says nothing.
    pub huge: Option<bool>,
    /// Positions the model was trained for (`max_position_embeddings`, or the
    /// `context_length` of a GGUF file), when the model says.
    pub context_length: Option<usize>,
    /// The ids after the first of an `eos_token_id` list.
    more_eos: Vec<u32>,
    generation_eos: Vec<u32>,
    sources: [Source; 13],
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hidden_size: DEFAULT_HIDDEN_SIZE,
            num_hidden_layers: DEFAULT_NUM_HIDDEN_LAYERS,
            num_attention_heads: DEFAULT_NUM_ATTENTION_HEADS,
            num_key_value_heads: DEFAULT_NUM_KEY_VALUE_HEADS,
            intermediate_size: DEFAULT_INTERMEDIATE_SIZE,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
            rope_theta: DEFAULT_ROPE_THETA,
            vocab_size: DEFAULT_VOCAB_SIZE,
            tie_word_embeddings: true,
            eos_token_id: DEFAULT_EOS_TOKEN_ID,
            rope_interleaved: false,
            architecture: Architecture::Llama,
            head_dim: None,
            prompt_ids: None,
            expected_tokens: None,
            new_tokens: None,
            threads: None,
            int8: None,
            batch: None,
            profile: None,
            q8_shape: None,
            avx512: None,
            pin: None,
            huge: None,
            context_length: None,
            more_eos: Vec::new(),
            generation_eos: Vec::new(),
            sources: [Source::Default; 13],
        }
    }
}

impl Config {
    /// The reference model defaults, for a boot without `config.json`.
    pub fn defaults() -> Self {
        Self::default()
    }

    /// The width of one attention head: the declared one, or `hidden_size`
    /// over `num_attention_heads`.
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Parse the config object. Absent fields keep their default value.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let (config, declared) = Self::scan(bytes)?;
        config.validate()?.declare(declared)
    }

    /// Read the fields without checking that they describe a model.
    fn scan(bytes: &[u8]) -> Result<(Self, Declared)> {
        let mut config = Self::defaults();
        let mut declared = Declared::default();
        let mut scanner = Scanner::new(bytes);
        let mut flat_theta = None;
        let mut flat_interleaved = None;
        let mut nested_theta = None;
        let mut nested_interleaved = None;

        scanner.skip_whitespace();
        scanner.expect(b'{')?;
        scanner.skip_whitespace();
        if scanner.peek() == Some(b'}') {
            scanner.expect(b'}')?;
            return Ok((config, declared));
        }

        loop {
            scanner.skip_whitespace();
            let key = scanner.parse_string()?;
            scanner.skip_whitespace();
            scanner.expect(b':')?;
            scanner.skip_whitespace();
            match key.as_str() {
                "model_type" => declared.model_type = parse_optional_string(&mut scanner)?,
                "architectures" => declared.class_name = parse_first_string(&mut scanner)?,
                "head_dim" => declared.head_dim = parse_optional_usize(&mut scanner)?,
                "attention_bias" => declared.attention_bias = parse_optional_bool(&mut scanner)?,
                "use_sliding_window" => {
                    declared.use_sliding_window = parse_optional_bool(&mut scanner)?;
                }
                "rope_scaling" => declared.rope_scaling = parse_rope_scaling(&mut scanner)?,
                "layer_types" => declared.other_layer_types = has_other_layer_type(&mut scanner)?,
                "hidden_size" => {
                    config.hidden_size = scanner.parse_usize()?;
                    config.set(Field::HiddenSize);
                }
                "num_hidden_layers" => {
                    config.num_hidden_layers = scanner.parse_usize()?;
                    config.set(Field::NumHiddenLayers);
                }
                "num_attention_heads" => {
                    config.num_attention_heads = scanner.parse_usize()?;
                    config.set(Field::NumAttentionHeads);
                }
                "num_key_value_heads" => {
                    config.num_key_value_heads = scanner.parse_usize()?;
                    config.set(Field::NumKeyValueHeads);
                }
                "intermediate_size" => {
                    config.intermediate_size = scanner.parse_usize()?;
                    config.set(Field::IntermediateSize);
                }
                "rms_norm_eps" => {
                    config.rms_norm_eps = scanner.parse_number()? as f32;
                    config.set(Field::RmsNormEps);
                }
                "rope_theta" => flat_theta = Some(scanner.parse_number()? as f32),
                "vocab_size" => {
                    config.vocab_size = scanner.parse_usize()?;
                    config.set(Field::VocabSize);
                }
                "tie_word_embeddings" => {
                    config.tie_word_embeddings = scanner.parse_bool()?;
                    config.set(Field::TieWordEmbeddings);
                }
                "eos_token_id" => {
                    let mut ids = parse_eos(&mut scanner)?.into_iter();
                    if let Some(first) = ids.next() {
                        config.eos_token_id = first;
                        config.more_eos = ids.collect();
                        config.set(Field::EosTokenId);
                    }
                }
                "rope_interleaved" => flat_interleaved = Some(scanner.parse_bool()?),
                "rope_parameters" => {
                    parse_rope_parameters(
                        &mut scanner,
                        &mut nested_theta,
                        &mut nested_interleaved,
                        &mut declared.rope_parameters_scaled,
                        &mut false,
                    )?;
                }
                "prompt_ids" => {
                    config.prompt_ids = Some(parse_id_array(&mut scanner)?);
                    config.set(Field::PromptIds);
                }
                "expected_tokens" => {
                    config.expected_tokens = Some(parse_id_array(&mut scanner)?);
                    config.set(Field::ExpectedTokens);
                }
                "max_position_embeddings" => {
                    config.context_length = parse_optional_usize(&mut scanner)?.filter(|&n| n > 0);
                }
                "new_tokens" => config.new_tokens = parse_optional_usize(&mut scanner)?,
                "threads" => config.threads = parse_optional_usize(&mut scanner)?,
                "int8" => config.int8 = parse_optional_bool(&mut scanner)?,
                "batch" => config.batch = parse_optional_usize(&mut scanner)?,
                "profile" => config.profile = parse_optional_bool(&mut scanner)?,
                "q8_shape" => config.q8_shape = parse_optional_usize(&mut scanner)?,
                "avx512" => config.avx512 = parse_optional_bool(&mut scanner)?,
                "pin" => config.pin = parse_optional_bool(&mut scanner)?,
                "huge" => config.huge = parse_optional_bool(&mut scanner)?,
                _ => scanner.skip_value()?,
            }
            scanner.skip_whitespace();
            match scanner.bump()? {
                b',' => continue,
                b'}' => break,
                _ => return Err(Error::new("config: expected ',' or '}'")),
            }
        }
        if !scanner.at_end() {
            return Err(Error::new("config: trailing bytes after the object"));
        }
        // A nested `rope_parameters` object is the current spelling; the flat
        // fields are the older one. The nested value wins when both are present.
        if let Some(theta) = nested_theta.or(flat_theta) {
            config.rope_theta = theta;
            config.set(Field::RopeTheta);
        }
        if let Some(interleaved) = nested_interleaved.or(flat_interleaved) {
            config.rope_interleaved = interleaved;
            config.set(Field::RopeInterleaved);
        }
        Ok((config, declared))
    }

    /// Check what the file declares against what the runtime derives and
    /// implements, and take the architecture from it.
    fn declare(mut self, declared: Declared) -> Result<Self> {
        let from_type = declared
            .model_type
            .as_deref()
            .map(Architecture::from_model_type)
            .transpose()?;
        let from_class = declared
            .class_name
            .as_deref()
            .map(Architecture::from_class_name)
            .transpose()?;
        self.architecture = match (from_type, from_class) {
            (Some(a), Some(b)) if a != b => {
                return Err(Error::new(format!(
                    "config: model_type {} and architectures {} name different architectures",
                    a.name(),
                    b.name()
                )));
            }
            (Some(a), _) | (None, Some(a)) => a,
            (None, None) => Architecture::Llama,
        };
        let derived = self.hidden_size / self.num_attention_heads;
        if let Some(head_dim) = declared.head_dim {
            if head_dim != derived {
                // A Qwen3 carries the width of its heads in the file, and the
                // matrices say the same; a Llama is derived and a config that
                // says another width would run a different model.
                if self.architecture != Architecture::Qwen3 {
                    return Err(Error::new(format!(
                        "config: head_dim {head_dim} differs from hidden_size / num_attention_heads {derived}"
                    )));
                }
                if head_dim == 0 || head_dim % 2 != 0 {
                    return Err(Error::new(format!(
                        "config: head_dim {head_dim} is not a positive even number"
                    )));
                }
                self.head_dim = Some(head_dim);
            }
        }
        let name = self.architecture.name();
        // A Qwen2 always has the bias of `q_proj`, `k_proj` and `v_proj`, whether
        // its config says so or not.
        if declared.attention_bias == Some(true) && self.architecture != Architecture::Qwen2 {
            return Err(Error::new(format!(
                "config: {name} attention_bias is not supported"
            )));
        }
        if declared.rope_scaling || declared.rope_parameters_scaled {
            return Err(Error::new(format!(
                "config: {name} rope_scaling is not supported"
            )));
        }
        if self.architecture != Architecture::Llama {
            if declared.other_layer_types {
                return Err(Error::new(format!(
                    "config: {name} layer_types other than full_attention are not supported"
                )));
            }
            if declared.use_sliding_window == Some(true) {
                return Err(Error::new(format!(
                    "config: {name} use_sliding_window is not supported"
                )));
            }
            if self.rope_interleaved {
                return Err(Error::new(format!(
                    "config: {name} rope_interleaved is not supported"
                )));
            }
        }
        Ok(self)
    }

    /// The new tokens a prompt of `prompt` tokens may ask for: `count`, cut to
    /// what is left of the trained context. A prompt that fills it is an error,
    /// because positions past it give wrong text.
    pub fn room(&self, prompt: usize, count: usize) -> Result<usize> {
        match self.context_length {
            Some(limit) if prompt >= limit => Err(Error::new(format!(
                "runtime: the prompt has {prompt} tokens and the context of the model is {limit} tokens"
            ))),
            Some(limit) => Ok(count.min(limit - prompt)),
            None => Ok(count),
        }
    }

    /// The config of a GGUF run: `self`, from the metadata of the model, plus
    /// the prompt and the expected tokens of an optional `config.json`.
    ///
    /// The whole file has to parse, but no other field of it reaches the result,
    /// so the other fields are not checked as a description of a model. The
    /// model refuses a prompt token outside its vocabulary when it reads it.
    pub fn with_run_fields(&self, config_json: Option<&[u8]>) -> Result<Self> {
        let mut config = self.clone();
        if let Some(bytes) = config_json {
            let (file, _) = Self::scan(bytes)?;
            for field in [Field::PromptIds, Field::ExpectedTokens] {
                config.sources[field as usize] = file.source(field);
            }
            config.prompt_ids = file.prompt_ids;
            config.expected_tokens = file.expected_tokens;
            config.new_tokens = file.new_tokens;
            config.threads = file.threads;
            config.int8 = file.int8;
            config.batch = file.batch;
            config.profile = file.profile;
            config.q8_shape = file.q8_shape;
            config.avx512 = file.avx512;
            config.pin = file.pin;
            config.huge = file.huge;
        }
        Ok(config)
    }

    /// What a `config.json` says about large pages, before the weights are
    /// mapped: the advice has to be given when the mapping is made, which for a
    /// GGUF file is before the config is read. `None` when the file says nothing
    /// or cannot be read; the real parse reports its errors later.
    pub fn huge_pages_setting(bytes: &[u8]) -> Option<bool> {
        Self::scan(bytes).ok().and_then(|(file, _)| file.huge)
    }

    /// Take the end of sequence ids of a `generation_config.json`, one id or
    /// a list of them. They end a generation as `eos_token_id` does.
    pub fn read_generation_config(&mut self, bytes: &[u8]) -> Result<()> {
        let mut scanner = Scanner::new(bytes);
        scanner.skip_whitespace();
        scanner.expect(b'{')?;
        loop {
            scanner.skip_whitespace();
            if scanner.peek() == Some(b'}') {
                return Ok(());
            }
            let key = scanner.parse_string()?;
            scanner.skip_whitespace();
            scanner.expect(b':')?;
            scanner.skip_whitespace();
            if key == "eos_token_id" {
                self.generation_eos = parse_eos(&mut scanner)?;
                return Ok(());
            }
            scanner.skip_value()?;
            scanner.skip_whitespace();
            if scanner.peek() != Some(b'}') {
                scanner.expect(b',')?;
            }
        }
    }

    /// The ids `generation_config.json` added, empty without the file.
    pub fn generation_eos(&self) -> &[u32] {
        &self.generation_eos
    }

    /// Also end a generation on `ids`, the end of turn tokens a tokenizer names.
    pub fn add_stop_ids(&mut self, ids: &[u32]) {
        self.generation_eos.extend_from_slice(ids);
    }

    /// `true` when `token` ends a generation.
    pub fn is_eos(&self, token: u32) -> bool {
        token == self.eos_token_id
            || self.more_eos.contains(&token)
            || self.generation_eos.contains(&token)
    }

    /// Where one field came from.
    pub fn source(&self, field: Field) -> Source {
        self.sources[field as usize]
    }

    /// A compact `name=value(source)` list for the serial log.
    pub fn provenance(&self) -> String {
        let mut out = String::new();
        for field in Field::ALL {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(field.name());
            out.push('=');
            out.push_str(&self.value(field));
            out.push('(');
            out.push_str(self.source(field).label());
            out.push(')');
        }
        out
    }

    /// Format one field value.
    fn value(&self, field: Field) -> String {
        match field {
            Field::HiddenSize => self.hidden_size.to_string(),
            Field::NumHiddenLayers => self.num_hidden_layers.to_string(),
            Field::NumAttentionHeads => self.num_attention_heads.to_string(),
            Field::NumKeyValueHeads => self.num_key_value_heads.to_string(),
            Field::IntermediateSize => self.intermediate_size.to_string(),
            Field::RmsNormEps => self.rms_norm_eps.to_string(),
            Field::RopeTheta => self.rope_theta.to_string(),
            Field::VocabSize => self.vocab_size.to_string(),
            Field::TieWordEmbeddings => self.tie_word_embeddings.to_string(),
            Field::EosTokenId => self.eos_token_id.to_string(),
            Field::RopeInterleaved => self.rope_interleaved.to_string(),
            Field::PromptIds => format_ids(self.prompt_ids.as_deref()),
            Field::ExpectedTokens => format_ids(self.expected_tokens.as_deref()),
        }
    }

    fn set(&mut self, field: Field) {
        self.sources[field as usize] = Source::Config;
    }

    /// Record that the model file itself carried a value, for a config that
    /// does not come from `config.json`.
    pub(crate) fn mark_present(&mut self, field: Field) {
        self.sources[field as usize] = Source::Gguf;
    }

    /// Reject values that cannot describe a model.
    pub(crate) fn validate(self) -> Result<Self> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.intermediate_size == 0
            || self.vocab_size == 0
        {
            return Err(Error::new("config: every dimension must be positive"));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Error::new(
                "config: hidden_size is not divisible by num_attention_heads",
            ));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::new(
                "config: num_key_value_heads does not divide num_attention_heads",
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::new("config: rms_norm_eps must be positive"));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::new("config: rope_theta must be positive"));
        }
        if core::iter::once(&self.eos_token_id)
            .chain(&self.more_eos)
            .any(|&id| usize::try_from(id).map_or(true, |id| id >= self.vocab_size))
        {
            return Err(Error::new("config: eos_token_id is outside the vocabulary"));
        }
        Ok(self)
    }
}

/// The fields of a config that are checked, not followed.
#[derive(Default)]
struct Declared {
    model_type: Option<String>,
    class_name: Option<String>,
    head_dim: Option<usize>,
    attention_bias: Option<bool>,
    use_sliding_window: Option<bool>,
    rope_scaling: bool,
    rope_parameters_scaled: bool,
    other_layer_types: bool,
}

/// Consume a `null` and say so, or leave any other value in place.
fn skip_null(scanner: &mut Scanner<'_>) -> Result<bool> {
    scanner.skip_whitespace();
    let null = scanner.peek() == Some(b'n');
    scanner.skip_value()?;
    Ok(null)
}

/// Parse a string that the file may spell `null`.
fn parse_optional_string(scanner: &mut Scanner<'_>) -> Result<Option<String>> {
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'n') {
        scanner.skip_value()?;
        return Ok(None);
    }
    scanner.parse_string().map(Some)
}

/// Read `layer_types` and say whether it names a layer that is not a full
/// attention one. A value that is not an array of strings counts as one.
fn has_other_layer_type(scanner: &mut Scanner<'_>) -> Result<bool> {
    scanner.skip_whitespace();
    if scanner.peek() != Some(b'[') {
        return Ok(!skip_null(scanner)?);
    }
    scanner.expect(b'[')?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b']') {
        scanner.expect(b']')?;
        return Ok(false);
    }
    let mut other = false;
    loop {
        scanner.skip_whitespace();
        if scanner.peek() == Some(b'"') {
            other |= scanner.parse_string()? != "full_attention";
        } else {
            scanner.skip_value()?;
            other = true;
        }
        scanner.skip_whitespace();
        match scanner.bump()? {
            b',' => continue,
            b']' => return Ok(other),
            _ => return Err(Error::new("config: expected ',' or ']' in layer_types")),
        }
    }
}

/// Parse a boolean that the file may spell `null`.
fn parse_optional_bool(scanner: &mut Scanner<'_>) -> Result<Option<bool>> {
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'n') {
        scanner.skip_value()?;
        return Ok(None);
    }
    scanner.parse_bool().map(Some)
}

/// Parse an integer that the file may spell `null`.
fn parse_optional_usize(scanner: &mut Scanner<'_>) -> Result<Option<usize>> {
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'n') {
        scanner.skip_value()?;
        return Ok(None);
    }
    scanner.parse_usize().map(Some)
}

/// Parse an array of strings and return its first entry, if any.
fn parse_first_string(scanner: &mut Scanner<'_>) -> Result<Option<String>> {
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'n') {
        scanner.skip_value()?;
        return Ok(None);
    }
    scanner.expect(b'[')?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b']') {
        scanner.expect(b']')?;
        return Ok(None);
    }
    let mut first = None;
    loop {
        scanner.skip_whitespace();
        let entry = scanner.parse_string()?;
        first.get_or_insert(entry);
        scanner.skip_whitespace();
        match scanner.bump()? {
            b',' => continue,
            b']' => return Ok(first),
            _ => return Err(Error::new("config: expected ',' or ']' in architectures")),
        }
    }
}

/// Parse an `eos_token_id`: one id, a list of them, or `null`, which is none.
fn parse_eos(scanner: &mut Scanner<'_>) -> Result<Vec<u32>> {
    scanner.skip_whitespace();
    match scanner.peek() {
        Some(b'[') => parse_id_array(scanner),
        Some(b'n') => {
            scanner.skip_value()?;
            Ok(Vec::new())
        }
        _ => {
            let id = u32::try_from(scanner.parse_usize()?)
                .map_err(|_| Error::new("config: eos_token_id does not fit u32"))?;
            Ok(vec![id])
        }
    }
}

/// Parse one array of token ids.
fn parse_id_array(scanner: &mut Scanner<'_>) -> Result<Vec<u32>> {
    let values = scanner.parse_usize_array()?;
    let mut ids = Vec::with_capacity(values.len());
    for value in values {
        ids.push(
            u32::try_from(value).map_err(|_| Error::new("config: token id does not fit u32"))?,
        );
    }
    Ok(ids)
}

/// Read the nested `rope_parameters` object.
///
/// `scaled` is set when it asks for a RoPE other than the plain one: a
/// `rope_type` other than `default` or a `factor` other than one.
fn parse_rope_parameters(
    scanner: &mut Scanner<'_>,
    theta: &mut Option<f32>,
    interleaved: &mut Option<bool>,
    scaled: &mut bool,
    plain: &mut bool,
) -> Result<()> {
    scanner.skip_whitespace();
    if scanner.peek() != Some(b'{') {
        return scanner.skip_value();
    }
    scanner.expect(b'{')?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        scanner.expect(b'}')?;
        return Ok(());
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string()?;
        scanner.skip_whitespace();
        scanner.expect(b':')?;
        scanner.skip_whitespace();
        match key.as_str() {
            "rope_theta" => *theta = Some(scanner.parse_number()? as f32),
            "rope_interleaved" => *interleaved = Some(scanner.parse_bool()?),
            "rope_type" | "type" => match scanner.peek() {
                Some(b'"') => {
                    let default = scanner.parse_string()? == "default";
                    *plain |= default;
                    *scaled |= !default;
                }
                _ => *scaled |= !skip_null(scanner)?,
            },
            "factor" => match scanner.peek() {
                Some(b'n') => scanner.skip_value()?,
                Some(b'0'..=b'9' | b'-' | b'+' | b'.') => *scaled |= scanner.parse_number()? != 1.0,
                _ => {
                    scanner.skip_value()?;
                    *scaled = true;
                }
            },
            _ => scanner.skip_value()?,
        }
        scanner.skip_whitespace();
        match scanner.bump()? {
            b',' => continue,
            b'}' => return Ok(()),
            _ => return Err(Error::new("config: expected ',' or '}' in rope_parameters")),
        }
    }
}

/// `true` when a `rope_scaling` value asks for a RoPE other than the plain
/// one. It is plain when it is `null`, or an object whose type is `default`
/// with no factor other than one.
fn parse_rope_scaling(scanner: &mut Scanner<'_>) -> Result<bool> {
    scanner.skip_whitespace();
    if scanner.peek() != Some(b'{') {
        return Ok(!skip_null(scanner)?);
    }
    let (mut scaled, mut plain) = (false, false);
    parse_rope_parameters(scanner, &mut None, &mut None, &mut scaled, &mut plain)?;
    Ok(scaled || !plain)
}

/// Format an optional id array for the log.
fn format_ids(ids: Option<&[u32]>) -> String {
    match ids {
        Some(ids) => ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
        None => "none".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Architecture, Config, Field, Source, DEFAULT_HIDDEN_SIZE, DEFAULT_NUM_HIDDEN_LAYERS,
        DEFAULT_RMS_NORM_EPS, DEFAULT_ROPE_THETA, DEFAULT_VOCAB_SIZE,
    };

    #[test]
    fn an_eos_token_id_list_ends_on_every_id() {
        let config = Config::parse(br#"{"eos_token_id":[2,4,7]}"#).unwrap();
        assert_eq!(config.eos_token_id, 2);
        assert_eq!(config.source(Field::EosTokenId), Source::Config);
        assert!([2, 4, 7].into_iter().all(|id| config.is_eos(id)));
        assert!(!config.is_eos(3));
    }

    #[test]
    fn a_generation_config_adds_to_the_eos_list_of_the_config() {
        let mut config = Config::parse(br#"{"eos_token_id":[2,4]}"#).unwrap();
        config
            .read_generation_config(br#"{"eos_token_id":9}"#)
            .unwrap();
        assert!([2, 4, 9].into_iter().all(|id| config.is_eos(id)));
    }

    #[test]
    fn a_null_or_empty_eos_token_id_keeps_the_default() {
        for text in [r#"{"eos_token_id":null}"#, r#"{"eos_token_id":[]}"#] {
            let config = Config::parse(text.as_bytes()).unwrap();
            assert_eq!(config.source(Field::EosTokenId), Source::Default);
        }
    }

    #[test]
    fn every_eos_id_of_a_list_is_inside_the_vocabulary() {
        let text = br#"{"vocab_size":8,"eos_token_id":[2,8]}"#;
        let error = Config::parse(text).unwrap_err().to_string();
        assert!(error.contains("eos_token_id"), "{error}");
    }

    #[test]
    fn a_llama_that_asks_for_what_is_not_implemented_is_refused() {
        for (field, text) in [
            (
                "rope_scaling",
                r#"{"model_type":"llama","rope_scaling":{"rope_type":"llama3","factor":8.0}}"#,
            ),
            (
                "rope_scaling",
                r#"{"rope_parameters":{"rope_type":"yarn","rope_theta":10000}}"#,
            ),
            (
                "attention_bias",
                r#"{"model_type":"llama","attention_bias":true}"#,
            ),
        ] {
            let error = Config::parse(text.as_bytes()).unwrap_err().to_string();
            assert!(error.contains(field), "{text}: {error}");
        }
    }

    #[test]
    fn a_qwen2_config_loads_with_its_bias() {
        for text in [
            r#"{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","use_sliding_window":false}"#,
            r#"{"model_type":"qwen2","attention_bias":true}"#,
        ] {
            let config = Config::parse(text.as_bytes()).unwrap();
            assert_eq!(config.architecture, Architecture::Qwen2);
        }
        for (text, named) in [
            (
                r#"{"model_type":"qwen2","use_sliding_window":true}"#,
                "use_sliding_window",
            ),
            (
                r#"{"model_type":"qwen2","rope_interleaved":true}"#,
                "rope_interleaved",
            ),
        ] {
            let error = Config::parse(text.as_bytes()).unwrap_err().to_string();
            assert!(error.contains(named), "{error}");
        }
    }

    #[test]
    fn a_rope_scaling_that_changes_nothing_loads() {
        for scaling in [
            r#"{"rope_type":"default"}"#,
            r#"{"type":"default","factor":1.0}"#,
        ] {
            for kind in ["llama", "qwen3"] {
                let text = format!(r#"{{"model_type":"{kind}","rope_scaling":{scaling}}}"#);
                assert!(Config::parse(text.as_bytes()).is_ok(), "{text}");
            }
        }
        for scaling in [
            "{}",
            r#"{"factor":1.0}"#,
            r#"{"rope_type":"default","factor":2.0}"#,
            r#"{"rope_type":"default","type":"yarn"}"#,
            r#""default""#,
        ] {
            let text = format!(r#"{{"rope_scaling":{scaling}}}"#);
            let error = Config::parse(text.as_bytes()).unwrap_err().to_string();
            assert!(error.contains("rope_scaling"), "{text}: {error}");
        }
    }

    #[test]
    fn a_llama_that_says_it_has_neither_loads() {
        // The two fields as the published SmolLM2 configs spell them.
        let text = br#"{"architectures":["LlamaForCausalLM"],"model_type":"llama",
            "attention_bias":false,"rope_scaling":null,"rope_theta":100000}"#;
        assert_eq!(
            Config::parse(text).unwrap().architecture,
            Architecture::Llama
        );
    }

    #[test]
    fn reads_every_field_and_skips_unknown_ones() {
        let config = Config::parse(
            br#"{"hidden_size":576,"num_hidden_layers":30,
                 "num_attention_heads":9,"num_key_value_heads":3,
                 "intermediate_size":1536,"rms_norm_eps":1e-5,
                 "rope_theta":100000.0,"vocab_size":49152,
                 "tie_word_embeddings":true,"eos_token_id":0,
                 "rope_interleaved":false,
                 "prompt_ids":[504,3575,282,4649,314],
                 "expected_tokens":[260,3575,282,260,1798,30,198,198],
                 "architectures":["LlamaForCausalLM"],"torch_dtype":"bfloat16"}"#,
        )
        .unwrap();
        assert_eq!(config.hidden_size, 576);
        assert_eq!(config.num_hidden_layers, 30);
        assert_eq!(config.num_attention_heads, 9);
        assert_eq!(config.num_key_value_heads, 3);
        assert_eq!(config.intermediate_size, 1536);
        assert_eq!(config.rope_theta, 100_000.0);
        assert_eq!(config.vocab_size, 49_152);
        assert!(config.tie_word_embeddings);
        assert_eq!(config.eos_token_id, 0);
        assert!(!config.rope_interleaved);
        assert_eq!(config.architecture, Architecture::Llama);
        assert_eq!(
            config.prompt_ids.as_deref(),
            Some(&[504, 3575, 282, 4649, 314][..])
        );
        assert_eq!(
            config.expected_tokens.as_deref(),
            Some(&[260, 3575, 282, 260, 1798, 30, 198, 198][..])
        );
        for field in Field::ALL {
            assert_eq!(config.source(field), Source::Config);
        }
    }

    #[test]
    fn uses_the_reference_defaults_when_the_file_is_missing() {
        let config = Config::defaults();
        assert_eq!(config.hidden_size, DEFAULT_HIDDEN_SIZE);
        assert_eq!(config.num_hidden_layers, DEFAULT_NUM_HIDDEN_LAYERS);
        assert_eq!(config.rms_norm_eps, DEFAULT_RMS_NORM_EPS);
        assert_eq!(config.rope_theta, DEFAULT_ROPE_THETA);
        assert_eq!(config.vocab_size, DEFAULT_VOCAB_SIZE);
        for field in Field::ALL {
            assert_eq!(config.source(field), Source::Default);
        }
    }

    #[test]
    fn keeps_the_default_for_a_field_the_file_omits() {
        let config = Config::parse(br#"{"hidden_size":576}"#).unwrap();
        assert_eq!(config.hidden_size, 576);
        assert_eq!(config.source(Field::HiddenSize), Source::Config);
        assert_eq!(config.num_hidden_layers, DEFAULT_NUM_HIDDEN_LAYERS);
        assert_eq!(config.source(Field::NumHiddenLayers), Source::Default);
        let provenance = config.provenance();
        assert!(provenance.contains("hidden_size=576(config)"));
        assert!(provenance.contains("num_hidden_layers=30(default)"));
    }

    #[test]
    fn reads_the_nested_rope_parameters() {
        let config = Config::parse(
            br#"{"hidden_size":576,"num_attention_heads":9,
                 "rope_parameters":{"rope_type":"default","rope_theta":100000.0,
                                    "rope_interleaved":false}}"#,
        )
        .unwrap();
        assert_eq!(config.rope_theta, 100_000.0);
        assert!(!config.rope_interleaved);
        assert_eq!(config.source(Field::RopeTheta), Source::Config);
        assert_eq!(config.source(Field::RopeInterleaved), Source::Config);
    }

    #[test]
    fn nested_rope_parameters_win_over_flat_fields() {
        let config = Config::parse(
            br#"{"hidden_size":576,"num_attention_heads":9,
                 "rope_theta":1.0,"rope_interleaved":true,
                 "rope_parameters":{"rope_theta":100000.0,"rope_interleaved":false}}"#,
        )
        .unwrap();
        assert_eq!(config.rope_theta, 100_000.0);
        assert!(!config.rope_interleaved);
    }

    #[test]
    fn reads_prompt_and_expected_tokens_from_the_config() {
        let config = Config::parse(
            br#"{"hidden_size":576,"num_attention_heads":9,
                 "prompt_ids":[504,3575,282,4649,314],
                 "expected_tokens":[260,3575,282,260,1798,30,198,198]}"#,
        )
        .unwrap();
        assert_eq!(
            config.prompt_ids.as_deref(),
            Some(&[504, 3575, 282, 4649, 314][..])
        );
        assert_eq!(config.source(Field::PromptIds), Source::Config);
        assert_eq!(config.source(Field::ExpectedTokens), Source::Config);
    }

    #[test]
    fn accepts_an_empty_object() {
        let config = Config::parse(b"{}").unwrap();
        assert_eq!(config, Config::defaults());
    }

    // Qwen/Qwen3-1.7B config.json at revision
    // 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, sha256
    // 1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197.
    const QWEN3_1_7B: &str = r#"{
  "architectures": [
    "Qwen3ForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2048,
  "initializer_range": 0.02,
  "intermediate_size": 6144,
  "max_position_embeddings": 40960,
  "max_window_layers": 28,
  "model_type": "qwen3",
  "num_attention_heads": 16,
  "num_hidden_layers": 28,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000,
  "sliding_window": null,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.0",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 151936
}"#;

    /// The Qwen3-1.7B config with one `"key": value` pair added last, so that
    /// it wins over the same key of the file.
    fn qwen3_with(extra: &str) -> Vec<u8> {
        let end = QWEN3_1_7B.rfind('}').unwrap();
        format!("{},{extra}}}", &QWEN3_1_7B[..end]).into_bytes()
    }

    fn error_of(bytes: &[u8]) -> String {
        Config::parse(bytes).unwrap_err().to_string()
    }

    #[test]
    fn parses_the_qwen3_1_7b_config() {
        let config = Config::parse(QWEN3_1_7B.as_bytes()).unwrap();
        assert_eq!(config.architecture, Architecture::Qwen3);
        assert_eq!(config.hidden_size, 2048);
        assert_eq!(config.num_hidden_layers, 28);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.num_key_value_heads, 8);
        assert_eq!(config.hidden_size / config.num_attention_heads, 128);
        assert_eq!(config.intermediate_size, 6144);
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.rope_theta, 1_000_000.0);
        assert_eq!(config.vocab_size, 151_936);
        assert!(config.tie_word_embeddings);
        assert_eq!(config.eos_token_id, 151_645);
        assert!(!config.rope_interleaved);
    }

    #[test]
    fn the_trained_context_is_kept_and_bounds_a_request() {
        let mut config = Config::parse(br#"{"max_position_embeddings":100}"#).unwrap();
        assert_eq!(config.context_length, Some(100));
        assert_eq!(config.room(60, 10).unwrap(), 10);
        assert_eq!(config.room(60, 500).unwrap(), 40);
        assert_eq!(config.room(99, 500).unwrap(), 1);
        let error = config.room(100, 1).unwrap_err().to_string();
        assert!(
            error.contains("100 tokens") && error.contains("context"),
            "{error}"
        );
        config.context_length = None;
        assert_eq!(config.room(1000, 500).unwrap(), 500);
    }

    #[test]
    fn a_config_that_names_no_architecture_is_a_llama() {
        assert_eq!(
            Config::parse(b"{}").unwrap().architecture,
            Architecture::Llama
        );
        assert_eq!(Config::defaults().architecture, Architecture::Llama);
    }

    #[test]
    fn reads_the_architecture_from_either_field() {
        for (json, expected) in [
            (r#"{"model_type":"llama"}"#, Architecture::Llama),
            (r#"{"model_type":"qwen3"}"#, Architecture::Qwen3),
            (
                r#"{"architectures":["LlamaForCausalLM"]}"#,
                Architecture::Llama,
            ),
            (
                r#"{"architectures":["Qwen3ForCausalLM"]}"#,
                Architecture::Qwen3,
            ),
            (
                r#"{"model_type":"llama","architectures":["LlamaForCausalLM"]}"#,
                Architecture::Llama,
            ),
            (r#"{"architectures":[]}"#, Architecture::Llama),
        ] {
            let config = Config::parse(json.as_bytes()).unwrap();
            assert_eq!(config.architecture, expected, "{json}");
        }
    }

    #[test]
    fn rejects_an_unknown_or_contradictory_architecture() {
        let message = error_of(br#"{"model_type":"mistral"}"#);
        assert!(message.contains("mistral"), "{message}");
        let message = error_of(br#"{"architectures":["MistralForCausalLM"]}"#);
        assert!(message.contains("MistralForCausalLM"), "{message}");
        let message = error_of(br#"{"model_type":"llama","architectures":["Qwen3ForCausalLM"]}"#);
        assert!(
            message.contains("llama") && message.contains("qwen3"),
            "{message}"
        );
        assert!(Config::parse(br#"{"architectures":"LlamaForCausalLM"}"#).is_err());
        assert!(Config::parse(br#"{"architectures":[1]}"#).is_err());
    }

    #[test]
    fn rejects_a_head_dim_that_the_runtime_would_not_derive() {
        let message = error_of(br#"{"hidden_size":576,"num_attention_heads":9,"head_dim":128}"#);
        assert!(
            message.contains("128") && message.contains("64"),
            "{message}"
        );
        let config =
            Config::parse(br#"{"hidden_size":576,"num_attention_heads":9,"head_dim":64}"#).unwrap();
        assert_eq!(config.hidden_size / config.num_attention_heads, 64);
        assert!(
            Config::parse(br#"{"hidden_size":576,"num_attention_heads":9,"head_dim":null}"#)
                .is_ok()
        );
        // A Qwen3 may declare another width than the one that is derived.
        let config = Config::parse(&qwen3_with(r#""head_dim":64"#)).unwrap();
        assert_eq!(config.head_dim(), 64);
        let derived = Config::parse(&qwen3_with(r#""head_dim":128"#)).unwrap();
        assert_eq!(derived.head_dim, None);
        assert_eq!(derived.head_dim(), 128);
        let message = error_of(&qwen3_with(r#""head_dim":7"#));
        assert!(message.contains("even"), "{message}");
    }

    #[test]
    fn rejects_what_qwen3_would_silently_lose() {
        for (extra, name) in [
            (r#""attention_bias":true"#, "attention_bias"),
            (
                r#""rope_scaling":{"rope_type":"yarn","factor":4.0}"#,
                "rope_scaling",
            ),
            (r#""use_sliding_window":true"#, "use_sliding_window"),
            (r#""rope_interleaved":true"#, "rope_interleaved"),
            (
                r#""rope_parameters":{"rope_theta":1000000.0,"rope_interleaved":true}"#,
                "rope_interleaved",
            ),
        ] {
            let message = error_of(&qwen3_with(extra));
            assert!(message.contains(name), "{extra}: {message}");
        }
    }

    #[test]
    fn rejects_a_nested_rope_scaling_for_qwen3() {
        for extra in [
            r#""rope_parameters":{"rope_type":"yarn","factor":4.0,"rope_theta":1000000.0}"#,
            r#""rope_parameters":{"rope_type":"linear","factor":2.0}"#,
            r#""rope_parameters":{"rope_type":"default","factor":2.0}"#,
            r#""rope_parameters":{"factor":4}"#,
            r#""rope_parameters":{"type":"yarn"}"#,
        ] {
            let message = error_of(&qwen3_with(extra));
            assert!(message.contains("rope_scaling"), "{extra}: {message}");
        }
        for extra in [
            r#""rope_parameters":{"rope_type":"default","rope_theta":1000000.0}"#,
            r#""rope_parameters":{"rope_type":"default","factor":1.0}"#,
            r#""rope_parameters":{"rope_type":null,"factor":null}"#,
            r#""rope_parameters":{}"#,
        ] {
            let config = Config::parse(&qwen3_with(extra)).unwrap();
            assert_eq!(config.architecture, Architecture::Qwen3, "{extra}");
        }
    }

    #[test]
    fn rejects_a_qwen3_layer_that_is_not_full_attention() {
        let message = error_of(&qwen3_with(
            r#""layer_types":["full_attention","sliding_attention"]"#,
        ));
        assert!(message.contains("layer_types"), "{message}");
        assert!(Config::parse(&qwen3_with(r#""layer_types":"full_attention""#)).is_err());
        assert!(Config::parse(&qwen3_with(r#""layer_types":[1]"#)).is_err());
        for extra in [
            r#""layer_types":["full_attention","full_attention"]"#,
            r#""layer_types":[]"#,
            r#""layer_types":null"#,
        ] {
            assert!(Config::parse(&qwen3_with(extra)).is_ok(), "{extra}");
        }
        let config =
            Config::parse(br#"{"model_type":"llama","layer_types":["sliding_attention"]}"#)
                .unwrap();
        assert_eq!(config.architecture, Architecture::Llama);
    }

    #[test]
    fn a_null_architecture_or_model_type_is_absent() {
        for json in [
            r#"{"architectures":null}"#,
            r#"{"model_type":null}"#,
            r#"{"model_type":null,"architectures":null}"#,
        ] {
            let config = Config::parse(json.as_bytes()).unwrap();
            assert_eq!(config.architecture, Architecture::Llama, "{json}");
        }
        let config =
            Config::parse(br#"{"model_type":null,"architectures":["Qwen3ForCausalLM"]}"#).unwrap();
        assert_eq!(config.architecture, Architecture::Qwen3);
        let config = Config::parse(br#"{"model_type":"qwen3","architectures":null}"#).unwrap();
        assert_eq!(config.architecture, Architecture::Qwen3);
    }

    #[test]
    fn accepts_the_neutral_spelling_of_what_qwen3_rejects() {
        for extra in [
            r#""attention_bias":false"#,
            r#""rope_scaling":null"#,
            r#""use_sliding_window":false"#,
            r#""rope_interleaved":false"#,
            r#""attention_bias":null"#,
        ] {
            let config = Config::parse(&qwen3_with(extra)).unwrap();
            assert_eq!(config.architecture, Architecture::Qwen3, "{extra}");
        }
    }

    #[test]
    fn a_llama_keeps_the_fields_a_qwen3_may_not_have() {
        let config = Config::parse(
            br#"{"model_type":"llama","use_sliding_window":true,"rope_interleaved":true}"#,
        )
        .unwrap();
        assert_eq!(config.architecture, Architecture::Llama);
        assert!(config.rope_interleaved);
    }

    #[test]
    fn a_gguf_run_does_not_read_the_architecture_of_config_json() {
        let merged = gguf_metadata()
            .with_run_fields(Some(
                br#"{"model_type":"qwen3","head_dim":3,"prompt_ids":[1]}"#,
            ))
            .unwrap();
        assert_eq!(merged.architecture, Architecture::Llama);
    }

    #[test]
    fn rejects_a_head_count_that_does_not_divide_the_hidden_size() {
        assert!(Config::parse(br#"{"hidden_size":10,"num_attention_heads":3}"#).is_err());
    }

    #[test]
    fn the_generation_config_adds_its_end_of_sequence_ids() {
        let base = Config::parse(br#"{"eos_token_id":151645,"vocab_size":151936}"#).unwrap();
        assert!(base.is_eos(151_645) && !base.is_eos(151_643));
        for (json, added) in [
            (
                r#"{"bos_token_id":1,"eos_token_id":[151645,151643],"top_p":0.95}"#,
                &[151_645, 151_643][..],
            ),
            (r#"{"eos_token_id":7}"#, &[7]),
            (r#"{"eos_token_id":null}"#, &[]),
            (r#"{"temperature":0.6}"#, &[]),
        ] {
            let mut config = base.clone();
            config.read_generation_config(json.as_bytes()).unwrap();
            assert_eq!(config.generation_eos(), added, "{json}");
            assert!(config.is_eos(151_645), "{json}");
            assert!(added.iter().all(|&id| config.is_eos(id)), "{json}");
            assert!(!config.is_eos(0), "{json}");
        }
        assert!(base
            .clone()
            .read_generation_config(br#"{"eos_token_id":"x"}"#)
            .is_err());
    }

    #[test]
    fn rejects_an_eos_outside_the_vocabulary() {
        assert!(Config::parse(br#"{"vocab_size":10,"eos_token_id":10}"#).is_err());
    }

    /// A config as the metadata of a GGUF file describes it.
    fn gguf_metadata() -> Config {
        let mut config = Config::defaults();
        config.hidden_size = 64;
        config.num_attention_heads = 4;
        config.num_key_value_heads = 2;
        config.rope_interleaved = true;
        for field in [
            Field::HiddenSize,
            Field::NumAttentionHeads,
            Field::NumKeyValueHeads,
            Field::RopeInterleaved,
        ] {
            config.mark_present(field);
        }
        config
    }

    #[test]
    fn config_json_cannot_override_the_architecture_of_a_gguf() {
        let merged = gguf_metadata()
            .with_run_fields(Some(
                br#"{"hidden_size":576,"num_hidden_layers":2,
                     "num_attention_heads":9,"num_key_value_heads":3,
                     "intermediate_size":8,"rms_norm_eps":0.5,
                     "rope_theta":2.0,"vocab_size":100,
                     "tie_word_embeddings":false,"eos_token_id":7,
                     "rope_interleaved":false,
                     "rope_parameters":{"rope_theta":3.0,"rope_interleaved":false}}"#,
            ))
            .unwrap();
        assert_eq!(merged, gguf_metadata());
    }

    #[test]
    fn a_gguf_run_takes_the_prompt_and_expected_tokens_from_config_json() {
        let merged = gguf_metadata()
            .with_run_fields(Some(br#"{"prompt_ids":[1,2],"expected_tokens":[3]}"#))
            .unwrap();
        assert_eq!(merged.prompt_ids.as_deref(), Some(&[1, 2][..]));
        assert_eq!(merged.expected_tokens.as_deref(), Some(&[3][..]));
        let provenance = merged.provenance();
        assert!(provenance.contains("hidden_size=64(gguf)"));
        assert!(provenance.contains("num_hidden_layers=30(default)"));
        assert!(provenance.contains("prompt_ids=1,2(config)"));
        assert!(provenance.contains("expected_tokens=3(config)"));
    }

    #[test]
    fn a_gguf_run_takes_the_token_count_from_config_json() {
        let merged = gguf_metadata()
            .with_run_fields(Some(
                br#"{"new_tokens":64,"threads":2,"int8":true,"batch":8}"#,
            ))
            .unwrap();
        assert_eq!(merged.new_tokens, Some(64));
        assert_eq!(merged.threads, Some(2));
        assert_eq!((merged.int8, merged.batch), (Some(true), Some(8)));
        assert_eq!(gguf_metadata().new_tokens, None);
    }

    #[test]
    fn a_run_can_skip_the_pin_and_leave_the_weights_on_small_pages() {
        let merged = gguf_metadata()
            .with_run_fields(Some(br#"{"pin":false,"huge":false}"#))
            .unwrap();
        assert_eq!((merged.pin, merged.huge), (Some(false), Some(false)));
        assert_eq!((gguf_metadata().pin, gguf_metadata().huge), (None, None));
        // The setting that has to be known before the weights are mapped.
        assert_eq!(
            Config::huge_pages_setting(br#"{"huge":false}"#),
            Some(false)
        );
        assert_eq!(Config::huge_pages_setting(br#"{"huge":true}"#), Some(true));
        assert_eq!(Config::huge_pages_setting(br#"{"int8":true}"#), None);
        assert_eq!(Config::huge_pages_setting(b"not json"), None);
    }

    #[test]
    fn a_gguf_run_without_config_json_is_the_metadata() {
        let merged = gguf_metadata().with_run_fields(None).unwrap();
        assert_eq!(merged, gguf_metadata());
        let provenance = merged.provenance();
        assert!(provenance.contains("prompt_ids=none(default)"));
        assert!(provenance.contains("expected_tokens=none(default)"));
    }

    #[test]
    fn a_gguf_run_ignores_architecture_fields_that_would_not_validate() {
        let merged = gguf_metadata()
            .with_run_fields(Some(
                br#"{"eos_token_id":128009,"hidden_size":0,"prompt_ids":[1]}"#,
            ))
            .unwrap();
        assert_eq!(merged.prompt_ids.as_deref(), Some(&[1][..]));
        assert_eq!(merged.hidden_size, gguf_metadata().hidden_size);
    }

    #[test]
    fn a_gguf_run_rejects_a_bad_config_json() {
        for bytes in [
            &b""[..],
            b"{",
            br#"{"prompt_ids":[1]} x"#,
            br#"{"prompt_ids":"1"}"#,
            br#"{"prompt_ids":[-1]}"#,
            br#"{"expected_tokens":[4294967296]}"#,
        ] {
            assert!(
                gguf_metadata().with_run_fields(Some(bytes)).is_err(),
                "{bytes:?}"
            );
        }
    }
}
