// SPDX-License-Identifier: GPL-2.0-only
//! The real SmolLM2-135M checkpoint decodes the same tokens on every code path
//! of a native `x86_64` processor with AVX2 and FMA.
//!
//! The test reads `model.safetensors` and `config.json` of the base model from
//! the directory named by `RABBIT_INFER_REFERENCE_DIR`, writes the Q8 and Q4
//! copies with the repository's own quantizer, and decodes the reference prompt
//! greedily on the scalar, SSE2 and AVX2 paths in all three formats. Every
//! logit of every step is compared with the scalar path. It is ignored by
//! default because it needs the download;
//! `.github/workflows/smollm2-paths.yml` runs it.
//!
//! It is a test binary of its own with a single test, because
//! `matvec::set_path_limit` is global to the process.

#![cfg(target_arch = "x86_64")]

use std::fs;
use std::path::{Path as FsPath, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rabbit_infer::config::Config;
use rabbit_infer::error::Result;
use rabbit_infer::math::argmax;
use rabbit_infer::matvec::{self, detected, Path};
use rabbit_infer::model::{Model, ModelFile};
use rabbit_infer::quantize::{self, Width};
use rabbit_infer::reference;

/// The environment variable that names the directory of the checkpoint.
const REFERENCE_DIR: &str = "RABBIT_INFER_REFERENCE_DIR";

/// The paths compared, the scalar one first.
const PATHS: [Path; 3] = [Path::Scalar, Path::Sse2, Path::Avx2];

/// The tokens decoded after the prompt, and the lengths of the prefix each
/// summary line covers.
const STEPS: usize = 64;
const SUMMARIES: [usize; 2] = [8, STEPS];

/// One greedy decoding: per step the token and the two best logits, and every
/// logit the token was chosen from.
struct Run {
    tokens: Vec<u32>,
    top: Vec<f32>,
    second: Vec<f32>,
    logits: Vec<f32>,
}

/// What one summary line reports.
struct Tally {
    tokens_equal: bool,
    bit_exact: bool,
    max_abs_logit_diff: f64,
    undecided: usize,
    min_margin: f64,
}

/// The directory of the quantized copies, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "rabbit-infer-real-paths-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir(&root).expect("the scratch directory is created");
        Self(root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The best and the second best of `logits`.
fn two_best(logits: &[f32]) -> (f32, f32) {
    let best = argmax(logits).unwrap_or(0);
    let second = logits
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != best)
        .map(|(_, value)| *value)
        .fold(f32::NEG_INFINITY, f32::max);
    (logits.get(best).copied().unwrap_or(f32::NAN), second)
}

/// Decode `STEPS` tokens after the reference prompt on `path`, whatever the
/// token is.
fn decode(model: &Model<'_>, path: Path) -> Result<Run> {
    matvec::set_path_limit(Some(path));
    assert_eq!(
        matvec::active(),
        path,
        "the limit {} did not take effect",
        path.name()
    );
    let prompt = &reference::PROMPT_IDS;
    let vocab = model.dims().vocab;
    let mut session = model.session(prompt.len() + STEPS)?;
    for &token in prompt {
        session.forward(token)?;
    }
    let mut run = Run {
        tokens: Vec::with_capacity(STEPS),
        top: Vec::with_capacity(STEPS),
        second: Vec::with_capacity(STEPS),
        logits: Vec::with_capacity(STEPS * vocab),
    };
    for step in 0..STEPS {
        let logits = session.logits();
        let (top, second) = two_best(logits);
        run.top.push(top);
        run.second.push(second);
        run.logits.extend_from_slice(logits);
        let token = session.sample()?;
        run.tokens.push(token);
        if step + 1 < STEPS {
            session.forward(token)?;
        }
    }
    Ok(run)
}

/// The difference of two logits; a NaN or an infinity on one side only is an
/// infinite difference, so it can never pass as small.
fn difference(left: f32, right: f32) -> f64 {
    if left.to_bits() == right.to_bits() {
        return 0.0;
    }
    let difference = (f64::from(left) - f64::from(right)).abs();
    if difference.is_nan() {
        f64::INFINITY
    } else {
        difference
    }
}

/// Compare the first `steps` steps of `run` with those of the scalar run, up to
/// and including the first step with another token. A step is undecided when
/// the logits differ and the margin between the two best logits of the scalar
/// run is not above twice the largest difference of that step.
fn compare(steps: usize, scalar: &Run, run: &Run) -> Tally {
    let vocab = scalar.logits.len() / STEPS;
    let mut tally = Tally {
        tokens_equal: true,
        bit_exact: true,
        max_abs_logit_diff: 0.0,
        undecided: 0,
        min_margin: f64::INFINITY,
    };
    for step in 0..steps {
        let expected = &scalar.logits[step * vocab..(step + 1) * vocab];
        let actual = &run.logits[step * vocab..(step + 1) * vocab];
        let mut largest = 0.0f64;
        for (&left, &right) in expected.iter().zip(actual) {
            tally.bit_exact &= left.to_bits() == right.to_bits();
            largest = largest.max(difference(left, right));
        }
        let margin = f64::from(scalar.top[step]) - f64::from(scalar.second[step]);
        tally.max_abs_logit_diff = tally.max_abs_logit_diff.max(largest);
        tally.min_margin = tally.min_margin.min(margin);
        if largest > 0.0 && margin <= 2.0 * largest {
            tally.undecided += 1;
        }
        if scalar.tokens[step] != run.tokens[step] {
            tally.tokens_equal = false;
            break;
        }
    }
    tally
}

/// The ids as a comma separated list.
fn joined(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// Decode one format on every path, print its lines and record every broken
/// expectation in `failures`.
fn check_format(format: &str, model_path: &FsPath, config: &Config, failures: &mut Vec<String>) {
    let file = ModelFile::open(model_path.to_str().expect("the model path is UTF-8"))
        .expect("the checkpoint opens");
    let model = Model::new(&file, config).expect("the checkpoint binds");
    let quantized = format != "bf16";
    let referenced = format != "q4";
    let mut scalar: Option<Run> = None;
    for path in PATHS {
        let run = decode(&model, path).expect("the prompt decodes");
        let baseline = scalar.as_ref().unwrap_or(&run);
        let name = path.name();
        for steps in SUMMARIES {
            let tally = compare(steps, baseline, &run);
            println!(
                "REAL format={format} path={name} steps={steps} tokens_equal={} bit_exact={} max_abs_logit_diff={} undecided={} min_margin={}",
                tally.tokens_equal,
                tally.bit_exact,
                tally.max_abs_logit_diff,
                tally.undecided,
                tally.min_margin,
            );
            if !tally.tokens_equal {
                failures.push(format!(
                    "{format} {name}: other tokens than scalar in {steps} steps"
                ));
            }
            if quantized && !tally.bit_exact {
                failures.push(format!(
                    "{format} {name}: the logits of {steps} steps are not bit exact"
                ));
            }
            if !quantized && tally.undecided != 0 {
                failures.push(format!(
                    "{format} {name}: {} undecided steps in {steps}",
                    tally.undecided
                ));
            }
        }
        println!(
            "REAL tokens format={format} path={name} ids={}",
            joined(&run.tokens)
        );
        if run.logits.iter().any(|value| !value.is_finite()) {
            failures.push(format!("{format} {name}: a logit is not finite"));
        }
        if referenced && !run.tokens.starts_with(&reference::NEW_TOKENS) {
            failures.push(format!(
                "{format} {name}: the first tokens are not the reference ones"
            ));
        }
        if path == Path::Scalar {
            scalar = Some(run);
        }
    }
}

#[test]
#[ignore = "needs the SmolLM2-135M checkpoint in RABBIT_INFER_REFERENCE_DIR"]
fn the_real_checkpoint_decodes_the_same_tokens_on_every_path() {
    let root = PathBuf::from(
        std::env::var_os(REFERENCE_DIR).unwrap_or_else(|| panic!("{REFERENCE_DIR} is not set")),
    );
    assert_eq!(
        detected(),
        Path::Avx2,
        "the processor does not offer AVX2 and FMA, so not every path can run"
    );
    let config_bytes = fs::read(root.join("config.json")).expect("config.json is readable");
    let config = Config::parse(&config_bytes).expect("the config parses");

    let scratch = Scratch::new();
    let mut formats = vec![("bf16", root.join("model.safetensors"))];
    for (format, width) in [("q8", Width::Eight), ("q4", Width::Four)] {
        let output = scratch.0.join(format);
        quantize::checkpoint(&root, &output, width).expect("the checkpoint is quantized");
        formats.push((format, output.join("model.safetensors")));
    }

    let mut failures = Vec::new();
    for (format, model_path) in &formats {
        check_format(format, model_path, &config, &mut failures);
    }
    matvec::set_path_limit(None);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
