// SPDX-License-Identifier: GPL-2.0-only
//! The model root and the four paths every run reads.
//!
//! In the guest the model, the vocabulary, the config and the merges live at
//! the initramfs root, and the kernel gives a program no environment, so the
//! four constants are the whole story. A native run is an ordinary host
//! process: it sets
//! [`ROOT_ENV`] to the directory that holds the files, and the same binary
//! opens them there. The root is resolved once, at the start of a run, and the
//! log records whether it came from the environment or from the guest.
//!
//! This module has no I/O and no architecture specific code, so the path rules
//! are tested on the host.
//!
//! `runtime.rs` opens the file [`choose_model`] picks: [`Paths::model`], or
//! [`Paths::gguf`] when only that one exists.

use std::ffi::OsString;

use crate::error::{Error, Result};
use crate::matvec::Path;

/// Model path in the initramfs root.
pub const MODEL_PATH: &str = "/model.safetensors";

/// GGUF model path in the initramfs root, the alternative to [`MODEL_PATH`].
pub const GGUF_PATH: &str = "/model.gguf";

/// Vocabulary path in the initramfs root.
pub const VOCAB_PATH: &str = "/vocab.json";

/// Config path in the initramfs root.
pub const CONFIG_PATH: &str = "/config.json";

/// Merges path in the initramfs root.
pub const MERGES_PATH: &str = "/merges.txt";

/// Tokenizer config path in the initramfs root, read for a Qwen3 model.
pub const TOKENIZER_CONFIG_PATH: &str = "/tokenizer_config.json";

/// Optional generation config path in the initramfs root.
pub const GENERATION_CONFIG_PATH: &str = "/generation_config.json";

/// Optional file that holds the one word of a requested code path.
pub const INFER_PATH_PATH: &str = "/infer.path";

/// Environment variable that replaces the initramfs root when it is defined.
pub const ROOT_ENV: &str = "RABBIT_INFER_ROOT";

/// The four paths a run reads, plus the root they were derived from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    /// Root the other paths were built from.
    pub root: String,
    /// `model.safetensors` under the root.
    pub model: String,
    /// `model.gguf` under the root.
    pub gguf: String,
    /// `vocab.json` under the root.
    pub vocab: String,
    /// `config.json` under the root.
    pub config: String,
    /// `merges.txt` under the root.
    pub merges: String,
    /// `tokenizer_config.json` under the root.
    pub tokenizer_config: String,
    /// `generation_config.json` under the root, optional.
    pub generation_config: String,
    /// `infer.path` under the root, the optional request of a code path.
    pub infer_path: String,
}

impl Paths {
    /// The guest root, byte for byte the paths the initramfs has always had.
    pub fn guest() -> Self {
        Self {
            root: "/".to_string(),
            model: MODEL_PATH.to_string(),
            gguf: GGUF_PATH.to_string(),
            vocab: VOCAB_PATH.to_string(),
            config: CONFIG_PATH.to_string(),
            merges: MERGES_PATH.to_string(),
            tokenizer_config: TOKENIZER_CONFIG_PATH.to_string(),
            generation_config: GENERATION_CONFIG_PATH.to_string(),
            infer_path: INFER_PATH_PATH.to_string(),
        }
    }

    /// A host directory that holds the files, or one `.gguf` file, which is the
    /// whole model: the other files are then those beside it under its name,
    /// such as `model.gguf.config.json`, and none has to be there.
    pub fn under(root: String) -> Self {
        if root.ends_with(".gguf") && !std::path::Path::new(&root).is_dir() {
            let beside = |name: &str| format!("{root}.{name}");
            return Self {
                model: beside("safetensors"),
                gguf: root.clone(),
                vocab: beside("vocab.json"),
                config: beside("config.json"),
                merges: beside("merges.txt"),
                tokenizer_config: beside("tokenizer_config.json"),
                generation_config: beside("generation_config.json"),
                infer_path: beside("infer.path"),
                root,
            };
        }
        let separator = if root.ends_with('/') { "" } else { "/" };
        Self {
            model: format!("{root}{separator}model.safetensors"),
            gguf: format!("{root}{separator}model.gguf"),
            vocab: format!("{root}{separator}vocab.json"),
            config: format!("{root}{separator}config.json"),
            merges: format!("{root}{separator}merges.txt"),
            tokenizer_config: format!("{root}{separator}tokenizer_config.json"),
            generation_config: format!("{root}{separator}generation_config.json"),
            infer_path: format!("{root}{separator}infer.path"),
            root,
        }
    }
}

/// Which file holds the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelChoice {
    /// `/model.safetensors`, with the config of `/config.json`.
    Safetensors,
    /// `/model.gguf`, which carries its own config.
    Gguf,
}

/// Neither `/model.safetensors` nor `/model.gguf` exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoModel;

impl core::fmt::Display for NoModel {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            formatter,
            "no model: neither {MODEL_PATH} nor {GGUF_PATH} exists"
        )
    }
}

impl std::error::Error for NoModel {}

/// Pick the model file from what exists.
///
/// The `safetensors` file wins when both are present: every archive that has
/// ever been built has it, so an archive that gains a GGUF file keeps running
/// what it ran. Neither is [`NoModel`], never a default.
pub fn choose_model(
    safetensors_exists: bool,
    gguf_exists: bool,
) -> core::result::Result<ModelChoice, NoModel> {
    match (safetensors_exists, gguf_exists) {
        (true, _) => Ok(ModelChoice::Safetensors),
        (false, true) => Ok(ModelChoice::Gguf),
        (false, false) => Err(NoModel),
    }
}

/// The code path an `infer.path` file asks for: its one word, trimmed.
///
/// The words are the names the serial log prints, so the paths of the other
/// architectures have their own. An unknown word is an error, never a silent
/// default: a measurement of "avx2" that ran on another path is a lie.
pub fn parse_path_request(bytes: &[u8]) -> Result<Path> {
    let word = std::str::from_utf8(bytes)
        .map_err(|_| Error::new("runtime: infer.path is not valid UTF-8"))?
        .trim();
    [
        Path::Scalar,
        #[cfg(target_arch = "x86_64")]
        Path::Sse2,
        #[cfg(target_arch = "x86_64")]
        Path::Avx2,
        #[cfg(target_arch = "aarch64")]
        Path::Neon,
    ]
    .into_iter()
    .find(|path| path.name() == word)
    .ok_or_else(|| Error::new(format!("runtime: unknown path {word:?} in infer.path")))
}

/// Resolve the root and say which source it came from.
pub fn resolve() -> Result<(Paths, &'static str)> {
    resolve_from(std::env::var_os(ROOT_ENV))
}

/// The pure half of [`resolve`], so both branches are tested without touching
/// the process environment.
fn resolve_from(value: Option<OsString>) -> Result<(Paths, &'static str)> {
    match value {
        Some(value) => {
            let root = value
                .into_string()
                .map_err(|_| Error::new("runtime: RABBIT_INFER_ROOT is not valid UTF-8"))?;
            // An empty value names the current directory; keep it visible in
            // the log instead of silently falling back to the guest root.
            let root = if root.is_empty() {
                ".".to_string()
            } else {
                root
            };
            Ok((Paths::under(root), "environment"))
        }
        None => {
            let (paths, source) = pick_guest_root(|path| std::fs::File::open(path).is_ok());
            Ok((paths, source))
        }
    }
}

/// Where a guest run finds the model: the initramfs root when it holds one, and
/// `/disk` when the root has none and the disk the kernel mounts there does.
/// When neither has one the root stays the initramfs, so the error names the
/// files the run has always looked for.
pub fn pick_guest_root(exists: impl Fn(&str) -> bool) -> (Paths, &'static str) {
    let has_model = |root: &str| {
        exists(&format!("{root}model.safetensors")) || exists(&format!("{root}model.gguf"))
    };
    if !has_model("/") && has_model(DISK_ROOT) {
        (Paths::under("/disk".to_string()), "disk")
    } else {
        (Paths::guest(), "guest")
    }
}

/// The disk mount, with the trailing slash the file names are appended to.
const DISK_ROOT: &str = "/disk/";

#[cfg(test)]
mod tests {
    use super::{
        choose_model, parse_path_request, resolve_from, ModelChoice, NoModel, Paths, CONFIG_PATH,
        GENERATION_CONFIG_PATH, GGUF_PATH, INFER_PATH_PATH, MERGES_PATH, MODEL_PATH,
        TOKENIZER_CONFIG_PATH, VOCAB_PATH,
    };
    use crate::matvec::Path;
    use std::ffi::OsString;

    #[test]
    fn the_model_is_taken_from_the_disk_only_when_the_root_has_none() {
        use super::pick_guest_root;
        let on_disk = |path: &str| path == "/disk/model.gguf";
        let (paths, source) = pick_guest_root(on_disk);
        assert_eq!(
            (paths.model.as_str(), source),
            ("/disk/model.safetensors", "disk")
        );
        assert_eq!(paths.gguf, "/disk/model.gguf");
        let both = |path: &str| path == "/disk/model.gguf" || path == "/model.safetensors";
        assert_eq!(pick_guest_root(both).1, "guest");
        assert_eq!(pick_guest_root(|_| false).1, "guest");
    }

    #[test]
    fn the_request_file_sits_at_the_root_like_the_others() {
        assert_eq!(Paths::guest().infer_path, INFER_PATH_PATH);
        assert_eq!(
            Paths::under("/models/x".to_string()).infer_path,
            "/models/x/infer.path"
        );
    }

    #[test]
    fn a_request_is_one_trimmed_word() {
        assert_eq!(parse_path_request(b"scalar").unwrap(), Path::Scalar);
        assert_eq!(parse_path_request(b" scalar\n").unwrap(), Path::Scalar);
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(parse_path_request(b"sse2\n").unwrap(), Path::Sse2);
            assert_eq!(parse_path_request(b"avx2\r\n").unwrap(), Path::Avx2);
        }
    }

    #[test]
    fn an_unknown_empty_or_odd_word_is_an_error() {
        for word in [&b""[..], b"\n", b"avx512", b"AVX2", b"sse2 avx2", b"\xff"] {
            assert!(parse_path_request(word).is_err(), "{word:?}");
        }
    }

    #[test]
    fn the_guest_paths_are_the_root_constants() {
        let paths = Paths::guest();
        assert_eq!(paths.root, "/");
        assert_eq!(paths.model, MODEL_PATH);
        assert_eq!(paths.vocab, VOCAB_PATH);
        assert_eq!(paths.config, CONFIG_PATH);
        assert_eq!(paths.merges, MERGES_PATH);
        assert_eq!(paths.tokenizer_config, TOKENIZER_CONFIG_PATH);
        assert_eq!(paths.generation_config, GENERATION_CONFIG_PATH);
    }

    #[test]
    fn an_environment_root_is_prepended() {
        let paths = Paths::under("/models/smollm2".to_string());
        assert_eq!(paths.model, "/models/smollm2/model.safetensors");
        assert_eq!(paths.vocab, "/models/smollm2/vocab.json");
        assert_eq!(paths.config, "/models/smollm2/config.json");
        assert_eq!(paths.merges, "/models/smollm2/merges.txt");
        assert_eq!(
            paths.tokenizer_config,
            "/models/smollm2/tokenizer_config.json"
        );
        let trailing = Paths::under("/models/smollm2/".to_string());
        assert_eq!(trailing.model, "/models/smollm2/model.safetensors");
    }

    #[test]
    fn an_absent_variable_names_the_guest_root() {
        let (paths, source) = resolve_from(None).expect("the guest root always resolves");
        assert_eq!(source, "guest");
        assert_eq!(paths, Paths::guest());
    }

    #[test]
    fn a_defined_variable_names_the_environment() {
        let (paths, source) =
            resolve_from(Some(OsString::from("/models/smollm2"))).expect("a UTF-8 root resolves");
        assert_eq!(source, "environment");
        assert_eq!(paths.model, "/models/smollm2/model.safetensors");
        assert_eq!(paths.root, "/models/smollm2");
        let (empty, source) = resolve_from(Some(OsString::from(""))).expect("an empty root");
        assert_eq!(source, "environment");
        assert_eq!(empty.model, "./model.safetensors");
    }

    #[test]
    fn one_gguf_file_is_a_root_of_its_own() {
        let paths = Paths::under("/disk/models/tiny.gguf".to_string());
        assert_eq!(paths.gguf, "/disk/models/tiny.gguf");
        assert_eq!(paths.config, "/disk/models/tiny.gguf.config.json");
        assert_eq!(paths.merges, "/disk/models/tiny.gguf.merges.txt");
    }

    #[test]
    fn a_folder_named_as_a_gguf_file_is_a_folder() {
        let folder = std::env::temp_dir().join(format!("rabbit-{}.gguf", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let root = folder.to_str().unwrap().to_string();
        assert_eq!(
            Paths::under(root.clone()).gguf,
            format!("{root}/model.gguf")
        );
        std::fs::remove_dir(&folder).unwrap();
    }

    #[test]
    fn the_gguf_sits_at_the_root_like_the_others() {
        assert_eq!(GGUF_PATH, "/model.gguf");
        assert_eq!(Paths::guest().gguf, GGUF_PATH);
        assert_eq!(Paths::under("/m/".to_string()).gguf, "/m/model.gguf");
    }

    #[test]
    fn the_safetensors_file_wins_when_both_exist_and_neither_is_an_error() {
        assert_eq!(choose_model(true, true), Ok(ModelChoice::Safetensors));
        assert_eq!(choose_model(true, false), Ok(ModelChoice::Safetensors));
        assert_eq!(choose_model(false, true), Ok(ModelChoice::Gguf));
        assert_eq!(choose_model(false, false), Err(NoModel));
        let shown = NoModel.to_string();
        assert!(
            shown.contains(MODEL_PATH) && shown.contains(GGUF_PATH),
            "{shown}"
        );
    }
}
