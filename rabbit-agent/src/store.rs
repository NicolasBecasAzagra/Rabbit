// SPDX-License-Identifier: GPL-2.0-only
//! The model store: the models on the disk, listed by the system with their hashes
//! checked (issue 37).
//!
//! The store is the directory `models` of the disk that the kernel mounts at `/disk`
//! (see `docs/BOOT.md`). Each model is a directory of it, `models/NAME/`, that holds
//! the files of the model and one file named `SHA256` in the format of `sha256sum`: a
//! line `HEX  FILE` for each file. A model is listed with its size, and it is `ok` only
//! when every file the `SHA256` names exists and has that digest. A mismatch, a file that
//! is missing and a directory with no `SHA256` are each reported as what they are, never
//! as a model that works.
//!
//! A model that is copied onto the disk is verified by the same code that lists it, and
//! nothing here writes: the store is read only, like the mount.

use std::fs;
use std::io::{self, Read};
use std::path::Path;

use rabbit_infer::sha256::{hex, Sha256};

/// Where the store is on a machine that has a disk.
pub const ROOT: &str = "/disk/models";

/// The file that carries the digests of a model.
pub const CHECKSUMS: &str = "SHA256";

/// What a model came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// Every file the `SHA256` lists is there with its digest.
    Ok,
    /// A file has another digest than the one listed.
    Mismatch {
        /// The file.
        file: String,
        /// The digest the `SHA256` lists.
        want: String,
        /// The digest of the bytes read.
        got: String,
    },
    /// The `SHA256` lists a file that is not in the directory.
    Missing(String),
    /// The directory has no `SHA256`, or one that is not in the format.
    NoChecksums,
}

/// One model of the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// The name of the directory.
    pub name: String,
    /// Files in the directory, the `SHA256` not counted.
    pub files: usize,
    /// Bytes of those files.
    pub bytes: u64,
    /// What the check came to.
    pub status: Status,
}

impl Report {
    /// The line that says it, the same on Rabbit and on Linux.
    pub fn line(&self) -> String {
        let status = match &self.status {
            Status::Ok => "sha256=ok".to_string(),
            Status::Mismatch { file, want, got } => {
                format!("sha256=MISMATCH file={file} want={want} got={got}")
            }
            Status::Missing(file) => format!("sha256=MISSING file={file}"),
            Status::NoChecksums => "sha256=none".to_string(),
        };
        format!(
            "MODEL name={} files={} bytes={} {status}",
            self.name, self.files, self.bytes
        )
    }
}

/// The digest of a file, read in pieces so a model of gigabytes is not held in memory.
fn digest_file(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 256 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            return Ok(hasher.finish());
        }
        hasher.update(&buffer[..count]);
    }
}

/// The lines of a `SHA256` file: `(digest, file)`, or `None` when a line is not in the
/// format of `sha256sum` (64 hexadecimal digits, two spaces or a space and a star, a name).
fn parse_checksums(text: &str) -> Option<Vec<(String, String)>> {
    let mut lines = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (digest, rest) = line.split_once(' ')?;
        let name = rest.strip_prefix(' ').or_else(|| rest.strip_prefix('*'))?;
        if digest.len() != 64
            || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            || name.is_empty()
        {
            return None;
        }
        lines.push((digest.to_ascii_lowercase(), name.to_string()));
    }
    (!lines.is_empty()).then_some(lines)
}

/// Check one model directory.
fn check_model(directory: &Path, name: &str) -> io::Result<Report> {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let mut names = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if file_name == CHECKSUMS || entry.file_type()?.is_dir() {
            continue;
        }
        // The size by seeking: the standard library asks `statx` for it otherwise,
        // which the kernel of Rabbit does not have.
        let mut file = fs::File::open(entry.path())?;
        bytes += io::Seek::seek(&mut file, io::SeekFrom::End(0))?;
        files += 1;
        names.push(file_name);
    }
    let report = |status| Report {
        name: name.to_string(),
        files,
        bytes,
        status,
    };
    let Ok(text) = fs::read_to_string(directory.join(CHECKSUMS)) else {
        return Ok(report(Status::NoChecksums));
    };
    let Some(listed) = parse_checksums(&text) else {
        return Ok(report(Status::NoChecksums));
    };
    for (want, file) in &listed {
        if !names.contains(file) {
            return Ok(report(Status::Missing(file.clone())));
        }
        let got = hex(&digest_file(&directory.join(file))?);
        if &got != want {
            return Ok(report(Status::Mismatch {
                file: file.clone(),
                want: want.clone(),
                got,
            }));
        }
    }
    // A file the `SHA256` does not list is not covered by it: say so.
    for file in &names {
        if !listed.iter().any(|(_, listed)| listed == file) {
            return Ok(report(Status::Missing(format!(
                "{file} (not in {CHECKSUMS})"
            ))));
        }
    }
    Ok(report(Status::Ok))
}

/// List and check every model under `root`, in the order of their names.
pub fn scan(root: &Path) -> io::Result<Vec<Report>> {
    let mut models = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            models.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    models.sort();
    models
        .iter()
        .map(|name| check_model(&root.join(name), name))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("rabbit-store-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn model(root: &Path, name: &str, files: &[(&str, &[u8])], sums: Option<Vec<(String, &str)>>) {
        let directory = root.join(name);
        fs::create_dir_all(&directory).unwrap();
        for (file, content) in files {
            fs::write(directory.join(file), content).unwrap();
        }
        if let Some(sums) = sums {
            let text: String = sums
                .iter()
                .map(|(digest, file)| format!("{digest}  {file}\n"))
                .collect();
            fs::write(directory.join(CHECKSUMS), text).unwrap();
        }
    }

    fn digest(bytes: &[u8]) -> String {
        hex(&rabbit_infer::sha256::digest(bytes))
    }

    #[test]
    fn a_model_with_the_right_digests_is_ok_and_the_others_are_what_they_are() {
        let root = store("mixed");
        model(
            &root,
            "good",
            &[("a.bin", b"hello"), ("b.bin", b"world!")],
            Some(vec![
                (digest(b"hello"), "a.bin"),
                (digest(b"world!"), "b.bin"),
            ]),
        );
        model(
            &root,
            "bad",
            &[("a.bin", b"hello")],
            Some(vec![(digest(b"other"), "a.bin")]),
        );
        model(
            &root,
            "gone",
            &[("a.bin", b"hello")],
            Some(vec![(digest(b"hello"), "a.bin"), (digest(b"x"), "b.bin")]),
        );
        model(&root, "bare", &[("a.bin", b"hello")], None);
        model(
            &root,
            "extra",
            &[("a.bin", b"hello"), ("b.bin", b"x")],
            Some(vec![(digest(b"hello"), "a.bin")]),
        );
        let reports = scan(&root).unwrap();
        let names: Vec<&str> = reports.iter().map(|report| report.name.as_str()).collect();
        assert_eq!(names, ["bad", "bare", "extra", "gone", "good"]);
        assert_eq!(reports[4].status, Status::Ok);
        assert_eq!((reports[4].files, reports[4].bytes), (2, 11));
        assert!(matches!(reports[0].status, Status::Mismatch { .. }));
        assert_eq!(reports[1].status, Status::NoChecksums);
        assert!(
            matches!(&reports[2].status, Status::Missing(file) if file.contains("not in SHA256"))
        );
        assert_eq!(reports[3].status, Status::Missing("b.bin".to_string()));
        assert!(reports[4].line().ends_with("files=2 bytes=11 sha256=ok"));
        assert!(reports[0]
            .line()
            .contains("sha256=MISMATCH file=a.bin want="));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_checksum_file_in_another_format_is_not_checksums() {
        assert!(parse_checksums("not a digest  file\n").is_none());
        assert!(parse_checksums("").is_none());
        let line = format!("{}  a.bin\n{} *b.bin\n", digest(b"1"), digest(b"2"));
        assert_eq!(parse_checksums(&line).unwrap().len(), 2);
    }

    #[test]
    fn the_digest_of_a_file_read_in_pieces_is_the_digest_of_its_bytes() {
        let root = store("pieces");
        let content = vec![7u8; 600_000];
        fs::write(root.join("big"), &content).unwrap();
        assert_eq!(
            hex(&digest_file(&root.join("big")).unwrap()),
            digest(&content)
        );
        fs::remove_dir_all(&root).unwrap();
    }
}
