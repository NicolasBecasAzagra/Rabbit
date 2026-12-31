// SPDX-License-Identifier: GPL-2.0-only
//! TLS under the `http_get` tool (issue 19).
//!
//! The decision of the issue, written down: TLS lives in the program and not in
//! the kernel. The kernel gives the program what a client needs from it, random
//! numbers it can hold keys with and a clock with a date (`getrandom` and
//! `CLOCK_REALTIME`), and the program speaks the protocol, so a fix of TLS is a
//! new agent and not a new kernel. The protocol is [`rustls`], the cryptography
//! is Graviola (see `Cargo.toml`).
//!
//! What the client checks, all of it by `rustls`: the chain of the certificate up
//! to a root, the dates of every certificate against the clock of the kernel, the
//! signature of the handshake, and that the certificate is for the name in the
//! address (a DNS name, or an IP address, which the certificate has to list).
//!
//! Trust. By default the roots are those of the Mozilla store (`webpki-roots`).
//! A run that has its own authority, as the gate of the pipeline has, names a file
//! of roots, `/ca.pem` of the initramfs or the file in `RABBIT_CA_FILE`, and then
//! those roots *replace* the built-in ones: a test never trusts the whole web by
//! accident.

use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

/// Where the extra roots are on a kernel with an initramfs.
pub const CA_FILE: &str = "/ca.pem";

/// How long the handshake may take.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// A TLS connection over a TCP stream.
pub type Stream = StreamOwned<ClientConnection, TcpStream>;

/// The CPU features that the cryptography of Graviola needs on x86-64. A
/// processor without them would stop the program, so the tool answers with an
/// error instead.
#[cfg(target_arch = "x86_64")]
fn missing_cpu_feature() -> Option<&'static str> {
    let features = [
        ("aes", std::arch::is_x86_feature_detected!("aes")),
        ("ssse3", std::arch::is_x86_feature_detected!("ssse3")),
        ("avx", std::arch::is_x86_feature_detected!("avx")),
        ("avx2", std::arch::is_x86_feature_detected!("avx2")),
        ("adx", std::arch::is_x86_feature_detected!("adx")),
        ("bmi2", std::arch::is_x86_feature_detected!("bmi2")),
        (
            "pclmulqdq",
            std::arch::is_x86_feature_detected!("pclmulqdq"),
        ),
    ];
    features
        .iter()
        .find(|(_, present)| !present)
        .map(|(name, _)| *name)
}

#[cfg(not(target_arch = "x86_64"))]
fn missing_cpu_feature() -> Option<&'static str> {
    None
}

/// The roots to trust: the file named by `RABBIT_CA_FILE` (which has to be
/// readable: a run that names its authority never falls back to the whole
/// web), else `/ca.pem` when the initramfs has one, else the built-in list.
fn roots() -> Result<RootCertStore, String> {
    let named = std::env::var("RABBIT_CA_FILE").ok();
    let path = named.clone().unwrap_or_else(|| CA_FILE.to_string());
    let mut store = RootCertStore::empty();
    match std::fs::read(&path) {
        Ok(bytes) => {
            let mut count = 0;
            for certificate in CertificateDer::pem_slice_iter(&bytes) {
                let certificate = certificate.map_err(|error| format!("{path}: {error}"))?;
                store
                    .add(certificate)
                    .map_err(|error| format!("{path}: {error}"))?;
                count += 1;
            }
            if count == 0 {
                return Err(format!("{path} holds no certificate"));
            }
        }
        Err(error) if named.is_some() => return Err(format!("{path}: {error}")),
        Err(_) => store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned()),
    }
    Ok(store)
}

/// Build the configuration now, before the policy of the agent is installed:
/// the file of roots is read here, and a process under the policy could not
/// read it. A failure is kept and told by the first `https` request.
pub fn prepare() {
    let _ = config();
}

/// The configuration, built once.
fn config() -> Result<Arc<ClientConfig>, String> {
    static CONFIG: OnceLock<Result<Arc<ClientConfig>, String>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            if let Some(feature) = missing_cpu_feature() {
                return Err(format!("the processor has no {feature}, which TLS needs"));
            }
            let provider = Arc::new(rustls_graviola::default_provider());
            let config = ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .map_err(|error| error.to_string())?
                .with_root_certificates(roots()?)
                .with_no_client_auth();
            Ok(Arc::new(config))
        })
        .clone()
}

/// What an error of the connection says, with the reason of `rustls` when it is
/// one (a certificate for another name, one that has expired, an unknown
/// authority).
pub fn describe(error: &std::io::Error) -> String {
    match error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<rustls::Error>())
    {
        Some(reason) => reason.to_string(),
        None => error.to_string(),
    }
}

/// Do the handshake with the server named `host` over `tcp`, checking its
/// certificate, and return the connection ready for the request.
pub fn connect(host: &str, mut tcp: TcpStream) -> Result<Stream, String> {
    let name = ServerName::try_from(host.to_string())
        .map_err(|error| format!("the name {host:?} is not valid: {error}"))?;
    let mut connection =
        ClientConnection::new(config()?, name).map_err(|error| error.to_string())?;
    let started = Instant::now();
    while connection.is_handshaking() {
        match connection.complete_io(&mut tcp) {
            Ok(_) => {}
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if started.elapsed() >= HANDSHAKE_TIMEOUT {
                    return Err("the handshake timed out".to_string());
                }
            }
            Err(error) => return Err(describe(&error)),
        }
    }
    Ok(StreamOwned::new(connection, tcp))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests run in parallel and `RABBIT_CA_FILE` belongs to the process.
    static ENVIRONMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn environment() -> std::sync::MutexGuard<'static, ()> {
        ENVIRONMENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn the_built_in_roots_are_the_mozilla_list() {
        let _environment = environment();
        std::env::remove_var("RABBIT_CA_FILE");
        let store = roots().expect("the roots");
        assert!(store.roots.len() > 100);
    }

    #[test]
    fn a_named_file_that_cannot_be_read_is_an_error_and_not_the_whole_web() {
        let _environment = environment();
        std::env::set_var("RABBIT_CA_FILE", "/no/such/ca.pem");
        let error = roots().expect_err("the named file is missing");
        assert!(error.contains("/no/such/ca.pem"), "{error}");
        std::env::remove_var("RABBIT_CA_FILE");
    }

    #[test]
    fn a_file_of_roots_replaces_the_built_in_ones() {
        let _environment = environment();
        let path = std::env::temp_dir().join(format!("rabbit-ca-{}.pem", std::process::id()));
        std::fs::write(&path, "not a certificate\n").unwrap();
        std::env::set_var("RABBIT_CA_FILE", &path);
        let error = roots().expect_err("a file with no certificate is refused");
        assert!(error.contains("holds no certificate"), "{error}");
        std::fs::remove_file(&path).unwrap();
    }
}
