// SPDX-License-Identifier: GPL-2.0-only
//! The inference runtime binary.
//!
//! The prompt is already encoded because the runtime has no pre-tokenizer. A
//! model config can carry `prompt_ids`; otherwise the runtime uses the baked
//! reference prompt, so the same binary serves the small synthetic model and
//! the real checkpoint.
//!
//! An optional positional argument is the number of tokens to generate. When it
//! is absent the count is `new_tokens` of `config.json`, or eight. The guest
//! passes no arguments; a native run can ask for more tokens to make its token rate stable. The
//! model root comes from `RABBIT_INFER_ROOT` when the environment defines it,
//! and from the initramfs root otherwise.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_os = "linux")]
fn leave(status: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    rabbit_infer::power_off::power_off();
    std::process::exit(status)
}

#[cfg(target_os = "linux")]
fn main() {
    let count = match rabbit_infer::cli::token_count(std::env::args_os().skip(1)) {
        Ok(count) => count,
        Err(error) => {
            eprintln!("INFER ERR {error}");
            leave(2);
        }
    };
    if let Err(error) = rabbit_infer::runtime::run(count) {
        eprintln!("INFER ERR {error}");
        leave(1);
    }
    leave(0);
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("rabbit-infer: build the runtime for x86_64-unknown-linux-musl");
    std::process::exit(2);
}
