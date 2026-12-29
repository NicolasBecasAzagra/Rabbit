// SPDX-License-Identifier: GPL-2.0-only
//! `ask`: a question to the model from the shell.
//!
//! With words it answers them and leaves. Without, it reads a line at a time and
//! keeps the conversation, until the end of file or `exit`. It installs no
//! policy (a policy is of the whole machine, and would stay on the shell), runs
//! no tool and does not turn the machine off.
//!
//! The runtime writes its notes on the standard output. When the descriptor 3 is
//! open the answer goes there, so a shell can ask with `3>&1 >/dev/null` and see
//! the answer alone.

use std::fs::File;
use std::io::{BufRead, Write};
use std::mem::ManuallyDrop;
use std::os::fd::FromRawFd;

use rabbit_infer::chat::{self, Role};
use rabbit_infer::runtime::Server;

use crate::encode::Encoder;
use crate::openai::TextStream;

/// The longest answer, in tokens.
const ANSWER: usize = 200;
/// The longest prompt, in tokens: past it the oldest turns are forgotten.
const PROMPT: usize = 1500;

/// The most threads it computes with: past the cores of a small machine each
/// one more waits for the others.
const THREADS: usize = 8;

/// What the model is told before the first turn.
const SYSTEM: &str = "You are a helpful assistant. Answer briefly.";

fn output() -> Box<dyn Write> {
    // SAFETY: the descriptor is only borrowed: it is never closed here.
    let third = ManuallyDrop::new(unsafe { File::from_raw_fd(3) });
    match third.try_clone() {
        Ok(file) => Box::new(file),
        Err(_) => Box::new(std::io::stdout()),
    }
}

pub fn run(words: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = output();
    let chatting = words.is_empty();
    write!(out, "Loading the model...\r\n")?;
    let mut server = Server::open()?;
    let processors = std::thread::available_parallelism().map_or(1, usize::from);
    server.set_threads(processors.min(THREADS));
    let encoder = Encoder::new(server.vocab(), server.architecture())?;
    let mut messages = vec![(Role::System, SYSTEM.to_string())];
    let input = std::io::stdin();
    let mut lines = input.lock().lines();
    if chatting {
        writeln!(out, "Ask anything; an empty line or Ctrl+D leaves.")?;
    }
    loop {
        let question = if chatting {
            write!(out, "\n> ")?;
            out.flush()?;
            match lines.next().transpose()? {
                Some(line) if !line.trim().is_empty() && line.trim() != "exit" => line,
                _ => return Ok(()),
            }
        } else {
            words.join(" ")
        };
        messages.push((Role::User, question));
        let prompt = loop {
            let parts = chat::messages_prompt(server.architecture(), &messages);
            let prompt = encoder.encode(server.vocab(), &parts)?;
            if prompt.len() <= PROMPT {
                break prompt;
            }
            if messages.len() <= 2 {
                return Err("the question is too long for the model".into());
            }
            messages.remove(1);
        };
        let mut answer = String::new();
        let mut joined = TextStream::default();
        let mut written = Ok(());
        server.generate_stream(&prompt, ANSWER, None, &mut |_, bytes| {
            let piece = joined.push(bytes);
            answer.push_str(&piece);
            written = out.write_all(piece.as_bytes()).and_then(|()| out.flush());
        })?;
        written?;
        let tail = joined.finish();
        answer.push_str(&tail);
        writeln!(out, "{tail}")?;
        if !chatting {
            return Ok(());
        }
        messages.push((Role::Assistant, answer));
    }
}
