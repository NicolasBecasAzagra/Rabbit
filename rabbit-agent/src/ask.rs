// SPDX-License-Identifier: GPL-2.0-only
//! `ask`: a question to the model from the shell.
//!
//! With words it answers them and leaves. Without, it reads a line at a time and
//! keeps the conversation, until the end of file or `/exit`.
//!
//! The models are the folders of `/models`, or the one at the root where there is
//! no such directory. `models` lists them and `models use NAME` chooses one; the
//! choice is kept in a file, which is in memory and lasts until the machine is
//! turned off. `ask -m NAME` takes one for a single question. It installs no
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
use std::path::Path;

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
const SYSTEM: &str =
    "You are a helpful assistant. Answer briefly, in the language of the question.";

/// Where the models are, the one the image starts with and the one chosen since.
const MODELS: &str = "/models";
const DEFAULT: &str = "/models/default";
const CHOSEN: &str = "/.model";

const HELP: &str = "  /new          forget the conversation\n  \
/model NAME   talk to another model\n  /models       list them\n  \
/exit         leave (so do an empty line and Ctrl+D)";

/// The names of the models there are, in order.
fn models() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(MODELS)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().join("config.json").exists())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The one to use: the first of what was asked for, chosen and set that there is.
fn pick<'a>(names: &'a [String], wanted: [Option<&str>; 2]) -> Option<&'a str> {
    wanted
        .into_iter()
        .flatten()
        .find_map(|name| names.iter().find(|known| *known == name.trim()))
        .or_else(|| names.first())
        .map(String::as_str)
}

fn current(names: &[String]) -> Option<&str> {
    let read = |path| std::fs::read_to_string(path).ok();
    let (chosen, default) = (read(CHOSEN), read(DEFAULT));
    pick(names, [chosen.as_deref(), default.as_deref()])
}

/// The names, each with the size of its weights and a mark on the one in use.
fn list(out: &mut dyn Write, names: &[String], used: Option<&str>) -> std::io::Result<()> {
    for name in names {
        let weights = Path::new(MODELS).join(name).join("model.safetensors");
        let size = std::fs::metadata(weights).map_or(0, |file| file.len() / 1_000_000);
        let mark = if used == Some(name) { '*' } else { ' ' };
        writeln!(out, "{mark} {name:<20} {size:>5} MB")?;
    }
    Ok(())
}

/// The command `models`.
pub fn manage(words: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = std::io::stdout();
    let names = models();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words.as_slice() {
        [] | ["list"] => {
            list(&mut out, &names, current(&names))?;
            writeln!(out, "models use NAME chooses one")?;
        }
        ["use", name] if names.iter().any(|known| known == name) => {
            std::fs::write(CHOSEN, name)?;
        }
        ["use", name] => return Err(format!("no model {name}, run models to see them").into()),
        _ => return Err("usage: models [list | use NAME]".into()),
    }
    Ok(())
}

/// Open the model of that name, or the one at the root.
fn open(name: Option<&str>) -> Result<(Server, Encoder), Box<dyn std::error::Error>> {
    if let Some(name) = name {
        std::env::set_var("RABBIT_INFER_ROOT", Path::new(MODELS).join(name));
    }
    let mut server = Server::open()?;
    let processors = std::thread::available_parallelism().map_or(1, usize::from);
    server.set_threads(processors.min(THREADS));
    let encoder = Encoder::new(server.vocab(), server.architecture())?;
    Ok((server, encoder))
}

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
    let names = models();
    let (asked, words) = match words {
        [flag, name, rest @ ..] if flag == "-m" => {
            if !names.iter().any(|known| known == name) {
                return Err(format!("no model {name}, run models to see them").into());
            }
            (Some(name.as_str()), rest)
        }
        _ => (None, words),
    };
    let chatting = words.is_empty();
    let mut used = asked.or_else(|| current(&names)).map(str::to_string);
    write!(
        out,
        "Loading {}...\r\n",
        used.as_deref().unwrap_or("the model")
    )?;
    let (mut server, mut encoder) = open(used.as_deref())?;
    let mut messages = vec![(Role::System, SYSTEM.to_string())];
    let input = std::io::stdin();
    let mut lines = input.lock().lines();
    if chatting {
        writeln!(out, "Ask anything. /help lists what else there is.")?;
    }
    loop {
        let question = if chatting {
            write!(out, "\n> ")?;
            out.flush()?;
            let Some(line) = lines.next().transpose()? else {
                return Ok(());
            };
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                [] | ["exit" | "/exit"] => return Ok(()),
                ["/help"] => writeln!(out, "{HELP}")?,
                ["/new"] => messages.truncate(1),
                ["/models"] => list(&mut out, &names, used.as_deref())?,
                ["/model", name] if names.iter().any(|known| known == name) => {
                    write!(out, "Loading {name}...\r\n")?;
                    (server, encoder) = open(Some(name))?;
                    used = Some((*name).to_string());
                    messages.truncate(1);
                }
                [word, ..] if word.starts_with('/') => {
                    writeln!(out, "not a command or not a model: {line}\n{HELP}")?;
                }
                _ => {}
            }
            if words.first().is_some_and(|word| word.starts_with('/')) {
                continue;
            }
            line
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

#[cfg(test)]
mod tests {
    use super::pick;

    #[test]
    fn the_model_asked_for_then_the_chosen_then_the_default() {
        let names = ["a".to_string(), "b".to_string(), "c".to_string()];
        assert_eq!(pick(&names, [Some("c"), Some("b")]), Some("c"));
        assert_eq!(pick(&names, [Some("gone"), Some("b\n")]), Some("b"));
        assert_eq!(pick(&names, [None, None]), Some("a"));
        assert_eq!(pick(&[], [Some("a"), None]), None);
    }
}
