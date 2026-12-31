// SPDX-License-Identifier: GPL-2.0-only
//! `ask`: a question to the model from the shell.
//!
//! With words it answers them and leaves. Without, it reads a line at a time and
//! keeps the conversation, until the end of file or `/exit`. Once it is going,
//! nothing that goes wrong ends it: it says what did and waits for the next line.
//!
//! The models are the folders and the `.gguf` files of `/models`, in the image, and
//! of `/disk/models`, on the disk, or the one at the root where there is neither. `models` lists them and `models use NAME` chooses one; the
//! choice is kept in a file, which is in memory and lasts until the machine is
//! turned off. `ask -m NAME` takes one for a single question. It installs no
//! policy (a policy is of the whole machine, and would stay on the shell), runs
//! no tool and does not turn the machine off.
//!
//! The runtime writes its notes on the standard output. When the descriptor 3 is
//! open the answer goes there, so a shell can ask with `3>&1 >/dev/null` and see
//! the answer alone.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufRead, IsTerminal, Write};
use std::mem::ManuallyDrop;
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, FromRawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use rabbit_infer::chat::{self, Role};
use rabbit_infer::runtime::{Server, STOP};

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
const DISK_MODELS: &str = "/disk/models";
const DEFAULT: &str = "/models/default";
const CHOSEN: &str = "/.model";

const NO_MODEL: &str =
    "No model in this image. On your computer, make image builds one with models.";

const HELP: &str = "  /new          forget the conversation\n  \
/model NAME   talk to another model\n  /models       list them\n  \
/exit         leave (so does Ctrl+D)";

const USAGE: &str = "usage: ask QUESTION         one question, one answer\n       \
ask                  a conversation, /exit leaves it\n       \
ask -m NAME ...      the same with another model\n       \
models [use NAME]    list the models, or choose one\n\
Put quotes around a question that has ' \" ? * ( ) ; & or | in it.";

fn wants_usage(words: &[impl AsRef<str>]) -> bool {
    matches!(words.first().map(AsRef::as_ref), Some("-h" | "--help"))
}

/// How many bytes after an escape are the rest of what a key sends. Only what a
/// key is known to send is taken, so that what is typed after `Esc`, or after a
/// sequence whose end was erased, is not eaten.
fn sequence(rest: &str) -> usize {
    let bytes = rest.as_bytes();
    let Some(&lead @ (b'[' | b'O')) = bytes.first() else {
        return 0;
    };
    let parameters = bytes[1..]
        .iter()
        .take_while(|&&byte| lead == b'[' && (byte.is_ascii_digit() || byte == b';'))
        .count();
    match bytes.get(1 + parameters) {
        // The arrows, `Home` and `End`.
        Some(b'A'..=b'D' | b'F' | b'H') => 2 + parameters,
        // The first four function keys.
        Some(b'P'..=b'S') if lead == b'O' || parameters > 0 => 2 + parameters,
        // `Insert`, `Delete`, the page keys and the other function keys.
        Some(b'~') if parameters > 0 => 2 + parameters,
        // What is left of a sequence that `Backspace` took the end of.
        _ if lead == b'[' => 1,
        _ => 0,
    }
}

/// What was typed without what the arrows and the other keys that write nothing
/// send: the terminal hands their escape sequences over as part of the line. The
/// new lines inside a question that was given whole are kept.
fn typed(line: &str) -> String {
    let mut text = String::new();
    let mut rest = line;
    while let Some(character) = rest.chars().next() {
        rest = &rest[character.len_utf8()..];
        match character {
            '\u{1b}' => rest = &rest[sequence(rest)..],
            '\n' => text.push('\n'),
            '\t' => text.push(' '),
            other if other.is_control() => {}
            other => text.push(other),
        }
    }
    text.trim().to_string()
}

/// The models of a directory: each a folder with a `config.json` or a
/// `model.gguf`, or one `.gguf` file, named as the file.
fn folders(directory: &str) -> impl Iterator<Item = (String, PathBuf)> {
    std::fs::read_dir(directory)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            model_name(&name, &path).map(|name| (name, path))
        })
}

/// What the entry `name` of a directory of models is called, when it is one.
fn model_name(name: &str, path: &Path) -> Option<String> {
    if path.is_dir() {
        let has = |file: &str| File::open(path.join(file)).is_ok();
        (has("config.json") || has("model.gguf")).then(|| name.to_string())
    } else {
        name.strip_suffix(".gguf").map(str::to_string)
    }
}

/// The models there are, by name. One of the image hides one of the disk that
/// is named the same.
fn models() -> BTreeMap<String, PathBuf> {
    folders(DISK_MODELS).chain(folders(MODELS)).collect()
}

/// The one to use: the first of what was asked for, chosen and set that there is.
fn pick<'a>(names: &[&'a String], wanted: [Option<&str>; 2]) -> Option<&'a str> {
    wanted
        .into_iter()
        .flatten()
        .find_map(|name| names.iter().find(|known| **known == name.trim()))
        .or_else(|| names.first())
        .map(|name| name.as_str())
}

fn current(models: &BTreeMap<String, PathBuf>) -> Option<&str> {
    let read = |path| std::fs::read_to_string(path).ok();
    let (chosen, default) = (read(CHOSEN), read(DEFAULT));
    let names: Vec<&String> = models.keys().collect();
    // With a model at the root and none in `/models`, the disk adds to the list
    // but does not take the place of that one.
    let at_root = folders(MODELS).next().is_none() && root_model();
    pick(&names, [chosen.as_deref(), default.as_deref()])
        .filter(|name| !at_root || chosen.as_deref().map(str::trim) == Some(name))
}

/// There is a model where the runtime looks when it is given no folder.
fn root_model() -> bool {
    ["/", "/disk/"].iter().any(|root| {
        ["model.safetensors", "model.gguf"]
            .iter()
            .any(|file| File::open(format!("{root}{file}")).is_ok())
    })
}

/// What to say where there is no list to give.
fn no_list() -> &'static str {
    if root_model() {
        "One model, at the root of the image: there is nothing to choose."
    } else {
        NO_MODEL
    }
}

/// The names, each with the size of its weights and a mark on the one in use.
fn list(
    out: &mut dyn Write,
    models: &BTreeMap<String, PathBuf>,
    used: Option<&str>,
) -> std::io::Result<()> {
    if models.is_empty() {
        return writeln!(out, "{}", no_list());
    }
    writeln!(out, "  {:<20} {:>8}", "NAME", "SIZE")?;
    for (name, folder) in models {
        let mark = if used == Some(name) { '*' } else { ' ' };
        let size = weights(folder) / 1_000_000;
        let place = if folder.starts_with("/disk") {
            "  on disk"
        } else {
            ""
        };
        writeln!(out, "{mark} {name:<20} {size:>5} MB{place}")?;
    }
    writeln!(out, "* is the one in use")
}

/// The bytes of the weights of a model, in one file or in several.
fn weights(folder: &Path) -> u64 {
    if let Ok(file) = std::fs::metadata(folder) {
        if file.is_file() {
            return file.len();
        }
    }
    std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|kind| kind == "safetensors" || kind == "gguf")
        })
        .filter_map(|path| std::fs::metadata(path).ok())
        .map(|file| file.len())
        .sum()
}

/// The command `models`.
pub fn manage(words: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = std::io::stdout();
    let models = models();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words.as_slice() {
        _ if wants_usage(&words) => writeln!(out, "{USAGE}")?,
        [] | ["list"] => {
            list(&mut out, &models, current(&models))?;
            if models.len() > 1 {
                writeln!(out, "models use NAME chooses another")?;
            }
        }
        ["use", name] if models.contains_key(*name) => {
            std::fs::write(CHOSEN, name)?;
            writeln!(out, "ask now uses {name}, until the machine is turned off.")?;
        }
        ["use", name] => return Err(format!("no model {name}, run models to see them").into()),
        _ => return Err("usage: models [list | use NAME]".into()),
    }
    Ok(())
}

/// The threads to give a model, one per processor up to [`THREADS`], or `None`
/// when its config chose.
fn threads_for(configured: Option<usize>, processors: usize) -> Option<usize> {
    configured.is_none().then(|| processors.min(THREADS))
}

/// Open the model of that name, or the one at the root.
fn open(folder: Option<&PathBuf>) -> Result<(Server, Encoder), Box<dyn std::error::Error>> {
    if let Some(folder) = folder {
        std::env::set_var("RABBIT_INFER_ROOT", folder);
    }
    let mut server = Server::open()?;
    let processors = std::thread::available_parallelism().map_or(1, usize::from);
    if let Some(threads) = threads_for(server.config_threads(), processors) {
        server.set_threads(threads);
    }
    let encoder = Encoder::new(server.vocab(), server.architecture(), server.splitter())?;
    Ok((server, encoder))
}

/// Where the answer goes, and its descriptor.
fn output() -> (Box<dyn Write>, i32) {
    // SAFETY: the descriptor is only borrowed: it is never closed here.
    let third = ManuallyDrop::new(unsafe { File::from_raw_fd(3) });
    match third.try_clone() {
        Ok(file) => {
            let descriptor = file.as_raw_fd();
            (Box::new(file), descriptor)
        }
        Err(_) => (Box::new(std::io::stdout()), 1),
    }
}

/// The chat waits for a line.
static WAITING: AtomicBool = AtomicBool::new(false);
/// Where its prompt is written.
static PROMPT_TO: AtomicI32 = AtomicI32::new(1);

/// `Ctrl+C` in a chat: stop the answer that is being written, or give a new
/// prompt where there is none. The chat goes on.
extern "C" fn interrupt(_: i32) {
    extern "C" {
        fn write(descriptor: i32, bytes: *const c_void, length: usize) -> isize;
    }
    if WAITING.load(Ordering::Relaxed) {
        // SAFETY: `write` may be called from a handler, and reads two bytes.
        unsafe { write(PROMPT_TO.load(Ordering::Relaxed), b"> ".as_ptr().cast(), 2) };
    } else {
        STOP.store(true, Ordering::Relaxed);
    }
}

fn keep_chat_on_interrupt(prompt_to: i32) {
    extern "C" {
        fn signal(number: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    PROMPT_TO.store(prompt_to, Ordering::Relaxed);
    // SAFETY: the handler only stores flags and writes.
    unsafe { signal(SIGINT, interrupt) };
}

pub fn run(words: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (mut out, out_descriptor) = output();
    // Before any model is loaded: it takes long, and this is not a question.
    if wants_usage(words) {
        writeln!(out, "{USAGE}")?;
        return Ok(());
    }
    let models = models();
    let (asked, words) = match words {
        [flag, name, rest @ ..] if flag == "-m" => {
            if !models.contains_key(name) {
                return Err(format!("no model {name}, run models to see them").into());
            }
            (Some(name.as_str()), rest)
        }
        [flag] if flag == "-m" => return Err(USAGE.into()),
        _ => (None, words),
    };
    if wants_usage(words) {
        writeln!(out, "{USAGE}")?;
        return Ok(());
    }
    // No words is a conversation; words with nothing in them are a mistake, told
    // before the wait for the model.
    let question = (!words.is_empty()).then(|| typed(&words.join(" ")));
    if question.as_deref() == Some("") {
        writeln!(out, "{USAGE}")?;
        return Ok(());
    }
    let chatting = question.is_none();
    // At a terminal a chat keeps going after `Ctrl+C`.
    let interactive = chatting && std::io::stdin().is_terminal();
    if models.is_empty() && !root_model() {
        return Err(NO_MODEL.into());
    }
    let mut used = asked.or_else(|| current(&models)).map(str::to_string);
    eprint!("Loading {}...\r\n", used.as_deref().unwrap_or("the model"));
    let (mut server, mut encoder) = open(used.as_ref().and_then(|name| models.get(name)))
        .map_err(|error| format!("could not load the model: {error} (models lists them)"))?;
    // The models the conversation has left. They are kept: the runtime does not
    // give back the memory of a model, so opening one again would take it twice.
    let mut others = BTreeMap::new();
    let mut messages = vec![(Role::System, SYSTEM.to_string())];
    let mut input = std::io::stdin().lock();
    if chatting {
        // Not before: `Ctrl+C` still ends the wait for the model.
        if interactive {
            keep_chat_on_interrupt(out_descriptor);
        }
        writeln!(out, "Ask anything. /help lists what else there is.")?;
    }
    loop {
        let question = if let Some(question) = &question {
            question.clone()
        } else {
            write!(out, "\n> ")?;
            out.flush()?;
            let mut bytes = Vec::new();
            WAITING.store(true, Ordering::Relaxed);
            let read = input.read_until(b'\n', &mut bytes);
            // Here and no later: a `Ctrl+C` right after `Enter` is for the
            // answer to this line.
            STOP.store(false, Ordering::Relaxed);
            WAITING.store(false, Ordering::Relaxed);
            if read? == 0 {
                writeln!(out)?;
                return Ok(());
            }
            let Ok(line) = String::from_utf8(bytes) else {
                writeln!(out, "That was not UTF-8 text. Type it again.")?;
                continue;
            };
            let line = typed(&line);
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                [] => continue,
                ["exit" | "/exit"] => return Ok(()),
                ["/help"] => writeln!(out, "{HELP}")?,
                ["/new"] => {
                    messages.truncate(1);
                    writeln!(out, "The conversation starts over.")?;
                }
                ["/models" | "/model"] => list(&mut out, &models, used.as_deref())?,
                ["/model", name] if used.as_deref() == Some(*name) => {
                    writeln!(out, "Already talking to {name}.")?;
                }
                ["/model", name] if models.contains_key(*name) => {
                    let next = match others.remove(*name) {
                        Some(kept) => Ok(kept),
                        None => {
                            let wait = if interactive {
                                " Ctrl+C cannot interrupt this."
                            } else {
                                ""
                            };
                            write!(out, "Loading {name}...{wait}\r\n")?;
                            open(models.get(*name))
                        }
                    };
                    match next {
                        Ok((next_server, next_encoder)) => {
                            let left = (
                                std::mem::replace(&mut server, next_server),
                                std::mem::replace(&mut encoder, next_encoder),
                            );
                            if let Some(previous) = used.replace((*name).to_string()) {
                                others.insert(previous, left);
                            }
                            messages.truncate(1);
                            writeln!(out, "Now talking to {name}, from the start.")?;
                        }
                        Err(error) => writeln!(
                            out,
                            "Could not load {name}: {error}\nThe conversation goes on as it was."
                        )?,
                    }
                }
                ["/model", name] => writeln!(out, "No model {name}. /models lists them.")?,
                [word, ..] if word.starts_with('/') => {
                    writeln!(out, "Not a command: {word}\n{HELP}")?;
                }
                _ => {}
            }
            if words.first().is_some_and(|word| word.starts_with('/')) {
                continue;
            }
            line
        };
        // The history is only changed by a question that gets its answer.
        let mut asked = messages.clone();
        asked.push((Role::User, question));
        let turns = asked.len();
        let prompt = match fit(&server, &encoder, &mut asked) {
            Ok(prompt) => prompt,
            Err(error) if chatting => {
                writeln!(out, "{error}")?;
                continue;
            }
            Err(error) => return Err(error),
        };
        // The notes go to the standard error, so that they are not taken for
        // the answer where it is read by a program.
        if asked.len() < turns {
            eprintln!("[The oldest turns are forgotten to make room. /new starts over.]");
        }
        let mut answer = String::new();
        let mut joined = TextStream::default();
        let mut written = Ok(());
        let generated = server.generate_stream(&prompt, ANSWER, None, &mut |_, bytes| {
            if STOP.load(Ordering::Relaxed) {
                return ControlFlow::Break(());
            }
            let piece = joined.push(bytes);
            answer.push_str(&piece);
            written = out.write_all(piece.as_bytes()).and_then(|()| out.flush());
            if written.is_ok() {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        });
        written?;
        let tail = joined.finish();
        answer.push_str(&tail);
        writeln!(out, "{tail}")?;
        match generated {
            Ok(_) if STOP.load(Ordering::Relaxed) => {
                writeln!(out, "[Stopped.]")?;
                // A question stopped before its answer began got none.
                if answer.is_empty() {
                    continue;
                }
            }
            Ok(done) if !done.eos_reached && done.tokens.len() >= ANSWER => {
                eprintln!("[The answer is cut at {ANSWER} tokens.]");
            }
            Ok(_) => {}
            Err(error) if chatting => {
                writeln!(
                    out,
                    "The answer failed: {error}\nAsk again, or /new to start over."
                )?;
                continue;
            }
            Err(error) => return Err(error.into()),
        }
        if !chatting {
            return Ok(());
        }
        asked.push((Role::Assistant, answer));
        messages = asked;
    }
}

/// The prompt of the conversation, without its oldest turns when it is too long.
fn fit(
    server: &Server,
    encoder: &Encoder,
    messages: &mut Vec<(Role, String)>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    loop {
        let parts = chat::messages_prompt(server.architecture(), messages);
        let prompt = encoder.encode(server.vocab(), &parts)?;
        if prompt.len() <= PROMPT {
            return Ok(prompt);
        }
        if messages.len() <= 2 {
            return Err("The question is too long for the model. Make it shorter.".into());
        }
        // A question and its answer go together.
        messages.drain(1..3);
    }
}

#[cfg(test)]
mod tests {
    use super::{pick, threads_for, typed};

    #[test]
    fn the_threads_of_the_config_are_left_alone() {
        assert_eq!(threads_for(Some(1), 4), None);
        assert_eq!(threads_for(None, 4), Some(4));
        assert_eq!(threads_for(None, 64), Some(super::THREADS));
    }

    #[test]
    fn what_the_arrows_send_is_no_part_of_a_question() {
        assert_eq!(
            typed("\u{1b}[Dwhat\u{1b}[1;5C is\u{1b}OA it?\u{1b}[3~\n"),
            "what is it?"
        );
        assert_eq!(typed("a\tb \u{1b}\u{1b}[A[c]\u{1b}"), "a b [c]");
        assert_eq!(typed("¿qué es? ñ"), "¿qué es? ñ");
        assert_eq!(typed("\u{1b}[A\r\n"), "");
    }

    #[test]
    fn what_is_typed_after_an_escape_is_kept() {
        assert_eq!(typed("\u{1b}Open it"), "Open it");
        assert_eq!(typed("a\u{1b}[what"), "awhat");
        assert_eq!(typed("\u{1b}[42 is it"), "42 is it");
        assert_eq!(typed("\u{1b}[ and \u{1b}O"), "and O");
    }

    #[test]
    fn the_lines_of_a_question_stay_apart() {
        assert_eq!(typed("one\r\ntwo\n\nthree\n"), "one\ntwo\n\nthree");
    }

    #[test]
    fn the_model_asked_for_then_the_chosen_then_the_default() {
        let names = ["a".to_string(), "b".to_string(), "c".to_string()];
        let names: Vec<&String> = names.iter().collect();
        assert_eq!(pick(&names, [Some("c"), Some("b")]), Some("c"));
        assert_eq!(pick(&names, [Some("gone"), Some("b\n")]), Some("b"));
        assert_eq!(pick(&names, [None, None]), Some("a"));
        assert_eq!(pick(&[], [Some("a"), None]), None);
    }
}
