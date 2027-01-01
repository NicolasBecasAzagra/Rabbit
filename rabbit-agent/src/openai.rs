// SPDX-License-Identifier: GPL-2.0-only
//! An endpoint that speaks the Chat Completions API of OpenAI (issue 36), so the
//! clients that exist work against the model of the agent with only the base URL
//! changed.
//!
//! ## What it does
//!
//! | request | answer |
//! |---|---|
//! | `GET /v1/models` | one model, the one that is loaded |
//! | `POST /v1/chat/completions` | a `chat.completion` object, or with `"stream": true` a stream of `chat.completion.chunk` objects as server sent events that ends with `data: [DONE]` |
//!
//! The chat template of the model writes the prompt ([`rabbit_infer::chat::messages_prompt`]),
//! the answer is the greedy choice of the model, and the streamed text is the text of
//! the answer: the tokens are joined into characters before they are written, so a
//! character that takes two tokens is never cut.
//!
//! ## What it does not do
//!
//! Said in the documentation and answered at run time, not left to the client to find
//! out:
//!
//! - **Sampling.** The model always takes its most likely token. `temperature`,
//!   `top_p`, `seed`, `presence_penalty`, `frequency_penalty` and `stop` are read and
//!   ignored; the answer is the same each time.
//! - **Tools and everything that depends on them.** `tools`, `tool_choice`,
//!   `functions`, `function_call`, `response_format`, `logprobs` and `top_logprobs`
//!   are refused with `400` and the name of the field, and so is an `n` other than 1.
//!   What asks for nothing is accepted: `null`, `false`, an empty `tools` or
//!   `functions`, an empty `tool_calls` and the `response_format` of type `text`.
//! - **Message parts that are not text** (images, audio) and the `tool` role.
//! - **Other endpoints:** completions, embeddings, files, audio, images, the
//!   Responses API.
//! - **Authentication.** The `Authorization` header is not read. The server is for a
//!   trusted client on a private address, like the transport of the protocol.
//! - **`usage` in a stream.** The chunks carry none; the answer without a stream
//!   does.
//!
//! The limits of the request are the ones of the model: a prompt of more than
//! [`MAX_PROMPT_TOKENS`] tokens is refused with `context_length_exceeded`, as is a
//! content over [`MAX_CONTENT_BYTES`], before it is encoded, and the
//! answer is at most [`MAX_NEW_TOKENS`] tokens.

use std::io::{self, Write};
use std::ops::ControlFlow;

use rabbit_infer::chat::Role;
use rabbit_infer::json::Scanner;

use crate::httpd::{origin_is_local, Reply, Req};

/// Tokens of a prompt the server accepts.
pub const MAX_PROMPT_TOKENS: usize = 4096;
/// Bytes of the content of all messages the server encodes. A token of the
/// vocabularies the runtime serves is at most 128 bytes, so no content of
/// [`MAX_PROMPT_TOKENS`] tokens is longer; more is refused without encoding it.
pub const MAX_CONTENT_BYTES: usize = 128 * MAX_PROMPT_TOKENS;
/// Tokens of an answer the server writes at most.
pub const MAX_NEW_TOKENS: usize = 512;
/// Tokens of an answer when the request does not say.
pub const DEFAULT_NEW_TOKENS: usize = 128;

/// A request of `POST /v1/chat/completions`, as far as this server reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatRequest {
    /// The model the client named, which is echoed and not used to choose.
    pub model: String,
    /// The conversation.
    pub messages: Vec<(Role, String)>,
    /// `max_tokens` or `max_completion_tokens`.
    pub max_tokens: Option<usize>,
    /// Whether the answer is a stream.
    pub stream: bool,
}

/// Why a request was refused, and what to tell the client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection {
    /// The HTTP status.
    pub status: u16,
    /// The `type` of the error object.
    pub kind: &'static str,
    /// The `param` of the error object: the field at fault.
    pub param: Option<String>,
    /// The `code` of the error object.
    pub code: Option<&'static str>,
    /// What to read.
    pub message: String,
}

impl Rejection {
    fn invalid(param: &str, message: &str) -> Self {
        Self {
            status: 400,
            kind: "invalid_request_error",
            param: Some(param.to_string()),
            code: None,
            message: message.to_string(),
        }
    }

    fn unsupported(param: &str) -> Self {
        Self {
            status: 400,
            kind: "invalid_request_error",
            param: Some(param.to_string()),
            code: Some("unsupported_parameter"),
            message: format!("{param} is not supported by this server"),
        }
    }

    /// The body of the answer, in the shape of the API.
    pub fn json(&self) -> String {
        format!(
            "{{\"error\":{{\"message\":{},\"type\":\"{}\",\"param\":{},\"code\":{}}}}}",
            quote(&self.message),
            self.kind,
            self.param.as_deref().map_or("null".to_string(), quote),
            self.code
                .map_or("null".to_string(), |code| format!("\"{code}\""))
        )
    }

    fn reply(&self) -> Reply {
        Reply::json(self.status, self.json())
    }
}

/// A JSON string, escaped.
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// The fields that ask for something the server does not do.
const UNSUPPORTED: [&str; 7] = [
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "response_format",
    "logprobs",
    "top_logprobs",
];

type Parsed<T> = Result<T, Rejection>;

fn bad_json() -> Rejection {
    Rejection {
        status: 400,
        kind: "invalid_request_error",
        param: None,
        code: Some("invalid_json"),
        message: "the body is not valid JSON".to_string(),
    }
}

/// Skip the value the scanner is at and give it as it was written in `body`.
fn raw_value<'a>(scanner: &mut Scanner<'_>, body: &'a str) -> Parsed<&'a str> {
    let start = scanner.position();
    scanner.skip_value().map_err(|_| bad_json())?;
    Ok(body[start..scanner.position()].trim())
}

/// `true` for `[]`: a list of tools that offers none.
fn is_empty_array(raw: &str) -> bool {
    raw.strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .is_some_and(|inside| inside.trim().is_empty())
}

/// `true` for `{"type":"text"}`, the format of an answer when none is asked for.
fn is_text_format(raw: &str) -> bool {
    let mut scanner = Scanner::new(raw.as_bytes());
    let mut token = |byte: Option<u8>| {
        scanner.skip_whitespace();
        match byte {
            Some(byte) => scanner.expect(byte).ok().map(|()| String::new()),
            None => scanner.parse_string().ok(),
        }
    };
    token(Some(b'{')).is_some()
        && token(None).as_deref() == Some("type")
        && token(Some(b':')).is_some()
        && token(None).as_deref() == Some("text")
        && token(Some(b'}')).is_some()
}

/// Parse the body of a request.
pub fn parse_chat(body: &str) -> Parsed<ChatRequest> {
    let mut scanner = Scanner::new(body.as_bytes());
    scanner.skip_whitespace();
    scanner.expect(b'{').map_err(|_| bad_json())?;
    let mut request = ChatRequest {
        model: String::new(),
        messages: Vec::new(),
        max_tokens: None,
        stream: false,
    };
    let mut have_messages = false;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        return Err(Rejection::invalid("messages", "messages is required"));
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string().map_err(|_| bad_json())?;
        scanner.skip_whitespace();
        scanner.expect(b':').map_err(|_| bad_json())?;
        scanner.skip_whitespace();
        match key.as_str() {
            "model" => match scanner.peek() {
                Some(b'"') => request.model = scanner.parse_string().map_err(|_| bad_json())?,
                _ => scanner.skip_value().map_err(|_| bad_json())?,
            },
            "messages" => {
                request.messages = parse_messages(&mut scanner, body)?;
                have_messages = true;
            }
            "max_tokens" | "max_completion_tokens" => {
                if scanner.peek() == Some(b'n') {
                    scanner.skip_value().map_err(|_| bad_json())?;
                } else {
                    let number = scanner.parse_number().map_err(|_| bad_json())?;
                    if number < 1.0 || number.fract() != 0.0 {
                        return Err(Rejection::invalid(&key, "must be a positive integer"));
                    }
                    request.max_tokens = Some(number as usize);
                }
            }
            "stream" => {
                if scanner.peek() == Some(b'n') {
                    scanner.skip_value().map_err(|_| bad_json())?;
                } else {
                    request.stream = scanner.parse_bool().map_err(|_| bad_json())?;
                }
            }
            "n" => {
                if scanner.peek() != Some(b'n') {
                    let number = scanner.parse_number().map_err(|_| bad_json())?;
                    if number != 1.0 {
                        return Err(Rejection::unsupported("n"));
                    }
                } else {
                    scanner.skip_value().map_err(|_| bad_json())?;
                }
            }
            other if UNSUPPORTED.contains(&other) => {
                let raw = raw_value(&mut scanner, body)?;
                let asks_nothing = match other {
                    "tools" | "functions" => is_empty_array(raw),
                    "response_format" => is_text_format(raw),
                    _ => false,
                };
                if raw != "null" && raw != "false" && !asks_nothing {
                    return Err(Rejection::unsupported(other));
                }
            }
            // Everything else is read and ignored, the sampling fields among it.
            _ => scanner.skip_value().map_err(|_| bad_json())?,
        }
        scanner.skip_whitespace();
        match scanner.bump().map_err(|_| bad_json())? {
            b',' => continue,
            b'}' => break,
            _ => return Err(bad_json()),
        }
    }
    if !scanner.at_end() {
        return Err(bad_json());
    }
    if !have_messages || request.messages.is_empty() {
        return Err(Rejection::invalid(
            "messages",
            "messages must hold at least one message",
        ));
    }
    Ok(request)
}

/// Read the array `messages`.
fn parse_messages(scanner: &mut Scanner<'_>, body: &str) -> Parsed<Vec<(Role, String)>> {
    scanner
        .expect(b'[')
        .map_err(|_| Rejection::invalid("messages", "messages must be an array"))?;
    let mut messages = Vec::new();
    scanner.skip_whitespace();
    if scanner.peek() == Some(b']') {
        scanner.bump().map_err(|_| bad_json())?;
        return Ok(messages);
    }
    loop {
        scanner.skip_whitespace();
        messages.push(parse_message(scanner, body)?);
        scanner.skip_whitespace();
        match scanner.bump().map_err(|_| bad_json())? {
            b',' => continue,
            b']' => return Ok(messages),
            _ => return Err(bad_json()),
        }
    }
}

/// Read one message: a role and a text.
fn parse_message(scanner: &mut Scanner<'_>, body: &str) -> Parsed<(Role, String)> {
    scanner
        .expect(b'{')
        .map_err(|_| Rejection::invalid("messages", "a message must be an object"))?;
    let mut role = None;
    let mut content: Option<String> = None;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        return Err(Rejection::invalid("messages", "a message needs a role"));
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string().map_err(|_| bad_json())?;
        scanner.skip_whitespace();
        scanner.expect(b':').map_err(|_| bad_json())?;
        scanner.skip_whitespace();
        match key.as_str() {
            "role" => {
                let name = scanner
                    .parse_string()
                    .map_err(|_| Rejection::invalid("messages", "role must be a string"))?;
                role = Some(match name.as_str() {
                    "system" | "developer" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    "tool" | "function" => {
                        return Err(Rejection::unsupported("messages[].role=tool"))
                    }
                    _ => return Err(Rejection::invalid("messages", "the role is not known")),
                });
            }
            "content" => content = Some(parse_content(scanner)?),
            "tool_calls" | "function_call" | "audio" => {
                let raw = raw_value(scanner, body)?;
                if raw != "null" && !(key == "tool_calls" && is_empty_array(raw)) {
                    return Err(Rejection::unsupported(&format!("messages[].{key}")));
                }
            }
            _ => scanner.skip_value().map_err(|_| bad_json())?,
        }
        scanner.skip_whitespace();
        match scanner.bump().map_err(|_| bad_json())? {
            b',' => continue,
            b'}' => break,
            _ => return Err(bad_json()),
        }
    }
    let role = role.ok_or_else(|| Rejection::invalid("messages", "a message needs a role"))?;
    Ok((role, content.unwrap_or_default()))
}

/// Read the content of a message: a string, `null`, or an array of text parts.
fn parse_content(scanner: &mut Scanner<'_>) -> Parsed<String> {
    match scanner.peek() {
        Some(b'"') => scanner.parse_string().map_err(|_| bad_json()),
        Some(b'n') => {
            scanner.skip_value().map_err(|_| bad_json())?;
            Ok(String::new())
        }
        Some(b'[') => {
            scanner.bump().map_err(|_| bad_json())?;
            let mut text = String::new();
            scanner.skip_whitespace();
            if scanner.peek() == Some(b']') {
                scanner.bump().map_err(|_| bad_json())?;
                return Ok(text);
            }
            loop {
                scanner.skip_whitespace();
                scanner.expect(b'{').map_err(|_| bad_json())?;
                let mut kind = String::new();
                let mut part = String::new();
                loop {
                    scanner.skip_whitespace();
                    let key = scanner.parse_string().map_err(|_| bad_json())?;
                    scanner.skip_whitespace();
                    scanner.expect(b':').map_err(|_| bad_json())?;
                    scanner.skip_whitespace();
                    match key.as_str() {
                        "type" => kind = scanner.parse_string().map_err(|_| bad_json())?,
                        "text" => part = scanner.parse_string().map_err(|_| bad_json())?,
                        _ => scanner.skip_value().map_err(|_| bad_json())?,
                    }
                    scanner.skip_whitespace();
                    match scanner.bump().map_err(|_| bad_json())? {
                        b',' => continue,
                        b'}' => break,
                        _ => return Err(bad_json()),
                    }
                }
                if kind != "text" {
                    return Err(Rejection::unsupported(
                        "messages[].content (parts that are not text)",
                    ));
                }
                text.push_str(&part);
                scanner.skip_whitespace();
                match scanner.bump().map_err(|_| bad_json())? {
                    b',' => continue,
                    b']' => return Ok(text),
                    _ => return Err(bad_json()),
                }
            }
        }
        _ => Err(Rejection::invalid("messages", "content must be a string")),
    }
}

/// Why the content of `messages` is too big to encode, if it is.
fn too_big(messages: &[(Role, String)]) -> Option<String> {
    let total: usize = messages.iter().map(|(_, text)| text.len()).sum();
    (total > MAX_CONTENT_BYTES)
        .then(|| format!("the content has {total} bytes and this server takes {MAX_CONTENT_BYTES}"))
}

/// The most tokens of a prompt for a model trained for `context` positions: one
/// has to stay for the answer, and never more than [`MAX_PROMPT_TOKENS`].
pub fn prompt_limit(context: Option<usize>) -> usize {
    context.map_or(MAX_PROMPT_TOKENS, |context| {
        MAX_PROMPT_TOKENS.min(context.saturating_sub(1))
    })
}

/// What the model produced for a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// The whole text of the answer.
    pub text: String,
    /// Tokens of the prompt.
    pub prompt_tokens: usize,
    /// Tokens of the answer, the end of sequence one not counted.
    pub completion_tokens: usize,
    /// `stop` when the model ended its answer, `length` when the limit did.
    pub finish: &'static str,
}

/// Why the model could not answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The prompt has more tokens than the server takes: how many, and the most.
    TooLong(usize, usize),
    /// Anything else, with the words of the runtime.
    Model(String),
}

/// The model behind the endpoint.
pub trait Backend {
    /// The name the endpoint gives the model.
    fn model_name(&self) -> &str;
    /// Say why `request` cannot be answered, before anything is written: a
    /// stream has sent its status by the time [`Backend::complete`] can fail.
    fn check(&mut self, request: &ChatRequest) -> Result<(), Failure>;
    /// Answer `request`, telling `on_text` each piece of text as soon as it is whole.
    /// The answer ends where `on_text` breaks: there is no one left to read it.
    fn complete(
        &mut self,
        request: &ChatRequest,
        on_text: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Completion, Failure>;
}

/// Joins the bytes of tokens into text, never cutting a character.
#[derive(Default)]
pub struct TextStream {
    pending: Vec<u8>,
}

impl TextStream {
    /// Take the bytes of a token and return the text that is whole now.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let out = text.to_string();
                self.pending.clear();
                out
            }
            Err(error) => {
                let good = error.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..good]).into_owned();
                // An error with a length is a byte that can never be a character:
                // it becomes the replacement character and the stream goes on. An
                // error without one is the start of a character that is not whole.
                if error.error_len().is_some() {
                    let skip = good + error.error_len().unwrap_or(1);
                    self.pending.drain(..skip);
                    let mut rest = out;
                    rest.push('\u{fffd}');
                    rest.push_str(&self.push(&[]));
                    rest
                } else {
                    self.pending.drain(..good);
                    out
                }
            }
        }
    }

    /// The end of the answer: what is left is not a whole character.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

fn completion_json(id: &str, created: u64, model: &str, done: &Completion) -> String {
    format!(
        "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{},\"refusal\":null}},\"logprobs\":null,\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        quote(model),
        quote(&done.text),
        done.finish,
        done.prompt_tokens,
        done.completion_tokens,
        done.prompt_tokens + done.completion_tokens
    )
}

fn chunk_json(id: &str, created: u64, model: &str, delta: &str, finish: Option<&str>) -> String {
    format!(
        "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta},\"logprobs\":null,\"finish_reason\":{}}}]}}",
        quote(model),
        finish.map_or("null".to_string(), |reason| format!("\"{reason}\""))
    )
}

fn event<W: Write>(stream: &mut W, data: &str) -> io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

/// The error answer for a failure of the model.
fn failure_reply(failure: &Failure) -> Reply {
    match failure {
        Failure::TooLong(tokens, limit) => Rejection {
            status: 400,
            kind: "invalid_request_error",
            param: Some("messages".to_string()),
            code: Some("context_length_exceeded"),
            message: format!("the prompt has {tokens} tokens and this server takes {limit}"),
        }
        .reply(),
        Failure::Model(message) => Rejection {
            status: 500,
            kind: "server_error",
            param: None,
            code: None,
            message: message.clone(),
        }
        .reply(),
    }
}

fn client_left() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "the client went away")
}

/// Answer a request of the API, writing to `stream`.
///
/// Returns the status written, or `None` when the path is not one of the API (the
/// caller then tries the other routes). `created` and `counter` make the `id` and
/// the `created` of the answer: the caller owns the clock, so the tests own it too.
/// `gone` says that the client left: nothing is generated for it, or the
/// generation stops, and the answer is an error of kind `BrokenPipe`.
pub fn handle<W: Write>(
    stream: &mut W,
    request: &Req,
    backend: &mut dyn Backend,
    created: u64,
    counter: u64,
    gone: &dyn Fn() -> bool,
) -> io::Result<Option<u16>> {
    let reply = |stream: &mut W, reply: Reply| -> io::Result<Option<u16>> {
        let status = reply.status;
        crate::httpd::write_reply(stream, &reply)?;
        Ok(Some(status))
    };
    // A page of another site gets neither the list nor an answer.
    if matches!(request.path(), "/v1/models" | "/v1/chat/completions") {
        if let Some(origin) = request.header("origin") {
            if !origin_is_local(origin, request.header("host")) {
                return reply(
                    stream,
                    Rejection {
                        status: 403,
                        ..Rejection::invalid("origin", "the origin is not allowed")
                    }
                    .reply(),
                );
            }
        }
    }
    match request.path() {
        "/v1/models" => {
            if request.method != "GET" {
                return reply(
                    stream,
                    Rejection::invalid("method", "use GET")
                        .reply()
                        .with("Allow", "GET"),
                );
            }
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{created},\"owned_by\":\"rabbit\"}}]}}",
                quote(backend.model_name())
            );
            reply(stream, Reply::json(200, body))
        }
        "/v1/chat/completions" => {
            if request.method != "POST" {
                return reply(
                    stream,
                    Rejection {
                        status: 405,
                        ..Rejection::invalid("method", "use POST")
                    }
                    .reply()
                    .with("Allow", "POST"),
                );
            }
            if !request
                .header("content-type")
                .unwrap_or("")
                .starts_with("application/json")
            {
                return reply(
                    stream,
                    Rejection {
                        status: 415,
                        ..Rejection::invalid("content-type", "the body must be application/json")
                    }
                    .reply(),
                );
            }
            let Ok(body) = std::str::from_utf8(&request.body) else {
                return reply(stream, bad_json().reply());
            };
            let chat = match parse_chat(body) {
                Ok(chat) => chat,
                Err(rejection) => return reply(stream, rejection.reply()),
            };
            if let Some(message) = too_big(&chat.messages) {
                return reply(
                    stream,
                    Rejection {
                        code: Some("context_length_exceeded"),
                        ..Rejection::invalid("messages", &message)
                    }
                    .reply(),
                );
            }
            let id = format!("chatcmpl-rabbit-{counter}");
            let model = if chat.model.is_empty() {
                backend.model_name().to_string()
            } else {
                chat.model.clone()
            };
            // It may have left while it waited for its turn.
            let mut left = gone();
            if left {
                return Err(client_left());
            }
            if !chat.stream {
                let result = backend.complete(&chat, &mut |_| {
                    left = left || gone();
                    if left {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                });
                if left {
                    return Err(client_left());
                }
                return match result {
                    Ok(done) => reply(
                        stream,
                        Reply::json(200, completion_json(&id, created, &model, &done)),
                    ),
                    Err(failure) => reply(stream, failure_reply(&failure)),
                };
            }

            if let Err(failure) = backend.check(&chat) {
                return reply(stream, failure_reply(&failure));
            }
            // A stream: the head goes first, then the role, then the text as it is
            // whole, then the reason it ended, then the end.
            let mut head = String::from("HTTP/1.1 200 OK\r\n");
            head.push_str("Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n");
            stream.write_all(head.as_bytes())?;
            event(
                stream,
                &chunk_json(
                    &id,
                    created,
                    &model,
                    "{\"role\":\"assistant\",\"content\":\"\"}",
                    None,
                ),
            )?;
            let mut broken = None;
            let result = backend.complete(&chat, &mut |text| {
                if broken.is_none() && gone() {
                    broken = Some(client_left());
                }
                if broken.is_none() && !text.is_empty() {
                    let delta = format!("{{\"content\":{}}}", quote(text));
                    if let Err(error) =
                        event(stream, &chunk_json(&id, created, &model, &delta, None))
                    {
                        broken = Some(error);
                    }
                }
                if broken.is_some() {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            if let Some(error) = broken {
                return Err(error);
            }
            match result {
                Ok(done) => {
                    event(
                        stream,
                        &chunk_json(&id, created, &model, "{}", Some(done.finish)),
                    )?;
                }
                Err(failure) => {
                    // The status is already written: the error travels as an event.
                    let body = match &failure {
                        Failure::TooLong(..) | Failure::Model(_) => {
                            String::from_utf8_lossy(&failure_reply(&failure).body).into_owned()
                        }
                    };
                    event(stream, &body)?;
                }
            }
            event(stream, "[DONE]")?;
            Ok(Some(200))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn request(method: &str, target: &str, body: &str) -> Req {
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_string(), "application/json".to_string());
        headers.insert("host".to_string(), "10.0.2.15:8080".to_string());
        Req {
            method: method.to_string(),
            target: target.to_string(),
            headers,
            body: body.as_bytes().to_vec(),
        }
    }

    /// A model that answers with fixed pieces of text.
    struct Fake {
        pieces: Vec<&'static str>,
        finish: &'static str,
        fail: Option<Failure>,
        seen: Option<ChatRequest>,
        told: usize,
    }

    impl Backend for Fake {
        fn model_name(&self) -> &str {
            "rabbit-test"
        }

        fn check(&mut self, _: &ChatRequest) -> Result<(), Failure> {
            self.fail.clone().map_or(Ok(()), Err)
        }

        fn complete(
            &mut self,
            request: &ChatRequest,
            on_text: &mut dyn FnMut(&str) -> ControlFlow<()>,
        ) -> Result<Completion, Failure> {
            self.seen = Some(request.clone());
            if let Some(failure) = self.fail.clone() {
                return Err(failure);
            }
            let mut text = String::new();
            for piece in &self.pieces {
                let next = on_text(piece);
                self.told += 1;
                text.push_str(piece);
                if next.is_break() {
                    break;
                }
            }
            Ok(Completion {
                completion_tokens: self.pieces.len(),
                prompt_tokens: 7,
                finish: self.finish,
                text,
            })
        }
    }

    fn fake(pieces: &[&'static str]) -> Fake {
        Fake {
            pieces: pieces.to_vec(),
            finish: "stop",
            fail: None,
            seen: None,
            told: 0,
        }
    }

    fn run(req: &Req, backend: &mut Fake) -> (Option<u16>, String) {
        let mut out = Vec::new();
        let status = handle(&mut out, req, backend, 1_700_000_000, 1, &|| false).unwrap();
        (status, String::from_utf8(out).unwrap())
    }

    const BASIC: &str = r#"{"model":"gpt-4o-mini","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi \"there\""}],"max_tokens":16,"temperature":0.7,"top_p":0.9,"stream":false}"#;

    #[test]
    fn a_chat_request_is_read_and_the_sampling_fields_are_ignored() {
        let parsed = parse_chat(BASIC).unwrap();
        assert_eq!(parsed.model, "gpt-4o-mini");
        assert_eq!(parsed.max_tokens, Some(16));
        assert!(!parsed.stream);
        assert_eq!(
            parsed.messages,
            vec![
                (Role::System, "Be brief.".to_string()),
                (Role::User, "Hi \"there\"".to_string())
            ]
        );
    }

    #[test]
    fn content_may_be_an_array_of_text_parts_and_a_developer_message_is_a_system_one() {
        let body = r#"{"messages":[{"role":"developer","content":"a"},{"role":"user","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]},{"role":"assistant","content":null}]}"#;
        let parsed = parse_chat(body).unwrap();
        assert_eq!(parsed.messages[0], (Role::System, "a".to_string()));
        assert_eq!(parsed.messages[1], (Role::User, "xy".to_string()));
        assert_eq!(parsed.messages[2], (Role::Assistant, String::new()));
    }

    #[test]
    fn what_the_server_does_not_do_is_refused_by_name() {
        let with =
            |extra: &str| format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{extra}}}"#);
        for (field, extra) in [
            ("tools", r#""tools":[{"type":"function"}]"#),
            ("tool_choice", r#""tool_choice":"auto""#),
            (
                "response_format",
                r#""response_format":{"type":"json_object"}"#,
            ),
            ("logprobs", r#""logprobs":true"#),
            ("n", r#""n":2"#),
        ] {
            let rejected = parse_chat(&with(extra)).unwrap_err();
            assert_eq!(rejected.status, 400, "{field}");
            assert_eq!(rejected.param.as_deref(), Some(field));
            assert_eq!(rejected.code, Some("unsupported_parameter"));
        }
        // Null, false and one answer are what a client sends by default.
        assert!(parse_chat(&with(r#""tools":null,"logprobs":false,"n":1"#)).is_ok());
        let image = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#;
        assert_eq!(
            parse_chat(image).unwrap_err().code,
            Some("unsupported_parameter")
        );
        let tool = r#"{"messages":[{"role":"tool","content":"x"}]}"#;
        assert_eq!(parse_chat(tool).unwrap_err().status, 400);
    }

    #[test]
    fn the_empty_values_that_clients_send_ask_for_nothing() {
        let body = r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y","tool_calls":null,"function_call":null,"audio":null},{"role":"assistant","content":"z","tool_calls":[ ]}],"tools":[ ],"functions":[],"response_format":{ "type" : "text" }}"#;
        assert_eq!(parse_chat(body).unwrap().messages.len(), 3);
        for message in [
            r#"{"role":"assistant","tool_calls":[{"id":"1"}]}"#,
            r#"{"role":"assistant","function_call":{"name":"f"}}"#,
        ] {
            let body = format!(r#"{{"messages":[{message}]}}"#);
            assert_eq!(
                parse_chat(&body).unwrap_err().code,
                Some("unsupported_parameter")
            );
        }
        for extra in [
            r#""response_format":{"type":"json_schema"}"#,
            r#""response_format":{"type":"text","x":1}"#,
            r#""response_format":[]"#,
            r#""tool_choice":[]"#,
        ] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{extra}}}"#);
            assert_eq!(
                parse_chat(&body).unwrap_err().code,
                Some("unsupported_parameter"),
                "{extra}"
            );
        }
    }

    #[test]
    fn a_malformed_request_is_a_400_with_the_shape_of_the_api() {
        for body in [
            "",
            "{",
            "[]",
            r#"{"messages":[]}"#,
            r#"{"model":"x"}"#,
            r#"{"messages":[{"content":"x"}]}"#,
        ] {
            let rejected = parse_chat(body).unwrap_err();
            assert_eq!(rejected.status, 400, "{body}");
            let json = rejected.json();
            assert!(json.starts_with("{\"error\":{\"message\":"), "{json}");
            assert!(json.contains("\"type\":\"invalid_request_error\""));
        }
    }

    #[test]
    fn an_answer_without_a_stream_is_a_chat_completion() {
        let mut backend = fake(&["Hello", ", ", "world"]);
        let (status, text) = run(
            &request("POST", "/v1/chat/completions", BASIC),
            &mut backend,
        );
        assert_eq!(status, Some(200));
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(text.contains("Content-Type: application/json"));
        let body = text.split("\r\n\r\n").nth(1).unwrap();
        assert!(body.contains("\"object\":\"chat.completion\""));
        assert!(body.contains("\"id\":\"chatcmpl-rabbit-1\""));
        assert!(body.contains("\"created\":1700000000"));
        assert!(body.contains("\"model\":\"gpt-4o-mini\""));
        assert!(body.contains("\"content\":\"Hello, world\""));
        assert!(body.contains("\"finish_reason\":\"stop\""));
        assert!(body.contains(
            "\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10}"
        ));
        assert_eq!(backend.seen.unwrap().messages.len(), 2);
    }

    #[test]
    fn a_stream_is_a_role_chunk_the_text_a_finish_chunk_and_done() {
        let body = BASIC.replace("\"stream\":false", "\"stream\":true");
        let mut backend = fake(&["Hel", "lo"]);
        let (status, text) = run(
            &request("POST", "/v1/chat/completions", &body),
            &mut backend,
        );
        assert_eq!(status, Some(200));
        assert!(text.contains("Content-Type: text/event-stream"));
        let events: Vec<&str> = text
            .split("\r\n\r\n")
            .nth(1)
            .unwrap()
            .split("\n\n")
            .filter(|event| !event.is_empty())
            .collect();
        assert_eq!(events.len(), 5, "{events:?}");
        assert!(events[0].starts_with("data: {"));
        assert!(events[0].contains("\"delta\":{\"role\":\"assistant\",\"content\":\"\"}"));
        assert!(events[0].contains("\"object\":\"chat.completion.chunk\""));
        assert!(events[1].contains("\"delta\":{\"content\":\"Hel\"}"));
        assert!(events[2].contains("\"delta\":{\"content\":\"lo\"}"));
        assert!(
            events[3].contains("\"delta\":{}") && events[3].contains("\"finish_reason\":\"stop\"")
        );
        assert_eq!(events[4], "data: [DONE]");
        // Every chunk of one answer has the same id.
        assert!(events[..4]
            .iter()
            .all(|event| event.contains("\"id\":\"chatcmpl-rabbit-1\"")));
    }

    /// A client that leaves after `room` writes.
    struct Leaving {
        room: usize,
    }

    impl Write for Leaving {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.room == 0 {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            self.room -= 1;
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_client_that_leaves_in_a_stream_stops_the_answer() {
        let body = BASIC.replace("\"stream\":false", "\"stream\":true");
        // The head and the role chunk are written, then the client is gone.
        for room in 4..12 {
            let mut backend = fake(&["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"]);
            let result = handle(
                &mut Leaving { room },
                &request("POST", "/v1/chat/completions", &body),
                &mut backend,
                1,
                1,
                &|| false,
            );
            assert!(result.is_err());
            assert!(backend.told <= room, "{} pieces after {room}", backend.told);
        }
    }

    #[test]
    fn a_client_that_leaves_without_a_stream_stops_the_answer() {
        // Gone before its turn: the model is not asked.
        let mut backend = fake(&["a", "b", "c"]);
        let chat = request("POST", "/v1/chat/completions", BASIC);
        let mut out = Vec::new();
        assert!(handle(&mut out, &chat, &mut backend, 1, 1, &|| true).is_err());
        assert!(backend.seen.is_none() && out.is_empty());
        // Gone during the answer: it stops at the next token.
        let looks = std::cell::Cell::new(0);
        let gone = || {
            looks.set(looks.get() + 1);
            looks.get() > 2
        };
        assert!(handle(&mut out, &chat, &mut backend, 1, 1, &gone).is_err());
        assert_eq!(backend.told, 2);
        assert!(out.is_empty());
    }

    #[test]
    fn a_limit_reached_says_length() {
        let mut backend = fake(&["a"]);
        backend.finish = "length";
        let (_, text) = run(
            &request("POST", "/v1/chat/completions", BASIC),
            &mut backend,
        );
        assert!(text.contains("\"finish_reason\":\"length\""));
    }

    #[test]
    fn the_models_list_has_the_loaded_model() {
        let mut backend = fake(&[]);
        let (status, text) = run(&request("GET", "/v1/models", ""), &mut backend);
        assert_eq!(status, Some(200));
        assert!(text.contains("\"object\":\"list\""));
        assert!(text.contains("\"id\":\"rabbit-test\""));
    }

    #[test]
    fn other_paths_are_not_the_api_and_the_method_and_origin_are_checked() {
        let mut backend = fake(&[]);
        assert_eq!(run(&request("GET", "/health", ""), &mut backend).0, None);
        assert_eq!(
            run(&request("GET", "/v1/chat/completions", ""), &mut backend).0,
            Some(405)
        );
        assert_eq!(
            run(&request("POST", "/v1/models", ""), &mut backend).0,
            Some(400)
        );
        let mut foreign = request("POST", "/v1/chat/completions", BASIC);
        foreign
            .headers
            .insert("origin".to_string(), "https://evil.example".to_string());
        assert_eq!(run(&foreign, &mut backend).0, Some(403));
        let mut list = request("GET", "/v1/models", "");
        list.headers
            .insert("origin".to_string(), "https://evil.example".to_string());
        assert_eq!(run(&list, &mut backend).0, Some(403));
        list.headers
            .insert("origin".to_string(), "http://localhost:3000".to_string());
        assert_eq!(run(&list, &mut backend).0, Some(200));
        let mut text = request("POST", "/v1/chat/completions", BASIC);
        text.headers
            .insert("content-type".to_string(), "text/plain".to_string());
        assert_eq!(run(&text, &mut backend).0, Some(415));
        assert!(
            backend.seen.is_none(),
            "no refused request reached the model"
        );
    }

    #[test]
    fn a_content_too_big_to_encode_is_refused_before_the_model() {
        let ask = |contents: &[String], stream: bool| {
            let messages: Vec<String> = contents
                .iter()
                .map(|text| format!(r#"{{"role":"user","content":{}}}"#, quote(text)))
                .collect();
            let body = format!(
                r#"{{"messages":[{}],"stream":{stream}}}"#,
                messages.join(",")
            );
            let mut backend = fake(&[]);
            let (status, text) = run(
                &request("POST", "/v1/chat/completions", &body),
                &mut backend,
            );
            if status == Some(400) {
                assert!(text.contains("context_length_exceeded"), "{text}");
                assert!(backend.seen.is_none());
            }
            status.unwrap()
        };
        for stream in [false, true] {
            let most = "-".repeat(MAX_CONTENT_BYTES);
            assert_eq!(ask(std::slice::from_ref(&most), stream), 200);
            assert_eq!(ask(&[most, "x".into()], stream), 400);
        }
    }

    #[test]
    fn a_prompt_that_is_too_long_is_refused_with_the_code_of_the_api() {
        let streamed = BASIC.replace("\"stream\":false", "\"stream\":true");
        for body in [BASIC, &streamed] {
            let mut backend = fake(&[]);
            backend.fail = Some(Failure::TooLong(5000, 4096));
            let (status, text) = run(&request("POST", "/v1/chat/completions", body), &mut backend);
            assert_eq!(status, Some(400));
            assert!(text.starts_with("HTTP/1.1 400 "), "{text}");
            assert!(text.contains("context_length_exceeded"));
        }
    }

    #[test]
    fn the_context_of_the_model_bounds_the_prompt() {
        assert_eq!(prompt_limit(None), MAX_PROMPT_TOKENS);
        assert_eq!(prompt_limit(Some(2048)), 2047);
        assert_eq!(prompt_limit(Some(131_072)), MAX_PROMPT_TOKENS);
    }

    #[test]
    fn the_text_of_tokens_is_joined_into_whole_characters() {
        let mut stream = TextStream::default();
        // "é" is 0xC3 0xA9, split between two tokens.
        assert_eq!(stream.push(b"caf\xc3"), "caf");
        assert_eq!(stream.push(b"\xa9 ok"), "é ok");
        // A byte that cannot start a character becomes the replacement character.
        assert_eq!(stream.push(b"a\xffb"), "a\u{fffd}b");
        // The end of the answer in the middle of a character.
        assert_eq!(stream.push(b"\xe2\x82"), "");
        assert_eq!(stream.finish(), "\u{fffd}");
    }

    #[test]
    fn quoting_escapes_what_json_requires() {
        assert_eq!(quote("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
    }
}
