// SPDX-License-Identifier: GPL-2.0-only
//! The model context protocol over standard input and output (issue 18).
//!
//! The agent decides what to do and runs the tools itself; this is another way
//! in, so that a client that speaks the protocol can list the tools of the agent
//! and call one. The transport is the one of the stdio revision: one JSON-RPC
//! message per line on standard input, one per line on standard output, and
//! nothing else on standard output.
//!
//! Two generations of the protocol are served, because the clients that exist
//! speak both:
//!
//! * the revision `2026-07-28`, which has no handshake: every request carries
//!   its protocol version and capabilities in `params._meta`, a client may probe
//!   with `server/discover`, and a version that is not supported is answered with
//!   the error `-32022` and the versions that are;
//! * the earlier revisions (`2025-11-25` and before), with `initialize`, the
//!   notification `notifications/initialized` and `ping`.
//!
//! The list of tools is made from the registry of the agent ([`tools::NAMES`]
//! and [`tools::REQUIREMENTS`]), so a tool that is added there shows up here
//! with its arguments. `done` is not offered: it ends the loop of the agent, and
//! a client has no loop to end. The result of a tool is its one line of text,
//! with `isError` set when the line is an error of the tool.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rabbit_infer::grammar::Argument;
use rabbit_infer::json::Scanner;

use crate::call::{Call, Value};
use crate::tools::{self, Outcome};

/// The revision without a handshake.
const STATELESS: &str = "2026-07-28";

/// The revisions the server answers to, newest first.
const SUPPORTED: [&str; 2] = [STATELESS, "2025-11-25"];

/// The revisions of the handshake that `initialize` may negotiate.
const LEGACY: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// The key of `_meta` that carries the version of the protocol of a request.
const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
/// The key of `_meta` that carries the capabilities of the client.
const META_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
/// The key of `_meta` of a result that carries the server.
const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";

/// How long a client may keep the list of tools, in milliseconds.
const TTL_MS: u64 = 3_600_000;

/// What a tool does, in the words a person reads in the list of a client.
const DESCRIPTIONS: &[(&str, &str)] = &[
    (
        "read_file",
        "Read a file under the read root of the agent and return its size and its content.",
    ),
    (
        "list_dir",
        "List the names of the entries of a directory under the read root.",
    ),
    (
        "write_file",
        "Write a text file under a write root, creating it or replacing it.",
    ),
    (
        "compute",
        "Evaluate an arithmetic expression such as 6*7 and return the result.",
    ),
    (
        "net_send",
        "Send one UDP datagram to ADDRESS:PORT and return the answer of the server.",
    ),
    (
        "http_get",
        "Request an URL written as http://HOST:PORT/PATH and return the status, the headers and the body.",
    ),
];

/// A request, as far as the server reads it.
#[derive(Debug, Default, PartialEq, Eq)]
struct Request {
    /// The `id`, as written (a number or a string), or `None` for a notification.
    id: Option<String>,
    method: String,
    /// `params.name`: the tool of a `tools/call`.
    name: Option<String>,
    /// `params.arguments`, when every value is a string.
    arguments: BTreeMap<String, String>,
    /// Whether an argument was not a string, or `arguments` not an object.
    bad_arguments: bool,
    /// `params._meta` protocol version.
    version: Option<String>,
    /// Whether `params._meta` carries the capabilities of the client.
    capabilities: bool,
    /// `params.protocolVersion` of an `initialize`.
    legacy_version: Option<String>,
}

/// Write one escaped JSON string.
fn quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if (character as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", character as u32);
            }
            character => out.push(character),
        }
    }
    out.push('"');
    out
}

/// Read the message into a [`Request`], or say that it is not JSON.
fn parse(line: &str) -> Result<Request, ()> {
    let mut scanner = Scanner::new(line.as_bytes());
    let mut request = Request::default();
    let mut version_ok = false;
    scanner.skip_whitespace();
    scanner.expect(b'{').map_err(|_| ())?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        return Err(());
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string().map_err(|_| ())?;
        scanner.skip_whitespace();
        scanner.expect(b':').map_err(|_| ())?;
        scanner.skip_whitespace();
        match key.as_str() {
            "jsonrpc" => {
                version_ok = scanner.parse_string().map_err(|_| ())? == "2.0";
            }
            "id" => {
                let start = scanner.position();
                scanner.skip_value().map_err(|_| ())?;
                let raw = &line[start..scanner.position()];
                if raw != "null" {
                    request.id = Some(raw.to_string());
                }
            }
            "method" => request.method = scanner.parse_string().map_err(|_| ())?,
            "params" => parse_params(&mut scanner, &mut request)?,
            _ => scanner.skip_value().map_err(|_| ())?,
        }
        scanner.skip_whitespace();
        match scanner.bump().map_err(|_| ())? {
            b',' => continue,
            b'}' => break,
            _ => return Err(()),
        }
    }
    if !scanner.at_end() {
        return Err(());
    }
    // A message that is JSON and is not a request: the caller answers -32600.
    if !version_ok || request.method.is_empty() {
        request.method.clear();
    }
    Ok(request)
}

/// Read `params` into `request`.
fn parse_params(scanner: &mut Scanner<'_>, request: &mut Request) -> Result<(), ()> {
    if scanner.peek() != Some(b'{') {
        return scanner.skip_value().map_err(|_| ());
    }
    scanner.expect(b'{').map_err(|_| ())?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        scanner.bump().map_err(|_| ())?;
        return Ok(());
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string().map_err(|_| ())?;
        scanner.skip_whitespace();
        scanner.expect(b':').map_err(|_| ())?;
        scanner.skip_whitespace();
        match key.as_str() {
            "name" => match scanner.peek() {
                Some(b'"') => request.name = Some(scanner.parse_string().map_err(|_| ())?),
                _ => scanner.skip_value().map_err(|_| ())?,
            },
            "protocolVersion" => match scanner.peek() {
                Some(b'"') => {
                    request.legacy_version = Some(scanner.parse_string().map_err(|_| ())?);
                }
                _ => scanner.skip_value().map_err(|_| ())?,
            },
            "arguments" => parse_arguments(scanner, request)?,
            "_meta" => parse_meta(scanner, request)?,
            _ => scanner.skip_value().map_err(|_| ())?,
        }
        scanner.skip_whitespace();
        match scanner.bump().map_err(|_| ())? {
            b',' => continue,
            b'}' => return Ok(()),
            _ => return Err(()),
        }
    }
}

/// Read `params.arguments`: an object whose values are strings.
fn parse_arguments(scanner: &mut Scanner<'_>, request: &mut Request) -> Result<(), ()> {
    if scanner.peek() != Some(b'{') {
        request.bad_arguments = true;
        return scanner.skip_value().map_err(|_| ());
    }
    scanner.expect(b'{').map_err(|_| ())?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        scanner.bump().map_err(|_| ())?;
        return Ok(());
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string().map_err(|_| ())?;
        scanner.skip_whitespace();
        scanner.expect(b':').map_err(|_| ())?;
        scanner.skip_whitespace();
        if scanner.peek() == Some(b'"') {
            let value = scanner.parse_string().map_err(|_| ())?;
            request.arguments.insert(key, value);
        } else {
            request.bad_arguments = true;
            scanner.skip_value().map_err(|_| ())?;
        }
        scanner.skip_whitespace();
        match scanner.bump().map_err(|_| ())? {
            b',' => continue,
            b'}' => return Ok(()),
            _ => return Err(()),
        }
    }
}

/// Read `params._meta`.
fn parse_meta(scanner: &mut Scanner<'_>, request: &mut Request) -> Result<(), ()> {
    if scanner.peek() != Some(b'{') {
        return scanner.skip_value().map_err(|_| ());
    }
    scanner.expect(b'{').map_err(|_| ())?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        scanner.bump().map_err(|_| ())?;
        return Ok(());
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string().map_err(|_| ())?;
        scanner.skip_whitespace();
        scanner.expect(b':').map_err(|_| ())?;
        scanner.skip_whitespace();
        match key.as_str() {
            META_VERSION if scanner.peek() == Some(b'"') => {
                request.version = Some(scanner.parse_string().map_err(|_| ())?);
            }
            META_CAPABILITIES => {
                request.capabilities = true;
                scanner.skip_value().map_err(|_| ())?;
            }
            _ => scanner.skip_value().map_err(|_| ())?,
        }
        scanner.skip_whitespace();
        match scanner.bump().map_err(|_| ())? {
            b',' => continue,
            b'}' => return Ok(()),
            _ => return Err(()),
        }
    }
}

/// A JSON-RPC error answer.
fn error(id: Option<&str>, code: i64, message: &str, data: Option<&str>) -> String {
    let mut out = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":{code},\"message\":{}",
        id.unwrap_or("null"),
        quote(message)
    );
    if let Some(data) = data {
        let _ = write!(out, ",\"data\":{data}");
    }
    out.push_str("}}");
    out
}

/// A JSON-RPC result answer, with the `_meta` that names the server when the
/// request was of the revision that asks for it.
fn result(id: &str, body: &str, with_meta: bool) -> String {
    let meta = if with_meta {
        format!(
            ",\"_meta\":{{{}:{{\"name\":\"rabbit-agent\",\"version\":\"{}\"}}}}",
            quote(META_SERVER),
            env!("CARGO_PKG_VERSION")
        )
    } else {
        String::new()
    };
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{{body}{meta}}}}}")
}

/// The tools a client is offered: the registry without `done`.
fn offered() -> impl Iterator<Item = (&'static str, &'static [Argument<'static>])> {
    tools::REQUIREMENTS
        .iter()
        .filter(|(name, _)| *name != "done")
        .map(|(name, arguments)| (*name, *arguments))
}

/// The JSON of the list of tools.
fn tool_list() -> String {
    let mut out = String::from("\"tools\":[");
    for (index, (name, arguments)) in offered().enumerate() {
        if index != 0 {
            out.push(',');
        }
        let description = DESCRIPTIONS
            .iter()
            .find(|(known, _)| *known == name)
            .map_or("", |(_, text)| *text);
        let _ = write!(
            out,
            "{{\"name\":{},\"description\":{},\"inputSchema\":{{\"type\":\"object\",\"properties\":{{",
            quote(name),
            quote(description)
        );
        for (position, argument) in arguments.iter().enumerate() {
            if position != 0 {
                out.push(',');
            }
            let _ = write!(out, "{}:{{\"type\":\"string\"}}", quote(argument.key));
        }
        out.push_str("},\"required\":[");
        for (position, argument) in arguments.iter().enumerate() {
            if position != 0 {
                out.push(',');
            }
            out.push_str(&quote(argument.key));
        }
        out.push_str("],\"additionalProperties\":false}}");
    }
    out.push(']');
    let _ = write!(
        out,
        ",\"resultType\":\"complete\",\"ttlMs\":{TTL_MS},\"cacheScope\":\"public\""
    );
    out
}

/// The versions as a JSON array.
fn versions(list: &[&str]) -> String {
    let items: Vec<String> = list.iter().map(|version| quote(version)).collect();
    format!("[{}]", items.join(","))
}

/// Check the `_meta` of a request of the revision without a handshake. `None`
/// when it is fine or when the request is of the earlier revisions (no version
/// at all, as after an `initialize`), and the answer when it is not.
fn check_meta(request: &Request, id: &str) -> Option<String> {
    match request.version.as_deref() {
        None => None,
        Some(version) => {
            if !SUPPORTED.contains(&version) {
                let data = format!(
                    "{{\"supported\":{},\"requested\":{}}}",
                    versions(&SUPPORTED),
                    quote(version)
                );
                return Some(error(
                    Some(id),
                    -32022,
                    "Unsupported protocol version",
                    Some(&data),
                ));
            }
            if !request.capabilities {
                return Some(error(
                    Some(id),
                    -32602,
                    "the client capabilities are missing from _meta",
                    None,
                ));
            }
            None
        }
    }
}

/// What a transport needs to know about a message before it answers it.
pub struct Peek {
    /// The method of the message.
    pub method: String,
    /// The `_meta` protocol version, which only a client of the revision without
    /// sessions sends.
    pub version: Option<String>,
    /// The tool of a `tools/call`.
    pub name: Option<String>,
    /// A message with no `id`: it has no answer.
    pub notification: bool,
}

/// Read the parts of a message that the headers of the HTTP transport repeat, or
/// `None` when the line is not a message.
pub fn peek(line: &str) -> Option<Peek> {
    let request = parse(line).ok()?;
    if request.method.is_empty() {
        return None;
    }
    Some(Peek {
        notification: request.id.is_none(),
        method: request.method,
        version: request.version,
        name: request.name,
    })
}

/// The answer to one line, or `None` for a notification, which has none.
pub fn handle(line: &str) -> Option<String> {
    let Ok(request) = parse(line) else {
        return Some(error(None, -32700, "Parse error", None));
    };
    if request.method.is_empty() {
        return Some(error(
            request.id.as_deref(),
            -32600,
            "Invalid Request",
            None,
        ));
    }
    let Some(id) = request.id.clone() else {
        // A notification: `notifications/initialized`, `notifications/cancelled`.
        return None;
    };
    // Whether the client speaks the revision whose results carry the server.
    let stateless = request.version.is_some();
    match request.method.as_str() {
        "initialize" => {
            let version = request
                .legacy_version
                .as_deref()
                .filter(|version| LEGACY.contains(version))
                .unwrap_or(LEGACY[0]);
            let body = format!(
                "\"protocolVersion\":{},\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"rabbit-agent\",\"version\":\"{}\"}}",
                quote(version),
                env!("CARGO_PKG_VERSION")
            );
            Some(result(&id, &body, false))
        }
        "ping" => Some(result(&id, "", false)),
        "server/discover" => {
            if request.version.is_none() || !request.capabilities {
                return Some(error(
                    Some(&id),
                    -32602,
                    "_meta needs the protocol version and the client capabilities",
                    None,
                ));
            }
            if let Some(refusal) = check_meta(&request, &id) {
                return Some(refusal);
            }
            let body = format!(
                "\"resultType\":\"complete\",\"supportedVersions\":{},\"capabilities\":{{\"tools\":{{}}}},\"ttlMs\":{TTL_MS},\"cacheScope\":\"public\"",
                versions(&SUPPORTED)
            );
            Some(result(&id, &body, true))
        }
        "tools/list" => {
            if let Some(refusal) = check_meta(&request, &id) {
                return Some(refusal);
            }
            Some(result(&id, &tool_list(), stateless))
        }
        "tools/call" => {
            if let Some(refusal) = check_meta(&request, &id) {
                return Some(refusal);
            }
            Some(call_tool(&request, &id, stateless))
        }
        _ => Some(error(Some(&id), -32601, "Method not found", None)),
    }
}

/// Answer a `tools/call`.
fn call_tool(request: &Request, id: &str, stateless: bool) -> String {
    let Some(name) = request.name.as_deref() else {
        return error(Some(id), -32602, "the name of the tool is missing", None);
    };
    let Some((_, arguments)) = offered().find(|(known, _)| *known == name) else {
        return error(Some(id), -32602, &format!("unknown tool: {name}"), None);
    };
    if request.bad_arguments {
        return error(
            Some(id),
            -32602,
            "the arguments of the tools are strings",
            None,
        );
    }
    for argument in arguments {
        if !request.arguments.contains_key(argument.key) {
            return error(
                Some(id),
                -32602,
                &format!("the argument {} is missing", argument.key),
                None,
            );
        }
    }
    let call = Call {
        tool: name.to_string(),
        args: request
            .arguments
            .iter()
            .map(|(key, value)| (key.clone(), Value::String(value.clone())))
            .collect(),
    };
    let step = tools::run(&call);
    let (Outcome::Continue(text) | Outcome::Done(text)) = &step.outcome;
    let failed = text.starts_with("error");
    let body = format!(
        "\"resultType\":\"complete\",\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":{failed}",
        quote(text)
    );
    result(id, &body, stateless)
}

/// The requests of the self test, one per line: what a client of each
/// generation sends first, and a call.
pub const SELFTEST: &[&str] = &[
    r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"selftest","version":"0"}}}"#,
    r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
    r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
    r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"compute","arguments":{"value":"6*7"}}}"#,
    r#"{"jsonrpc":"2.0","id":4,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
    r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"compute","arguments":{"value":"1+1"},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
    r#"{"jsonrpc":"2.0","id":6,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"1900-01-01","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
];

#[cfg(test)]
mod tests {
    use super::{handle, tool_list, SELFTEST};
    use crate::tools;

    fn answer(line: &str) -> String {
        handle(line).expect("an answer")
    }

    #[test]
    fn the_handshake_of_the_earlier_revisions_negotiates_a_version() {
        let reply = answer(SELFTEST[0]);
        assert!(
            reply.contains(r#""id":1,"result":{"protocolVersion":"2025-06-18""#),
            "{reply}"
        );
        assert!(reply.contains(r#""capabilities":{"tools":{}}"#));
        // An unknown version is answered with the newest of the handshake.
        let reply = answer(
            r#"{"jsonrpc":"2.0","id":"a","method":"initialize","params":{"protocolVersion":"1999-01-01"}}"#,
        );
        assert!(
            reply.contains(r#""id":"a""#) && reply.contains(r#""protocolVersion":"2025-11-25""#)
        );
    }

    #[test]
    fn a_notification_has_no_answer() {
        assert_eq!(handle(SELFTEST[1]), None);
        assert_eq!(
            handle(
                r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}"#
            ),
            None
        );
    }

    #[test]
    fn the_list_of_tools_is_the_registry_without_done() {
        let list = tool_list();
        for name in tools::NAMES {
            let offered = format!(r#""name":"{name}""#);
            assert_eq!(list.contains(&offered), name != "done", "{name}");
        }
        assert!(
            list.contains(r#""required":["path","text"]"#),
            "write_file keeps its arguments"
        );
        assert!(list.contains(r#""cacheScope":"public""#));
        let reply = answer(SELFTEST[2]);
        assert!(
            reply.starts_with(r#"{"jsonrpc":"2.0","id":2,"result":{"tools":["#),
            "{reply}"
        );
        assert!(
            !reply.contains("io.modelcontextprotocol/serverInfo"),
            "the earlier revisions do not ask for it"
        );
    }

    #[test]
    fn every_offered_tool_has_a_description() {
        for (name, _) in super::offered() {
            assert!(
                super::DESCRIPTIONS
                    .iter()
                    .any(|(known, text)| *known == name && !text.is_empty()),
                "{name}"
            );
        }
    }

    #[test]
    fn a_tool_is_called_and_its_text_comes_back() {
        let reply = answer(SELFTEST[3]);
        assert!(
            reply.contains(r#""content":[{"type":"text","text":"value=42"#),
            "{reply}"
        );
        assert!(reply.contains(r#""isError":false"#));
        let reply = answer(SELFTEST[5]);
        assert!(
            reply.contains("io.modelcontextprotocol/serverInfo"),
            "{reply}"
        );
        assert!(reply.contains(r#""resultType":"complete""#));
    }

    #[test]
    fn a_tool_that_fails_is_a_result_with_is_error() {
        let reply = answer(
            r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"/no/such/file"}}}"#,
        );
        assert!(reply.contains(r#""isError":true"#), "{reply}");
    }

    #[test]
    fn a_bad_call_is_a_protocol_error() {
        let unknown = answer(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"done","arguments":{"text":"x"}}}"#,
        );
        assert!(
            unknown.contains(r#""code":-32602"#),
            "done is not offered: {unknown}"
        );
        let missing = answer(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"write_file","arguments":{"path":"/a"}}}"#,
        );
        assert!(
            missing.contains("the argument text is missing"),
            "{missing}"
        );
        let number = answer(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"compute","arguments":{"value":6}}}"#,
        );
        assert!(number.contains(r#""code":-32602"#), "{number}");
        assert!(answer(r#"{"jsonrpc":"2.0","id":1,"method":"nope"}"#).contains("-32601"));
        assert!(answer("not json").contains(r#""id":null,"error":{"code":-32700"#));
        assert!(answer(r#"{"id":1}"#).contains("-32600"));
        assert!(answer(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"} x"#).contains("-32700"));
    }

    #[test]
    fn the_revision_without_a_handshake_is_discovered_and_checked() {
        let reply = answer(SELFTEST[4]);
        assert!(
            reply.contains(r#""supportedVersions":["2026-07-28","2025-11-25"]"#),
            "{reply}"
        );
        assert!(reply.contains(r#""ttlMs":3600000"#));
        let refused = answer(SELFTEST[6]);
        assert!(
            refused.contains(r#""code":-32022"#)
                && refused.contains(
                    r#""data":{"supported":["2026-07-28","2025-11-25"],"requested":"1900-01-01"}"#
                ),
            "{refused}"
        );
        let without = answer(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28"}}}"#,
        );
        assert!(without.contains("-32602"), "{without}");
        let bare = answer(r#"{"jsonrpc":"2.0","id":4,"method":"server/discover"}"#);
        assert!(bare.contains("-32602"), "{bare}");
    }

    #[test]
    fn strings_are_escaped() {
        assert_eq!(super::quote("a\"b\\c\nd\u{1}"), r#""a\"b\\c\nd\u0001""#);
    }
}
