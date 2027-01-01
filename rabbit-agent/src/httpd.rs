// SPDX-License-Identifier: GPL-2.0-only
//! The server side of HTTP for the agent: read one request, route it, write the
//! answer (issue 18, the streamable HTTP transport of the Model Context Protocol).
//!
//! It takes one request on each connection: every answer says `Connection: close`.
//! [`accept_all`] reads several clients at once, each on a thread of its own, and
//! hands their requests over one at a time, so that one generation runs at a time
//! and a slow client holds nobody. At most [`MAX_CLIENTS`] connections are open;
//! the next one is told `503`. Every read of a client has a deadline ([`Timed`]),
//! so one that sends nothing or stops in the middle of a request is dropped. The
//! server is still for a trusted client on a private address.
//!
//! [`read_request`] reads with the incremental reader of `rabbit-http`, which
//! checks every length before it reads. [`route_mcp`] is a pure function of a
//! [`Req`], so the rules of the transport are tested on the host.
//!
//! ## What the transport requires, and what this does
//!
//! From the revision 2026-07-28 of the specification (no sessions, no GET stream):
//!
//! | rule | answer |
//! |---|---|
//! | one endpoint, `/mcp` | another path is `404` |
//! | only `POST` | `GET`, `DELETE` and the rest are `405` with `Allow: POST` |
//! | an `Origin` that is present has to be a loopback name, or `Host` when that is an IP address | `403` |
//! | `Accept` lists `application/json` and `text/event-stream` | `406` when it does not |
//! | the body is JSON | `415` when the type is not, `400` when it does not parse |
//! | a notification | `202`, no body |
//! | a request | `200`, `application/json`, one object |
//! | `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name` repeat the body | `400` with `-32020` when they differ or are missing |
//! | an unsupported version | `400` with `-32022` |
//! | an unknown method | `404` with `-32601` |
//!
//! A message of an older revision (`initialize`, no `_meta` version) is accepted
//! without the headers of the new one, and no session id is ever minted.

use std::collections::{BTreeMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use rabbit_http::{Error, MessageReader, Method, Progress};

use crate::mcp;

/// Bytes of the head of a request the reader accepts.
const HEAD_BYTES: usize = 16 * 1024;
/// Bytes of the body of a request the reader accepts.
const BODY_BYTES: usize = 1024 * 1024;
/// Bytes of a refused request that are read and dropped after the answer.
const DRAIN_BYTES: usize = 8 * 1024 * 1024;
/// How long a client may take to send its first byte. A browser opens connections
/// ahead of need and sends nothing on them; the next client waits this long.
const FIRST_BYTE_TIME: Duration = Duration::from_secs(5);
/// How long a client may take to send its whole request.
const REQUEST_TIME: Duration = Duration::from_secs(30);
/// How long a write may wait for a client that takes nothing.
pub const WRITE_IDLE_TIME: Duration = Duration::from_secs(10);
/// How long the rest of a refused request is read.
const DRAIN_TIME: Duration = Duration::from_secs(5);

/// Connections that are being read, wait for their turn or are being answered.
pub const MAX_CLIENTS: usize = 16;
/// Bytes one connection may hold while it is read or waits: the buffer of the
/// reader, the decoded body, the request and the stack of its thread.
pub const CLIENT_BYTES: usize = 3 * 1024 * 1024;
/// How long the request of a client over the limit is read after its `503`. It
/// holds the next `accept`, so it is short.
const REFUSAL_DRAIN_TIME: Duration = Duration::from_millis(200);
/// The stack of a thread that reads one request: its buffers are on the heap.
const READER_STACK: usize = 256 * 1024;

/// `POLLIN`: data, or the end of it, may be read.
const POLLIN: i16 = 1;

/// `struct pollfd`.
#[repr(C)]
struct PollFd {
    descriptor: i32,
    events: i16,
    returned: i16,
}

/// `nfds_t` of the C library.
#[cfg(target_os = "linux")]
type Descriptors = core::ffi::c_ulong;
#[cfg(not(target_os = "linux"))]
type Descriptors = core::ffi::c_uint;

extern "C" {
    fn poll(descriptors: *mut PollFd, count: Descriptors, milliseconds: i32) -> i32;
}

/// A stream whose reads end at a deadline.
///
/// It waits with `poll` and not with `SO_RCVTIMEO`: the Rabbit kernel accepts
/// every socket option and applies none of them.
pub struct Timed<'a> {
    stream: &'a TcpStream,
    /// The deadline of the whole exchange.
    end: Instant,
    /// The earlier deadline of the first byte, until it arrives.
    first: Option<Instant>,
}

impl<'a> Timed<'a> {
    /// Reads of `stream` that fail when `first` passes with no byte, or `whole`
    /// passes at all.
    pub fn new(stream: &'a TcpStream, first: Duration, whole: Duration) -> Self {
        let now = Instant::now();
        Self {
            stream,
            end: now + whole,
            first: Some(now + first.min(whole)),
        }
    }

    /// The deadlines of a request.
    pub fn request(stream: &'a TcpStream) -> Self {
        Self::new(stream, FIRST_BYTE_TIME, REQUEST_TIME)
    }
}

impl Read for Timed<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let deadline = self.first.unwrap_or(self.end);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(ErrorKind::TimedOut.into());
            }
            let mut entry = PollFd {
                descriptor: self.stream.as_raw_fd(),
                events: POLLIN,
                returned: 0,
            };
            let milliseconds = i32::try_from(left.as_millis()).map_or(i32::MAX, |ms| ms.max(1));
            // SAFETY: one valid entry, borrowed for the length of the call.
            match unsafe { poll(&mut entry, 1, milliseconds) } {
                0 => {}
                ready if ready > 0 => break,
                _ => {
                    let error = std::io::Error::last_os_error();
                    if error.kind() != ErrorKind::Interrupted {
                        return Err(error);
                    }
                }
            }
        }
        let count = self.stream.read(buffer)?;
        if count > 0 {
            self.first = None;
        }
        Ok(count)
    }
}

/// One request, with the names of its headers in lower case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Req {
    /// `GET`, `POST`, ...
    pub method: String,
    /// The path and the query.
    pub target: String,
    /// The headers.
    pub headers: BTreeMap<String, String>,
    /// The body, empty when there is none.
    pub body: Vec<u8>,
}

impl Req {
    /// A header by its lower case name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }

    /// The path, without the query.
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or("")
    }
}

/// Why a request could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadError {
    /// The client closed before it sent a whole request.
    Closed,
    /// The bytes are not an HTTP request.
    Malformed,
    /// The head or the body is over its limit.
    TooLarge,
    /// The socket failed.
    Io,
    /// The client did not send a whole request in time.
    TimedOut,
}

/// Read one request from `stream`.
pub fn read_request<R: Read>(stream: &mut R) -> Result<Req, ReadError> {
    // The reader keeps the head and the body as they arrived in one buffer, and
    // the decoded body in the other.
    let mut input = vec![0u8; HEAD_BYTES + BODY_BYTES];
    let mut body = vec![0u8; BODY_BYTES];
    let mut reader = MessageReader::for_request(&mut input, &mut body);
    let mut chunk = [0u8; 4096];
    let mut received = 0usize;
    loop {
        let count = stream
            .read(&mut chunk)
            .map_err(|error| match error.kind() {
                ErrorKind::TimedOut => ReadError::TimedOut,
                _ => ReadError::Io,
            })?;
        if count == 0 {
            return Err(ReadError::Closed);
        }
        received += count;
        let progress = reader.feed(&chunk[..count]);
        let head = reader.head_len();
        if head.unwrap_or(received) > HEAD_BYTES {
            return Err(ReadError::TooLarge);
        }
        match progress {
            Ok(Progress::Complete) => break,
            Ok(Progress::NeedMore) => {}
            Err(Error::BufferFull { .. }) => return Err(ReadError::TooLarge),
            Err(_) => return Err(ReadError::Malformed),
        }
    }
    let request = reader.request().map_err(|_| ReadError::Malformed)?;
    let headers = request
        .head
        .headers
        .iter()
        .map(|header| {
            (
                String::from_utf8_lossy(header.name).into_owned(),
                String::from_utf8_lossy(header.value).trim().to_string(),
            )
        })
        .collect();
    Ok(Req {
        method: request.head.method.as_str().to_string(),
        target: request.head.target.to_string(),
        headers,
        body: request.body.map(<[u8]>::to_vec).unwrap_or_default(),
    })
}

/// Make a write to `stream` fail when the client takes nothing for `idle`. The
/// time starts again with each byte taken, so a long answer or a slow stream of
/// events is not cut.
///
/// Linux applies it. The Rabbit kernel accepts the option and does not need it:
/// it ends a `send` that is not acknowledged by itself, and its `poll` reports a
/// connected stream as writable even with no room, so waiting on it would not
/// help.
pub fn bound_writes(stream: &TcpStream, idle: Duration) {
    if let Err(error) = stream.set_write_timeout(Some(idle)) {
        println!("SERVE write timeout not set: {error}");
    }
}

/// `true` when the client closed its side of `stream`, or the connection failed.
///
/// For a connection whose request was read whole: what a client sends after it is
/// not part of any request, and is read and dropped here. A client that only
/// shuts its sending side is taken to be gone too.
pub fn client_gone(stream: &TcpStream) -> bool {
    let mut entry = PollFd {
        descriptor: stream.as_raw_fd(),
        events: POLLIN,
        returned: 0,
    };
    // SAFETY: `entry` is one valid `struct pollfd`, and the count is one.
    if unsafe { poll(&mut entry, 1, 0) } <= 0 {
        return false;
    }
    let mut stream = stream;
    match stream.read(&mut [0u8; 512]) {
        Ok(count) => count == 0,
        Err(error) => !matches!(error.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock),
    }
}

/// A place among the [`MAX_CLIENTS`], given back when it is dropped.
pub struct Place(Arc<AtomicUsize>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// What came of one connection.
pub struct Incoming {
    /// The connection, to write the answer to.
    pub stream: TcpStream,
    /// The request. One that could not be read has had its answer already.
    pub request: Result<Req, ReadError>,
    /// The place of this connection, until it is dropped.
    pub place: Place,
}

/// The connections that were read and wait for their turn.
#[derive(Default)]
struct Queue {
    waiting: Mutex<VecDeque<Incoming>>,
    ready: Condvar,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, VecDeque<Incoming>> {
        // The programs end at a panic, so no guard is ever left poisoned.
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn push(&self, client: Incoming) {
        self.lock().push_back(client);
        self.ready.notify_one();
    }

    /// Drop what holds a place for nothing: the waiting clients that left, and
    /// the requests that could not be read, whose answer is already written.
    fn prune(&self) {
        self.lock().retain(|client| match client.request {
            Ok(_) => {
                let left = client_gone(&client.stream);
                if left {
                    println!("SERVE waiting client went away");
                }
                !left
            }
            Err(error) => {
                if let Some(reply) = read_failure(error) {
                    println!("SERVE request unreadable status={}", reply.status);
                }
                false
            }
        });
    }
}

/// The clients of [`accept_all`], in the order their requests were whole.
pub struct Clients(Arc<Queue>);

impl Clients {
    /// The next client, waiting for one until `time` passes.
    #[cfg(test)]
    fn recv_timeout(&self, time: Duration) -> Option<Incoming> {
        let waiting = self.0.lock();
        let (mut waiting, _) = self
            .0
            .ready
            .wait_timeout_while(waiting, time, |waiting| waiting.is_empty())
            .unwrap_or_else(PoisonError::into_inner);
        waiting.pop_front()
    }
}

impl Iterator for Clients {
    type Item = Incoming;

    fn next(&mut self) -> Option<Incoming> {
        let waiting = self.0.lock();
        let mut waiting = self
            .0
            .ready
            .wait_while(waiting, |waiting| waiting.is_empty())
            .unwrap_or_else(PoisonError::into_inner);
        waiting.pop_front()
    }
}

/// Accept the clients of `listener` on a thread, read each on a thread of its
/// own, and hand over what they sent in the order the requests were whole. At
/// most `limit` connections at a time; when they are all taken, those that
/// waited and left are dropped first.
pub fn accept_all(listener: TcpListener, limit: usize) -> Clients {
    let queue = Arc::new(Queue::default());
    let clients = Clients(Arc::clone(&queue));
    let open = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || {
        let mut failures = 0u32;
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                // One failure, a client that left early or a full table, does not
                // end the server.
                Err(error) => {
                    failures = failures.saturating_add(1);
                    println!("SERVE accept failed: {error}");
                    std::thread::sleep(accept_backoff(failures));
                    continue;
                }
            };
            failures = 0;
            bound_writes(&stream, WRITE_IDLE_TIME);
            // This thread alone adds, so the check and the addition agree.
            if open.load(Ordering::Acquire) >= limit {
                queue.prune();
            }
            if open.load(Ordering::Acquire) >= limit {
                refuse(&mut stream);
                continue;
            }
            open.fetch_add(1, Ordering::AcqRel);
            let place = Place(Arc::clone(&open));
            let queue = Arc::clone(&queue);
            let reader = std::thread::Builder::new().stack_size(READER_STACK);
            if let Err(error) = reader.spawn(move || {
                let request = read_request(&mut Timed::request(&stream));
                if let Err(error) = request {
                    if let Some(reply) = read_failure(error) {
                        let _ = write_reply(&mut stream, &reply);
                        linger(&mut stream);
                    }
                }
                queue.push(Incoming {
                    stream,
                    request,
                    place,
                });
            }) {
                println!("SERVE cannot start a thread: {error}");
            }
        }
    });
    clients
}

/// Tell a client over the limit to come back.
fn refuse(stream: &mut TcpStream) {
    let reply =
        Reply::rpc_error(503, -32000, "The server is busy, try again").with("Retry-After", "5");
    let _ = write_reply(stream, &reply);
    linger_for(stream, REFUSAL_DRAIN_TIME);
    println!("SERVE refused busy");
}

/// Before the close of a connection whose request was not read to its end: say
/// that the answer is over, then read and drop what the client still sends. A
/// close with bytes still to read resets the connection, and the client loses the
/// answer.
pub fn linger(stream: &mut TcpStream) {
    linger_for(stream, DRAIN_TIME);
}

/// [`linger`] for at most `time`.
fn linger_for(stream: &mut TcpStream, time: Duration) {
    let _ = stream.shutdown(Shutdown::Write);
    let mut rest = Timed::new(stream, time, time).take(DRAIN_BYTES as u64);
    let _ = std::io::copy(&mut rest, &mut std::io::sink());
}

/// An answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    /// The status code.
    pub status: u16,
    /// The `Content-Type`, when there is a body.
    pub content_type: &'static str,
    /// Headers besides the ones every answer has.
    pub headers: Vec<(&'static str, String)>,
    /// The body.
    pub body: Vec<u8>,
}

impl Reply {
    /// An answer with a JSON body.
    pub fn json(status: u16, body: String) -> Self {
        Self {
            status,
            content_type: "application/json",
            headers: Vec::new(),
            body: body.into_bytes(),
        }
    }

    /// An answer with no body.
    pub fn empty(status: u16) -> Self {
        Self {
            status,
            content_type: "",
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    /// An error with a JSON-RPC body, the shape the clients of the protocol read.
    pub fn rpc_error(status: u16, code: i32, message: &str) -> Self {
        Self::json(
            status,
            format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":{code},\"message\":\"{message}\"}}}}"
            ),
        )
    }

    /// Add a header.
    pub fn with(mut self, name: &'static str, value: &str) -> Self {
        self.headers.push((name, value.to_string()));
        self
    }
}

/// The reason phrase of the statuses this server writes.
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        406 => "Not Acceptable",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

/// Write an answer, the head and the body in one write, so that they leave
/// together: a refused client may get no second segment before the close.
pub fn write_reply<W: Write>(stream: &mut W, reply: &Reply) -> std::io::Result<()> {
    let mut head = format!("HTTP/1.1 {} {}\r\n", reply.status, reason(reply.status));
    if !reply.content_type.is_empty() {
        head.push_str(&format!("Content-Type: {}\r\n", reply.content_type));
    }
    head.push_str(&format!("Content-Length: {}\r\n", reply.body.len()));
    head.push_str("Connection: close\r\n");
    for (name, value) in &reply.headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    let mut answer = head.into_bytes();
    answer.extend_from_slice(&reply.body);
    stream.write_all(&answer)?;
    stream.flush()
}

/// The answer to a request that could not be read.
pub fn read_failure(error: ReadError) -> Option<Reply> {
    match error {
        ReadError::Malformed => Some(Reply::rpc_error(400, -32700, "Bad request")),
        ReadError::TooLarge => Some(Reply::rpc_error(413, -32600, "The request is too large")),
        ReadError::Closed | ReadError::Io | ReadError::TimedOut => None,
    }
}

/// How long to wait after the `failures`th `accept` in a row that failed. A
/// failure that lasts must not turn the server into a busy loop.
pub fn accept_backoff(failures: u32) -> Duration {
    Duration::from_millis((10 << failures.clamp(1, 8).saturating_sub(1)).min(1000))
}

/// The host of an authority, without its port and its brackets.
fn host_name(authority: &str) -> &str {
    match authority.strip_prefix('[') {
        Some(inner) => inner.split(']').next().unwrap_or(""),
        None => authority.split(':').next().unwrap_or(""),
    }
}

/// `true` when `origin` is a loopback name, or is this host by an IP address.
///
/// A browser sends `Origin` on a request that a page made; a tool does not. A page
/// of another site that makes the request is the attack the rule is for (DNS
/// rebinding): the name of the page then resolves to this machine, so `Origin`
/// and `Host` agree. Matching them says something only when `Host` is an address,
/// which no resolver can point somewhere else.
pub(crate) fn origin_is_local(origin: &str, host: Option<&str>) -> bool {
    let Some((_, rest)) = origin.split_once("://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    if matches!(host_name(authority), "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    host.is_some_and(|host| {
        host.eq_ignore_ascii_case(authority) && host_name(host).parse::<IpAddr>().is_ok()
    })
}

/// Route one request of the MCP endpoint.
pub fn route_mcp(request: &Req) -> Reply {
    if request.path() != "/mcp" {
        return Reply::rpc_error(404, -32601, "Not found");
    }
    if request.method != "POST" {
        return Reply::rpc_error(405, -32600, "The endpoint takes POST").with("Allow", "POST");
    }
    if let Some(origin) = request.header("origin") {
        if !origin_is_local(origin, request.header("host")) {
            return Reply::rpc_error(403, -32600, "Origin not allowed");
        }
    }
    let accept = request.header("accept").unwrap_or("");
    let accepts = |kind: &str| accept.contains(kind) || accept.contains("*/*");
    if !(accepts("application/json") && accepts("text/event-stream")) {
        return Reply::rpc_error(
            406,
            -32600,
            "Accept must list application/json and text/event-stream",
        );
    }
    let content_type = request.header("content-type").unwrap_or("");
    if !content_type.starts_with("application/json") {
        return Reply::rpc_error(415, -32600, "The body must be application/json");
    }
    let Ok(line) = std::str::from_utf8(&request.body) else {
        return Reply::rpc_error(400, -32700, "Parse error");
    };
    let Some(peek) = mcp::peek(line) else {
        return Reply::rpc_error(400, -32700, "Parse error");
    };

    // The headers of the revision without sessions repeat the body, and a mismatch
    // is an error of the request, not of the method.
    if let Some(version) = &peek.version {
        let mismatch =
            |what: &str| Reply::rpc_error(400, -32020, &format!("Header mismatch: {what}"));
        if request.header("mcp-protocol-version") != Some(version.as_str()) {
            return mismatch("MCP-Protocol-Version");
        }
        if request.header("mcp-method") != Some(peek.method.as_str()) {
            return mismatch("Mcp-Method");
        }
        if peek.method == "tools/call" && request.header("mcp-name") != peek.name.as_deref() {
            return mismatch("Mcp-Name");
        }
    }

    if peek.notification {
        return Reply::empty(202);
    }
    let Some(answer) = mcp::handle(line) else {
        return Reply::empty(202);
    };
    let status = if answer.contains("\"code\":-32022") || answer.contains("\"code\":-32700") {
        400
    } else if answer.contains("\"code\":-32601") {
        404
    } else {
        200
    };
    Reply::json(status, answer)
}

// A reference to `Method` keeps the dependency named where the method strings are
// compared: the strings above are the ones of its `as_str`.
const _: fn() = || {
    let _ = Method::Post.as_str();
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn post(body: &str, extra: &[(&str, &str)]) -> Req {
        let mut headers = BTreeMap::new();
        headers.insert(
            "accept".into(),
            "application/json, text/event-stream".into(),
        );
        headers.insert("content-type".into(), "application/json".into());
        headers.insert("host".into(), "10.0.2.15:8080".into());
        for (name, value) in extra {
            headers.insert((*name).to_string(), (*value).to_string());
        }
        Req {
            method: "POST".into(),
            target: "/mcp".into(),
            headers,
            body: body.as_bytes().to_vec(),
        }
    }

    const LEGACY_LIST: &str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
    const STATELESS_LIST: &str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#;

    #[test]
    fn a_failing_accept_waits_longer_each_time_and_never_long() {
        assert_eq!(accept_backoff(1), Duration::from_millis(10));
        assert_eq!(accept_backoff(2), Duration::from_millis(20));
        assert_eq!(accept_backoff(8), Duration::from_secs(1));
        assert_eq!(accept_backoff(u32::MAX), Duration::from_secs(1));
    }

    #[test]
    fn only_post_to_the_endpoint_is_served() {
        let mut get = post("", &[]);
        get.method = "GET".into();
        let reply = route_mcp(&get);
        assert_eq!(reply.status, 405);
        assert!(reply.headers.contains(&("Allow", "POST".to_string())));
        let mut elsewhere = post(LEGACY_LIST, &[]);
        elsewhere.target = "/other".into();
        assert_eq!(route_mcp(&elsewhere).status, 404);
        let mut query = post(LEGACY_LIST, &[]);
        query.target = "/mcp?x=1".into();
        assert_eq!(route_mcp(&query).status, 200);
    }

    #[test]
    fn a_foreign_origin_is_refused_and_a_local_one_is_not() {
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("origin", "https://evil.example")])).status,
            403
        );
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("origin", "http://localhost:3000")])).status,
            200
        );
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("origin", "http://127.0.0.1")])).status,
            200
        );
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("origin", "http://[::1]:9")])).status,
            200
        );
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("origin", "http://10.0.2.15:8080")])).status,
            200
        );
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("origin", "null")])).status,
            403
        );
    }

    #[test]
    fn a_name_that_was_rebound_to_this_host_is_refused() {
        let with = |host: &str, origin: &str| {
            route_mcp(&post(LEGACY_LIST, &[("host", host), ("origin", origin)])).status
        };
        // DNS rebinding: the page and the request carry the same foreign name.
        assert_eq!(with("evil.example:8080", "http://evil.example:8080"), 403);
        assert_eq!(
            with("127.0.0.1.evil.example", "http://127.0.0.1.evil.example"),
            403
        );
        assert_eq!(with("192.168.1.20:8080", "http://192.168.1.20:8080"), 200);
        assert_eq!(with("[fd00::2]:8080", "http://[fd00::2]:8080"), 200);
        assert_eq!(with("192.168.1.20:8080", "http://192.168.1.99:8080"), 403);
        // A page of this machine may reach the server by a name.
        assert_eq!(with("rabbit.lan:8080", "http://localhost:3000"), 200);
        // A tool sends no Origin, so the name it used is not checked.
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("host", "rabbit.lan:8080")])).status,
            200
        );
    }

    #[test]
    fn accept_and_content_type_are_checked() {
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("accept", "application/json")])).status,
            406
        );
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("accept", "*/*")])).status,
            200
        );
        assert_eq!(
            route_mcp(&post(LEGACY_LIST, &[("content-type", "text/plain")])).status,
            415
        );
        assert_eq!(route_mcp(&post("{", &[])).status, 400);
    }

    #[test]
    fn a_request_is_answered_and_a_notification_is_accepted() {
        let reply = route_mcp(&post(LEGACY_LIST, &[]));
        assert_eq!(reply.status, 200);
        assert_eq!(reply.content_type, "application/json");
        assert!(String::from_utf8_lossy(&reply.body).contains("read_file"));
        let note = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let reply = route_mcp(&post(note, &[]));
        assert_eq!(reply.status, 202);
        assert!(reply.body.is_empty());
    }

    #[test]
    fn the_headers_of_the_new_revision_must_repeat_the_body() {
        let good = [
            ("mcp-protocol-version", "2026-07-28"),
            ("mcp-method", "tools/list"),
        ];
        assert_eq!(route_mcp(&post(STATELESS_LIST, &good)).status, 200);
        assert_eq!(route_mcp(&post(STATELESS_LIST, &[])).status, 400);
        let wrong_method = [
            ("mcp-protocol-version", "2026-07-28"),
            ("mcp-method", "tools/call"),
        ];
        let reply = route_mcp(&post(STATELESS_LIST, &wrong_method));
        assert_eq!(reply.status, 400);
        assert!(String::from_utf8_lossy(&reply.body).contains("-32020"));
        let wrong_version = [
            ("mcp-protocol-version", "2025-11-25"),
            ("mcp-method", "tools/list"),
        ];
        assert_eq!(route_mcp(&post(STATELESS_LIST, &wrong_version)).status, 400);
    }

    #[test]
    fn a_tool_call_must_name_its_tool_in_a_header() {
        let call = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"compute","arguments":{"expression":"1+1"},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#;
        let base = [
            ("mcp-protocol-version", "2026-07-28"),
            ("mcp-method", "tools/call"),
        ];
        assert_eq!(route_mcp(&post(call, &base)).status, 400);
        let named = [
            ("mcp-protocol-version", "2026-07-28"),
            ("mcp-method", "tools/call"),
            ("mcp-name", "compute"),
        ];
        assert_eq!(route_mcp(&post(call, &named)).status, 200);
    }

    #[test]
    fn an_unknown_method_is_404_and_an_unsupported_version_is_400() {
        let unknown = r#"{"jsonrpc":"2.0","id":3,"method":"nope"}"#;
        assert_eq!(route_mcp(&post(unknown, &[])).status, 404);
        let old = STATELESS_LIST.replace("2026-07-28", "1999-01-01");
        let headers = [
            ("mcp-protocol-version", "1999-01-01"),
            ("mcp-method", "tools/list"),
        ];
        let reply = route_mcp(&post(&old, &headers));
        assert_eq!(reply.status, 400);
        assert!(String::from_utf8_lossy(&reply.body).contains("-32022"));
    }

    fn raw_post(headers: &str, body: &[u8]) -> Vec<u8> {
        let mut raw = format!("POST /mcp HTTP/1.1\r\nHost: x\r\n{headers}\r\n").into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    #[test]
    fn a_body_over_the_limit_of_the_head_is_read() {
        let body = vec![b'a'; BODY_BYTES];
        let raw = raw_post(&format!("Content-Length: {BODY_BYTES}\r\n"), &body);
        let request = read_request(&mut raw.as_slice()).unwrap();
        assert_eq!(request.body, body);

        let mut chunked = format!("{:x}\r\n", 64 * 1024).into_bytes();
        chunked.extend_from_slice(&[b'b'; 64 * 1024]);
        chunked.extend_from_slice(b"\r\n0\r\n\r\n");
        let raw = raw_post("Transfer-Encoding: chunked\r\n", &chunked);
        let request = read_request(&mut raw.as_slice()).unwrap();
        assert_eq!(request.body.len(), 64 * 1024);
    }

    #[test]
    fn a_request_over_a_limit_is_413() {
        let body = vec![b'a'; BODY_BYTES + 1];
        let raw = raw_post(&format!("Content-Length: {}\r\n", body.len()), &body);
        assert_eq!(read_request(&mut raw.as_slice()), Err(ReadError::TooLarge));

        let filler = "a".repeat(HEAD_BYTES);
        let whole = raw_post(&format!("X-Filler: {filler}\r\n"), b"");
        assert_eq!(
            read_request(&mut whole.as_slice()),
            Err(ReadError::TooLarge)
        );
        let endless = format!("POST /mcp HTTP/1.1\r\nX-Filler: {filler}");
        assert_eq!(
            read_request(&mut endless.as_bytes()),
            Err(ReadError::TooLarge)
        );

        let mut chunked = format!("{:x}\r\n", BODY_BYTES + 1).into_bytes();
        chunked.extend_from_slice(&body);
        chunked.extend_from_slice(b"\r\n0\r\n\r\n");
        let raw = raw_post("Transfer-Encoding: chunked\r\n", &chunked);
        assert_eq!(read_request(&mut raw.as_slice()), Err(ReadError::TooLarge));

        assert_eq!(read_failure(ReadError::TooLarge).unwrap().status, 413);
    }

    #[test]
    fn a_refused_client_still_reads_the_413() {
        let filler = vec![b'a'; 4 * BODY_BYTES];
        let cases = [
            format!("Content-Length: {}\r\n\r\n", filler.len()),
            "Transfer-Encoding: chunked\r\n\r\n400000\r\n".to_string(),
            "X-Filler: ".to_string(),
        ];
        for headers in cases {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let address = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let error = read_request(&mut stream).unwrap_err();
                write_reply(&mut stream, &read_failure(error).unwrap()).unwrap();
                linger(&mut stream);
            });
            let mut client = TcpStream::connect(address).unwrap();
            client
                .write_all(format!("POST /mcp HTTP/1.1\r\n{headers}").as_bytes())
                .unwrap();
            client.write_all(&filler).unwrap();
            let mut answer = String::new();
            client.read_to_string(&mut answer).unwrap();
            assert!(answer.starts_with("HTTP/1.1 413 "), "{headers} {answer}");
            drop(client);
            server.join().unwrap();
        }
    }

    #[test]
    fn a_client_that_sends_nothing_or_half_a_request_times_out() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (stream, _) = listener.accept().unwrap();
        let short = Duration::from_millis(50);
        let mut idle = Timed::new(&stream, short, short);
        assert_eq!(read_request(&mut idle), Err(ReadError::TimedOut));
        // The first byte lifts the first deadline, not the second.
        client.write_all(b"POST /mcp HT").unwrap();
        let mut half = Timed::new(&stream, short, short * 4);
        let begin = Instant::now();
        assert_eq!(read_request(&mut half), Err(ReadError::TimedOut));
        assert!(begin.elapsed() >= short * 4);
        client
            .write_all(b"TP/1.1\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
        let mut rest = b"POST /mcp HT".chain(Timed::new(&stream, short, short * 4));
        assert_eq!(read_request(&mut rest).unwrap().path(), "/mcp");
    }

    #[test]
    fn a_client_that_stops_reading_does_not_hold_a_write() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        bound_writes(&stream, Duration::from_millis(50));
        let answer = Reply::json(200, "a".repeat(64 * BODY_BYTES));
        let error = write_reply(&mut stream, &answer).unwrap_err();
        assert!(
            matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut),
            "{error}"
        );
    }

    #[test]
    fn a_request_is_read_in_pieces_and_an_answer_is_written() {
        struct Pieces(Vec<Vec<u8>>);
        impl Read for Pieces {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                if self.0.is_empty() {
                    return Ok(0);
                }
                let piece = self.0.remove(0);
                buffer[..piece.len()].copy_from_slice(&piece);
                Ok(piece.len())
            }
        }
        let raw = b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nContent-Type: application/json\r\n\r\nhello";
        let pieces = raw.chunks(7).map(<[u8]>::to_vec).collect();
        let request = read_request(&mut Pieces(pieces)).unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path(), "/mcp");
        assert_eq!(request.header("content-type"), Some("application/json"));
        assert_eq!(request.body, b"hello");
        assert_eq!(read_request(&mut Pieces(vec![])), Err(ReadError::Closed));

        let mut out = Vec::new();
        write_reply(&mut out, &Reply::json(200, "{}".into())).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(text.contains("Content-Length: 2\r\n"));
        assert!(text.ends_with("\r\n\r\n{}"));
    }

    fn connect(address: std::net::SocketAddr, bytes: &[u8]) -> TcpStream {
        let mut client = TcpStream::connect(address).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        client.write_all(bytes).unwrap();
        client
    }

    const WHOLE: &[u8] = b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n";

    #[test]
    fn a_slow_client_does_not_hold_the_one_after_it() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let clients = accept_all(listener, 4);
        let _slow = connect(address, b"GET /v1/mo");
        let _quick = connect(address, WHOLE);
        // Long before the deadline of the slow one.
        let first = clients.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(first.request.unwrap().path(), "/v1/models");
    }

    #[test]
    fn a_client_over_the_limit_is_told_to_come_back() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let clients = accept_all(listener, 1);
        let _first = connect(address, WHOLE);
        let held = clients.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut refused = connect(address, WHOLE);
        let mut answer = String::new();
        refused.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 503 "), "{answer}");
        assert!(answer.contains("Retry-After:"), "{answer}");
        // The place is free again once the first one is done.
        drop(held);
        let _next = connect(address, WHOLE);
        assert!(clients.recv_timeout(Duration::from_secs(2)).is_some());
    }

    #[test]
    fn a_waiting_client_that_left_gives_its_place_to_the_next() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let clients = accept_all(listener, 1);
        let gone = connect(address, WHOLE);
        // Read and waiting for its turn when it leaves.
        std::thread::sleep(Duration::from_millis(300));
        drop(gone);
        std::thread::sleep(Duration::from_millis(100));
        let _next = connect(address, b"GET /next HTTP/1.1\r\nHost: x\r\n\r\n");
        std::thread::sleep(Duration::from_millis(300));
        let first = clients.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(first.request.unwrap().path(), "/next");
    }

    #[test]
    fn a_request_that_could_not_be_read_gives_its_place_to_the_next() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let clients = accept_all(listener, 1);
        let mut bad = connect(address, b"nonsense\r\n\r\n");
        // Answered by its reader, and waiting only to be counted.
        let mut answer = String::new();
        bad.read_to_string(&mut answer).unwrap();
        drop(bad);
        std::thread::sleep(Duration::from_millis(300));
        let _next = connect(address, WHOLE);
        std::thread::sleep(Duration::from_millis(300));
        let first = clients.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(first.request.unwrap().path(), "/v1/models");
    }

    #[test]
    fn an_answer_is_one_write() {
        struct Writes(usize);
        impl Write for Writes {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 += 1;
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut writes = Writes(0);
        let reply = Reply::rpc_error(503, -32000, "busy").with("Retry-After", "5");
        write_reply(&mut writes, &reply).unwrap();
        assert_eq!(writes.0, 1);
    }

    #[test]
    fn a_client_that_closed_is_seen_and_one_that_waits_is_not() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = connect(listener.local_addr().unwrap(), b"x");
        let (mut server, _) = listener.accept().unwrap();
        server.read_exact(&mut [0u8; 1]).unwrap();
        assert!(!client_gone(&server));
        drop(client);
        let until = Instant::now() + Duration::from_secs(2);
        while !client_gone(&server) {
            assert!(Instant::now() < until, "the close was not seen");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
