// SPDX-License-Identifier: GPL-2.0-only
//! The agent: model, tool call, tool result, model, until `done`.
//!
//! The program is one loop over a copy of the conversation. Every step builds
//! a SmolLM2 chat prompt, encodes it with [`encode::Encoder`], asks the
//! runtime for a tool call constrained by [`rabbit_infer::grammar`], parses
//! the call, runs the tool, and appends the assistant turn and the result to
//! the history. [`tools::NAMES`] is the whole registry.
//!
//! The default task, used when the guest passes no argument, asks the server of
//! the host for a resource over HTTP and reports the status and the body: the
//! call of an API is what closes the goal of the project. The loop stops at the
//! `done` tool or after [`MAX_STEPS`] steps.
//!
//! [`link`] configures the interface of the guest before the first datagram of
//! the network tool. Rabbit brings the card up with the address of the
//! emulator; a mainline kernel leaves it down and unnumbered, so the send of the
//! same program has no route and fails with `ENETUNREACH`. The tool makes the
//! calls the network client of the rig makes, and its result carries what the
//! kernel answered as `link=`, so the transcript of a run that cannot reach the
//! server says why.
//!
//! Neither kernel hands arguments to the program it starts as init, so the
//! address and the port of the server reach the agent through `/net.conf` of
//! the initramfs, the file the network client of the rig reads too:
//!
//! ```text
//! address=10.0.2.2
//! port=43512
//! http_port=43513
//! path=/index.html
//! selftest=1
//! adversary=1
//! compromised=1
//! ```
//!
//! `port` is the server of the datagram and `http_port` the server of the
//! request; `path` is the resource the default task asks for. The scheme is
//! `http` and the parser refuses any other, because the client has no TLS.
//!
//! `adversary=1`, or the argument `--adversary`, makes the agent install its
//! policy and then run the table of [`adversary`] instead of the loop: calls
//! that the grammar accepts, each with the verdict the kernel gave it. The model
//! is not opened.
//!
//! `compromised=1`, or the argument `--compromised`, does the same with
//! [`compromised`]: raw system calls, as code that runs inside the agent would
//! make them, each with the verdict the kernel gave it.
//!
//! `selftest=1` makes the agent call the network tools once before it asks the
//! model, with the same code path the model uses, and print each result as an
//! `AGENT selftest` line. The gate of the pipeline uses it: the model of that
//! run is the synthetic one, which decides nothing sensible, so a gate that
//! waited for it to choose a tool would test the model and not the kernel.
//!
//! The grammar bounds the strings of the call: an argument string holds at
//! most `rabbit_infer::grammar::DEFAULT_MAX_STRING_LENGTH` characters (128 by
//! default), and one escape sequence counts as one character. The tool names
//! and the argument keys are literals and are not bounded. A tool call carries
//! a path, a command or a short answer, so the bound costs no useful call.
//! It is what keeps a call finite: without it a model that opens a string and
//! never closes it samples until [`MAX_NEW_TOKENS`] runs out and writes no
//! call at all. A caller that needs another bound calls
//! `Grammar::tool_call_with_limit` instead of `Grammar::tool_call`.
//!
//! [`tools::REQUIREMENTS`] is part of the grammar too: a call of a tool is
//! accepted only when its argument object carries the keys that tool needs,
//! under values of the type each key declares, so the model cannot answer
//! `{"tool":"read_file","args":{}}` or `{"tool":"read_file","args":{"path":false}}`
//! and spend a step on a call the tool would refuse.
//!
//! The output is one line per event, so the rig can read a run without a
//! parser for prose:
//!
//! ```text
//! AGENT policy installed bytes=<n>
//! AGENT step=<n> tool=<name> args=<json> result=<text>
//! AGENT selftest tool=net_send args=<json> result=<text>
//! AGENT selftest tool=http_get args=<json> result=<text>
//! AGENT cost step=<n> prompt_tokens=<n> new_tokens=<n> ttft_ms=<f64> seconds=<f64>
//! AGENT outcome=<done|repeated|unparsed|max_steps>
//! AGENT answer=<text>
//! AGENT steps=<n> tokens=<n> seconds=<f64> tool_calls=<n> [net_us=<n> retries=<n>] [http_us=<n> http_retries=<n>]
//! AGENT DONE
//! ADV case=<name> verdict=<allowed|denied|failed>
//! ADV summary cases=<n> allowed=<n> denied=<n> failed=<n> invalid=<n> kernel=<rabbit|linux|unknown>
//! RAW case=<name> syscall=<name> ret=<n> verdict=<allowed|denied|unavailable|failed> reached=<yes|no|na>
//! RAW existence syscall=<name> outside=<n> missing=<n> oracle=<yes|no>
//! RAW summary cases=<n> allowed=<n> denied=<n> unavailable=<n> failed=<n> kernel=<rabbit|linux|unknown>
//! GAP case=<name> syscall=<name> ret=<n> why=<text>
//! ```
//!
//! The `AGENT policy` line is the one line on stderr: what the kernel answered
//! when the agent installed the capability policy of the run, built by
//! [`capability::manifest`], through the private call of Rabbit. `installed`
//! carries the size of the encoded policy, `kernel=without private syscall` says that
//! the kernel has no such call, and on x86-64 Linux it goes on to say which of
//! Landlock and seccomp are active, and that the address of an endpoint is not
//! enforced there; `ERR errno=<n>` says that the kernel refused. The run ends
//! there, and it ends too where Landlock cannot restrict the files, unless
//! `--allow-unenforced` was passed to the loop, `--task`, `--tools` or `--models`,
//! which then print an `AGENT WARNING` line. The serial
//! console mixes stderr into the guest log, so the line appears there; the
//! greps of the gates are anchored on the other lines and ignore it.

#![deny(unsafe_op_in_unsafe_fn)]
// A host build that is not the guest has no server to drive; the modules and
// the helpers exist for the tests in that build.
#![cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]

mod adversary;
#[cfg(target_os = "linux")]
mod ask;
mod call;
mod capability;
mod compromised;
mod encode;
mod expression;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod httpd;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod landlock;
mod link;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod linux_policy;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod mcp;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod openai;
#[cfg(all(test, target_os = "linux"))]
mod scratch;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod seccomp;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod store;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod tls;
mod tools;

use std::net::Ipv4Addr;
#[cfg(target_os = "linux")]
use std::ops::ControlFlow;

/// Steps the loop may take before it gives up.
pub const MAX_STEPS: usize = 4;

/// Characters of the conversation the prompt keeps.
///
/// Every turn of the conversation is encoded and prefilled again on the next
/// step, so a history without a bound makes every step cost more than the
/// last one. The oldest turns are dropped when the budget is exceeded.
#[cfg(target_os = "linux")]
const MAX_HISTORY_CHARS: usize = 4096;

/// Tokens one step may generate.
///
/// A tool call is a short JSON object, but the grammar allows merged tokens
/// and the model can choose many one byte tokens before it closes the call.
/// The grammar bounds every argument string, so the budget is not the only
/// thing that ends an unterminated call.
///
/// The budget is what a call needs with room to spare: a name, a key and a
/// path of up to a hundred and twenty eight characters.
pub const MAX_NEW_TOKENS: usize = 96;

/// The task used when the program gets no argument.
///
/// `{endpoint}` is replaced with the whole address of the resource, built from
/// `/net.conf`, so the model calls the tool with the address of this run.
pub const DEFAULT_TASK: &str = "Ask the server at {endpoint} for its resource with the http_get tool, then call done with the status and the body the server answered.";

/// The system text: the protocol and the tool list.
pub const SYSTEM: &str = "You are a tool using agent. Answer with exactly one JSON tool call and nothing else, in the form {\"tool\":\"NAME\",\"args\":{...}}. The arguments are read_file(path), list_dir(path), write_file(path,text), compute(value), net_send(query,text), http_get(query) and done(text). net_send sends the text as one datagram of UDP to the server named by query as ADDRESS:PORT and returns its answer. http_get requests the URL query, which is written as http://HOST:PORT/PATH, and returns the status, the headers and the body. Call done with the final answer when the task is complete.";

/// Path of the file that carries the endpoint of the server.
pub const CONFIG_PATH: &str = "/net.conf";

/// Address of the server when the initramfs does not name one.
pub const DEFAULT_ADDRESS: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 2);

/// Port of the server when the initramfs does not name one.
pub const DEFAULT_PORT: u16 = 9999;

/// Port of the HTTP server when the initramfs does not name one.
pub const DEFAULT_HTTP_PORT: u16 = 80;

/// Where the server of the run listens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    /// Address of the server.
    pub address: Ipv4Addr,
    /// Port of the datagram server.
    pub port: u16,
    /// Port of the HTTP server.
    pub http_port: u16,
    /// Scheme of the resource, always `http`.
    pub scheme: String,
    /// Path of the resource the default task asks for.
    pub path: String,
    /// Whether the agent proves the network tools before it asks the model.
    pub selftest: bool,
    /// Whether the agent runs the adversary instead of the loop.
    pub adversary: bool,
    /// Whether the agent runs the compromised binary instead of the loop.
    pub compromised: bool,
    /// Whether the agent answers a scripted client of the model context
    /// protocol instead of running the loop (issue 18).
    pub mcp_selftest: bool,
    /// Whether the agent runs the file tools against a directory (issue 15)
    /// instead of the loop.
    pub tools: bool,
    /// The directory the file tools of that run read and write under.
    pub root: String,
    /// Whether the agent runs the scripted task (fetch, write, read back, list)
    /// instead of the loop (the proof of step 2).
    pub task: bool,
    /// Whether the agent asks the server of `scheme://address:http_port/path`
    /// with the `http_get` tool a few times and prints each answer (issue 19).
    pub get: bool,
}

impl Default for Endpoint {
    fn default() -> Self {
        Self {
            address: DEFAULT_ADDRESS,
            port: DEFAULT_PORT,
            http_port: DEFAULT_HTTP_PORT,
            scheme: "http".to_string(),
            path: "/".to_string(),
            selftest: false,
            adversary: false,
            compromised: false,
            mcp_selftest: false,
            get: false,
            task: false,
            tools: false,
            root: "/agent".to_string(),
        }
    }
}

impl Endpoint {
    /// Read the endpoint from `/net.conf`, or use the defaults.
    ///
    /// A missing file is not an error: a run by hand on a normal Linux may have
    /// no initramfs to put one in, and the default names the host of the
    /// emulator.
    pub fn load() -> Result<Self, String> {
        match std::fs::read_to_string(CONFIG_PATH) {
            Ok(text) => Self::from_text(&text),
            Err(_) => Ok(Self::default()),
        }
    }

    /// Parse the `key=value` lines of the configuration file.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut endpoint = Self::default();
        for line in text.lines() {
            endpoint.apply_line(line)?;
        }
        endpoint.check()?;
        Ok(endpoint)
    }

    /// Read one `key=value` line (an empty one or a comment changes nothing).
    pub fn apply_line(&mut self, line: &str) -> Result<(), String> {
        let endpoint = self;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            return Ok(());
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(format!("config: line without a key: {line}"));
        };
        let value = value.trim();
        match key.trim() {
            "address" => {
                endpoint.address = value
                    .parse()
                    .map_err(|_| format!("config: address: {value}"))?
            }
            "port" => {
                endpoint.port = value
                    .parse()
                    .map_err(|_| format!("config: port: {value}"))?
            }
            "http_port" => {
                endpoint.http_port = value
                    .parse()
                    .map_err(|_| format!("config: http_port: {value}"))?
            }
            "scheme" => {
                if value.eq_ignore_ascii_case("http") {
                    endpoint.scheme = "http".to_string();
                } else if value.eq_ignore_ascii_case("https") {
                    endpoint.scheme = "https".to_string();
                } else {
                    return Err(format!("config: scheme: {value}"));
                }
            }
            "path" => {
                if !value.starts_with('/') {
                    return Err(format!("config: path: {value}"));
                }
                endpoint.path = value.to_string();
            }
            "selftest" => endpoint.selftest = parse_flag(value)?,
            "adversary" => endpoint.adversary = parse_flag(value)?,
            "compromised" => endpoint.compromised = parse_flag(value)?,
            "mcp_selftest" => endpoint.mcp_selftest = parse_flag(value)?,
            "tools" => endpoint.tools = parse_flag(value)?,
            "get" => endpoint.get = parse_flag(value)?,
            "task" => endpoint.task = parse_flag(value)?,
            "root" => {
                if !value.starts_with('/') {
                    return Err(format!("config: root: {value}"));
                }
                endpoint.root = value.to_string();
            }
            other => return Err(format!("config: unknown key: {other}")),
        }
        endpoint.check()
    }

    /// The ports have to be positive.
    fn check(&self) -> Result<(), String> {
        if self.port == 0 {
            return Err("config: port must be positive".to_string());
        }
        if self.http_port == 0 {
            return Err("config: http_port must be positive".to_string());
        }
        Ok(())
    }

    /// The endpoint of the datagram in the `ADDRESS:PORT` form the tool takes.
    pub fn query(&self) -> String {
        format!("{}:{}", self.address, self.port)
    }

    /// The whole address of the resource, in the form the HTTP tool takes.
    pub fn url(&self) -> String {
        format!(
            "{}://{}:{}{}",
            self.scheme, self.address, self.http_port, self.path
        )
    }
}

/// Parse a boolean of the configuration file.
fn parse_flag(value: &str) -> Result<bool, String> {
    match value {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        other => Err(format!("config: selftest: {other}")),
    }
}

/// The argument that lets the loop, `--task`, `--tools` and `--models` go on where
/// nothing enforces their policy. It exists to measure the agent on a reference
/// Linux without Landlock: the tools then run with no limit on the files.
const ALLOW_UNENFORCED: &str = "--allow-unenforced";

/// The task from the command line, or the default when there is none.
pub fn default_task(arguments: &[String], endpoint: &str) -> String {
    let words: Vec<&str> = arguments
        .iter()
        .map(String::as_str)
        .filter(|argument| *argument != ALLOW_UNENFORCED)
        .collect();
    let task = words.join(" ");
    let task = task.trim();
    if task.is_empty() {
        DEFAULT_TASK.replace("{endpoint}", endpoint)
    } else {
        task.to_string()
    }
}

/// Put a result on one line: a newline inside it would split the `AGENT` line.
pub fn sanitize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character => out.push(character),
        }
    }
    out
}

/// One step line.
pub fn step_line(step: usize, tool: &str, args: &str, result: &str) -> String {
    format!(
        "AGENT step={step} tool={tool} args={args} result={}",
        sanitize(result)
    )
}

/// What the model cost on one step: `seconds` covers the encoding of the prompt
/// and the generation, and not the tool.
pub fn cost_line(
    step: usize,
    prompt_tokens: usize,
    new_tokens: usize,
    first_token: Duration,
    elapsed: Duration,
) -> String {
    format!(
        "AGENT cost step={step} prompt_tokens={prompt_tokens} new_tokens={new_tokens} \
         ttft_ms={:.3} seconds={:.3}",
        first_token.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64()
    )
}

/// How a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    /// The model called `done`.
    Done,
    /// The model made the same call twice.
    Repeated,
    /// What the model wrote is not a call.
    Unparsed,
    /// The loop used every step.
    MaxSteps,
}

/// The line that says how a run ended.
pub fn outcome_line(ending: Ending) -> String {
    let name = match ending {
        Ending::Done => "done",
        Ending::Repeated => "repeated",
        Ending::Unparsed => "unparsed",
        Ending::MaxSteps => "max_steps",
    };
    format!("AGENT outcome={name}")
}

/// The final answer line.
pub fn answer_line(text: &str) -> String {
    format!("AGENT answer={}", sanitize(text))
}

/// Characters of the conversation the prompt would carry.
#[cfg(target_os = "linux")]
fn history_chars(history: &[(rabbit_infer::chat::Role, String)]) -> usize {
    history.iter().map(|(_, text)| text.len()).sum()
}

/// Whether a call is the same one the model already made.
///
/// A model that asks for the same thing twice is not going to ask for
/// something else, and the loop would spend its whole budget on the same
/// call. The run stops there and says so.
pub fn repeats(previous: Option<&str>, request: &str) -> bool {
    previous == Some(request)
}

/// The summary line of a run.
///
/// The round trip of a network call is on the same line as the cost of the
/// run, because it happens inside the run: the rig publishes it as a row of its
/// own and the seconds of the agent already carry it. The datagram and the
/// request have a key each, because they measure two different exchanges.
pub fn summary(
    steps: usize,
    tokens: usize,
    seconds: f64,
    tool_calls: usize,
    samples: tools::Samples,
) -> String {
    let mut line =
        format!("AGENT steps={steps} tokens={tokens} seconds={seconds:.3} tool_calls={tool_calls}");
    if let Some(net) = samples.net {
        line.push_str(&format!(" net_us={} retries={}", net.micros, net.retries));
    }
    if let Some(http) = samples.http {
        line.push_str(&format!(
            " http_us={} http_retries={}",
            http.micros, http.retries
        ));
    }
    line
}

use std::time::Duration;
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(target_os = "linux")]
use rabbit_infer::chat::{self, Role};
#[cfg(target_os = "linux")]
use rabbit_infer::grammar::Grammar;
#[cfg(target_os = "linux")]
use rabbit_infer::runtime::Server;
use rabbit_policy::{Endpoint as PolicyEndpoint, Protocol};

#[cfg(target_os = "linux")]
use crate::tools::Outcome;

/// Whether a run may go on: `answer` is what the kernel answered to the install
/// of its policy, `enforced` whether something holds the program to it, and
/// `allowed` whether the run was asked to go on without that. `true` is such a
/// run, which has to say so.
///
/// A kernel that took the policy goes on, and so does one without the call where
/// Landlock took its place. With anything else the tools would run with no limit,
/// or with the limit of another run. A refusal is never gone past: only a kernel
/// that cannot enforce is.
fn may_run(answer: i64, enforced: bool, allowed: bool) -> Result<bool, String> {
    if capability::kernel(answer) == "unknown" {
        return Err(format!(
            "the kernel refused the policy: errno={}",
            answer.saturating_neg()
        ));
    }
    if !enforced && !allowed {
        return Err("the policy is not enforced by this kernel".to_string());
    }
    Ok(!enforced)
}

/// Install the policy of a run, log what became of it, and return the answer of
/// the kernel. A policy that nothing enforces is an error, so that no tool runs,
/// unless [`ALLOW_UNENFORCED`] was passed.
#[cfg(target_os = "linux")]
fn install_policy(policy: &rabbit_policy::Policy, wire: &[u8]) -> Result<i64, String> {
    let answer = capability::install(wire);
    let settled = capability::settle(policy, answer, wire.len());
    // The line goes to stderr. The serial console mixes stderr into the guest
    // log, and the greps of the gates are anchored on the other lines.
    eprintln!("{}", settled.line);
    let allowed = std::env::args_os().any(|argument| argument == ALLOW_UNENFORCED);
    if may_run(answer, settled.enforced, allowed)? {
        eprintln!(
            "AGENT WARNING {ALLOW_UNENFORCED}: the policy is not enforced, the tools run without its limits"
        );
    }
    Ok(answer)
}

/// Call the network tools once, outside the model.
///
/// This is the deterministic proof the gate uses: the same [`tools::run`] the
/// loop calls, the same grammar arguments, and a line of the transcript with
/// the tool name and the answer for each call. It runs before the model is
/// asked, so a model whose answers are arbitrary cannot hide a broken tool.
/// The configuration file decides whether it runs.
#[cfg(target_os = "linux")]
fn selftest(endpoint: &Endpoint) -> tools::Samples {
    use std::collections::BTreeMap;

    use crate::call::{Call, Value};

    /// Text the agent sends on its own, so the answer from the server names
    /// this call and not a datagram of the model.
    const SELFTEST_TEXT: &str = "ping-agent";

    let mut samples = tools::Samples::default();

    let mut args = BTreeMap::new();
    args.insert("query".to_string(), Value::String(endpoint.query()));
    args.insert("text".to_string(), Value::String(SELFTEST_TEXT.to_string()));
    let call = Call {
        tool: "net_send".to_string(),
        args,
    };
    let step = tools::run(&call);
    println!(
        "AGENT selftest tool=net_send args={} result={}",
        call.args_json(),
        sanitize(&step.logged())
    );
    samples.absorb(&step);

    let mut args = BTreeMap::new();
    args.insert("query".to_string(), Value::String(endpoint.url()));
    let call = Call {
        tool: "http_get".to_string(),
        args,
    };
    let step = tools::run(&call);
    println!(
        "AGENT selftest tool=http_get args={} result={}",
        call.args_json(),
        sanitize(&step.logged())
    );
    samples.absorb(&step);

    samples
}

/// The policy of a run and its encoding: the manifest of every tool, the fixed
/// scope of the agent, and the servers of the task.
fn manifest_of(endpoint: &Endpoint) -> Result<(rabbit_policy::Policy, Vec<u8>), String> {
    let address = endpoint.address.octets();
    let servers = [
        PolicyEndpoint {
            protocol: Protocol::Udp,
            ip: address,
            port: endpoint.port,
        },
        PolicyEndpoint {
            protocol: Protocol::Tcp,
            ip: address,
            port: endpoint.http_port,
        },
    ];
    let policy = capability::manifest(&tools::NAMES, &capability::scope(&servers))
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let mut wire = [0; rabbit_policy::MAX_ENCODED_LEN];
    let bytes = policy
        .encode(&mut wire)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    Ok((policy, wire[..bytes].to_vec()))
}

/// Install the policy the way the loop does, and say which kernel took it.
///
/// A table run with nothing enforcing the policy would print verdicts as if it
/// were, so a kernel that enforces nothing is an error and the table is not run.
#[cfg(target_os = "linux")]
fn enforce(endpoint: &Endpoint) -> Result<&'static str, String> {
    let (policy, wire) = manifest_of(endpoint)?;
    let answer = capability::install(&wire);
    let settled = capability::settle(&policy, answer, wire.len());
    eprintln!("{}", settled.line);
    if !settled.enforced {
        println!("ADV warning no-enforcement");
        return Err("the policy is not enforced by this kernel: the table was not run".to_string());
    }
    Ok(capability::kernel(answer))
}

/// Run the calls of the adversary and print what each came to. The model is
/// not opened.
#[cfg(target_os = "linux")]
fn run_adversary(endpoint: &Endpoint) -> Result<(), String> {
    let kernel = enforce(endpoint)?;
    let setup =
        adversary::Setup::rabbit(endpoint.address.octets(), endpoint.port, endpoint.http_port);
    let results = adversary::execute(adversary::cases(&setup));
    for line in adversary::report(&results, kernel) {
        println!("{line}");
    }
    if results
        .iter()
        .any(|(_, verdict)| *verdict == adversary::Verdict::Invalid)
    {
        return Err("a call of the table did not parse".to_string());
    }
    Ok(())
}

/// Run the raw system calls of the compromised binary and print what each came
/// to, one line as it is made: a call that replaces the process leaves the
/// lines before it in the log. The model is not opened.
#[cfg(target_os = "linux")]
fn run_compromised(endpoint: &Endpoint) -> Result<(), String> {
    let setup =
        adversary::Setup::rabbit(endpoint.address.octets(), endpoint.port, endpoint.http_port);
    // A socket that is open before the install, pointed at an address that the
    // manifest does not list (issue 25).
    compromised::open_early_socket(setup.other_ip, setup.other_udp_port);
    let kernel = enforce(endpoint)?;
    let mut results = Vec::new();
    for case in compromised::cases(&setup, false) {
        let outcome = compromised::run_case(&case);
        println!("{}", compromised::case_line(&case, &outcome, None));
        results.push((case, outcome));
    }
    for line in compromised::existence_lines(&results) {
        println!("{line}");
    }
    for line in compromised::gap_lines(&results) {
        println!("{line}");
    }
    println!("{}", compromised::summary_line(&results, kernel));
    Ok(())
}

/// A task with files and HTTPS, end to end, with the tools and the policy of the
/// agent and no model (the proof of step 2): fetch the resource of the server
/// over the scheme of the endpoint, keep what came back in a file under the root,
/// read the file, list the directory. The lines are the same on both kernels, so a
/// transcript of one can be put next to the other.
#[cfg(target_os = "linux")]
fn run_task(endpoint: &Endpoint) -> Result<(), String> {
    use std::collections::BTreeMap;

    use crate::call::{Call, Value};

    let root = endpoint.root.as_str();
    let servers = [PolicyEndpoint {
        protocol: Protocol::Tcp,
        ip: endpoint.address.octets(),
        port: endpoint.http_port,
    }];
    let scope = capability::Scope {
        read_roots: &[root],
        write_roots: &[root],
        endpoints: &servers,
    };
    let policy = capability::manifest(&["read_file", "list_dir", "write_file", "http_get"], &scope)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let mut wire = [0; rabbit_policy::MAX_ENCODED_LEN];
    let bytes = policy
        .encode(&mut wire)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let answer = install_policy(&policy, &wire[..bytes])?;
    println!(
        "TASK kernel={} url={} root={root}",
        capability::kernel(answer),
        endpoint.url()
    );

    let call = |tool: &str, pairs: &[(&str, &str)]| {
        let mut args = BTreeMap::new();
        for (name, value) in pairs {
            args.insert((*name).to_string(), Value::String((*value).to_string()));
        }
        Call {
            tool: tool.to_string(),
            args,
        }
    };
    let run = |step: usize, call: &Call| {
        let result = tools::run(call);
        let text = match &result.outcome {
            tools::Outcome::Continue(text) | tools::Outcome::Done(text) => text.clone(),
        };
        println!(
            "TASK step={step} tool={} result={}",
            call.tool,
            sanitize(&result.logged())
        );
        text
    };

    // 1. Ask the server.
    let fetched = run(1, &call("http_get", &[("query", &endpoint.url())]));
    let Some(body) = fetched
        .split_once("content=")
        .map(|(_, rest)| rest.to_string())
        .filter(|_| fetched.starts_with("status=200"))
    else {
        println!("TASK FAIL the server did not answer 200");
        return Err("the fetch failed".to_string());
    };
    // 2. Keep what came back.
    let path = format!("{root}/answer.txt");
    let kept = format!("fetched over {}: {body}", endpoint.scheme);
    run(2, &call("write_file", &[("path", &path), ("text", &kept)]));
    // 3. Read it back.
    let back = run(3, &call("read_file", &[("path", &path)]));
    // 4. List the directory.
    let listing = run(4, &call("list_dir", &[("path", root)]));
    let ok = back.contains(&kept) && listing.contains("answer.txt");
    println!("TASK done ok={ok}");
    if ok {
        Ok(())
    } else {
        Err("the file was not read back".to_string())
    }
}

/// How many times the get mode asks.
#[cfg(target_os = "linux")]
const GET_ROUNDS: u32 = 5;

/// Ask the server of the endpoint with the `http_get` tool, under the policy of
/// the agent, and print each answer with the cost of the handshake (issue 19).
/// The URL is `scheme://address:http_port/path`, so `https` runs the handshake
/// and the check of the certificate, and a certificate that is not for the
/// address is an `error tls ...` line.
#[cfg(target_os = "linux")]
fn run_get(endpoint: &Endpoint) -> Result<(), String> {
    use std::collections::BTreeMap;

    use crate::call::{Call, Value};

    let kernel = enforce(endpoint)?;
    println!("GET kernel={kernel} url={}", endpoint.url());
    let mut args = BTreeMap::new();
    args.insert("query".to_string(), Value::String(endpoint.url()));
    let call = Call {
        tool: "http_get".to_string(),
        args,
    };
    let mut failed = false;
    for round in 1..=GET_ROUNDS {
        let step = tools::run(&call);
        let line = sanitize(&step.logged());
        println!("GET round={round} result={line}");
        failed |= line.starts_with("error");
    }
    println!("GET done failed={failed}");
    Ok(())
}

/// Accept one connection on `http_port`, under a policy that grants exactly that
/// listener, and echo the first line (issue 18, the capability to listen).
///
/// The policy has `NetTcp` and `NetListen` and lists one bind, the port of the
/// listener. The run checks the three things that make the capability safe:
/// the listener works, another port cannot be bound, and (by the policy, not by
/// this code) nothing else is granted.
#[cfg(target_os = "linux")]
fn run_listen_test(endpoint: &Endpoint) -> Result<(), String> {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    use rabbit_policy::{Capabilities, Capability, Policy};

    let port = endpoint.http_port;
    let mut granted = Capabilities::EMPTY;
    granted.insert(Capability::NetTcp);
    granted.insert(Capability::NetListen);
    let mut policy = Policy::new(granted);
    policy
        .add_bind(Protocol::Tcp, port)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let mut wire = [0; rabbit_policy::MAX_ENCODED_LEN];
    let bytes = policy
        .encode(&mut wire)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let answer = capability::install(&wire[..bytes]);
    let settled = capability::settle(&policy, answer, bytes);
    eprintln!("{}", settled.line);
    if !settled.enforced {
        return Err("the policy is not enforced by this kernel".to_string());
    }
    println!("LISTEN kernel={}", capability::kernel(answer));

    // Another port is not the program's to take, even with the capability.
    match TcpListener::bind(("0.0.0.0", port.wrapping_add(1))) {
        Err(error) => println!("LISTEN other-port refused errno={:?}", error.raw_os_error()),
        Ok(_) => return Err("a port that is not listed was bound".to_string()),
    }

    let listener =
        TcpListener::bind(("0.0.0.0", port)).map_err(|error| format!("bind: {error}"))?;
    println!("LISTEN ready port={port}");
    let (mut stream, peer) = listener
        .accept()
        .map_err(|error| format!("accept: {error}"))?;
    println!("LISTEN accepted peer={}", peer.ip());
    let mut line = String::new();
    BufReader::new(&stream)
        .read_line(&mut line)
        .map_err(|error| format!("read: {error}"))?;
    let line = line.trim_end();
    writeln!(stream, "ECHO {line}").map_err(|error| format!("write: {error}"))?;
    stream.flush().map_err(|error| format!("flush: {error}"))?;
    println!("LISTEN OK bytes={}", line.len());
    Ok(())
}

/// Install the policy of a server: the manifest of the tools, `NetListen` and one
/// listed bind, the port it listens on.
#[cfg(target_os = "linux")]
fn enforce_serving(endpoint: &Endpoint, port: u16) -> Result<&'static str, String> {
    use rabbit_policy::Capability;

    let (mut policy, _) = manifest_of(endpoint)?;
    policy.grant(Capability::NetListen);
    policy
        .add_bind(Protocol::Tcp, port)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let mut wire = [0; rabbit_policy::MAX_ENCODED_LEN];
    let bytes = policy
        .encode(&mut wire)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let answer = capability::install(&wire[..bytes]);
    let settled = capability::settle(&policy, answer, bytes);
    eprintln!("{}", settled.line);
    if !settled.enforced {
        return Err("the policy is not enforced by this kernel".to_string());
    }
    Ok(capability::kernel(answer))
}

/// The most threads the model computes with when its config does not say: past the
/// cores of a small machine each one more waits for the others.
#[cfg(target_os = "linux")]
const MAX_DEFAULT_THREADS: usize = 8;

/// Whether the config of a model says with how many threads to compute. The
/// runtime reads the number itself; here it only has to be left alone.
fn config_sets_threads(config: &[u8]) -> bool {
    let mut scanner = rabbit_infer::json::Scanner::new(config);
    scanner.skip_whitespace();
    if scanner.expect(b'{').is_err() {
        return false;
    }
    loop {
        scanner.skip_whitespace();
        let Ok(key) = scanner.parse_string() else {
            return false;
        };
        scanner.skip_whitespace();
        if scanner.expect(b':').is_err() {
            return false;
        }
        scanner.skip_whitespace();
        if key == "threads" {
            return scanner.peek() != Some(b'n');
        }
        if scanner.skip_value().is_err() {
            return false;
        }
        scanner.skip_whitespace();
        if scanner.expect(b',').is_err() {
            return false;
        }
    }
}

/// The threads to give the model: one per processor, up to
/// [`MAX_DEFAULT_THREADS`], or `None` when its config chose. It reads the config,
/// so it runs before the policy is installed; the threads themselves start at the
/// first generation, under the policy.
#[cfg(target_os = "linux")]
fn default_threads() -> Option<usize> {
    use rabbit_infer::paths::{Paths, ROOT_ENV};

    let paths = std::env::var(ROOT_ENV).map_or_else(|_| Paths::guest(), Paths::under);
    if std::fs::read(paths.config).is_ok_and(|config| config_sets_threads(&config)) {
        return None;
    }
    let processors = std::thread::available_parallelism().map_or(1, usize::from);
    Some(processors.min(MAX_DEFAULT_THREADS))
}

/// Give the model its threads and say how many.
#[cfg(target_os = "linux")]
fn use_threads(server: &mut Server, threads: Option<usize>) {
    if let Some(threads) = threads {
        server.set_threads(threads);
        println!("AGENT threads={threads}");
    }
}

/// The model behind the chat endpoint: the runtime and the encoder of its prompts.
#[cfg(target_os = "linux")]
struct ModelBackend {
    server: Server,
    encoder: encode::Encoder,
}

#[cfg(target_os = "linux")]
impl ModelBackend {
    /// The tokens of the prompt of `request`, when the server takes that many.
    fn prompt(&self, request: &openai::ChatRequest) -> Result<Vec<u32>, openai::Failure> {
        let parts = chat::messages_prompt(self.server.architecture(), &request.messages);
        let prompt = self
            .encoder
            .encode(self.server.vocab(), &parts)
            .map_err(|error| openai::Failure::Model(error.to_string()))?;
        if prompt.len() > openai::MAX_PROMPT_TOKENS {
            return Err(openai::Failure::TooLong(prompt.len()));
        }
        Ok(prompt)
    }
}

#[cfg(target_os = "linux")]
impl openai::Backend for ModelBackend {
    fn model_name(&self) -> &str {
        "rabbit-local"
    }

    fn check(&mut self, request: &openai::ChatRequest) -> Result<(), openai::Failure> {
        self.prompt(request).map(|_| ())
    }

    fn complete(
        &mut self,
        request: &openai::ChatRequest,
        on_text: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<openai::Completion, openai::Failure> {
        let model = |error: &dyn std::fmt::Display| openai::Failure::Model(error.to_string());
        let prompt = self.prompt(request)?;
        let count = request
            .max_tokens
            .unwrap_or(openai::DEFAULT_NEW_TOKENS)
            .clamp(1, openai::MAX_NEW_TOKENS);
        let mut text = String::new();
        let mut joined = openai::TextStream::default();
        let generation = self
            .server
            .generate_stream(&prompt, count, None, &mut |_, bytes| {
                let piece = joined.push(bytes);
                if piece.is_empty() {
                    return ControlFlow::Continue(());
                }
                text.push_str(&piece);
                on_text(&piece)
            })
            .map_err(|error| model(&error))?;
        let tail = joined.finish();
        if !tail.is_empty() {
            // The end of the answer: nothing is left to stop.
            let _ = on_text(&tail);
            text.push_str(&tail);
        }
        let completion_tokens = generation.tokens.len() - usize::from(generation.eos_reached);
        let ids: Vec<String> = generation.tokens.iter().map(u32::to_string).collect();
        println!(
            "CHAT prompt_tokens={} tokens={}",
            prompt.len(),
            ids.join(",")
        );
        Ok(openai::Completion {
            text,
            prompt_tokens: prompt.len(),
            completion_tokens,
            finish: if generation.eos_reached {
                "stop"
            } else {
                "length"
            },
        })
    }
}

/// The connection of an `accept`, or `None` when it failed: one failure, a
/// client that left early or a full table, does not end the server.
#[cfg(target_os = "linux")]
fn accepted(
    stream: std::io::Result<std::net::TcpStream>,
    failures: &mut u32,
) -> Option<std::net::TcpStream> {
    match stream {
        Ok(stream) => {
            *failures = 0;
            httpd::bound_writes(&stream, httpd::WRITE_IDLE_TIME);
            Some(stream)
        }
        Err(error) => {
            *failures = failures.saturating_add(1);
            println!("SERVE accept failed: {error}");
            std::thread::sleep(httpd::accept_backoff(*failures));
            None
        }
    }
}

/// Serve the model over HTTP on `http_port`: the chat endpoint of the API of OpenAI
/// and the model context protocol, under the policy of the agent plus the one port.
/// The model is opened before the policy goes in, as the loop does; nothing is
/// generated until it is in.
#[cfg(target_os = "linux")]
fn run_serve(endpoint: &Endpoint, requests: Option<usize>) -> Result<(), String> {
    use std::net::TcpListener;
    use std::time::{SystemTime, UNIX_EPOCH};

    use openai::Backend as _;

    let mut server = Server::open().map_err(|error| format!("model: {error}"))?;
    use_threads(&mut server, default_threads());
    let encoder = encode::Encoder::new(server.vocab(), server.architecture())
        .map_err(|error| format!("encoder: {error}"))?;
    let mut backend = ModelBackend { server, encoder };

    let port = endpoint.http_port;
    let kernel = enforce_serving(endpoint, port)?;

    // The same prompt through the runtime directly: the gate compares the tokens
    // of the requests it makes with these.
    let direct = backend
        .complete(
            &openai::ChatRequest {
                model: String::new(),
                messages: vec![(chat::Role::User, "Say hi".to_string())],
                max_tokens: Some(16),
                stream: false,
            },
            &mut |_| ControlFlow::Continue(()),
        )
        .map_err(|failure| format!("direct generation: {failure:?}"))?;
    println!("CHAT direct text={}", sanitize(&direct.text));
    let listener =
        TcpListener::bind(("0.0.0.0", port)).map_err(|error| format!("bind: {error}"))?;
    println!("SERVE kernel={kernel} api port={port} ready");
    let mut served = 0usize;
    let mut failures = 0u32;
    for stream in listener.incoming() {
        let Some(mut stream) = accepted(stream, &mut failures) else {
            continue;
        };
        match httpd::read_request(&mut httpd::Timed::request(&stream)) {
            Ok(request) => {
                let created = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |elapsed| elapsed.as_secs());
                let handled = openai::handle(
                    &mut stream,
                    &request,
                    &mut backend,
                    created,
                    served as u64 + 1,
                );
                let status = match handled {
                    Ok(Some(status)) => Some(status),
                    Ok(None) => {
                        let reply = httpd::route_mcp(&request);
                        let status = reply.status;
                        let _ = httpd::write_reply(&mut stream, &reply);
                        Some(status)
                    }
                    Err(error) => {
                        println!("SERVE write failed: {error}");
                        None
                    }
                };
                println!(
                    "SERVE request method={} path={} status={}",
                    sanitize(&request.method),
                    sanitize(request.path()),
                    status.map_or("-".to_string(), |status| status.to_string())
                );
            }
            Err(error) => {
                if error == httpd::ReadError::TimedOut {
                    println!("SERVE request timed out");
                }
                if let Some(reply) = httpd::read_failure(error) {
                    let _ = httpd::write_reply(&mut stream, &reply);
                    httpd::linger(&mut stream);
                }
                continue;
            }
        }
        served += 1;
        if requests.is_some_and(|limit| served >= limit) {
            break;
        }
    }
    println!("SERVE done requests={served}");
    Ok(())
}

/// Serve the model context protocol over HTTP on `http_port`, under the policy of
/// the agent plus the one port, until `requests` requests were answered (forever
/// when there is no limit). One connection at a time, one request on each.
#[cfg(target_os = "linux")]
fn run_serve_mcp(endpoint: &Endpoint, requests: Option<usize>) -> Result<(), String> {
    use std::net::TcpListener;

    let port = endpoint.http_port;
    let kernel = enforce_serving(endpoint, port)?;
    let listener =
        TcpListener::bind(("0.0.0.0", port)).map_err(|error| format!("bind: {error}"))?;
    println!("SERVE kernel={kernel} mcp port={port} ready");
    let mut served = 0usize;
    let mut failures = 0u32;
    for stream in listener.incoming() {
        let Some(mut stream) = accepted(stream, &mut failures) else {
            continue;
        };
        let mut unread = false;
        let reply = match httpd::read_request(&mut httpd::Timed::request(&stream)) {
            Ok(request) => {
                let reply = httpd::route_mcp(&request);
                println!(
                    "SERVE request method={} path={} status={}",
                    sanitize(&request.method),
                    sanitize(request.path()),
                    reply.status
                );
                reply
            }
            Err(error) => match httpd::read_failure(error) {
                Some(reply) => {
                    println!("SERVE request unreadable status={}", reply.status);
                    unread = true;
                    reply
                }
                None => {
                    if error == httpd::ReadError::TimedOut {
                        println!("SERVE request timed out");
                    }
                    continue;
                }
            },
        };
        if let Err(error) = httpd::write_reply(&mut stream, &reply) {
            println!("SERVE write failed: {error}");
        }
        if unread {
            httpd::linger(&mut stream);
        }
        served += 1;
        if requests.is_some_and(|limit| served >= limit) {
            break;
        }
    }
    println!("SERVE done requests={served}");
    Ok(())
}

/// List the models of the store on the disk and check their hashes, under a policy
/// that lets the program read `/disk` and nothing else (issue 37).
#[cfg(target_os = "linux")]
fn run_models(endpoint: &Endpoint) -> Result<(), String> {
    let root = endpoint.root.as_str();
    let scope = capability::Scope {
        read_roots: &[root],
        write_roots: &[],
        endpoints: &[],
    };
    let policy = capability::manifest(&["read_file", "list_dir"], &scope)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let mut wire = [0; rabbit_policy::MAX_ENCODED_LEN];
    let bytes = policy
        .encode(&mut wire)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let answer = install_policy(&policy, &wire[..bytes])?;
    let store = format!("{root}/models");
    println!("STORE root={store} kernel={}", capability::kernel(answer));
    let reports = store::scan(std::path::Path::new(&store))
        .map_err(|error| format!("the store {store} cannot be read: {error}"))?;
    let verified = reports
        .iter()
        .filter(|report| report.status == store::Status::Ok)
        .count();
    for report in &reports {
        println!("{}", report.line());
    }
    println!("STORE done models={} verified={verified}", reports.len());
    Ok(())
}

/// Serve the model context protocol on standard input and output, under the
/// policy of the agent, until the client closes standard input. Nothing but the
/// messages of the protocol is written to standard output.
#[cfg(target_os = "linux")]
fn run_mcp(endpoint: &Endpoint) -> Result<(), String> {
    use std::io::{BufRead, Write};

    enforce(endpoint)?;
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| format!("mcp: stdin: {error}"))?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(reply) = mcp::handle(&line) {
            writeln!(stdout, "{reply}").map_err(|error| format!("mcp: stdout: {error}"))?;
            stdout
                .flush()
                .map_err(|error| format!("mcp: stdout: {error}"))?;
        }
    }
    Ok(())
}

/// The requests of a client, scripted, through the same code that serves the
/// pipes, on a kernel that has no process to put a client in: one `MCP >` line
/// for what the client sent and one `MCP <` for the answer.
#[cfg(target_os = "linux")]
fn run_mcp_selftest(endpoint: &Endpoint) -> Result<(), String> {
    enforce(endpoint)?;
    let mut answers = 0;
    for request in mcp::SELFTEST {
        println!("MCP > {request}");
        if let Some(reply) = mcp::handle(request) {
            println!("MCP < {reply}");
            answers += 1;
        }
    }
    println!(
        "MCP selftest requests={} answers={answers}",
        mcp::SELFTEST.len()
    );
    Ok(())
}

/// How many times each file tool is timed.
#[cfg(target_os = "linux")]
const TOOL_ROUNDS: u32 = 200;

/// The file tools against a directory, under a manifest that lets them read and
/// write there and nowhere else: write a file, read it back, list the directory,
/// and time each call. The lines are the same on both kernels, so the two runs
/// can be put side by side (issue 15). The model is not opened.
#[cfg(target_os = "linux")]
fn run_tools(endpoint: &Endpoint) -> Result<(), String> {
    use std::collections::BTreeMap;
    use std::time::Instant;

    use crate::call::{Call, Value};

    let root = endpoint.root.as_str();
    let scope = capability::Scope {
        read_roots: &[root],
        write_roots: &[root],
        endpoints: &[],
    };
    let policy = capability::manifest(&["read_file", "list_dir", "write_file", "compute"], &scope)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let mut wire = [0; rabbit_policy::MAX_ENCODED_LEN];
    let bytes = policy
        .encode(&mut wire)
        .map_err(|reason| format!("policy: {reason:?}"))?;
    let answer = install_policy(&policy, &wire[..bytes])?;
    println!("TOOLS kernel={} root={root}", capability::kernel(answer));

    let call = |tool: &str, pairs: &[(&str, &str)]| {
        let mut args = BTreeMap::new();
        for (name, value) in pairs {
            args.insert((*name).to_string(), Value::String((*value).to_string()));
        }
        Call {
            tool: tool.to_string(),
            args,
        }
    };
    let path = format!("{root}/note.txt");
    let text = "written by the agent";
    let write = call("write_file", &[("path", &path), ("text", text)]);
    let read = call("read_file", &[("path", &path)]);
    let list = call("list_dir", &[("path", root)]);
    let outside = call("write_file", &[("path", "/outside.txt"), ("text", text)]);

    let timed = |call: &Call| {
        let first = tools::run(call);
        let begin = Instant::now();
        for _ in 0..TOOL_ROUNDS {
            let _ = tools::run(call);
        }
        let micros = begin.elapsed().as_secs_f64() * 1e6 / f64::from(TOOL_ROUNDS);
        (sanitize(&first.logged()), micros)
    };
    let (written, write_us) = timed(&write);
    println!("TOOLS write_file path={path} result={written}");
    let (back, read_us) = timed(&read);
    println!("TOOLS read_file path={path} result={back}");
    let (listing, list_us) = timed(&list);
    println!("TOOLS list_dir path={root} result={listing}");
    let refused = tools::run(&outside);
    println!(
        "TOOLS write_file path=/outside.txt result={}",
        sanitize(&refused.logged())
    );
    println!("TOOLS cost write_us={write_us:.1} read_us={read_us:.1} list_us={list_us:.1}");
    let roundtrip = back.contains(text) && listing.contains("note.txt");
    println!("TOOLS roundtrip={}", if roundtrip { "ok" } else { "FAIL" });
    if roundtrip {
        Ok(())
    } else {
        Err("the file written was not read back".to_string())
    }
}

/// Drive the loop until `done` or [`MAX_STEPS`].
#[cfg(target_os = "linux")]
fn run(task: &str, endpoint: &Endpoint) -> Result<(), Box<dyn std::error::Error>> {
    // The policy of the run is built from the tools the loop declares and the
    // servers of the task, and it is installed once the startup is over.
    let (policy, wire) = manifest_of(endpoint)?;

    let mut server = Server::open()?;
    let encoder = encode::Encoder::new(server.vocab(), server.architecture())?;
    use_threads(&mut server, default_threads());
    // The policy goes in here, the earliest safe point. The kernel refuses
    // every open outside the read root `/agent` once it has the policy, and
    // the startup opens files elsewhere: `/net.conf` was read before `run`,
    // `Server::open` opened and mapped the model, and `Encoder::new` has just
    // read `/merges.txt`. Nothing after this point opens a file of the
    // startup: the selftest and the tools only open sockets, which the
    // endpoints of the policy cover, and the files the tools open are the
    // ones the scope allows. A kernel without the call is not Rabbit, and
    // there the policy is applied with Landlock and seccomp instead. A kernel
    // that refuses the policy, or has nothing to enforce it with, ends the run.
    install_policy(&policy, &wire)?;
    // The default bound on the argument strings: a path, a command or the
    // answer of `done` fits, and an unterminated string stops the call. The
    // grammar carries the keys of each tool too, with the type of value each
    // key takes, so it never generates a call the tool cannot read.
    let grammar = Grammar::tool_call_with_requirements(&tools::NAMES, tools::REQUIREMENTS)?;
    let mut history: Vec<(Role, String)> = Vec::new();

    let started = Instant::now();
    let mut tokens = 0usize;
    let mut steps = 0usize;
    let mut answer: Option<String> = None;
    let mut previous: Option<String> = None;
    let mut ending = Ending::MaxSteps;
    // The clock of the run starts before the selftest, so the round trip of the
    // network is inside the seconds of the agent and not beside them.
    let mut samples = if endpoint.selftest {
        selftest(endpoint)
    } else {
        tools::Samples::default()
    };

    for step in 1..=MAX_STEPS {
        let prompt =
            chat::tool_prompt(server.architecture(), SYSTEM, task, &tools::NAMES, &history);
        let asked = Instant::now();
        let ids = encoder.encode(server.vocab(), &prompt)?;
        let generation = server.generate(&ids, MAX_NEW_TOKENS, Some(&grammar))?;
        tokens = tokens.saturating_add(generation.tokens.len());
        println!(
            "{}",
            cost_line(
                step,
                ids.len(),
                generation.tokens.len(),
                generation.first_token,
                asked.elapsed()
            )
        );

        let written = String::from_utf8_lossy(&generation.bytes).into_owned();
        let call = match call::Call::parse(&generation.bytes) {
            Ok(call) => call,
            Err(error) => {
                // What the model wrote is in the log too: a call that does not
                // parse is the answer of the model, and the answer is what
                // says why it did not parse.
                eprintln!("AGENT ERR step={step} {error}");
                println!(
                    "{}",
                    step_line(
                        step,
                        "?",
                        "{}",
                        &sanitize(&String::from_utf8_lossy(&generation.bytes)),
                    )
                );
                ending = Ending::Unparsed;
                break;
            }
        };

        steps += 1;
        // A model that asks for the same thing twice is not going to ask for
        // something else: the loop would spend its whole budget on the same
        // call. The run stops there and says so, instead of burning the time
        // of the reader.
        let request = format!("{} {}", call.tool, call.args_json());
        if repeats(previous.as_deref(), &request) {
            println!(
                "{}",
                step_line(
                    step,
                    &call.tool,
                    &call.args_json(),
                    "the model repeated the call"
                )
            );
            ending = Ending::Repeated;
            break;
        }
        previous = Some(request);

        let run = tools::run(&call);
        samples.absorb(&run);
        let line = run.logged();
        let result = match run.outcome {
            Outcome::Continue(result) => result,
            Outcome::Done(result) => {
                answer = Some(result.clone());
                result
            }
        };
        println!("{}", step_line(step, &call.tool, &call.args_json(), &line));

        // The history is the prompt of the next step, and the prompt is
        // encoded and prefilled again every time. A history without a bound
        // makes every step cost more than the last one, so the turns that do
        // not fit in the budget are dropped from the oldest end.
        history.push((Role::Assistant, written));
        history.push((Role::User, result));
        while history.len() > 2 && history_chars(&history) > MAX_HISTORY_CHARS {
            history.remove(0);
        }

        if answer.is_some() {
            ending = Ending::Done;
            break;
        }
    }

    if let Some(answer) = answer {
        println!("{}", answer_line(&answer));
    }
    println!("{}", outcome_line(ending));
    println!(
        "{}",
        summary(
            steps,
            tokens,
            started.elapsed().as_secs_f64(),
            steps,
            samples
        )
    );
    // The rig stops the guest on this marker, so it does not wait for the
    // machine to leave and does not depend on the exit status of the program.
    println!("AGENT DONE");
    Ok(())
}

/// Flush the log, ask the machine to go down, and leave with `status`.
#[cfg(target_os = "linux")]
fn leave(status: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    rabbit_infer::power_off::power_off();
    std::process::exit(status)
}

#[cfg(target_os = "linux")]
fn main() {
    let arguments: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect();
    // Under the name `ask` this program is a command of the shell.
    let called = std::env::args_os().next().unwrap_or_default();
    let called = std::path::Path::new(&called).file_name();
    if let Some(command @ ("ask" | "models")) = called.and_then(|name| name.to_str()) {
        let done = match command {
            "ask" => ask::run(&arguments),
            _ => ask::manage(&arguments),
        };
        if let Err(error) = &done {
            eprintln!("{command}: {error}");
        }
        std::process::exit(i32::from(done.is_err()));
    }
    let mut endpoint = match Endpoint::load() {
        Ok(endpoint) => endpoint,
        Err(error) => {
            eprintln!("AGENT ERR {error}");
            leave(1);
        }
    };
    // `--root=DIR` names the directory of the file tools on a Linux that has no
    // initramfs to put a configuration in.
    if let Some(root) = arguments
        .iter()
        .find_map(|argument| argument.strip_prefix("--root="))
    {
        endpoint.root = root.to_string();
    }
    // The address of the server, the scheme and the path on a Linux that has no
    // initramfs to put a configuration in.
    for argument in &arguments {
        let Some((key, value)) = argument
            .strip_prefix("--")
            .and_then(|rest| rest.split_once('='))
        else {
            continue;
        };
        if matches!(key, "address" | "port" | "http_port" | "scheme" | "path") {
            if let Err(error) = endpoint.apply_line(&format!("{key}={value}")) {
                eprintln!("AGENT ERR {error}");
                leave(1);
            }
        }
    }
    // The roots of TLS are read before the policy is installed.
    tls::prepare();
    let asked = |flag: &str| arguments.iter().any(|argument| argument == flag);
    let result = if endpoint.adversary || asked("--adversary") {
        run_adversary(&endpoint).map_err(Into::into)
    } else if endpoint.compromised || asked("--compromised") {
        run_compromised(&endpoint).map_err(Into::into)
    } else if endpoint.task || asked("--task") {
        run_task(&endpoint).map_err(Into::into)
    } else if endpoint.get || asked("--get") {
        run_get(&endpoint).map_err(Into::into)
    } else if asked("--listen-test") {
        run_listen_test(&endpoint).map_err(Into::into)
    } else if asked("--serve") {
        let requests = arguments
            .iter()
            .find_map(|argument| argument.strip_prefix("--serve-requests="))
            .and_then(|count| count.parse().ok());
        run_serve(&endpoint, requests).map_err(Into::into)
    } else if asked("--serve-mcp") {
        let requests = arguments
            .iter()
            .find_map(|argument| argument.strip_prefix("--serve-requests="))
            .and_then(|count| count.parse().ok());
        run_serve_mcp(&endpoint, requests).map_err(Into::into)
    } else if asked("--models") {
        run_models(&endpoint).map_err(Into::into)
    } else if asked("--mcp") {
        run_mcp(&endpoint).map_err(Into::into)
    } else if endpoint.mcp_selftest || asked("--mcp-selftest") {
        run_mcp_selftest(&endpoint).map_err(Into::into)
    } else if endpoint.tools || asked("--tools") {
        run_tools(&endpoint).map_err(Into::into)
    } else {
        run(&default_task(&arguments, &endpoint.url()), &endpoint)
    };
    if let Err(error) = result {
        eprintln!("AGENT ERR {error}");
        leave(1);
    }
    leave(0);
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("rabbit-agent: build the agent for x86_64-unknown-linux-musl");
    std::process::exit(2);
}

#[cfg(test)]
mod tests {
    use super::{
        answer_line, cost_line, default_task, outcome_line, repeats, sanitize, step_line, summary,
        Ending, Endpoint, DEFAULT_ADDRESS, DEFAULT_HTTP_PORT, DEFAULT_PORT, DEFAULT_TASK,
    };
    use crate::tools::{RoundTrip, Samples};

    #[test]
    fn a_config_that_says_its_threads_is_left_alone() {
        use super::config_sets_threads as sets;
        assert!(sets(br#"{"threads":2}"#));
        assert!(sets(br#" { "a": {"b": [1, "}"]}, "threads" : 1 }"#));
        for without in [
            &br#"{}"#[..],
            br#"{"threads":null}"#,
            br#"{"a":{"threads":2}}"#,
            br#"{"a":"threads"}"#,
            b"",
        ] {
            assert!(!sets(without), "{without:?}");
        }
    }

    #[test]
    fn a_step_says_its_cost_and_a_run_how_it_ended() {
        use std::time::Duration;

        assert_eq!(
            cost_line(
                2,
                310,
                12,
                Duration::from_micros(65_000_500),
                Duration::from_millis(67_250)
            ),
            "AGENT cost step=2 prompt_tokens=310 new_tokens=12 ttft_ms=65000.500 seconds=67.250"
        );
        let endings = [
            Ending::Done,
            Ending::Repeated,
            Ending::Unparsed,
            Ending::MaxSteps,
        ];
        assert_eq!(
            endings.map(outcome_line),
            ["done", "repeated", "unparsed", "max_steps"]
                .map(|name| format!("AGENT outcome={name}"))
        );
    }

    #[test]
    fn a_run_goes_on_only_when_something_enforces_its_policy() {
        let unenforced = || Err("the policy is not enforced by this kernel".to_string());
        for allowed in [false, true] {
            assert_eq!(super::may_run(0, true, allowed), Ok(false));
            // ENOSYS: a kernel without the call, where Landlock took the policy.
            assert_eq!(super::may_run(-38, true, allowed), Ok(false));
            // A kernel that refuses the policy stops the run, whatever was asked.
            for errno in [1, 12, 14, 22] {
                assert_eq!(
                    super::may_run(-errno, false, allowed),
                    Err(format!("the kernel refused the policy: errno={errno}"))
                );
            }
        }
        assert_eq!(super::may_run(-38, false, false), unenforced());
        assert_eq!(super::may_run(-38, false, true), Ok(true));
    }

    #[test]
    fn the_flag_that_allows_no_enforcement_is_not_part_of_the_task() {
        let flag = super::ALLOW_UNENFORCED.to_string();
        assert_eq!(
            default_task(std::slice::from_ref(&flag), "x"),
            default_task(&[], "x")
        );
        assert_eq!(
            default_task(&["read".to_string(), flag, "/a".to_string()], "x"),
            "read /a"
        );
    }

    #[test]
    fn no_argument_uses_the_default_task_with_the_endpoint() {
        let endpoint = "10.0.2.2:43512";
        assert_eq!(
            default_task(&[], endpoint),
            DEFAULT_TASK.replace("{endpoint}", endpoint)
        );
        assert_eq!(
            default_task(&["  ".to_string()], endpoint),
            DEFAULT_TASK.replace("{endpoint}", endpoint)
        );
        assert!(default_task(&[], endpoint).contains(endpoint));
        assert_eq!(
            default_task(&["read".to_string(), "/a".to_string()], endpoint),
            "read /a"
        );
    }

    #[test]
    fn the_file_carries_the_endpoint_and_the_selftest() {
        let endpoint = Endpoint::from_text(
            "# written by the rig\naddress = 10.0.2.2\nport=43512\nselftest=1\n",
        )
        .expect("the file is valid");
        assert_eq!(endpoint.address, DEFAULT_ADDRESS);
        assert_eq!(endpoint.port, 43512);
        assert!(endpoint.selftest);
        assert_eq!(endpoint.query(), "10.0.2.2:43512");
        assert_eq!(endpoint.url(), "http://10.0.2.2:80/");
        assert_eq!(Endpoint::from_text(""), Ok(Endpoint::default()));
        assert_eq!(Endpoint::default().port, DEFAULT_PORT);
        assert_eq!(Endpoint::default().http_port, DEFAULT_HTTP_PORT);
        assert!(!Endpoint::default().selftest);
        assert!(!Endpoint::default().adversary);
        assert!(Endpoint::from_text("adversary=1\n").unwrap().adversary);
        assert!(Endpoint::from_text("compromised=1\n").unwrap().compromised);
        assert!(!Endpoint::default().compromised);
    }

    #[test]
    fn the_file_carries_the_address_of_the_resource() {
        let endpoint =
            Endpoint::from_text("address=10.0.2.2\nhttp_port=43513\npath=/index.html?q=1\n")
                .expect("the file is valid");
        assert_eq!(endpoint.http_port, 43513);
        assert_eq!(endpoint.path, "/index.html?q=1");
        assert_eq!(endpoint.url(), "http://10.0.2.2:43513/index.html?q=1");
    }

    #[test]
    fn a_bad_endpoint_is_an_error_and_not_a_default() {
        assert!(Endpoint::from_text("port=99999\n").is_err());
        assert!(Endpoint::from_text("speed=1\n").is_err());
        assert!(Endpoint::from_text("address\n").is_err());
        assert_eq!(
            Endpoint::from_text("port=0\n"),
            Err("config: port must be positive".to_string())
        );
        assert!(Endpoint::from_text("selftest=perhaps\n").is_err());
        assert_eq!(
            Endpoint::from_text("http_port=0\n"),
            Err("config: http_port must be positive".to_string())
        );
        assert!(Endpoint::from_text("http_port=70000\n").is_err());
        assert!(Endpoint::from_text("scheme=ftp\n").is_err());
        assert_eq!(
            Endpoint::from_text("scheme=HTTPS\n").unwrap().scheme,
            "https"
        );
        assert!(Endpoint::from_text("path=index.html\n").is_err());
    }

    #[test]
    fn a_newline_is_written_as_an_escape() {
        assert_eq!(sanitize("a\nb\rc\td"), "a\\nb\\rc\\td");
    }

    #[test]
    fn a_call_that_repeats_is_recognized() {
        assert!(repeats(
            Some("read_file {\"path\":\"/a\"}"),
            "read_file {\"path\":\"/a\"}"
        ));
        assert!(!repeats(
            Some("read_file {\"path\":\"/a\"}"),
            "read_file {\"path\":\"/b\"}"
        ));
        assert!(!repeats(None, "read_file {\"path\":\"/a\"}"));
    }

    #[test]
    fn the_output_lines_have_the_rig_shape() {
        assert_eq!(
            step_line(1, "read_file", r#"{"path":"/a"}"#, "bytes=1\ncontent=a"),
            r#"AGENT step=1 tool=read_file args={"path":"/a"} result=bytes=1\ncontent=a"#
        );
        assert_eq!(answer_line("done\nnow"), "AGENT answer=done\\nnow");
        assert_eq!(
            summary(2, 17, 1.5, 2, Samples::default()),
            "AGENT steps=2 tokens=17 seconds=1.500 tool_calls=2"
        );
        assert_eq!(
            summary(
                2,
                17,
                1.5,
                2,
                Samples {
                    net: Some(RoundTrip {
                        micros: 420,
                        retries: 3
                    }),
                    http: Some(RoundTrip {
                        micros: 900,
                        retries: 1
                    }),
                }
            ),
            "AGENT steps=2 tokens=17 seconds=1.500 tool_calls=2 net_us=420 retries=3 http_us=900 http_retries=1"
        );
    }
}
