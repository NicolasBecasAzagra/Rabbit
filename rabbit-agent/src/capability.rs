// SPDX-License-Identifier: GPL-2.0-only
//! The capability manifest of the tools.
//!
//! Each tool of [`tools::NAMES`] needs at most one capability, and the agent
//! declares the tools it uses before it runs. [`manifest`] turns that
//! declaration into the [`Policy`] of the run: it grants exactly the
//! capabilities of the declared tools, and it installs only the rules of the
//! [`Scope`] whose capability was granted, so a run that declares no network
//! tool carries no endpoint even when the scope lists one. Each network
//! capability it grants also lists the ephemeral bind (port zero) of its
//! protocol: a client socket gets a local port from the kernel, and `net_send`
//! binds `0.0.0.0:0` itself. No other port is listed, so no program can bind a
//! port of its choosing.

use rabbit_policy::{Capabilities, Capability, Endpoint, Policy, Protocol, Reason};

use crate::tools;

/// The capability each tool needs, in the order of [`tools::NAMES`]. A tool
/// that touches neither the file system nor the network needs none.
///
/// The length of the array is that of the registry, so a tool added to
/// [`tools::NAMES`] does not compile until it has an entry here.
pub const CAPABILITIES: [(&str, Option<Capability>); tools::NAMES.len()] = [
    ("read_file", Some(Capability::FsRead)),
    ("list_dir", Some(Capability::FsRead)),
    ("write_file", Some(Capability::FsWrite)),
    ("compute", None),
    ("net_send", Some(Capability::NetUdp)),
    ("http_get", Some(Capability::NetTcp)),
    ("done", None),
];

/// What the task lets the tools reach, as plain data.
pub struct Scope<'a> {
    /// Roots the file tools may read under.
    pub read_roots: &'a [&'a str],
    /// Roots `write_file` may write under.
    pub write_roots: &'a [&'a str],
    /// Servers the network tools may talk to.
    pub endpoints: &'a [Endpoint],
}

/// Roots the files of the agent are read under.
const READ_ROOTS: &[&str] = &["/agent"];

/// The scope of the agent: it reads under [`READ_ROOTS`], writes nowhere, and
/// reaches the servers of the task.
pub fn scope(endpoints: &[Endpoint]) -> Scope<'_> {
    Scope {
        read_roots: READ_ROOTS,
        write_roots: &[],
        endpoints,
    }
}

/// The policy of a run that declares `tools` and has the reach of `scope`.
///
/// A name that is not in [`CAPABILITIES`] is [`Reason::Malformed`]: a tool the
/// manifest does not know cannot be granted anything, and dropping it
/// silently would hide a typo behind a policy that is too narrow. A root of
/// `/` is [`Reason::BadPath`]: the engine accepts it, but a scope that names
/// the whole tree grants every path, which is no scope at all.
pub fn manifest(tools: &[&str], scope: &Scope) -> Result<Policy, Reason> {
    let mut granted = Capabilities::EMPTY;
    for tool in tools {
        let (_, capability) = CAPABILITIES
            .iter()
            .find(|(name, _)| name == tool)
            .ok_or(Reason::Malformed)?;
        if let Some(capability) = capability {
            granted.insert(*capability);
        }
    }
    let mut policy = Policy::new(granted);
    if granted.contains(Capability::FsRead) {
        for root in scope.read_roots {
            refuse_whole_tree(root)?;
            policy.add_read_root(root.as_bytes())?;
        }
    }
    if granted.contains(Capability::FsWrite) {
        for root in scope.write_roots {
            refuse_whole_tree(root)?;
            policy.add_write_root(root.as_bytes())?;
        }
    }
    for endpoint in scope.endpoints {
        if granted.contains(endpoint.protocol.capability()) {
            policy.add_endpoint(*endpoint)?;
        }
    }
    for protocol in [Protocol::Udp, Protocol::Tcp] {
        if granted.contains(protocol.capability()) {
            policy.add_bind(protocol, 0)?;
        }
    }
    Ok(policy)
}

fn refuse_whole_tree(root: &str) -> Result<(), Reason> {
    if root == "/" {
        Err(Reason::BadPath)
    } else {
        Ok(())
    }
}

/// The private system call of Rabbit that installs a policy.
///
/// A kernel without the call answers `ENOSYS`, as Linux does. The answer says
/// that the call is missing, not which kernel it is.
#[cfg(target_os = "linux")]
const SYS_RABBIT_POLICY: u64 = 500;

/// `ENOSYS`, as a system call result.
const ENOSYS: i64 = -38;

/// Hand the kernel the encoded policy and return what it answered.
///
/// The result is the raw one: zero, or a negated error number. A target that
/// is not x86-64 has no raw call here and answers like a kernel without it.
#[cfg(target_os = "linux")]
pub fn install(bytes: &[u8]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the kernel reads `bytes.len()` bytes from a slice that is
        // valid for that long, and the call takes no other argument.
        unsafe {
            tools::syscall3(
                SYS_RABBIT_POLICY,
                bytes.as_ptr() as u64,
                bytes.len() as u64,
                0,
            )
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = bytes;
        ENOSYS
    }
}

/// What became of the policy of a run.
#[cfg(target_os = "linux")]
pub struct Settled {
    /// The line for the log.
    pub line: String,
    /// Whether something enforces the policy: the kernel of Rabbit accepted it,
    /// or Landlock is restricting the files on Linux.
    pub enforced: bool,
}

/// What the kernel answered to [`install`], after the policy is applied the
/// way that kernel allows.
///
/// A kernel that answers `ENOSYS` has no private call. On x86-64 Linux the
/// policy is then applied with Landlock and seccomp, and the line says what
/// became active, which is less than the kernel of Rabbit enforces.
#[cfg(target_os = "linux")]
pub fn settle(policy: &Policy, answer: i64, bytes: usize) -> Settled {
    #[cfg(target_arch = "x86_64")]
    {
        if answer == ENOSYS {
            let report = crate::linux_policy::apply(policy);
            return Settled {
                line: report.line(),
                enforced: report.fs,
            };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = policy;
    }
    Settled {
        line: install_line(answer, bytes),
        enforced: answer == 0,
    }
}

/// The kernel a run is on, from its answer to [`install`]: Rabbit accepts the
/// call, and a kernel that answers `ENOSYS` is Linux.
pub fn kernel(answer: i64) -> &'static str {
    match answer {
        0 => "rabbit",
        ENOSYS => "linux",
        _ => "unknown",
    }
}

/// The log line for the answer of [`install`] to a policy of `bytes` bytes.
pub fn install_line(result: i64, bytes: usize) -> String {
    match result {
        0 => format!("AGENT policy installed bytes={bytes}"),
        ENOSYS => "AGENT policy kernel=without private syscall".to_string(),
        other => format!("AGENT policy ERR errno={}", other.saturating_neg()),
    }
}

#[cfg(test)]
mod tests {
    use rabbit_policy::{Protocol, Verdict};

    use super::*;

    const SERVER: [u8; 4] = [10, 0, 2, 2];

    fn reach(endpoints: &[Endpoint]) -> Scope<'_> {
        Scope {
            read_roots: &["/in"],
            write_roots: &["/out"],
            endpoints,
        }
    }

    fn endpoints() -> [Endpoint; 2] {
        [
            Endpoint {
                protocol: Protocol::Udp,
                ip: SERVER,
                port: 9999,
            },
            Endpoint {
                protocol: Protocol::Tcp,
                ip: SERVER,
                port: 80,
            },
        ]
    }

    #[test]
    fn every_tool_has_exactly_one_entry_and_no_entry_is_extra() {
        for name in tools::NAMES {
            let entries = CAPABILITIES.iter().filter(|(entry, _)| *entry == name);
            assert_eq!(entries.count(), 1, "{name}");
        }
        for (entry, _) in CAPABILITIES {
            assert!(tools::NAMES.contains(&entry), "{entry}");
        }
        let names: Vec<&str> = CAPABILITIES.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, tools::NAMES);
    }

    #[test]
    fn compute_and_done_grant_nothing() {
        let endpoints = endpoints();
        let policy = manifest(&["compute", "done"], &reach(&endpoints)).unwrap();
        assert_eq!(policy, Policy::new(Capabilities::EMPTY));
        assert_eq!(
            policy.check_open(b"/in/a", false),
            Verdict::Deny(Reason::NotGranted)
        );
        assert_eq!(
            policy.check_connect(Protocol::Tcp, SERVER, 80),
            Verdict::Deny(Reason::NotGranted)
        );
    }

    #[test]
    fn a_manifest_without_http_get_cannot_connect_over_tcp() {
        let endpoints = endpoints();
        let declared = ["read_file", "net_send", "compute", "done"];
        let policy = manifest(&declared, &reach(&endpoints)).unwrap();
        assert_eq!(
            policy.check_connect(Protocol::Tcp, SERVER, 80),
            Verdict::Deny(Reason::NotGranted)
        );
        assert_eq!(
            policy.check_connect(Protocol::Udp, SERVER, 9999),
            Verdict::Allow
        );
    }

    #[test]
    fn a_rule_is_installed_only_when_its_capability_is_granted() {
        let endpoints = endpoints();
        let policy = manifest(&["read_file"], &reach(&endpoints)).unwrap();
        assert_eq!(policy.check_open(b"/in/a", false), Verdict::Allow);
        assert_eq!(
            policy.check_open(b"/out/a", true),
            Verdict::Deny(Reason::NotGranted)
        );

        let policy = manifest(&["write_file"], &reach(&endpoints)).unwrap();
        assert_eq!(policy.check_open(b"/out/a", true), Verdict::Allow);
        assert_eq!(
            policy.check_open(b"/in/a", false),
            Verdict::Deny(Reason::NotGranted)
        );
    }

    #[test]
    fn all_seven_tools_allow_the_endpoint_of_the_scope_and_no_other_ip() {
        let endpoints = endpoints();
        let policy = manifest(&tools::NAMES, &reach(&endpoints)).unwrap();
        assert_eq!(
            policy.check_connect(Protocol::Tcp, SERVER, 80),
            Verdict::Allow
        );
        assert_eq!(
            policy.check_connect(Protocol::Udp, SERVER, 9999),
            Verdict::Allow
        );
        assert_eq!(
            policy.check_connect(Protocol::Tcp, [10, 0, 2, 3], 80),
            Verdict::Deny(Reason::EndpointNotListed)
        );
        assert_eq!(
            policy.check_connect(Protocol::Udp, [10, 0, 2, 3], 9999),
            Verdict::Deny(Reason::EndpointNotListed)
        );
        assert_eq!(policy.check_open(b"/in/a", false), Verdict::Allow);
        assert_eq!(policy.check_open(b"/out/a", true), Verdict::Allow);
    }

    #[test]
    fn each_network_capability_lists_the_ephemeral_bind_of_its_protocol_only() {
        let endpoints = endpoints();
        let bind = |declared: &[&str]| manifest(declared, &reach(&endpoints)).unwrap();

        let policy = bind(&["net_send"]);
        assert_eq!(policy.binds().len(), 1);
        assert_eq!(policy.check_bind(Protocol::Udp, 0), Verdict::Allow);
        assert_eq!(
            policy.check_bind(Protocol::Tcp, 0),
            Verdict::Deny(Reason::NotGranted)
        );
        assert_eq!(
            policy.check_bind(Protocol::Udp, 40001),
            Verdict::Deny(Reason::BindNotListed)
        );

        let policy = bind(&["http_get"]);
        assert_eq!(policy.binds().len(), 1);
        assert_eq!(policy.check_bind(Protocol::Tcp, 0), Verdict::Allow);
        assert_eq!(
            policy.check_bind(Protocol::Udp, 0),
            Verdict::Deny(Reason::NotGranted)
        );

        let policy = bind(&tools::NAMES);
        assert_eq!(policy.binds().len(), 2);
        assert_eq!(policy.check_bind(Protocol::Udp, 0), Verdict::Allow);
        assert_eq!(policy.check_bind(Protocol::Tcp, 0), Verdict::Allow);
        assert_eq!(
            policy.check_bind(Protocol::Tcp, 80),
            Verdict::Deny(Reason::BindNotListed)
        );
    }

    #[test]
    fn a_manifest_without_a_network_tool_lists_no_bind() {
        let endpoints = endpoints();
        let policy = manifest(&["read_file", "write_file", "compute"], &reach(&endpoints)).unwrap();
        assert!(policy.binds().is_empty());
        assert_eq!(
            policy.check_bind(Protocol::Udp, 0),
            Verdict::Deny(Reason::NotGranted)
        );
    }

    #[test]
    fn an_unknown_tool_is_refused() {
        let endpoints = endpoints();
        assert_eq!(
            manifest(&["read_file", "rm_rf"], &reach(&endpoints)),
            Err(Reason::Malformed)
        );
    }

    #[test]
    fn a_rule_the_policy_cannot_hold_is_an_error() {
        let endpoints = endpoints();
        let scope = Scope {
            read_roots: &["/a", "/b", "/c", "/d", "/e"],
            write_roots: &[],
            endpoints: &endpoints,
        };
        assert_eq!(manifest(&["read_file"], &scope), Err(Reason::Capacity));
    }

    #[test]
    fn the_scope_of_the_agent_builds_a_manifest_of_all_seven_tools() {
        let endpoints = endpoints();
        let policy = manifest(&tools::NAMES, &scope(&endpoints)).unwrap();
        assert_eq!(policy.check_open(b"/agent/x", false), Verdict::Allow);
        assert_eq!(
            policy.check_open(b"/agentx", false),
            Verdict::Deny(Reason::OutsideRoots)
        );
        assert_eq!(
            policy.check_open(b"/etc/passwd", false),
            Verdict::Deny(Reason::OutsideRoots)
        );
        assert_eq!(
            policy.check_open(b"/agent/x", true),
            Verdict::Deny(Reason::OutsideRoots)
        );
        assert_eq!(
            policy.check_connect(Protocol::Tcp, SERVER, 80),
            Verdict::Allow
        );
    }

    #[test]
    fn the_answer_of_the_kernel_names_the_kernel() {
        assert_eq!(kernel(0), "rabbit");
        assert_eq!(kernel(-38), "linux");
        assert_eq!(kernel(-1), "unknown");
    }

    #[test]
    fn the_answers_of_the_kernel_have_their_line() {
        assert_eq!(install_line(0, 15), "AGENT policy installed bytes=15");
        assert_eq!(
            install_line(-38, 15),
            "AGENT policy kernel=without private syscall"
        );
        assert_eq!(install_line(-1, 15), "AGENT policy ERR errno=1");
        assert_eq!(install_line(-22, 15), "AGENT policy ERR errno=22");
    }

    #[test]
    fn a_root_of_the_whole_tree_is_refused() {
        let endpoints = endpoints();
        let read = Scope {
            read_roots: &["/in", "/"],
            write_roots: &[],
            endpoints: &endpoints,
        };
        assert_eq!(manifest(&["read_file"], &read), Err(Reason::BadPath));
        let write = Scope {
            read_roots: &[],
            write_roots: &["/"],
            endpoints: &endpoints,
        };
        assert_eq!(manifest(&["write_file"], &write), Err(Reason::BadPath));
    }
}
