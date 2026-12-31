// SPDX-License-Identifier: GPL-2.0-only
//! The capability policy of the running program, installed once and enforced.
//!
//! The program hands the kernel an encoded [`rabbit_policy::Policy`] through
//! the private system call `SYS_RABBIT_POLICY` of [`super::syscall`]. The
//! kernel decodes it, which validates every byte, and keeps it for the rest of
//! the boot. A second install is refused and leaves the first policy in place:
//! a program that could replace its own policy could widen it, so the policy
//! can only be set while it is still absent.
//!
//! Until a policy is installed every request is allowed, which is what the
//! kernel did before the policy existed. Once it is installed the rule is deny
//! by default, and these are refused unless the policy lists the request: the
//! calls that name a path, `execve`, `fork`, `socket`, `connect`, `bind`,
//! `sendto` with an address on a datagram socket, `listen` and `accept`. A few
//! calls are refused under any policy (a local socket, a signal to a stranger).
//! Every refusal goes through [`deny`] or [`refuse`], which count it.
//!
//! `bind` is asked with the protocol and the port of the call, and port 0 stands
//! for an ephemeral port. A socket that never calls `bind` gets an ephemeral
//! port from `connect` or `sendto`, and those calls are checked as connect and
//! sendto, not as a bind.
//!
//! `recvfrom` is not checked against the endpoints, and the data calls on a
//! file opened before the install are not asked. A socket opened before it is
//! refused.
//!
//! Each denial prints one line, with a limit, and the text that comes from the
//! program is sanitized first so a program cannot forge a line of the log.

use core::cell::UnsafeCell;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_policy::{Access, Policy, Protocol, Reason, Verdict, MAX_ENCODED_LEN, PATH_BUFFER_LEN};

use crate::net::SocketType;
use crate::sync::IrqSpinLock;

use super::errno::{EACCES, EFAULT, EINVAL, EPERM};
use super::syscall::user_range_faulted;

/// The slot of the policy.
///
/// There is one policy per boot, for every process: a child and a program
/// started by `execve` run under it, so a second install answers `EPERM`.
struct Installed(UnsafeCell<Option<Policy>>);

// SAFETY: the cell is only reached while `LOCK` is held, which also keeps
// interrupts disabled, so no other thread or handler borrows it meanwhile.
unsafe impl Sync for Installed {}

static INSTALLED: Installed = Installed(UnsafeCell::new(None));

/// Guards [`INSTALLED`]. The recursion guard of the lock rejects a nested take.
static LOCK: IrqSpinLock = IrqSpinLock::new("policy");

/// Denial lines the log prints per boot. A program that is refused in a loop
/// cannot flood the serial console with them.
const MAX_DENIAL_LINES: u64 = 16;

/// Bytes of a path that a denial line prints.
const MAX_LOGGED_PATH: usize = 48;

/// Denials seen so far, printed or not.
static DENIALS: AtomicU64 = AtomicU64::new(0);

/// Bytes the kernel did not write (a path of the program, a payload of the
/// network), as text that is safe to print.
///
/// Only the first [`MAX_LOGGED_PATH`] bytes are shown and every byte that is
/// not printable ASCII is shown as `?`, so a path that holds a newline and the
/// text of another line cannot make a line of the log that is not the
/// kernel's.
pub(crate) struct Sanitized<'a>(pub(crate) &'a [u8]);

impl fmt::Display for Sanitized<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for &byte in self.0.iter().take(MAX_LOGGED_PATH) {
            let shown = if (0x20..=0x7e).contains(&byte) {
                char::from(byte)
            } else {
                '?'
            };
            fmt::Write::write_char(f, shown)?;
        }
        Ok(())
    }
}

/// The address of an endpoint as `a.b.c.d:port`.
struct Address([u8; 4], u16);

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [a, b, c, d] = self.0;
        write!(f, "{a}.{b}.{c}.{d}:{}", self.1)
    }
}

fn protocol_name(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::Udp => "udp",
        Protocol::Tcp => "tcp",
    }
}

fn protocol_of(socket_type: SocketType) -> Protocol {
    match socket_type {
        SocketType::Datagram => Protocol::Udp,
        SocketType::Stream => Protocol::Tcp,
    }
}

/// Run `check` on the installed policy, or return `None` when there is none.
///
/// The slot is read inside one critical section and through a reference: the
/// policy is large for a kernel stack and is not copied. `check` must not
/// print or call anything that takes the lock.
fn with_installed<R>(check: impl FnOnce(&Policy) -> R) -> Option<R> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held, so nothing writes the cell while this borrow
    // lives.
    let installed = unsafe { &*INSTALLED.0.get() };
    installed.as_ref().map(check)
}

/// Ask whether the program may make a new process.
pub fn check_spawn() -> Result<(), i64> {
    match with_installed(|policy| policy.check_spawn()) {
        None | Some(rabbit_policy::Verdict::Allow) => Ok(()),
        Some(rabbit_policy::Verdict::Deny(reason)) => {
            Err(deny(format_args!("spawn reason={reason:?}")))
        }
    }
}

/// `true` once a program installed its policy.
pub fn is_installed() -> bool {
    let _guard = LOCK.lock();
    // SAFETY: the lock is held for the read.
    unsafe { (*INSTALLED.0.get()).is_some() }
}

/// Print the count of the denials of the boot, printed or not, when there were
/// any.
///
/// The log prints at most [`MAX_DENIAL_LINES`] lines, so a program could spend
/// that budget on cheap denials and probe in silence. The total is printed when
/// the program ends, with how many of the denials had no line of their own.
pub fn report_denials() {
    let total = DENIALS.load(Ordering::Relaxed);
    if total > 0 {
        crate::kprintln!(
            "POLICY deny total={total} suppressed={}",
            total.saturating_sub(MAX_DENIAL_LINES)
        );
    }
}

/// Count a refusal under the policy and print its line, within the limit, and
/// return `EACCES`.
pub fn deny(line: fmt::Arguments<'_>) -> i64 {
    refuse(EACCES, line)
}

/// [`deny`] for a call that answers another error than `EACCES`.
pub fn refuse(error: i64, line: fmt::Arguments<'_>) -> i64 {
    let seen = DENIALS.fetch_add(1, Ordering::Relaxed);
    if seen < MAX_DENIAL_LINES {
        crate::kprintln!("POLICY deny {line}");
    } else if seen == MAX_DENIAL_LINES {
        crate::kprintln!("POLICY deny log limit reached");
    }
    error
}

/// Ask whether the program may open `path` with `access`, and return the path to
/// open.
///
/// With a policy installed the result is the normalized path the policy
/// accepted, written into `normalized`: the string that was checked is the
/// string the caller opens. Without a policy it is `path` itself. The caller
/// passes a path it has already copied into the kernel.
pub fn check_open<'a>(
    path: &'a [u8],
    access: Access,
    normalized: &'a mut [u8; PATH_BUFFER_LEN],
) -> Result<&'a [u8], i64> {
    match with_installed(|policy| policy.check_access_normalized(path, access, normalized)) {
        None => Ok(path),
        Some(Ok(length)) => Ok(&normalized[..length]),
        Some(Err(reason)) => Err(deny(format_args!(
            "open reason={reason:?} path={}",
            Sanitized(path)
        ))),
    }
}

/// Ask whether the program may change the mode, the owner or the times of an
/// open file through its descriptor.
///
/// The policy names paths and a descriptor keeps none, so the right to write is
/// the one the open was checked for: a descriptor that only reads was asked
/// about the read roots, and does not change what it reads.
pub fn check_change(writable: bool) -> Result<(), i64> {
    if !writable && is_installed() {
        return Err(deny(format_args!("change reason=ReadOnlyDescriptor")));
    }
    Ok(())
}

/// Ask whether the program may move the file at `from` to `to`. The caller has
/// already asked for the right to write both and passes the paths it got back.
pub fn check_rename(from: &[u8], to: &[u8]) -> Result<(), i64> {
    match with_installed(|policy| policy.check_rename(from, to)) {
        None | Some(Verdict::Allow) => Ok(()),
        Some(Verdict::Deny(reason)) => Err(deny(format_args!(
            "rename reason={reason:?} path={}",
            Sanitized(from)
        ))),
    }
}

/// Ask whether the program may make a symbolic link. With a policy it may not:
/// the policy lists paths, and a link would make one of them lead elsewhere.
pub fn check_link() -> Result<(), i64> {
    if is_installed() {
        return Err(deny(format_args!("symlink")));
    }
    Ok(())
}

/// Ask whether the program may start the program at `path`, and return the path
/// to start.
///
/// Without a policy the path is returned as it is. With one it is the
/// normalized path the policy listed, and the program that was checked is the
/// program that is started.
pub fn check_exec<'a>(
    path: &'a [u8],
    normalized: &'a mut [u8; PATH_BUFFER_LEN],
) -> Result<&'a [u8], i64> {
    match with_installed(|policy| policy.check_exec_normalized(path, normalized)) {
        None => Ok(path),
        Some(Ok(length)) => Ok(&normalized[..length]),
        Some(Err(reason)) => Err(deny(format_args!(
            "exec reason={reason:?} path={}",
            Sanitized(path)
        ))),
    }
}

/// Ask whether the program may use the PCI device `id`.
///
/// Unlike the other capabilities, a program without a policy gets nothing here: a device that
/// reads memory by itself is not handed to a program nobody described.
pub fn check_device(id: u16) -> Result<(), i64> {
    match with_installed(|policy| policy.check_device(id)) {
        None => Err(deny(format_args!("device reason=NoPolicy id={id:04x}"))),
        Some(Verdict::Allow) => Ok(()),
        Some(Verdict::Deny(reason)) => {
            Err(deny(format_args!("device reason={reason:?} id={id:04x}")))
        }
    }
}

/// Refuse a path that is too long to be copied, once a policy is installed.
///
/// No path of that length can be under a root, so the answer does not depend
/// on its bytes, which are not read.
pub fn check_long_path() -> Result<(), i64> {
    match with_installed(|_| ()) {
        None => Ok(()),
        Some(()) => Err(deny(format_args!(
            "open reason={:?} path=<too long>",
            Reason::BadPath
        ))),
    }
}

/// Ask whether the program may create a socket of `socket_type`.
pub fn check_socket(socket_type: SocketType) -> Result<(), i64> {
    let protocol = protocol_of(socket_type);
    match with_installed(|policy| policy.granted().contains(protocol.capability())) {
        None | Some(true) => Ok(()),
        Some(false) => Err(deny(format_args!(
            "socket reason={:?} proto={}",
            Reason::NotGranted,
            protocol_name(protocol)
        ))),
    }
}

/// Ask whether the program may reach `address` on `port` with a socket of
/// `socket_type`.
pub fn check_connect(socket_type: SocketType, address: [u8; 4], port: u16) -> Result<(), i64> {
    let protocol = protocol_of(socket_type);
    match with_installed(|policy| policy.check_connect(protocol, address, port)) {
        None | Some(Verdict::Allow) => Ok(()),
        Some(Verdict::Deny(reason)) => Err(deny(format_args!(
            "connect reason={reason:?} proto={} addr={}",
            protocol_name(protocol),
            Address(address, port)
        ))),
    }
}

/// Ask whether the program may bind `port` with a socket of `socket_type`.
///
/// Port zero asks for an ephemeral port chosen by the kernel, and a policy has
/// to list it as such.
pub fn check_bind(socket_type: SocketType, port: u16) -> Result<(), i64> {
    let protocol = protocol_of(socket_type);
    match with_installed(|policy| policy.check_bind(protocol, port)) {
        None | Some(Verdict::Allow) => Ok(()),
        Some(Verdict::Deny(reason)) => Err(deny(format_args!(
            "bind reason={reason:?} proto={} port={port}",
            protocol_name(protocol)
        ))),
    }
}

/// The sockets that were open when the policy was installed, one bit per slot of
/// the network table. Their descriptors may not be used afterwards: the policy
/// checks a socket when it is made and when it is pointed at an address, and
/// these were not.
static PRE_INSTALL_SOCKETS: AtomicU64 = AtomicU64::new(0);

/// A socket was made in slot `index`: it is newer than the policy.
pub fn socket_made(index: usize) {
    if index < 64 {
        PRE_INSTALL_SOCKETS.fetch_and(!(1u64 << index), Ordering::SeqCst);
    }
}

/// Refuse the use (`read`, `write`, `sendto`, `recvfrom`) of the socket in slot
/// `index` once a policy is installed, if it was open before the install.
pub fn check_socket_use(index: usize, call: &str) -> Result<(), i64> {
    if index >= 64 || PRE_INSTALL_SOCKETS.load(Ordering::SeqCst) & (1u64 << index) == 0 {
        return Ok(());
    }
    Err(deny(format_args!(
        "{call} reason={:?} socket=opened-before-the-install",
        Reason::NotGranted
    )))
}

/// Ask whether the program may listen on `port`, the port its socket is bound
/// to (zero when it is not bound yet).
///
/// With a policy installed, listening needs the `NetListen` capability and the
/// port listed as a TCP bind, so a program that was not given a port cannot
/// open one by listening.
pub fn check_listen(port: u16) -> Result<(), i64> {
    match with_installed(|policy| policy.check_listen(port)) {
        None | Some(Verdict::Allow) => Ok(()),
        Some(Verdict::Deny(reason)) => Err(deny(format_args!(
            "listen reason={reason:?} proto=tcp port={port}"
        ))),
    }
}

/// Ask whether the program may accept a connection on the socket in slot
/// `index`: it needs `NetListen`, and the socket has to be newer than the policy.
pub fn check_accept(index: usize) -> Result<(), i64> {
    check_socket_use(index, "accept")?;
    match with_installed(|policy| policy.may_accept()) {
        None | Some(true) => Ok(()),
        Some(false) => Err(deny(format_args!("accept reason={:?}", Reason::NotGranted))),
    }
}

/// Install the policy encoded in `length` bytes at `address` of user memory.
///
/// `length` must be between one byte and [`MAX_ENCODED_LEN`], else `EINVAL`.
/// The bytes are copied into the kernel before they are decoded: the program
/// owns the memory and could change it while the decoder reads it, so the
/// bytes that were validated are the bytes that are kept. Bytes that do not
/// decode answer `EINVAL`, memory that is not mapped answers `EFAULT`, and a
/// policy that is already installed answers `EPERM`.
pub fn install(address: u64, length: u64) -> i64 {
    let length = match usize::try_from(length) {
        Ok(length) if (1..=MAX_ENCODED_LEN).contains(&length) => length,
        _ => return EINVAL,
    };
    let Some(length) = user_range_faulted(address, length as u64) else {
        return EFAULT;
    };
    let mut bytes = [0u8; MAX_ENCODED_LEN];
    // A copy that cannot fault the kernel: the program owns the memory, may
    // rewrite it while the kernel reads it, and may unmap it.
    if !super::syscall::copy_in(address, &mut bytes[..length]) {
        return EFAULT;
    }
    let Ok(policy) = Policy::decode(&bytes[..length]) else {
        return EINVAL;
    };

    {
        let _guard = LOCK.lock();
        // SAFETY: `LOCK` is held, so this is the only borrow of the cell.
        let installed = unsafe { &mut *INSTALLED.0.get() };
        if installed.is_some() {
            return EPERM;
        }
        *installed = Some(policy);
        PRE_INSTALL_SOCKETS.store(crate::net::open_slots(), Ordering::SeqCst);
    }
    crate::kprintln!("POLICY installed bytes={length}");
    0
}
