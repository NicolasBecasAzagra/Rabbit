// SPDX-License-Identifier: GPL-2.0-only
//! Linux error numbers, as the system call dispatcher returns them.
//!
//! A system call reports a failure by returning the negated number in RAX.
//! The values are the x86-64 Linux ones, so a standard library program that
//! compares against `errno` sees the numbers it expects.

/// Operation not permitted.
pub const EPERM: i64 = -1;
/// No such file or directory.
pub const ENOENT: i64 = -2;
/// `E2BIG`: an argument is longer than the kernel passes on.
pub const E2BIG: i64 = -7;
/// `ENOEXEC`: the file is not a program the loader can run.
pub const ENOEXEC: i64 = -8;
/// Input/output error: the disk failed.
pub const EIO: i64 = -5;
/// Bad file descriptor.
pub const EBADF: i64 = -9;
/// Resource temporarily unavailable.
pub const EAGAIN: i64 = -11;
/// `EINTR`: the wait ended because the program is exiting or a signal came.
pub const EINTR: i64 = -4;
/// Cannot allocate memory.
pub const ENOMEM: i64 = -12;
/// The thing is in use by another thread.
pub const EBUSY: i64 = -16;
/// Bad address.
pub const EFAULT: i64 = -14;
/// Invalid argument.
pub const EINVAL: i64 = -22;
/// Function not implemented.
pub const ENOSYS: i64 = -38;
/// Permission denied: the policy of the program does not list the request.
pub const EACCES: i64 = -13;
/// A datagram that does not fit the buffer of the kernel.
pub const EMSGSIZE: i64 = -90;
/// File exists.
pub const EEXIST: i64 = -17;
/// Is a directory.
pub const EISDIR: i64 = -21;
/// Illegal seek.
pub const ESPIPE: i64 = -29;
/// Read-only file system.
pub const EROFS: i64 = -30;
/// Broken pipe.
pub const EPIPE: i64 = -32;
/// Numerical result out of range.
pub const ERANGE: i64 = -34;
/// Inappropriate ioctl for device.
pub const ENOTTY: i64 = -25;
/// No such device.
pub const ENODEV: i64 = -19;
/// Too many open files.
pub const EMFILE: i64 = -24;
/// `ENFILE`: the table of open files of the system is full.
pub const ENFILE: i64 = -23;
/// `ENOTEMPTY`: the directory has something in it.
pub const ENOTEMPTY: i64 = -39;
/// No such process.
pub const ESRCH: i64 = -3;
/// `ECHILD`: the caller has no child to wait for.
pub const ECHILD: i64 = -10;
/// Socket operation on a non-socket.
pub const ENOTSOCK: i64 = -88;
/// Protocol not supported.
pub const EPROTONOSUPPORT: i64 = -93;
/// Operation not supported.
pub const EOPNOTSUPP: i64 = -95;
/// Address family not supported by the protocol.
pub const EAFNOSUPPORT: i64 = -97;
/// Address already in use.
pub const EADDRINUSE: i64 = -98;
/// Cannot assign the requested address.
pub const EADDRNOTAVAIL: i64 = -99;
/// Network is unreachable.
pub const ENETUNREACH: i64 = -101;
/// Connection reset by peer.
pub const ECONNRESET: i64 = -104;
/// Transport endpoint is already connected.
pub const EISCONN: i64 = -106;
/// Transport endpoint is not connected.
pub const ENOTCONN: i64 = -107;
/// Timed out.
pub const ETIMEDOUT: i64 = -110;
/// Connection refused.
pub const ECONNREFUSED: i64 = -111;
/// No route to host.
pub const EHOSTUNREACH: i64 = -113;

/// The path names a file where a directory is needed.
pub const ENOTDIR: i64 = -20;
/// The file would be larger than the store allows.
pub const EFBIG: i64 = -27;
/// The store has no room left.
pub const ENOSPC: i64 = -28;
/// The name is longer than the store keeps.
pub const ENAMETOOLONG: i64 = -36;

/// Too many symbolic links in one path.
pub const ELOOP: i64 = -40;

/// No room for one more record lock.
pub const ENOLCK: i64 = -37;

/// The protocol has no such option.
pub const ENOPROTOOPT: i64 = -92;

/// The two names are not on one file system.
pub const EXDEV: i64 = -18;
