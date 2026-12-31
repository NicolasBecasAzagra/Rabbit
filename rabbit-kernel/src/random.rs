// SPDX-License-Identifier: GPL-2.0-only
//! The random numbers of `getrandom` and `AT_RANDOM`.
//!
//! A generator that a TLS client can trust with its keys: ChaCha20 as a
//! deterministic random bit generator with fast key erasure (each request ends by
//! replacing the key with the first half of one more block, so a later leak of
//! the state does not reveal what was given out before). The seed comes from the
//! hardware: `RDSEED` when the processor has it, `RDRAND` otherwise, and `RDRAND`
//! is mixed into the key again at every request. The counter of the time stamp is
//! mixed in too, but it is not entropy: a machine with neither instruction has
//! no source the kernel can name and says so in the log. There `getrandom` fails
//! unless the caller asks for weak numbers (`GRND_INSECURE`): a program that
//! wants a key gets an error and not a key that can be guessed, and opening
//! `/dev/random` fails with `EIO`. `/dev/urandom`
//! and `AT_RANDOM` still answer, as they do on Linux before it has entropy, and
//! what they give is not for cryptography.
//!
//! Every value of the two instructions is checked: all zeros, all ones (what
//! some processors answer, as a success, after a suspend) and a repeat of the
//! value before are taken for failures and asked again.

use core::arch::x86_64::{_rdrand64_step, _rdseed64_step};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use rabbit_arch::cpu;

use crate::sync::IrqSpinLock;

/// The state of the generator.
struct State {
    key: [u32; 8],
    counter: u64,
    /// `RDSEED` or `RDRAND` gave the seed.
    hardware: bool,
    /// The processor has `RDRAND`, to be mixed in at each request.
    rdrand: bool,
}

struct Guarded(core::cell::UnsafeCell<State>);

// SAFETY: every access takes `LOCK` first.
unsafe impl Sync for Guarded {}

static STATE: Guarded = Guarded(core::cell::UnsafeCell::new(State {
    key: [0; 8],
    counter: 0,
    hardware: false,
    rdrand: false,
}));
static LOCK: IrqSpinLock = IrqSpinLock::new("random");

/// A key of its own for [`boot_keyed`], drawn once by [`init`].
static BOOT_KEY: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

/// The last value an instruction gave that passed [`healthy`].
static LAST: AtomicU64 = AtomicU64::new(0);

/// Whether `value`, which an instruction reported as a success, can be random.
fn healthy(value: u64) -> bool {
    value != 0 && value != u64::MAX && LAST.swap(value, Ordering::Relaxed) != value
}

/// One quarter round of ChaCha20.
fn quarter(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(7);
}

/// The block function of ChaCha20 (RFC 8439): 64 bytes from a key, a 32 bit
/// counter and a 96 bit nonce.
pub fn chacha20_block(key: &[u32; 8], counter: u32, nonce: &[u32; 3]) -> [u8; 64] {
    let mut input = [0u32; 16];
    input[..4].copy_from_slice(&[0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574]);
    input[4..12].copy_from_slice(key);
    input[12] = counter;
    input[13..16].copy_from_slice(nonce);
    let mut work = input;
    for _ in 0..10 {
        quarter(&mut work, 0, 4, 8, 12);
        quarter(&mut work, 1, 5, 9, 13);
        quarter(&mut work, 2, 6, 10, 14);
        quarter(&mut work, 3, 7, 11, 15);
        quarter(&mut work, 0, 5, 10, 15);
        quarter(&mut work, 1, 6, 11, 12);
        quarter(&mut work, 2, 7, 8, 13);
        quarter(&mut work, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for (index, word) in work.iter().enumerate() {
        out[index * 4..index * 4 + 4]
            .copy_from_slice(&word.wrapping_add(input[index]).to_le_bytes());
    }
    out
}

/// `RDSEED`, retried a few times, as the manual says to.
#[target_feature(enable = "rdseed")]
unsafe fn rdseed() -> Option<u64> {
    for _ in 0..32 {
        let mut value = 0u64;
        if _rdseed64_step(&mut value) == 1 && healthy(value) {
            return Some(value);
        }
    }
    None
}

/// `RDRAND`, retried ten times, as the manual says to.
#[target_feature(enable = "rdrand")]
unsafe fn rdrand() -> Option<u64> {
    for _ in 0..10 {
        let mut value = 0u64;
        if _rdrand64_step(&mut value) == 1 && healthy(value) {
            return Some(value);
        }
    }
    None
}

/// Whether the processor reports `RDRAND` (CPUID.1:ECX bit 30).
fn has_rdrand() -> bool {
    cpu::cpuid(1).ecx & (1 << 30) != 0
}

/// Whether the processor reports `RDSEED` (CPUID.7:EBX bit 18).
fn has_rdseed() -> bool {
    cpu::cpuid(0).eax >= 7 && cpu::cpuid_subleaf(7, 0).ebx & (1 << 18) != 0
}

/// Eight words from the hardware, `RDSEED` first.
fn hardware_words(rdrand_present: bool, rdseed_present: bool) -> Option<[u32; 8]> {
    let mut words = [0u32; 8];
    for pair in words.chunks_mut(2) {
        let value = if rdseed_present {
            // SAFETY: CPUID said the processor has the instruction.
            unsafe { rdseed() }
        } else {
            None
        }
        .or_else(|| {
            if rdrand_present {
                // SAFETY: CPUID said the processor has the instruction.
                unsafe { rdrand() }
            } else {
                None
            }
        })?;
        pair[0] = value as u32;
        pair[1] = (value >> 32) as u32;
    }
    Some(words)
}

/// Seed the generator, and check the block function against the vector of the
/// RFC. Called once at boot.
pub fn init() {
    let known = chacha20_block(
        &[
            0x0302_0100,
            0x0706_0504,
            0x0b0a_0908,
            0x0f0e_0d0c,
            0x1312_1110,
            0x1716_1514,
            0x1b1a_1918,
            0x1f1e_1d1c,
        ],
        1,
        &[0x0900_0000, 0x4a00_0000, 0],
    );
    let expected = [
        0x10, 0xf1, 0xe7, 0xe4, 0xd1, 0x3b, 0x59, 0x15, 0x50, 0x0f, 0xdd, 0x1f, 0xa3, 0x20, 0x71,
        0xc4,
    ];
    if known[..16] == expected {
        crate::kprintln!("[random] ChaCha20 block matches RFC 8439");
    } else {
        crate::kprintln!("[random] ChaCha20 block FAILED the test of RFC 8439");
    }

    let rdrand_present = has_rdrand();
    let rdseed_present = has_rdseed();
    let seed = hardware_words(rdrand_present, rdseed_present);
    let hardware = seed.is_some();
    let mut key = seed.unwrap_or([0; 8]);
    // The counter of the time stamp is not entropy, but it makes two boots of a
    // machine without hardware numbers differ.
    let tsc = cpu::read_tsc();
    key[0] ^= tsc as u32;
    key[1] ^= (tsc >> 32) as u32;
    let guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { &mut *STATE.0.get() };
    state.key = key;
    state.counter = 0;
    state.hardware = hardware;
    state.rdrand = rdrand_present;
    if hardware {
        crate::kprintln!(
            "[random] seeded from {}",
            if rdseed_present { "RDSEED" } else { "RDRAND" }
        );
    } else {
        crate::kprintln!(
            "[random] WARNING no working RDSEED or RDRAND: getrandom answers an error"
        );
    }
    drop(guard);
    let mut bytes = [0u8; 32];
    fill(&mut bytes);
    for (word, chunk) in BOOT_KEY.iter().zip(bytes.as_chunks::<4>().0) {
        word.store(u32::from_le_bytes(*chunk), Ordering::Relaxed);
    }
}

/// A pseudorandom function of 128 bits of input under a secret of the boot: the
/// same input gives the same word until the machine starts again, and a word
/// says nothing about the one of another input.
pub fn boot_keyed(counter: u32, nonce: &[u32; 3]) -> u32 {
    let mut key = [0u32; 8];
    for (word, stored) in key.iter_mut().zip(&BOOT_KEY) {
        *word = stored.load(Ordering::Relaxed);
    }
    let block = chacha20_block(&key, counter, nonce);
    u32::from_le_bytes([block[0], block[1], block[2], block[3]])
}

/// Whether the seed came from the hardware.
pub fn seeded() -> bool {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held for the read.
    unsafe { (*STATE.0.get()).hardware }
}

/// Fill `bytes` with random bytes.
pub fn fill(bytes: &mut [u8]) {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held, so this is the only borrow of the cell.
    let state = unsafe { &mut *STATE.0.get() };
    // Fresh hardware numbers into the key at every request, and the time stamp.
    if state.rdrand {
        // SAFETY: `rdrand` is only set when CPUID reported the instruction.
        if let Some(value) = unsafe { rdrand() } {
            state.key[0] ^= value as u32;
            state.key[1] ^= (value >> 32) as u32;
        }
        // SAFETY: as above.
        if let Some(value) = unsafe { rdrand() } {
            state.key[2] ^= value as u32;
            state.key[3] ^= (value >> 32) as u32;
        }
    }
    let tsc = cpu::read_tsc();
    state.key[7] ^= tsc as u32;
    let nonce = [
        state.counter as u32,
        (state.counter >> 32) as u32,
        0x5242_4954,
    ];
    state.counter = state.counter.wrapping_add(1);
    // Block zero is the next key, the others are the output.
    let next = chacha20_block(&state.key, 0, &nonce);
    let mut block_counter = 1u32;
    for chunk in bytes.chunks_mut(64) {
        let block = chacha20_block(&state.key, block_counter, &nonce);
        chunk.copy_from_slice(&block[..chunk.len()]);
        block_counter = block_counter.wrapping_add(1);
    }
    for (index, word) in state.key.iter_mut().enumerate() {
        *word = u32::from_le_bytes([
            next[index * 4],
            next[index * 4 + 1],
            next[index * 4 + 2],
            next[index * 4 + 3],
        ]);
    }
}
