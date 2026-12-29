// SPDX-License-Identifier: GPL-2.0-only
//! The reports of a USB keyboard in its boot protocol, as the scan codes a PS/2
//! keyboard would send, so that one decoder serves both.

/// Modifier bits, the first byte of a report: control, shift, alt and the
/// logo key, left then right. Of those that change what is typed.
const MODIFIERS: [(u8, bool, u8); 5] = [
    (1 << 0, false, 0x1d),
    (1 << 1, false, 0x2a),
    (1 << 4, true, 0x1d),
    (1 << 5, false, 0x36),
    (1 << 6, true, 0x38),
];

/// The scan code of a usage of the keyboard page, and whether it has the `0xE0`
/// prefix. `None` for a key with nothing to type here.
pub fn scan_code(usage: u8) -> Option<(bool, u8)> {
    /// The usages from 4, `a`, to 0x39, caps lock.
    const PLAIN: [u8; 54] = [
        0x1e, 0x30, 0x2e, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32, 0x31, 0x18,
        0x19, 0x10, 0x13, 0x1f, 0x14, 0x16, 0x2f, 0x11, 0x2d, 0x15, 0x2c, // letters
        0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, // digits
        0x1c, 0x01, 0x0e, 0x0f, 0x39, // enter, escape, backspace, tab, space
        0x0c, 0x0d, 0x1a, 0x1b, 0x2b, 0x2b, 0x27, 0x28, 0x29, 0x33, 0x34, 0x35, 0x3a,
    ];
    Some(match usage {
        0x04..=0x39 => (false, PLAIN[usize::from(usage - 4)]),
        // The keypad: its signs and numbers.
        0x55 => (false, 0x37),
        0x56 => (false, 0x4a),
        0x57 => (false, 0x4e),
        0x59 => (false, 0x4f),
        0x5a => (false, 0x50),
        0x5b => (false, 0x51),
        0x5c => (false, 0x4b),
        0x5d => (false, 0x4c),
        0x5e => (false, 0x4d),
        0x5f => (false, 0x47),
        0x60 => (false, 0x48),
        0x61 => (false, 0x49),
        0x62 => (false, 0x52),
        0x63 => (false, 0x53),
        // The one more key of a European keyboard, and of a Brazilian one.
        0x64 => (false, 0x56),
        0x87 => (false, 0x73),
        0x49 => (true, 0x52),
        0x4a => (true, 0x47),
        0x4b => (true, 0x49),
        0x4e => (true, 0x51),
        0x4c => (true, 0x53),
        0x4d => (true, 0x4f),
        0x4f => (true, 0x4d),
        0x50 => (true, 0x4b),
        0x51 => (true, 0x50),
        0x52 => (true, 0x48),
        0x54 => (true, 0x35),
        0x58 => (true, 0x1c),
        _ => return None,
    })
}

/// What changed from one report to the next, as scan codes: each with the
/// release bit when the key was let go.
pub fn changes(before: &[u8; 8], after: &[u8; 8], mut emit: impl FnMut(u8)) {
    // A report of too many keys at once says nothing of which they are.
    if after[2..].iter().all(|&usage| usage == 1) {
        return;
    }
    let mut key = |(extended, code): (bool, u8), pressed: bool| {
        if extended {
            emit(0xe0);
        }
        emit(if pressed { code } else { code | 0x80 });
    };
    for (bit, extended, code) in MODIFIERS {
        if before[0] & bit != after[0] & bit {
            key((extended, code), after[0] & bit != 0);
        }
    }
    for &usage in &before[2..] {
        if !after[2..].contains(&usage) {
            if let Some(code) = scan_code(usage) {
                key(code, false);
            }
        }
    }
    for &usage in &after[2..] {
        if !before[2..].contains(&usage) {
            if let Some(code) = scan_code(usage) {
                key(code, true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ps2::Keyboard;
    use std::vec::Vec;

    fn typed(reports: &[[u8; 8]]) -> Vec<u8> {
        let mut keyboard = Keyboard::new();
        let mut before = [0; 8];
        let mut bytes = Vec::new();
        for report in reports {
            changes(&before, report, |code| {
                if let Some(typed) = keyboard.take(code) {
                    bytes.extend_from_slice(typed.bytes());
                }
            });
            before = *report;
        }
        bytes
    }

    #[test]
    fn keys_and_modifiers_type_what_a_ps2_keyboard_would() {
        // l, s held together, then shift and 1, then control and c.
        let reports = [
            [0, 0, 0x0f, 0, 0, 0, 0, 0],
            [0, 0, 0x0f, 0x16, 0, 0, 0, 0],
            [0; 8],
            [2, 0, 0, 0, 0, 0, 0, 0],
            [2, 0, 0x1e, 0, 0, 0, 0, 0],
            [0; 8],
            [1, 0, 0x06, 0, 0, 0, 0, 0],
            [0; 8],
        ];
        assert_eq!(typed(&reports), b"ls!\x03");
        assert_eq!(typed(&[[0, 0, 0x52, 0, 0, 0, 0, 0]]), b"\x1b[A");
        // Too many keys at once, and a key with nothing to type.
        assert_eq!(
            typed(&[[0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0x3a, 0, 0, 0, 0, 0]]),
            b""
        );
    }
}
