// SPDX-License-Identifier: GPL-2.0-only
//! The single precision sine and cosine of glibc 2.28 and later.
//!
//! The angles of RoPE go through `sinf` and `cosf`, and a different last bit of
//! one of them moves one element of a query or a key by one unit, which can move
//! it to the next step of the quantized activation and change the products that
//! follow. `llama.cpp` on Linux calls the `sinf` and `cosf` of the glibc it runs
//! on. These are not correctly rounded (their worst case is 0.5607 ULP): the
//! polynomials of this file, and the range reduction that goes with them, are what
//! make the same bits, so this is the same algorithm and not the nearest `f32`
//! to the sine.
//!
//! The functions are those of `sysdeps/ieee754/flt-32` of glibc 2.39
//! (`s_sinf.c`, `s_cosf.c`, `s_sincosf.h`, `s_sincosf_data.c` and
//! `sincosf_poly.h`, written by Szabolcs Nagy for the ARM optimized routines,
//! copyright the Free Software Foundation and ARM Ltd, GNU Lesser General Public
//! License 2.1 or later), ported to Rust and used here under the terms of the GNU
//! General Public License version 2 that section 3 of that license allows. The
//! polynomial is evaluated in `f64` without fused operations: the build of glibc
//! that `llama.cpp` runs with `fma` fuses some of them, which moves a double by
//! about `1e-16` of its value and a result of `f32` only when the exact value is
//! that close to the middle of two floats, a chance of about one in a billion.
//! `trig_vectors.txt` holds the answers of glibc 2.39 (the `fma` build) for 1658
//! inputs, which the tests of this file reproduce bit for bit.

/// The constants and polynomials of one entry of `__sincosf_table`.
struct Poly {
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
    s1: f64,
    s2: f64,
    s3: f64,
}

/// The sign of the sine in the quadrants 0 to 3.
const SIGN: [f64; 4] = [1.0, -1.0, -1.0, 1.0];
/// `2 / pi * 2^24`, so that the quadrant ends in bits 24 to 31 of the product.
const HPI_INV: f64 = f64::from_bits(0x41645f306dc9c883);
/// `pi / 2`.
const HPI: f64 = f64::from_bits(0x3ff921fb54442d18);
/// `2 pi * 2^-64`.
const PI63: f64 = f64::from_bits(0x3c1921fb54442d18);
/// `pi / 4` as a `f32`.
const PIO4: f32 = f32::from_bits(0x3f490fdb);

const POLY: [Poly; 2] = [
    Poly {
        c0: f64::from_bits(0x3ff0000000000000),
        c1: f64::from_bits(0xbfdffffffd0c621c),
        c2: f64::from_bits(0x3fa55553e1068f19),
        c3: f64::from_bits(0xbf56c087e89a359d),
        c4: f64::from_bits(0x3ef99343027bf8c3),
        s1: f64::from_bits(0xbfc555545995a603),
        s2: f64::from_bits(0x3f81107605230bc4),
        s3: f64::from_bits(0xbf2994eb3774cf24),
    },
    // The cosine polynomial negated: the second entry computes `-cos(x)`.
    Poly {
        c0: f64::from_bits(0xbff0000000000000),
        c1: f64::from_bits(0x3fdffffffd0c621c),
        c2: f64::from_bits(0xbfa55553e1068f19),
        c3: f64::from_bits(0x3f56c087e89a359d),
        c4: f64::from_bits(0xbef99343027bf8c3),
        s1: f64::from_bits(0xbfc555545995a603),
        s2: f64::from_bits(0x3f81107605230bc4),
        s3: f64::from_bits(0xbf2994eb3774cf24),
    },
];

/// 4 / pi to 192 bits, eight new bits per entry.
const INV_PIO4: [u32; 24] = [
    0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529, 0x441529fc,
    0x1529fc27, 0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db,
    0xddc0db62, 0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041,
];

/// The top 12 bits of the float with the sign cleared.
fn abstop12(x: f32) -> u32 {
    (x.to_bits() >> 20) & 0x7ff
}

/// The modulo of `x` between -pi/4 and pi/4, and the quadrant, for `|x| < 120`.
fn reduce_fast(x: f64) -> (f64, i32) {
    let r = x * HPI_INV;
    let n = ((r as i32).wrapping_add(0x80_0000)) >> 24;
    (x - f64::from(n) * HPI, n)
}

/// The same for a larger `|x|`, from the bits of the float, with the table of
/// 4 / pi: a 32 by 96 bit multiply that gives the modulo exactly.
fn reduce_large(xi: u32) -> (f64, i32) {
    let arr = &INV_PIO4[((xi >> 26) & 15) as usize..];
    let shift = (xi >> 23) & 7;
    let xi = ((xi & 0xff_ffff) | 0x80_0000) << shift;
    // `xi * arr[0]` is a product of two `uint32_t` in C: it wraps at 32 bits.
    let mut res0 = u64::from(xi.wrapping_mul(arr[0]));
    let res1 = u64::from(xi) * u64::from(arr[4]);
    let res2 = u64::from(xi) * u64::from(arr[8]);
    res0 = (res2 >> 32) | (res0 << 32);
    res0 = res0.wrapping_add(res1);
    let n = res0.wrapping_add(1u64 << 61) >> 62;
    res0 = res0.wrapping_sub(n << 62);
    ((res0 as i64) as f64 * PI63, n as i32)
}

/// The sine (`n` even) or the minus cosine polynomial (`n` odd) of `x`, with
/// `x2` its square, as `sinf_poly` does.
fn poly(x: f64, x2: f64, p: &Poly, n: i32) -> f32 {
    if n & 1 == 0 {
        let x3 = x * x2;
        let s1 = p.s2 + x2 * p.s3;
        let x7 = x3 * x2;
        let s = x + x3 * p.s1;
        (s + x7 * s1) as f32
    } else {
        let x4 = x2 * x2;
        let c2 = p.c3 + x2 * p.c4;
        let c1 = p.c0 + x2 * p.c1;
        let x6 = x4 * x2;
        let c = c1 + x4 * p.c2;
        (c + x6 * c2) as f32
    }
}

/// The sine of `y`, as glibc computes it.
pub fn sinf(y: f32) -> f32 {
    let mut x = f64::from(y);
    if abstop12(y) < abstop12(PIO4) {
        if abstop12(y) < abstop12(f32::from_bits(0x3980_0000)) {
            // 2^-12: the sine of a tiny angle is the angle.
            return y;
        }
        return poly(x, x * x, &POLY[0], 0);
    }
    let (n, sign_bit) = if abstop12(y) < abstop12(120.0) {
        let (reduced, n) = reduce_fast(x);
        x = reduced;
        (n, 0)
    } else if abstop12(y) < abstop12(f32::INFINITY) {
        let sign = (y.to_bits() >> 31) as i32;
        let (reduced, n) = reduce_large(y.to_bits());
        x = reduced;
        (n, sign)
    } else {
        return f32::NAN;
    };
    let s = SIGN[((n + sign_bit) & 3) as usize];
    let p = if (n + sign_bit) & 2 != 0 {
        &POLY[1]
    } else {
        &POLY[0]
    };
    poly(x * s, x * x, p, n)
}

/// The cosine of `y`, as glibc computes it.
pub fn cosf(y: f32) -> f32 {
    let mut x = f64::from(y);
    if abstop12(y) < abstop12(PIO4) {
        let x2 = x * x;
        if abstop12(y) < abstop12(f32::from_bits(0x3980_0000)) {
            return 1.0;
        }
        return poly(x, x2, &POLY[0], 1);
    }
    let (n, sign_bit) = if abstop12(y) < abstop12(120.0) {
        let (reduced, n) = reduce_fast(x);
        x = reduced;
        (n, 0)
    } else if abstop12(y) < abstop12(f32::INFINITY) {
        let sign = (y.to_bits() >> 31) as i32;
        let (reduced, n) = reduce_large(y.to_bits());
        x = reduced;
        (n, sign)
    } else {
        return f32::NAN;
    };
    let s = SIGN[((n + sign_bit) & 3) as usize];
    let p = if (n + sign_bit) & 2 != 0 {
        &POLY[1]
    } else {
        &POLY[0]
    };
    poly(x * s, x * x, p, n ^ 1)
}

#[cfg(test)]
mod tests {
    use super::{cosf, sinf};

    #[test]
    fn the_sine_and_the_cosine_have_the_bits_of_glibc() {
        let vectors = include_str!("trig_vectors.txt");
        let mut count = 0;
        for line in vectors.lines() {
            let mut words = line.split_whitespace();
            let mut next = || u32::from_str_radix(words.next().unwrap(), 16).unwrap();
            let (input, sine, cosine) = (next(), next(), next());
            let y = f32::from_bits(input);
            let (got_sine, got_cosine) = (sinf(y), cosf(y));
            if y.is_nan() {
                continue;
            }
            assert_eq!(got_sine.to_bits(), sine, "sinf({y:e}) = {got_sine:e}");
            assert_eq!(got_cosine.to_bits(), cosine, "cosf({y:e}) = {got_cosine:e}");
            count += 1;
        }
        assert!(count > 1600, "{count}");
    }
}
