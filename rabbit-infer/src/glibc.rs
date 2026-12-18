// SPDX-License-Identifier: GPL-2.0-only
//! The single precision sine, cosine and exponential of glibc 2.28 and later.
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
//! `glibc_trig_vectors.txt` holds the answers of glibc 2.39 (the `fma` build) for
//! 1658 inputs, which the tests of this file reproduce bit for bit.
//!
//! The exponential is `expf` of `e_expf.c` and its table `e_exp2f_data.c` (32
//! entries, a polynomial of order 3), with its own vectors in
//! `glibc_exp_vectors.txt`. The flash attention of `llama.cpp` calls it for every
//! score, and `vexp` has the vector `ggml_v_expf` of its softmax, which is another
//! function.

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

/// `2^(i/32)` as the bits of a double with `i << 47` taken off: `tab` of
/// `__exp2f_data`.
const EXP_TAB: [u64; 32] = [
    0x3ff0000000000000,
    0x3fefd9b0d3158574,
    0x3fefb5586cf9890f,
    0x3fef9301d0125b51,
    0x3fef72b83c7d517b,
    0x3fef54873168b9aa,
    0x3fef387a6e756238,
    0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715,
    0x3feef1a7373aa9cb,
    0x3feedea64c123422,
    0x3feece086061892d,
    0x3feebfdad5362a27,
    0x3feeb42b569d4f82,
    0x3feeab07dd485429,
    0x3feea47eb03a5585,
    0x3feea09e667f3bcd,
    0x3fee9f75e8ec5f74,
    0x3feea11473eb0187,
    0x3feea589994cce13,
    0x3feeace5422aa0db,
    0x3feeb737b0cdc5e5,
    0x3feec49182a3f090,
    0x3feed503b23e255d,
    0x3feee89f995ad3ad,
    0x3feeff76f2fb5e47,
    0x3fef199bdd85529c,
    0x3fef3720dcef9069,
    0x3fef5818dcfba487,
    0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da,
    0x3fefd0765b6e4540,
];
/// The polynomial, scaled as `poly_scaled`: `c0 / N^3`, `c1 / N^2` and `c2 / N`.
const EXP_C0: f64 = f64::from_bits(0x3ebc6af84b912394);
const EXP_C1: f64 = f64::from_bits(0x3f2ebfce50fac4f3);
const EXP_C2: f64 = f64::from_bits(0x3f962e42ff0c52d6);
/// `N / ln 2`, and `0x1.8p52`, the constant that rounds to an integer.
const EXP_INVLN2N: f64 = f64::from_bits(0x40471547652b82fe);
const EXP_SHIFT: f64 = f64::from_bits(0x4338000000000000);

/// `e^x`, as glibc computes it.
pub fn expf(x: f32) -> f32 {
    let xd = f64::from(x);
    let abstop = (x.to_bits() >> 20) & 0x7ff;
    if abstop >= (88.0f32.to_bits() >> 20) {
        // |x| >= 88 or x is NaN.
        if x.to_bits() == f32::NEG_INFINITY.to_bits() {
            return 0.0;
        }
        if abstop >= (f32::INFINITY.to_bits() >> 20) {
            return x + x;
        }
        if x > f32::from_bits(0x42b17217) {
            return f32::INFINITY;
        }
        if x < f32::from_bits(0xc2cff1b4) {
            return 0.0;
        }
    }
    let z = EXP_INVLN2N * xd;
    let mut kd = z + EXP_SHIFT;
    let ki = kd.to_bits();
    kd -= EXP_SHIFT;
    let r = z - kd;
    let t = EXP_TAB[(ki % 32) as usize].wrapping_add(ki << 47);
    let s = f64::from_bits(t);
    let z = EXP_C0 * r + EXP_C1;
    let r2 = r * r;
    let y = EXP_C2 * r + 1.0;
    let y = z * r2 + y;
    (y * s) as f32
}

/// [`expf`] of every element of `values`, in place: four at a time with AVX2 when
/// the processor has it, which is the same arithmetic in `f64` and gives the same
/// bits (the arguments with `|x| >= 88` or NaN take [`expf`]).
pub fn expf_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor reports `avx2`.
        unsafe { x86::expf_in_place(values) };
        return;
    }
    for value in values {
        *value = expf(*value);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{expf, EXP_C0, EXP_C1, EXP_C2, EXP_INVLN2N, EXP_SHIFT, EXP_TAB};
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_add_pd, _mm256_and_si256, _mm256_castpd_si256,
        _mm256_castsi256_pd, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_i64gather_epi64,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_slli_epi64, _mm256_sub_pd,
        _mm_loadu_ps, _mm_storeu_ps,
    };

    /// # Safety
    ///
    /// The processor reports `avx2`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn expf_in_place(values: &mut [f32]) {
        let (fours, rest) = values.as_chunks_mut::<4>();
        // SAFETY: every load and store is of the four elements of a chunk, and the
        // table has 32 entries, which the index is masked to.
        unsafe {
            let invln2n = _mm256_set1_pd(EXP_INVLN2N);
            let shift = _mm256_set1_pd(EXP_SHIFT);
            let (c0, c1, c2) = (
                _mm256_set1_pd(EXP_C0),
                _mm256_set1_pd(EXP_C1),
                _mm256_set1_pd(EXP_C2),
            );
            let one = _mm256_set1_pd(1.0);
            let mask = _mm256_set1_epi64x(31);
            for four in fours {
                // Out of the range of the polynomial or not a number: one at a time.
                if four
                    .iter()
                    .any(|x| (x.to_bits() >> 20) & 0x7ff >= (88.0f32.to_bits() >> 20))
                {
                    for value in four.iter_mut() {
                        *value = expf(*value);
                    }
                    continue;
                }
                let xd = _mm256_cvtps_pd(_mm_loadu_ps(four.as_ptr()));
                let z = _mm256_mul_pd(invln2n, xd);
                let rounded = _mm256_add_pd(z, shift);
                let ki = _mm256_castpd_si256(rounded);
                let kd = _mm256_sub_pd(rounded, shift);
                let r = _mm256_sub_pd(z, kd);
                let entry = _mm256_i64gather_epi64::<8>(
                    EXP_TAB.as_ptr() as *const i64,
                    _mm256_and_si256(ki, mask),
                );
                let s = _mm256_castsi256_pd(_mm256_add_epi64(entry, _mm256_slli_epi64::<47>(ki)));
                let w = _mm256_add_pd(_mm256_mul_pd(c0, r), c1);
                let r2 = _mm256_mul_pd(r, r);
                let y = _mm256_add_pd(_mm256_mul_pd(c2, r), one);
                let y = _mm256_add_pd(_mm256_mul_pd(w, r2), y);
                _mm_storeu_ps(four.as_mut_ptr(), _mm256_cvtpd_ps(_mm256_mul_pd(y, s)));
            }
        }
        for value in rest {
            *value = expf(*value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{cosf, expf, expf_in_place, sinf};

    #[test]
    fn the_sine_and_the_cosine_have_the_bits_of_glibc() {
        let vectors = include_str!("glibc_trig_vectors.txt");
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

    #[test]
    fn the_exponential_has_the_bits_of_glibc() {
        let vectors = include_str!("glibc_exp_vectors.txt");
        let mut count = 0;
        for line in vectors.lines() {
            let mut words = line.split_whitespace();
            let mut next = || u32::from_str_radix(words.next().unwrap(), 16).unwrap();
            let (input, output) = (next(), next());
            let x = f32::from_bits(input);
            let got = expf(x);
            assert_eq!(got.to_bits(), output, "expf({x:e}) = {got:e}");
            count += 1;
        }
        assert!(count > 2000, "{count}");
    }

    #[test]
    fn the_exponential_four_at_a_time_has_the_bits_of_the_one_at_a_time() {
        let vectors = include_str!("glibc_exp_vectors.txt");
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for line in vectors.lines() {
            let mut words = line.split_whitespace();
            let mut next = || u32::from_str_radix(words.next().unwrap(), 16).unwrap();
            inputs.push(f32::from_bits(next()));
            outputs.push(next());
        }
        for length in [1usize, 3, 4, 5, 8, 2000, inputs.len()] {
            let mut values = inputs[..length].to_vec();
            expf_in_place(&mut values);
            for (index, value) in values.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    outputs[index],
                    "length {length}, element {index}"
                );
            }
        }
    }

    /// The same over every vector that glibc gave when the port was made
    /// (300015 of them): `GLIBC_EXP_VECTORS=file cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn the_exponential_over_the_whole_file_of_vectors() {
        let path = std::env::var("GLIBC_EXP_VECTORS").expect("GLIBC_EXP_VECTORS names the file");
        let text = std::fs::read_to_string(path).unwrap();
        let mut wrong = 0;
        let mut total = 0;
        for line in text.lines() {
            let mut words = line.split_whitespace();
            let mut next = || u32::from_str_radix(words.next().unwrap(), 16).unwrap();
            let (input, output) = (next(), next());
            total += 1;
            if expf(f32::from_bits(input)).to_bits() != output {
                wrong += 1;
            }
        }
        assert_eq!(wrong, 0, "{wrong} of {total}");
    }
}
