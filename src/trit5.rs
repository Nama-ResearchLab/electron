//! Mixed-radix 5-trit (1.60 bpw) packing inspired solely by electron packed-trit kernels.
//! Packs 5 ternary weights in {-1, 0, +1} (3^5 = 243 states) per byte.
//! Used by electron to test whether reducing BitNet 2B ternary body bytes
//! (~497 MB -> ~398 MB) beats `i2s_shard4_i16_avx2` in wall time on DDR4-2400.

/// Const decode LUT: byte in 0..243 -> 5 signed trits in {-1, 0, +1}.
pub const TRIT_LUT5: [[i8; 5]; 256] = {
    let mut lut = [[0i8; 5]; 256];
    let mut b = 0usize;
    while b < 243 {
        let low = b % 9;
        let high = b / 9;
        lut[b] = [
            (low % 3) as i8 - 1,
            (low / 3) as i8 - 1,
            (high % 3) as i8 - 1,
            ((high / 3) % 3) as i8 - 1,
            (high / 9) as i8 - 1,
        ];
        b += 1;
    }
    lut
};

/// Pack a row-major `I2_S` tensor slice (codes 0/1/2 = -1/0/+1) into 5-trit bytes.
/// Returns `(packed_bytes, row_bytes)`. Pads trailing (<5) columns with 0 (code 1).
pub fn pack_i2s_to_5trit(slice: &[u8], rows: usize, cols: usize) -> (Vec<u8>, usize) {
    debug_assert_eq!(cols % 128, 0);
    let src_stride = cols / 4;
    let dst_stride = cols.div_ceil(5);
    let mut out = vec![0u8; rows * dst_stride];
    let mut row_codes = vec![1u8; cols];

    for r in 0..rows {
        let src_row = &slice[r * src_stride..(r + 1) * src_stride];
        let nb = cols / 128;
        for bi in 0..nb {
            let blk = &src_row[bi * 32..(bi + 1) * 32];
            let base = bi * 128;
            for gp in 0..32 {
                let byte = blk[gp];
                row_codes[base + gp] = (byte >> 6) & 3;
                row_codes[base + gp + 32] = (byte >> 4) & 3;
                row_codes[base + gp + 64] = (byte >> 2) & 3;
                row_codes[base + gp + 96] = byte & 3;
            }
        }
        let dst_row = &mut out[r * dst_stride..(r + 1) * dst_stride];
        for (gi, chunk) in row_codes.chunks(5).enumerate() {
            let mut acc = 0u8;
            let mut pow = 1u8;
            for k in 0..5 {
                let d = if k < chunk.len() { chunk[k].min(2) } else { 1 };
                acc += d * pow;
                pow = pow.saturating_mul(3);
            }
            dst_row[gi] = acc;
        }
    }
    (out, dst_stride)
}

/// Scalar 5-trit dot product against per-tensor `i8` quantized activations.
#[inline]
pub fn dot_5trit_row_i8(row: &[u8], qx: &[i8]) -> i32 {
    let mut acc = 0i32;
    let full = qx.len() / 5;
    for i in 0..full {
        let t = TRIT_LUT5[row[i] as usize];
        let b = i * 5;
        acc += t[0] as i32 * qx[b] as i32
            + t[1] as i32 * qx[b + 1] as i32
            + t[2] as i32 * qx[b + 2] as i32
            + t[3] as i32 * qx[b + 3] as i32
            + t[4] as i32 * qx[b + 4] as i32;
    }
    if full * 5 < qx.len() {
        let t = TRIT_LUT5[row[full] as usize];
        for k in 0..(qx.len() - full * 5) {
            acc += t[k] as i32 * qx[full * 5 + k] as i32;
        }
    }
    acc
}

/// 4-row unrolled 5-trit matvec over `[r0, r1)` (shares loaded `qx` across 4 rows).
pub fn matvec_5trit_4row_i8(
    packed: &[u8],
    dst_stride: usize,
    r0: usize,
    r1: usize,
    qx: &[i8],
    scale: f32,
    out: &mut [f32],
) {
    let full = qx.len() / 5;
    let tail = qx.len() - full * 5;
    let mut r = r0;
    while r + 4 <= r1 {
        let p0 = &packed[r * dst_stride..(r + 1) * dst_stride];
        let p1 = &packed[(r + 1) * dst_stride..(r + 2) * dst_stride];
        let p2 = &packed[(r + 2) * dst_stride..(r + 3) * dst_stride];
        let p3 = &packed[(r + 3) * dst_stride..(r + 4) * dst_stride];
        let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
        for i in 0..full {
            let b = i * 5;
            let x0 = qx[b] as i32;
            let x1 = qx[b + 1] as i32;
            let x2 = qx[b + 2] as i32;
            let x3 = qx[b + 3] as i32;
            let x4 = qx[b + 4] as i32;
            let t0 = TRIT_LUT5[p0[i] as usize];
            let t1 = TRIT_LUT5[p1[i] as usize];
            let t2 = TRIT_LUT5[p2[i] as usize];
            let t3 = TRIT_LUT5[p3[i] as usize];
            a0 += t0[0] as i32 * x0 + t0[1] as i32 * x1 + t0[2] as i32 * x2 + t0[3] as i32 * x3 + t0[4] as i32 * x4;
            a1 += t1[0] as i32 * x0 + t1[1] as i32 * x1 + t1[2] as i32 * x2 + t1[3] as i32 * x3 + t1[4] as i32 * x4;
            a2 += t2[0] as i32 * x0 + t2[1] as i32 * x1 + t2[2] as i32 * x2 + t2[3] as i32 * x3 + t2[4] as i32 * x4;
            a3 += t3[0] as i32 * x0 + t3[1] as i32 * x1 + t3[2] as i32 * x2 + t3[3] as i32 * x3 + t3[4] as i32 * x4;
        }
        if tail > 0 {
            let base = full * 5;
            for k in 0..tail {
                let xk = qx[base + k] as i32;
                a0 += TRIT_LUT5[p0[full] as usize][k] as i32 * xk;
                a1 += TRIT_LUT5[p1[full] as usize][k] as i32 * xk;
                a2 += TRIT_LUT5[p2[full] as usize][k] as i32 * xk;
                a3 += TRIT_LUT5[p3[full] as usize][k] as i32 * xk;
            }
        }
        out[r] = a0 as f32 * scale;
        out[r + 1] = a1 as f32 * scale;
        out[r + 2] = a2 as f32 * scale;
        out[r + 3] = a3 as f32 * scale;
        r += 4;
    }
    while r < r1 {
        out[r] = dot_5trit_row_i8(&packed[r * dst_stride..(r + 1) * dst_stride], qx) as f32 * scale;
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trit5_roundtrip_bit_exact_vs_i2s() {
        let rows = 9usize;
        let nb = 4usize; // 512 cols (not divisible by 5 -> exercises tail!)
        let cols = nb * 128;
        let mut src = vec![0u8; rows * cols / 4 + 32];
        for r in 0..rows {
            for bi in 0..nb {
                for gp in 0..32 {
                    let c0 = ((r * 3 + bi + gp) % 3) as u8;
                    let c1 = ((r * 5 + bi * 2 + gp) % 3) as u8;
                    let c2 = ((r + bi * 3 + gp * 2) % 3) as u8;
                    let c3 = ((r * 7 + bi + gp * 3) % 3) as u8;
                    src[(r * nb + bi) * 32 + gp] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
        }
        let (packed, stride) = pack_i2s_to_5trit(&src, rows, cols);
        let qx: Vec<i8> = (0..cols).map(|i| ((i * 19 % 255) as i32 - 127) as i8).collect();
        let scale = 0.0125f32;
        let mut y5 = vec![0.0f32; rows];
        matvec_5trit_4row_i8(&packed, stride, 0, rows, &qx, scale, &mut y5);

        let s_stride = cols / 4;
        for r in 0..rows {
            let mut acc = 0i32;
            for bi in 0..nb {
                let blk = &src[r * s_stride + bi * 32..r * s_stride + (bi + 1) * 32];
                let base = bi * 128;
                for gp in 0..32 {
                    let b = blk[gp];
                    acc += (((b >> 6) & 3) as i32 - 1) * qx[base + gp] as i32;
                    acc += (((b >> 4) & 3) as i32 - 1) * qx[base + gp + 32] as i32;
                    acc += (((b >> 2) & 3) as i32 - 1) * qx[base + gp + 64] as i32;
                    acc += ((b & 3) as i32 - 1) * qx[base + gp + 96] as i32;
                }
            }
            let expected = acc as f32 * scale;
            assert_eq!(y5[r].to_bits(), expected.to_bits(), "row {r}: got {} exp {}", y5[r], expected);
        }
    }
}
