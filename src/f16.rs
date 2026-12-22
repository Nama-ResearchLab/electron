//! Pure-Rust IEEE 754 binary16 -> binary32 helper with L2-resident 256 KB LUT.

use std::sync::OnceLock;

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> f16 with round-to-nearest-even (added for Q8 head
/// quantization scales in electron 9ah; mirrors the inverse map).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    if exp <= 112 {
        // Subnormal half or zero (biased f32 exp <= 112).
        if exp < 103 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (126 - exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut hm = m >> shift;
        if rem > half || (rem == half && (hm & 1) == 1) {
            hm += 1;
        }
        return sign | (hm as u16);
    }
    if exp >= 143 {
        return sign | 0x7C00;
    }
    let mut e = (exp - 112) as u16;
    let mut m = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | (e << 10) | (m as u16)
}

static F16_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();

#[inline]
pub fn f16_lut() -> &'static [f32; 65536] {
    F16_LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for i in 0..65536 {
            table[i] = f16_to_f32(i as u16);
        }
        table.try_into().unwrap()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_roundtrip_and_edges() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 65504.0, -65504.0, 6.1035156e-5] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert_eq!(back.to_bits(), v.to_bits(), "roundtrip failed for {v}");
        }
        assert_eq!(f16_to_f32(f32_to_f16(1e9)), f32::INFINITY);
        assert_eq!(f16_to_f32(f32_to_f16(-1e9)), f32::NEG_INFINITY);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Subnormal half roundtrip check
        let tiny = 5.9604645e-8f32;
        assert!((f16_to_f32(f32_to_f16(tiny)) - tiny).abs() < 1e-10);
        // Very small value underflows cleanly to signed zero
        assert_eq!(f32_to_f16(1e-12), 0x0000);
        assert_eq!(f32_to_f16(-1e-12), 0x8000);
        // Exact inverse consistency across all finite half encodings
        for bits in 0u16..=0xFFFF {
            let f = f16_to_f32(bits);
            if !f.is_nan() {
                assert_eq!(f32_to_f16(f), bits, "bits mismatch for 0x{bits:04x} ({f})");
            }
        }
    }
}
