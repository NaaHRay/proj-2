//! Fast 64-bit fingerprint. Every step is reversible, so any change confined
//! to one 8-byte word (a single flip or a small burst) always changes the result.
const K: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
pub fn step(h: u64, w: u64) -> u64 {
    (h ^ w).wrapping_mul(K).rotate_left(29)
}

pub fn bytes(b: &[u8]) -> u64 {
    let mut l = [1u64, 2, 3, 4];
    let mut it = b.chunks_exact(32);
    for c in &mut it {
        for i in 0..4 {
            l[i] = step(l[i], u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap()));
        }
    }
    let mut h = b.len() as u64;
    for c in it.remainder().chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = step(h, u64::from_le_bytes(w));
    }
    l.iter().fold(h, |h, &x| step(h, x))
}

/// View plain-old-data as bytes.
pub fn of<T: Copy>(s: &[T]) -> u64 {
    bytes(unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) })
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_single_flip_is_seen() {
        let mut v: Vec<u8> = (0..203u32).map(|i| (i * 37) as u8).collect();
        let h = super::bytes(&v);
        for bit in 0..v.len() * 8 {
            v[bit / 8] ^= 1 << (bit % 8);
            assert_ne!(h, super::bytes(&v));
            v[bit / 8] ^= 1 << (bit % 8);
        }
    }
}
