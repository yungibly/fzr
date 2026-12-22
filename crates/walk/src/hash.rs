//! One fast 64-bit hash, used for lookups by name and to detect damaged or
//! changed files. Its value is stored on disk: changing it means bumping
//! `saved::VERSION`.

const K0: u64 = 0xa076_1d64_78bd_642f;
const K1: u64 = 0xe703_7ed1_a0b4_28db;
const K2: u64 = 0x8ebc_6af0_9c88_c6e3;

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let r = a as u128 * b as u128;
    r as u64 ^ (r >> 64) as u64
}

#[inline(always)]
fn rd8(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline(always)]
fn rd4(b: &[u8], i: usize) -> u64 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as u64
}

#[inline]
pub fn hash(b: &[u8]) -> u64 {
    keyed(b, K1)
}

/// Whoever knows `key` can make any number of names with the same hash.
#[inline(always)]
pub fn keyed(b: &[u8], key: u64) -> u64 {
    let n = b.len();
    let mut h = n as u64 ^ K0;
    let mut i = 0;
    while n - i > 16 {
        h = fold(rd8(b, i) ^ key, rd8(b, i + 8) ^ h);
        i += 16;
    }
    let (x, y) = if n >= 16 {
        (rd8(b, n - 16), rd8(b, n - 8))
    } else if n >= 8 {
        (rd8(b, 0), rd8(b, n - 8))
    } else if n >= 4 {
        (rd4(b, 0), rd4(b, n - 4))
    } else if n > 0 {
        (b[0] as u64 | (b[n / 2] as u64) << 8 | (b[n - 1] as u64) << 16, 0)
    } else {
        (0, 0)
    };
    fold(fold(x ^ key, y ^ h) ^ K0, K2)
}

/// Combines hashes; order matters.
#[inline]
pub fn mix(h: u64, x: u64) -> u64 {
    fold(h ^ K0, x ^ K2).rotate_left(23) ^ x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_and_the_length_count() {
        for n in 0..70 {
            let b: Vec<u8> = (0..n as u8).collect();
            let h = hash(&b);
            for i in 0..n {
                let mut c = b.clone();
                c[i] ^= 0x40;
                assert_ne!(hash(&c), h, "length {n}, byte {i}");
            }
            let mut c = b.clone();
            c.push(0);
            assert_ne!(hash(&c), h, "length {n}");
        }
    }
}
