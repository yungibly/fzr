//! One fast 64-bit hash, used to detect damaged or changed files and, with a
//! secret key, for lookups by name. The value of [`hash`] is stored on disk:
//! changing it means bumping `saved::VERSION`.
use std::hash::{BuildHasher, RandomState};
use std::sync::OnceLock;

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
    Key([K1, K0]).hash(b)
}

/// What a hash depends on besides the bytes. Two of them, as each step
/// multiplies two numbers: whoever knows what goes into one of these can make
/// it zero, and any number of names with the same hash.
#[derive(Clone, Copy)]
pub struct Key([u64; 2]);

impl Key {
    /// For tables that others may fill. Differs from process to process.
    pub fn secret() -> Key {
        static KEY: OnceLock<Key> = OnceLock::new();
        *KEY.get_or_init(|| {
            let random = RandomState::new();
            Key([0, 1].map(|i| random.hash_one(i)))
        })
    }

    #[inline(always)]
    pub fn hash(self, b: &[u8]) -> u64 {
        let Key([key, start]) = self;
        let n = b.len();
        let mut h = n as u64 ^ start;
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
}

/// Combines hashes; order matters.
#[inline]
pub fn mix(h: u64, x: u64) -> u64 {
    fold(h ^ K0, x ^ K2).rotate_left(23) ^ x
}

/// Lists of `count` names that could be files. Within each list, [`hash`] is
/// always the same, because one side of a multiplication is zero: the left
/// one in the first list, the right one in the others.
#[cfg(test)]
pub fn made_up_names(count: usize) -> Vec<Vec<Vec<u8>>> {
    let number = |i: usize| format!(".{i:07}").into_bytes();
    let list = |name: &dyn Fn(usize) -> Vec<u8>| (0..count).map(name).collect();
    let mut lists = vec![list(&|i| [&K1.to_le_bytes()[..], &number(i)].concat())];
    for len in [16, 24, 32] {
        let known = (len as u64 ^ K0).to_le_bytes();
        lists.push(list(&|i| {
            let mut name = [&number(i)[..], &known].concat();
            name.resize(len, b'x');
            name
        }));
    }
    lists
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_tells_made_up_names_apart() {
        for names in made_up_names(1000) {
            assert!(!names[0].contains(&0) && !names[0].contains(&b'/'));
            let count = |f: &dyn Fn(&[u8]) -> u64| {
                names.iter().map(|n| f(n)).collect::<std::collections::HashSet<_>>().len()
            };
            assert_eq!(count(&hash), 1, "{:?}", names[0]);
            for key in [Key::secret(), Key([1, 2])] {
                assert_eq!(count(&|n| key.hash(n)), names.len(), "{:?}", names[0]);
            }
        }
    }

    /// Saved lists depend on it.
    #[test]
    fn values_stay_the_same() {
        let b: Vec<u8> = (0..100).collect();
        let all = [0, 1, 3, 4, 7, 8, 15, 16, 17, 32, 33, 100].map(|n| hash(&b[..n]));
        assert_eq!(all.into_iter().fold(0, mix), 0xab7a_99ac_d2ce_bdca);
    }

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
