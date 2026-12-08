/// Jenkins lookup3 hash function, as used by HDF5 for metadata checksums.
///
/// This is a direct translation of Bob Jenkins' lookup3 hashlittle() function
/// from the HDF5 C source (H5checksum.c). It must produce bit-identical output.
#[inline]
fn rot(x: u32, k: u32) -> u32 {
    (x << k) ^ (x >> (32 - k))
}

#[inline]
#[allow(clippy::many_single_char_names)]
fn mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *a = a.wrapping_sub(*c);
    *a ^= rot(*c, 4);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rot(*a, 6);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rot(*b, 8);
    *b = b.wrapping_add(*a);
    *a = a.wrapping_sub(*c);
    *a ^= rot(*c, 16);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rot(*a, 19);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rot(*b, 4);
    *b = b.wrapping_add(*a);
}

#[inline]
#[allow(clippy::many_single_char_names)]
fn final_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 14));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 11));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 25));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 16));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 4));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 14));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 24));
}

const LOOKUP3_BLOCK_LEN: usize = 12;

fn lookup3_state(len: usize, initval: u32) -> [u32; 3] {
    [0xdeadbeef_u32
        .wrapping_add(len as u32)
        .wrapping_add(initval); 3]
}

fn add_lookup3_block(state: &mut [u32; 3], block: &[u8; LOOKUP3_BLOCK_LEN]) {
    for (state, word) in state.iter_mut().zip(block.chunks_exact(4)) {
        *state = state.wrapping_add(u32::from_le_bytes(word.try_into().unwrap()));
    }
}

fn mix_lookup3_block(state: &mut [u32; 3], block: &[u8; LOOKUP3_BLOCK_LEN]) {
    add_lookup3_block(state, block);
    let [a, b, c] = state;
    mix(a, b, c);
}

fn finish_lookup3(mut state: [u32; 3], mut key: &[u8]) -> u32 {
    // All but the final block use mix, including when the final block is full.
    while key.len() > LOOKUP3_BLOCK_LEN {
        let (block, rest) = key.split_first_chunk::<LOOKUP3_BLOCK_LEN>().unwrap();
        mix_lookup3_block(&mut state, block);
        key = rest;
    }
    if key.is_empty() {
        return state[2];
    }

    let mut last = [0; LOOKUP3_BLOCK_LEN];
    last[..key.len()].copy_from_slice(key);
    add_lookup3_block(&mut state, &last);
    let [a, b, c] = &mut state;
    final_mix(a, b, c);
    *c
}

/// Compute the Jenkins lookup3 checksum used by HDF5 for metadata.
///
/// This matches `H5_checksum_lookup3()` / `H5_checksum_metadata()` from the C library.
pub fn checksum_lookup3(key: &[u8], initval: u32) -> u32 {
    finish_lookup3(lookup3_state(key.len(), initval), key)
}

/// Checksum state for replacing a fixed-size suffix without rereading metadata.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetadataChecksumSuffix<const N: usize> {
    state: [u32; 3],
    prefix_tail: [u8; LOOKUP3_BLOCK_LEN],
    prefix_tail_len: usize,
}

impl<const N: usize> MetadataChecksumSuffix<N> {
    pub(crate) fn new(data: &[u8]) -> Option<Self> {
        let prefix_len = data.len().checked_sub(N)?;
        let mixed_blocks =
            (prefix_len / LOOKUP3_BLOCK_LEN).min(data.len().saturating_sub(1) / LOOKUP3_BLOCK_LEN);
        let mixed_len = mixed_blocks * LOOKUP3_BLOCK_LEN;

        let mut state = lookup3_state(data.len(), 0);
        for block in data[..mixed_len].chunks_exact(LOOKUP3_BLOCK_LEN) {
            mix_lookup3_block(&mut state, block.try_into().unwrap());
        }
        let tail = &data[mixed_len..prefix_len];
        let mut prefix_tail = [0; LOOKUP3_BLOCK_LEN];
        prefix_tail[..tail.len()].copy_from_slice(tail);
        Some(Self {
            state,
            prefix_tail,
            prefix_tail_len: tail.len(),
        })
    }

    pub(crate) fn checksum_with_suffix(&self, suffix: &[u8; N]) -> u32 {
        let first = N.min(LOOKUP3_BLOCK_LEN - self.prefix_tail_len);
        let len = self.prefix_tail_len + first;
        let mut block = self.prefix_tail;
        block[self.prefix_tail_len..len].copy_from_slice(&suffix[..first]);

        let mut state = self.state;
        let remaining = &suffix[first..];
        if remaining.is_empty() {
            return finish_lookup3(state, &block[..len]);
        }
        mix_lookup3_block(&mut state, &block);
        finish_lookup3(state, remaining)
    }
}

/// Compute HDF5 metadata checksum (convenience wrapper).
pub fn checksum_metadata(data: &[u8]) -> u32 {
    checksum_lookup3(data, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacing_suffix_matches_rehashing_the_entire_image() {
        fn check<const N: usize>() {
            for prefix_len in 0..48 {
                let mut image: Vec<_> = (0..prefix_len + N)
                    .map(|index| (index * 37 + 13) as u8)
                    .collect();
                let saved = MetadataChecksumSuffix::<N>::new(&image).unwrap();
                let replacement = [0x73; N];
                image[prefix_len..].copy_from_slice(&replacement);
                assert_eq!(
                    saved.checksum_with_suffix(&replacement),
                    checksum_metadata(&image),
                    "prefix length {prefix_len}, suffix length {N}"
                );
            }
        }

        assert!(MetadataChecksumSuffix::<9>::new(&[0; 8]).is_none());
        check::<0>();
        check::<9>();
        check::<26>();
    }

    #[test]
    fn test_empty_ish() {
        // Single byte
        let hash = checksum_lookup3(&[0x42], 0);
        // Just verify it doesn't panic and returns a deterministic value
        assert_eq!(hash, checksum_lookup3(&[0x42], 0));
    }

    #[test]
    fn test_deterministic() {
        let data = b"Hello, HDF5!";
        let h1 = checksum_lookup3(data, 0);
        let h2 = checksum_lookup3(data, 0);
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_initval_differs() {
        let data = b"test";
        let h1 = checksum_lookup3(data, 0);
        let h2 = checksum_lookup3(data, 1);
        assert_ne!(h1, h2);
    }

    #[test]
    fn test_longer_than_12() {
        // Test the mix path with > 12 bytes
        let data = b"This is a test string that is longer than twelve bytes";
        let h = checksum_lookup3(data, 0);
        assert_eq!(h, checksum_lookup3(data, 0));
    }
}
