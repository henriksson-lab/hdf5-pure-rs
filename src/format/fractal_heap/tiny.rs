//! Fractal heap tiny-object access — mirrors libhdf5's `H5HFtiny.c`.
//! Tiny objects live entirely inside the heap-ID byte string; no I/O.

use crate::error::{Error, Result};

use super::FractalHeapHeader;

impl FractalHeapHeader {
    /// Whether tiny objects store their length in two heap-ID bytes
    /// (`H5HF__tiny_init`: heap IDs longer than 18 bytes).
    fn tiny_len_extended(&self) -> bool {
        usize::from(self.heap_id_len).saturating_sub(1) > H5HF_TINY_LEN_SHORT + 1
    }

    /// Locate a tiny object's bytes inside its heap ID. Mirrors
    /// `H5HF__tiny_get_obj_len` + `H5HF__tiny_op_real`.
    pub(super) fn read_tiny_payload<'a>(&self, heap_id: &'a [u8]) -> Result<&'a [u8]> {
        let (length, start) = if self.tiny_len_extended() {
            let second = *heap_id
                .get(1)
                .ok_or_else(|| Error::InvalidFormat("tiny heap ID too short".into()))?;
            let enc = (usize::from(heap_id[0] & 0x0f) << 8) | usize::from(second);
            (enc + 1, 2)
        } else {
            (usize::from(heap_id[0] & 0x0f) + 1, 1)
        };
        let data = tiny_heap_payload(heap_id, start, length)?;
        self.trace_tiny_object(heap_id, u64::try_from(length).unwrap_or(u64::MAX));
        Ok(data)
    }
}

/// Max. length able to be encoded in the first heap ID byte.
const H5HF_TINY_LEN_SHORT: usize = 16;

fn tiny_heap_payload(heap_id: &[u8], start: usize, length: usize) -> Result<&[u8]> {
    let end = start
        .checked_add(length)
        .ok_or_else(|| Error::InvalidFormat("tiny heap ID length overflow".into()))?;
    heap_id
        .get(start..end)
        .ok_or_else(|| Error::InvalidFormat("tiny heap ID too short".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_heap_payload_rejects_length_overflow() {
        let err = tiny_heap_payload(&[0], 1, usize::MAX).unwrap_err();
        assert!(
            err.to_string().contains("tiny heap ID length overflow"),
            "unexpected error: {err}"
        );
    }
}
