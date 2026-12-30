//! Fractal heap direct blocks — mirrors libhdf5's `H5HFdblock.c` plus
//! the dblock half of `H5HFcache.c` (`H5HF__cache_dblock_deserialize`).
//! In the Rust port, direct-block reads are pull-style (no separate
//! cache layer), so this file just holds `read_from_direct_block`.

use std::{
    collections::hash_map::Entry,
    io::{Read, Seek},
    ops::Range,
};

use crate::error::{Error, Result};
use crate::io::reader::HdfReader;

use super::{
    heap_object_len, new_heap_buffer_zeroed, DirectBlockCacheKey, FractalHeapHeader,
    FractalHeapManagedObjectCache,
};

impl FractalHeapHeader {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_from_direct_block<R: Read + Seek>(
        &self,
        reader: &mut HdfReader<R>,
        block_addr: u64,
        block_size: u64,
        filtered_size: Option<u64>,
        filter_mask: u32,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.read_from_direct_block_into(
            reader,
            block_addr,
            block_size,
            filtered_size,
            filter_mask,
            offset,
            length,
            &mut out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_from_direct_block_into<R: Read + Seek>(
        &self,
        reader: &mut HdfReader<R>,
        block_addr: u64,
        block_size: u64,
        filtered_size: Option<u64>,
        filter_mask: u32,
        offset: u64,
        length: u64,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let range = direct_block_object_range(
            block_size,
            offset,
            length,
            if filtered_size.is_some() {
                "fractal heap object exceeds filtered direct block"
            } else {
                "fractal heap object exceeds direct block"
            },
        )?;

        if let Some(filtered_size) = filtered_size {
            reader.ensure_range_in_file(
                block_addr,
                filtered_size,
                "filtered fractal heap block",
            )?;
            reader.seek(block_addr)?;
            let mut filtered = new_heap_buffer_zeroed(
                heap_object_len(filtered_size, "filtered fractal heap block size")?,
                "filtered fractal heap block",
            )?;
            reader.read_bytes_into(&mut filtered)?;
            let pipeline = self.filter_pipeline.as_ref().ok_or_else(|| {
                Error::InvalidFormat("filtered fractal heap missing filter pipeline".into())
            })?;
            let object_len = range.len();
            let mut decoded = Vec::new();
            // The decoded block must be exactly block_size bytes; bounding
            // the decoder by it stops decompression bombs.
            crate::filters::apply_pipeline_reverse_with_mask_expected_into(
                &filtered,
                pipeline,
                1,
                filter_mask,
                heap_object_len(block_size, "fractal heap direct block size")?,
                &mut decoded,
            )?;
            self.validate_direct_block_image(&mut decoded)?;
            if range.start == 0 && range.end == decoded.len() {
                out.try_reserve_exact(decoded.len()).map_err(|err| {
                    Error::InvalidFormat(format!("fractal heap object allocation failed: {err}"))
                })?;
                out.clear();
                out.extend_from_slice(&decoded);
                self.trace_managed_object(
                    block_addr,
                    block_size,
                    offset,
                    length,
                    filter_mask,
                    true,
                );
                return Ok(());
            }
            let end = range.end;
            if end > decoded.len() {
                return Err(Error::InvalidFormat(
                    "fractal heap object exceeds filtered direct block".into(),
                ));
            }
            out.try_reserve_exact(object_len).map_err(|err| {
                Error::InvalidFormat(format!("fractal heap object allocation failed: {err}"))
            })?;
            out.clear();
            out.extend_from_slice(&decoded[range]);
            self.trace_managed_object(block_addr, block_size, offset, length, filter_mask, true);
            return Ok(());
        }

        if self.has_checksum {
            // The checksum covers the whole block, so read and validate all
            // of it, then copy the object out.
            reader.ensure_range_in_file(block_addr, block_size, "fractal heap direct block")?;
            reader.seek(block_addr)?;
            let mut block = new_heap_buffer_zeroed(
                heap_object_len(block_size, "fractal heap direct block size")?,
                "fractal heap direct block",
            )?;
            reader.read_bytes_into(&mut block)?;
            self.validate_direct_block_image(&mut block)?;
            out.try_reserve_exact(range.len()).map_err(|err| {
                Error::InvalidFormat(format!("fractal heap object allocation failed: {err}"))
            })?;
            out.clear();
            out.extend_from_slice(&block[range]);
            self.trace_managed_object(block_addr, block_size, offset, length, 0, false);
            return Ok(());
        }
        // The prefix is decoded within the block (H5HF__cache_dblock_deserialize),
        // so a block smaller than its prefix is refused.
        let prefix_len = self.direct_block_prefix_len()?;
        if prefix_len as u64 > block_size {
            return Err(Error::InvalidFormat(
                "fractal heap direct block is smaller than its prefix: ran off end of buffer while decoding"
                    .into(),
            ));
        }
        let mut prefix = vec![0u8; prefix_len];
        reader.seek(block_addr)?;
        reader.read_bytes_into(&mut prefix)?;
        self.validate_direct_block_prefix(&prefix)?;
        let addr = block_addr
            .checked_add(offset)
            .ok_or_else(|| Error::InvalidFormat("fractal heap object address overflow".into()))?;
        reader.seek(addr)?;
        let mut next = new_heap_buffer_zeroed(range.len(), "fractal heap object")?;
        reader.read_bytes_into(&mut next)?;
        out.try_reserve_exact(next.len()).map_err(|err| {
            Error::InvalidFormat(format!("fractal heap object allocation failed: {err}"))
        })?;
        out.clear();
        out.extend_from_slice(&next);
        self.trace_managed_object(block_addr, block_size, offset, length, 0, false);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_from_direct_block_cached_slice<'cache, R: Read + Seek>(
        &self,
        reader: &mut HdfReader<R>,
        block_addr: u64,
        block_size: u64,
        filtered_size: Option<u64>,
        filter_mask: u32,
        offset: u64,
        length: u64,
        cache: &'cache mut FractalHeapManagedObjectCache,
    ) -> Result<&'cache [u8]> {
        let range = direct_block_object_range(
            block_size,
            offset,
            length,
            if filtered_size.is_some() {
                "fractal heap object exceeds filtered direct block"
            } else {
                "fractal heap object exceeds direct block"
            },
        )?;
        let key = DirectBlockCacheKey {
            block_addr,
            block_size,
            filtered_size,
            filter_mask,
        };

        if let Some(filtered_size) = filtered_size {
            let data = match cache.direct_blocks.entry(key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    reader.ensure_range_in_file(
                        block_addr,
                        filtered_size,
                        "filtered fractal heap block",
                    )?;
                    reader.seek(block_addr)?;
                    let mut filtered = new_heap_buffer_zeroed(
                        heap_object_len(filtered_size, "filtered fractal heap block size")?,
                        "filtered fractal heap block",
                    )?;
                    reader.read_bytes_into(&mut filtered)?;
                    let pipeline = self.filter_pipeline.as_ref().ok_or_else(|| {
                        Error::InvalidFormat("filtered fractal heap missing filter pipeline".into())
                    })?;
                    let mut data = Vec::new();
                    // The decoded block must be exactly block_size bytes; bounding
                    // the decoder by it stops decompression bombs.
                    crate::filters::apply_pipeline_reverse_with_mask_expected_into(
                        &filtered,
                        pipeline,
                        1,
                        filter_mask,
                        heap_object_len(block_size, "fractal heap direct block size")?,
                        &mut data,
                    )?;
                    self.validate_direct_block_image(&mut data)?;
                    entry.insert(data)
                }
            };
            let slice = data.get(range).ok_or_else(|| {
                Error::InvalidFormat("fractal heap object exceeds filtered direct block".into())
            })?;
            self.trace_managed_object(block_addr, block_size, offset, length, filter_mask, true);
            return Ok(slice);
        }

        let block = match cache.direct_blocks.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                reader.ensure_range_in_file(block_addr, block_size, "fractal heap direct block")?;
                reader.seek(block_addr)?;
                let mut data = new_heap_buffer_zeroed(
                    heap_object_len(block_size, "fractal heap direct block size")?,
                    "fractal heap direct block",
                )?;
                reader.read_bytes_into(&mut data)?;
                self.validate_direct_block_image(&mut data)?;
                entry.insert(data)
            }
        };
        let data = &block[range];
        self.trace_managed_object(block_addr, block_size, offset, length, 0, false);
        Ok(data)
    }
}

fn direct_block_object_range(
    block_size: u64,
    offset: u64,
    length: u64,
    exceeds_context: &str,
) -> Result<Range<usize>> {
    let start = heap_object_len(offset, "fractal heap object offset")?;
    let len = heap_object_len(length, "fractal heap object length")?;
    let block_len = heap_object_len(block_size, "fractal heap direct block size")?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat("fractal heap object range overflow".into()))?;
    if end > block_len {
        return Err(Error::InvalidFormat(exceeds_context.into()));
    }
    Ok(start..end)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::io::reader::HdfReader;

    use super::*;

    fn test_header() -> FractalHeapHeader {
        FractalHeapHeader {
            heap_addr: 0,
            heap_id_len: 8,
            io_filter_len: 0,
            flags: 0,
            max_managed_obj_size: 64,
            table_width: 1,
            start_block_size: 8,
            max_direct_block_size: 64,
            max_heap_size: 8,
            start_root_rows: 0,
            root_block_addr: 0,
            current_root_rows: 0,
            num_managed_objects: 0,
            has_checksum: false,
            sizeof_addr: 8,
            sizeof_size: 8,
            huge_btree_addr: 0,
            root_direct_filtered_size: None,
            root_direct_filter_mask: 0,
            filter_pipeline: None,
        }
    }

    /// A 32-byte direct block image for `test_header()`: the 14-byte prefix
    /// (signature, version, owner address 0, 1-byte block offset) followed
    /// by `payload`, zero-padded.
    fn direct_block_image(payload: &[u8]) -> Vec<u8> {
        let mut image = b"FHDB\0".to_vec();
        image.extend_from_slice(&0u64.to_le_bytes());
        image.push(0);
        image.extend_from_slice(payload);
        image.resize(32, 0);
        image
    }

    #[test]
    fn direct_block_into_reuses_output_buffer() {
        let header = test_header();
        let mut reader = HdfReader::new(Cursor::new(direct_block_image(b"0123456789abcdef")));
        let mut out = Vec::with_capacity(32);

        header
            .read_from_direct_block_into(&mut reader, 0, 32, None, 0, 14 + 4, 6, &mut out)
            .unwrap();

        assert_eq!(out, b"456789");
        assert!(out.capacity() >= 32);
    }

    #[test]
    fn filtered_direct_block_validates_window_before_pipeline_lookup() {
        let header = FractalHeapHeader {
            io_filter_len: 1,
            ..test_header()
        };
        let mut reader = HdfReader::new(Cursor::new(Vec::<u8>::new()));
        let err = header
            .read_from_direct_block(&mut reader, 0, 8, Some(4), 0, 7, 2)
            .expect_err("invalid filtered object window should fail before filter decode");

        assert!(err
            .to_string()
            .contains("fractal heap object exceeds filtered direct block"));
    }

    #[test]
    fn cached_direct_block_slice_borrows_cached_payload() {
        let header = test_header();
        let mut reader = HdfReader::new(Cursor::new(direct_block_image(b"abcdefghijklmnop")));
        let mut cache = FractalHeapManagedObjectCache::new();

        let slice = header
            .read_from_direct_block_cached_slice(&mut reader, 0, 32, None, 0, 14 + 2, 5, &mut cache)
            .unwrap();

        assert_eq!(slice, b"cdefg");
    }

    #[test]
    fn direct_block_rejects_bad_signature_and_owner() {
        let header = test_header();
        let mut bad_magic = direct_block_image(b"abcdefghijklmnop");
        bad_magic[0] = b'X';
        let mut reader = HdfReader::new(Cursor::new(bad_magic));
        let err = header
            .read_from_direct_block(&mut reader, 0, 32, None, 0, 16, 5)
            .expect_err("bad direct block signature should fail");
        assert!(err.to_string().contains("signature"));

        let mut bad_owner = direct_block_image(b"abcdefghijklmnop");
        bad_owner[5] = 1;
        let mut reader = HdfReader::new(Cursor::new(bad_owner));
        let err = header
            .read_from_direct_block(&mut reader, 0, 32, None, 0, 16, 5)
            .expect_err("wrong owner address should fail");
        assert!(err.to_string().contains("heap header address"));
    }

    #[test]
    fn checksummed_direct_block_covers_whole_block() {
        let header = FractalHeapHeader {
            has_checksum: true,
            ..test_header()
        };
        // Prefix is now 18 bytes: checksum follows the block offset.
        let mut image = b"FHDB\0".to_vec();
        image.extend_from_slice(&0u64.to_le_bytes());
        image.push(0);
        image.extend_from_slice(&[0; 4]);
        image.extend_from_slice(b"abcdefghijklmn");
        let checksum = crate::format::checksum::checksum_metadata(&image);
        image[14..18].copy_from_slice(&checksum.to_le_bytes());

        let mut reader = HdfReader::new(Cursor::new(image.clone()));
        let data = header
            .read_from_direct_block(&mut reader, 0, 32, None, 0, 18, 3)
            .unwrap();
        assert_eq!(data, b"abc");

        let mut corrupt = image;
        corrupt[31] ^= 0xff;
        let mut reader = HdfReader::new(Cursor::new(corrupt));
        let err = header
            .read_from_direct_block(&mut reader, 0, 32, None, 0, 18, 3)
            .expect_err("payload corruption should fail the checksum");
        assert!(err.to_string().contains("checksum mismatch"));
    }
}
