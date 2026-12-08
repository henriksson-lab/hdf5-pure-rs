use crate::error::{Error, Result};

// Reader support for the third-party HDF5 LZ4 plugin filter (id 32004). This
// is intentionally an extension beyond the original HDF5 library filters and
// should be preserved during compatibility/parity audits.
pub fn decompress_into(data: &[u8], expected_len: Option<usize>, out: &mut Vec<u8>) -> Result<()> {
    // The HDF5 plugin limits a chunk to i32::MAX bytes and stores the length
    // as a big-endian u64. The framed size can include earlier filters' output.
    if data.len() >= 16 && data.starts_with(&[0; 4]) {
        let total_size = u32::from_be_bytes(data[4..8].try_into().unwrap());
        if (1..=i32::MAX as u32).contains(&total_size) {
            let block_size = u32::from_be_bytes(data[8..12].try_into().unwrap()) as usize;
            return decompress_hdf5_blocks(&data[12..], total_size as usize, block_size, out);
        }
    }

    // Retain support for raw and size-prefixed blocks accepted by earlier readers.
    let expected_len = expected_len.ok_or_else(|| {
        Error::Unsupported("LZ4 HDF5 filter requires an expected output size".into())
    })?;
    resize_zeroed_checked(out, expected_len, "lz4 output allocation")?;

    let raw_result = try_decompress_block(data, out);
    if raw_result.is_ok() {
        return Ok(());
    }

    if data.len() >= 4 {
        let size_le = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let size_be = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
        if (size_le == expected_len || size_be == expected_len)
            && try_decompress_block(&data[4..], out).is_ok()
        {
            return Ok(());
        }
    }

    raw_result
}

fn decompress_hdf5_blocks(
    mut data: &[u8],
    total_size: usize,
    block_size: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    if block_size == 0 || total_size > data.len().saturating_mul(255) {
        return Err(Error::InvalidFormat(format!(
            "invalid HDF5 LZ4 sizes: {total_size} output bytes, {block_size} bytes per block"
        )));
    }
    resize_zeroed_checked(out, total_size, "lz4 output allocation")?;
    for decoded in out.chunks_mut(block_size) {
        let (stored_size, rest) = data
            .split_first_chunk::<4>()
            .ok_or_else(|| Error::InvalidFormat("truncated HDF5 LZ4 block length".into()))?;
        let len = u32::from_be_bytes(*stored_size) as usize;
        let (stored, rest) = rest
            .split_at_checked(len)
            .ok_or_else(|| Error::InvalidFormat("truncated HDF5 LZ4 block".into()))?;
        if len == decoded.len() {
            decoded.copy_from_slice(stored);
        } else {
            try_decompress_block(stored, decoded)?;
        }
        data = rest;
    }
    if !data.is_empty() {
        return Err(Error::InvalidFormat(
            "trailing bytes in HDF5 LZ4 chunk".into(),
        ));
    }
    Ok(())
}

fn try_decompress_block(data: &[u8], out: &mut [u8]) -> Result<()> {
    let expected_len = out.len();
    let actual = lz4_flex::block::decompress_into(data, out)
        .map_err(|err| Error::InvalidFormat(format!("lz4 decompression failed: {err}")))?;
    if actual != expected_len {
        return Err(Error::InvalidFormat(format!(
            "lz4 decompression output length mismatch: expected {expected_len}, got {actual}"
        )));
    }
    Ok(())
}

fn resize_zeroed_checked(out: &mut Vec<u8>, len: usize, context: &str) -> Result<()> {
    if len > out.len() {
        out.try_reserve_exact(len - out.len())
            .map_err(|err| Error::InvalidFormat(format!("{context} failed: {err}")))?;
    }
    out.resize(len, 0);
    Ok(())
}
