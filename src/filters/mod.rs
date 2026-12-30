// Third-party Bitshuffle HDF5 filter (id 32008); intentional extension.
#[cfg(feature = "bitshuffle")]
pub mod bitshuffle;
pub mod blosc;
pub mod deflate;
pub mod fletcher32;
// Third-party HDF5 LZ4 plugin filter support (id 32004). This is an
// intentional extension beyond the original HDF5 library filters; do not remove
// it during parity/audit cleanups.
#[cfg(feature = "lz4")]
pub mod lz4;
pub mod lzf;
pub mod nbit;
pub mod registry;
pub mod scaleoffset;
pub mod shuffle;
pub mod szip;
// Third-party HDF5 Zstandard plugin filter (id 32015); intentional extension.
#[cfg(feature = "zstd")]
pub mod zstd;

use std::borrow::Cow;

use crate::error::{Error, Result};
use crate::format::messages::filter_pipeline::{
    FilterDesc, FilterPipelineMessage, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_NBIT,
    FILTER_SCALEOFFSET, FILTER_SHUFFLE, FILTER_SZIP,
};

/// Apply filter pipeline in reverse (for reading/decompression).
/// Filters are applied in reverse order of their definition.
pub fn apply_pipeline_reverse(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
) -> Result<Vec<u8>> {
    apply_pipeline_reverse_with_mask(data, pipeline, element_size, 0)
}

/// Apply filter pipeline in reverse while honoring an HDF5 per-chunk filter mask.
/// Bit `i` set means filter `i` in the stored pipeline was not applied to the chunk.
pub fn apply_pipeline_reverse_with_mask(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
) -> Result<Vec<u8>> {
    apply_pipeline_reverse_with_mask_and_expected(data, pipeline, element_size, filter_mask, None)
}

pub fn apply_pipeline_reverse_with_mask_into(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    out: &mut Vec<u8>,
) -> Result<()> {
    apply_pipeline_reverse_with_mask_into_inner(
        data,
        pipeline,
        element_size,
        filter_mask,
        None,
        out,
    )
}

pub fn apply_pipeline_reverse_with_mask_expected(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    expected_len: usize,
) -> Result<Vec<u8>> {
    apply_pipeline_reverse_with_mask_and_expected(
        data,
        pipeline,
        element_size,
        filter_mask,
        Some(expected_len),
    )
}

pub fn apply_pipeline_reverse_with_mask_expected_into(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    expected_len: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    apply_pipeline_reverse_with_mask_into_inner(
        data,
        pipeline,
        element_size,
        filter_mask,
        Some(expected_len),
        out,
    )
}

fn apply_pipeline_reverse_with_mask_into_inner(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    expected_len: Option<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut staged = Vec::new();
    apply_pipeline_reverse_with_mask_into_inner_unchecked(
        data,
        pipeline,
        element_size,
        filter_mask,
        expected_len,
        &mut staged,
    )?;
    *out = staged;
    Ok(())
}

fn apply_pipeline_reverse_with_mask_into_inner_unchecked(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    expected_len: Option<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    validate_filter_mask(pipeline, filter_mask)?;

    let mut active_filters = pipeline
        .filters
        .iter()
        .enumerate()
        .filter(|(index, _)| filter_mask & (1u32 << index) == 0);

    let Some((index, filter)) = active_filters.next_back() else {
        out.clear();
        out.extend_from_slice(data);
        validate_expected_len(out.len(), expected_len)?;
        return Ok(());
    };

    if active_filters.next_back().is_none() {
        let deflate_exact_len = deflate_exact_len_hint(pipeline, filter_mask, index, expected_len);
        apply_filter_reverse_into(
            data,
            filter,
            element_size,
            expected_len,
            deflate_exact_len,
            out,
        )?;
        validate_expected_len(out.len(), expected_len)?;
        return Ok(());
    }

    apply_pipeline_reverse_multi_into(
        data,
        pipeline,
        element_size,
        filter_mask,
        expected_len,
        out,
    )?;
    validate_expected_len(out.len(), expected_len)?;
    Ok(())
}

enum PipelineBuffer {
    Input,
    Out,
    Scratch,
}

fn apply_pipeline_reverse_multi_into(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    expected_len: Option<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut current = PipelineBuffer::Input;
    let mut scratch = Vec::new();

    for (index, filter) in pipeline.filters.iter().enumerate().rev() {
        if filter_mask & (1u32 << index) != 0 {
            continue;
        }

        let deflate_exact_len = deflate_exact_len_hint(pipeline, filter_mask, index, expected_len);
        current = match current {
            PipelineBuffer::Input => {
                apply_filter_reverse_into(
                    data,
                    filter,
                    element_size,
                    expected_len,
                    deflate_exact_len,
                    out,
                )?;
                PipelineBuffer::Out
            }
            PipelineBuffer::Out => {
                apply_filter_reverse_into(
                    out,
                    filter,
                    element_size,
                    expected_len,
                    deflate_exact_len,
                    &mut scratch,
                )?;
                PipelineBuffer::Scratch
            }
            PipelineBuffer::Scratch => {
                apply_filter_reverse_into(
                    &scratch,
                    filter,
                    element_size,
                    expected_len,
                    deflate_exact_len,
                    out,
                )?;
                PipelineBuffer::Out
            }
        };
    }

    if let PipelineBuffer::Scratch = current {
        std::mem::swap(out, &mut scratch);
    }
    Ok(())
}

fn apply_pipeline_reverse_with_mask_and_expected(
    data: &[u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    expected_len: Option<usize>,
) -> Result<Vec<u8>> {
    apply_pipeline_reverse_with_mask_and_expected_cow(
        data,
        pipeline,
        element_size,
        filter_mask,
        expected_len,
    )
    .map(Cow::into_owned)
}

fn apply_pipeline_reverse_with_mask_and_expected_cow<'a>(
    data: &'a [u8],
    pipeline: &FilterPipelineMessage,
    element_size: usize,
    filter_mask: u32,
    expected_len: Option<usize>,
) -> Result<Cow<'a, [u8]>> {
    validate_filter_mask(pipeline, filter_mask)?;

    #[cfg(feature = "tracehash")]
    let mut th = {
        let mut th = tracehash::th_call!("hdf5.filter_pipeline.apply");
        th.input_u64(usize_to_u64(
            pipeline.filters.len(),
            "filter pipeline length",
        )?);
        th.input_u64(0x0100);
        th.input_u64(u64::from(filter_mask));
        th.input_u64(usize_to_u64(data.len(), "filter input length")?);
        th
    };

    let mut buf: Cow<'a, [u8]> = Cow::Borrowed(data);

    // Apply filters in reverse order
    for (index, filter) in pipeline.filters.iter().enumerate().rev() {
        if filter_mask & (1u32 << index) != 0 {
            continue;
        }
        let deflate_exact_len = deflate_exact_len_hint(pipeline, filter_mask, index, expected_len);
        buf = apply_filter_reverse(buf, filter, element_size, expected_len, deflate_exact_len)?;
    }

    validate_expected_len(buf.len(), expected_len)?;

    #[cfg(feature = "tracehash")]
    {
        th.output_value(&(true));
        th.output_u64(0);
        th.output_u64(usize_to_u64(buf.len(), "filter output length")?);
        th.finish();
    }

    Ok(buf)
}

fn validate_filter_mask(pipeline: &FilterPipelineMessage, filter_mask: u32) -> Result<()> {
    if pipeline.filters.len() > 32 {
        return Err(Error::InvalidFormat(format!(
            "filter pipeline length {} exceeds 32-bit chunk filter mask",
            pipeline.filters.len()
        )));
    }

    let valid_mask = if pipeline.filters.len() >= 32 {
        u32::MAX
    } else {
        (1u32 << pipeline.filters.len()) - 1
    };
    if filter_mask & !valid_mask != 0 {
        return Err(Error::InvalidFormat(format!(
            "filter mask {filter_mask:#x} references filters outside pipeline length {}",
            pipeline.filters.len()
        )));
    }
    Ok(())
}

/// Largest intermediate output a reverse filter may produce for a chunk
/// whose final decoded size is `expected_len`. Intermediate stages are at
/// most slightly larger than the final data (Fletcher-32 adds 4 bytes), so
/// twice the size plus slack is generous while still stopping
/// decompression bombs, which libhdf5 does not guard against.
fn filter_output_limit(expected_len: usize) -> usize {
    expected_len
        .saturating_mul(2)
        .max(expected_len.saturating_add(4096))
}

/// N-bit and scale-offset size their output from `cd_values` (element count
/// at index 2, element size at index 4) and allocate it before decoding.
/// Reject declared sizes beyond `filter_output_limit` up front; libhdf5
/// (H5Znbit.c, H5Zscaleoffset.c) allocates whatever the parameters say.
fn check_declared_filter_output(filter: &FilterDesc, expected_len: Option<usize>) -> Result<()> {
    if !matches!(filter.id, FILTER_NBIT | FILTER_SCALEOFFSET) {
        return Ok(());
    }
    let Some(expected_len) = expected_len else {
        return Ok(());
    };
    let (Some(&nelmts), Some(&size)) = (filter.client_data.get(2), filter.client_data.get(4))
    else {
        return Ok(());
    };
    let declared = u64::from(nelmts) * u64::from(size);
    let limit = u64::try_from(filter_output_limit(expected_len)).unwrap_or(u64::MAX);
    if declared > limit {
        return Err(Error::InvalidFormat(format!(
            "filter {} declares {declared} output bytes for a {expected_len}-byte chunk",
            filter.id
        )));
    }
    Ok(())
}

fn validate_expected_len(actual_len: usize, expected_len: Option<usize>) -> Result<()> {
    if let Some(expected_len) = expected_len {
        if actual_len != expected_len {
            return Err(Error::InvalidFormat(format!(
                "filter pipeline output length mismatch: expected {expected_len}, got {actual_len}"
            )));
        }
    }
    Ok(())
}

fn apply_filter_reverse<'a>(
    data: Cow<'a, [u8]>,
    filter: &FilterDesc,
    element_size: usize,
    expected_len: Option<usize>,
    deflate_exact_len: Option<usize>,
) -> Result<Cow<'a, [u8]>> {
    let bytes = data.as_ref();
    check_declared_filter_output(filter, expected_len)?;
    match filter.id {
        FILTER_DEFLATE => {
            // Reject impossible declared sizes before allocating them.
            if let Some(declared) = deflate_exact_len.or(expected_len) {
                if declared > deflate::max_decompressed_len(bytes.len()) {
                    return Err(Error::InvalidFormat(format!(
                        "deflate stream of {} bytes cannot decode to {declared} bytes",
                        bytes.len()
                    )));
                }
            }
            let mut out = Vec::new();
            if let Some(expected_len) = deflate_exact_len {
                resize_zeroed_checked(
                    &mut out,
                    expected_len,
                    "deflate decompression output allocation",
                )?;
                deflate::decompress_exact_in_place(bytes, &mut out)?;
            } else {
                match expected_len {
                    Some(expected_len) => deflate::decompress_bounded_into(
                        bytes,
                        expected_len,
                        filter_output_limit(expected_len),
                        &mut out,
                    )?,
                    None => deflate::decompress_with_hint_into(bytes, None, &mut out)?,
                }
            }
            Ok(Cow::Owned(out))
        }
        FILTER_SHUFFLE => {
            let shuffle_element_size =
                shuffle_element_size(filter, element_size).ok_or_else(|| {
                    Error::InvalidFormat("shuffle filter element size is zero".into())
                })?;
            if shuffle::is_noop(data.len(), shuffle_element_size) {
                return Ok(data);
            }
            let mut out = vec![0u8; bytes.len()];
            shuffle::unshuffle_into(bytes, shuffle_element_size, &mut out)?;
            Ok(Cow::Owned(out))
        }
        FILTER_FLETCHER32 => match data {
            Cow::Borrowed(bytes) => {
                let payload = fletcher32::verify_and_strip_view(bytes)?;
                Ok(Cow::Borrowed(payload))
            }
            Cow::Owned(mut bytes) => {
                let payload_len = fletcher32::verify_and_strip_view(&bytes)?.len();
                bytes.truncate(payload_len);
                Ok(Cow::Owned(bytes))
            }
        },
        FILTER_NBIT => match data {
            Cow::Borrowed(bytes) => {
                if let Some(payload) = nbit::decompress_view_if_noop(bytes, &filter.client_data)? {
                    return Ok(Cow::Borrowed(payload));
                }
                let mut out = Vec::new();
                nbit::decompress_into(bytes, &filter.client_data, &mut out)?;
                Ok(Cow::Owned(out))
            }
            Cow::Owned(bytes) => {
                if nbit::decompress_view_if_noop(&bytes, &filter.client_data)?.is_some() {
                    return Ok(Cow::Owned(bytes));
                }
                let mut out = Vec::new();
                nbit::decompress_into(&bytes, &filter.client_data, &mut out)?;
                Ok(Cow::Owned(out))
            }
        },
        FILTER_SCALEOFFSET => {
            let mut out = Vec::new();
            scaleoffset::decompress_into(bytes, &filter.client_data, &mut out)?;
            Ok(Cow::Owned(out))
        }
        FILTER_SZIP => {
            let mut out = Vec::new();
            szip::decompress_into(
                bytes,
                &filter.client_data,
                expected_len.map(filter_output_limit),
                &mut out,
            )?;
            Ok(Cow::Owned(out))
        }
        32001 => blosc::decompress(bytes).map(Cow::Owned), // HDF5 Blosc filter ID
        // Third-party HDF5 LZ4 plugin filter. Intentional extension beyond the
        // original HDF5 library filter set.
        #[cfg(feature = "lz4")]
        32004 => {
            let mut out = Vec::new();
            lz4::decompress_into(bytes, expected_len, &mut out)?;
            Ok(Cow::Owned(out))
        }
        32000 => {
            let mut out = Vec::new();
            lzf::decompress_filter_into(bytes, &filter.client_data, &mut out)?;
            Ok(Cow::Owned(out))
        }
        // Third-party HDF5 Zstandard plugin filter. Intentional extension
        // beyond the original HDF5 library filter set.
        #[cfg(feature = "zstd")]
        32015 => {
            let mut out = Vec::new();
            zstd::decompress_into(bytes, expected_len.map(filter_output_limit), &mut out)?;
            Ok(Cow::Owned(out))
        }
        // Third-party Bitshuffle HDF5 filter. Intentional extension beyond
        // the original HDF5 library filter set.
        #[cfg(feature = "bitshuffle")]
        32008 => {
            let mut out = Vec::new();
            bitshuffle::bshuf_h5_filter(
                &filter.client_data,
                bytes,
                expected_len.map(filter_output_limit),
                &mut out,
            )?;
            Ok(Cow::Owned(out))
        }
        _ => Err(Error::Unsupported(format!(
            "filter {} not implemented",
            filter.id
        ))),
    }
}

fn apply_filter_reverse_into(
    data: &[u8],
    filter: &FilterDesc,
    element_size: usize,
    expected_len: Option<usize>,
    deflate_exact_len: Option<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    check_declared_filter_output(filter, expected_len)?;
    match filter.id {
        FILTER_DEFLATE => {
            if let Some(expected_len) = deflate_exact_len {
                resize_zeroed_checked(
                    out,
                    expected_len,
                    "deflate decompression output allocation",
                )?;
                deflate::decompress_exact_into(data, out)?;
            } else {
                match expected_len {
                    Some(expected_len) => deflate::decompress_bounded_into(
                        data,
                        expected_len,
                        filter_output_limit(expected_len),
                        out,
                    )?,
                    None => deflate::decompress_with_hint_into(data, None, out)?,
                }
            }
        }
        FILTER_SHUFFLE => {
            let shuffle_element_size =
                shuffle_element_size(filter, element_size).ok_or_else(|| {
                    Error::InvalidFormat("shuffle filter element size is zero".into())
                })?;
            if shuffle::is_noop(data.len(), shuffle_element_size) {
                out.extend_from_slice(data);
            } else {
                out.resize(data.len(), 0);
                shuffle::unshuffle_into(data, shuffle_element_size, out)?;
            }
        }
        FILTER_FLETCHER32 => {
            out.extend_from_slice(fletcher32::verify_and_strip_view(data)?);
        }
        FILTER_NBIT => {
            if let Some(payload) = nbit::decompress_view_if_noop(data, &filter.client_data)? {
                out.extend_from_slice(payload);
            } else {
                nbit::decompress_into(data, &filter.client_data, out)?;
            }
        }
        FILTER_SCALEOFFSET => {
            scaleoffset::decompress_into(data, &filter.client_data, out)?;
        }
        FILTER_SZIP => {
            szip::decompress_into(
                data,
                &filter.client_data,
                expected_len.map(filter_output_limit),
                out,
            )?;
        }
        32001 => {
            *out = blosc::decompress(data)?;
        }
        // Third-party HDF5 LZ4 plugin filter. Intentional extension beyond the
        // original HDF5 library filter set.
        #[cfg(feature = "lz4")]
        32004 => {
            lz4::decompress_into(data, expected_len, out)?;
        }
        32000 => {
            lzf::decompress_filter_into(data, &filter.client_data, out)?;
        }
        // Third-party HDF5 Zstandard plugin filter. Intentional extension
        // beyond the original HDF5 library filter set.
        #[cfg(feature = "zstd")]
        32015 => {
            zstd::decompress_into(data, expected_len.map(filter_output_limit), out)?;
        }
        // Third-party Bitshuffle HDF5 filter. Intentional extension beyond
        // the original HDF5 library filter set.
        #[cfg(feature = "bitshuffle")]
        32008 => {
            bitshuffle::bshuf_h5_filter(
                &filter.client_data,
                data,
                expected_len.map(filter_output_limit),
                out,
            )?;
        }
        _ => {
            return Err(Error::Unsupported(format!(
                "filter {} not implemented",
                filter.id
            )));
        }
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

#[cfg(feature = "tracehash")]
fn usize_to_u64(value: usize, context: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u64")))
}

fn shuffle_element_size(filter: &FilterDesc, dataset_element_size: usize) -> Option<usize> {
    let Some(&encoded_size) = filter.client_data.first() else {
        return (dataset_element_size != 0).then_some(dataset_element_size);
    };
    if encoded_size == 0 {
        return None;
    }
    usize::try_from(encoded_size).ok()
}

fn deflate_exact_len_hint(
    pipeline: &FilterPipelineMessage,
    filter_mask: u32,
    current_index: usize,
    expected_len: Option<usize>,
) -> Option<usize> {
    let mut intermediate_len = expected_len?;
    if pipeline.filters[current_index].id != FILTER_DEFLATE {
        return None;
    }
    for (index, filter) in pipeline.filters[..current_index].iter().enumerate() {
        if filter_mask & (1u32 << index) != 0 {
            continue;
        }
        match filter.id {
            FILTER_SHUFFLE => {}
            FILTER_FLETCHER32 => {
                intermediate_len = intermediate_len.checked_add(size_of::<u32>())?;
            }
            _ => return None,
        }
    }
    Some(intermediate_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deflate followed (in reverse) by another filter gets no exact size
    /// hint; a zlib bomb must still be cut off near the chunk size.
    #[test]
    fn deflate_output_is_bounded_without_exact_hint() {
        let mut bomb = Vec::new();
        deflate::compress_into(&vec![0u8; 1 << 20], 9, &mut bomb).unwrap();
        let pipeline = FilterPipelineMessage {
            version: 2,
            filters: vec![
                FilterDesc {
                    id: FILTER_NBIT,
                    name: None,
                    flags: 0,
                    client_data: vec![5, 1, 0, 0, 1],
                },
                FilterDesc {
                    id: FILTER_DEFLATE,
                    name: None,
                    flags: 0,
                    client_data: vec![9],
                },
            ],
        };
        let err = apply_pipeline_reverse_with_mask_expected(&bomb, &pipeline, 1, 0, 1024)
            .expect_err("oversized deflate output should be rejected");
        assert!(
            err.to_string().contains("exceeds"),
            "unexpected error: {err}"
        );
    }

    /// Scale-offset sizes its output from cd_values; a huge element count
    /// must be rejected before allocating.
    #[test]
    fn scaleoffset_declared_output_is_bounded() {
        let pipeline = FilterPipelineMessage {
            version: 2,
            filters: vec![FilterDesc {
                id: FILTER_SCALEOFFSET,
                name: None,
                flags: 0,
                client_data: vec![2, 0, 1 << 26, 0, 8, 0, 0, 0],
            }],
        };
        let err = apply_pipeline_reverse_with_mask_expected(&[0u8; 21], &pipeline, 8, 0, 64)
            .expect_err("declared output far beyond the chunk should be rejected");
        assert!(
            err.to_string().contains("declares"),
            "unexpected error: {err}"
        );
    }

    fn deflate_pipeline() -> FilterPipelineMessage {
        FilterPipelineMessage {
            version: 2,
            filters: vec![FilterDesc {
                id: FILTER_DEFLATE,
                name: Some("deflate".into()),
                flags: 0,
                client_data: vec![4],
            }],
        }
    }

    fn unknown_pipeline(flags: u16) -> FilterPipelineMessage {
        FilterPipelineMessage {
            version: 2,
            filters: vec![FilterDesc {
                id: 32_099,
                name: Some("unknown".into()),
                flags,
                client_data: Vec::new(),
            }],
        }
    }

    fn shuffle_pipeline(element_size: u32) -> FilterPipelineMessage {
        FilterPipelineMessage {
            version: 2,
            filters: vec![FilterDesc {
                id: FILTER_SHUFFLE,
                name: Some("shuffle".into()),
                flags: 0,
                client_data: vec![element_size],
            }],
        }
    }

    fn nbit_noop_pipeline() -> FilterPipelineMessage {
        FilterPipelineMessage {
            version: 2,
            filters: vec![FilterDesc {
                id: FILTER_NBIT,
                name: Some("nbit".into()),
                flags: 0,
                client_data: vec![5, 1, 0, 0, 1],
            }],
        }
    }

    fn deflate_compress(data: &[u8], level: u32) -> Vec<u8> {
        let mut out = Vec::new();
        deflate::compress_into(data, level, &mut out).unwrap();
        out
    }

    #[test]
    fn no_filter_reverse_borrows_input_internally() {
        let pipeline = FilterPipelineMessage {
            version: 2,
            filters: Vec::new(),
        };
        let out = apply_pipeline_reverse_with_mask_and_expected_cow(b"abcd", &pipeline, 1, 0, None)
            .unwrap();
        assert!(matches!(out, Cow::Borrowed(b"abcd")));
    }

    #[test]
    fn fully_masked_reverse_borrows_input_internally() {
        let out = apply_pipeline_reverse_with_mask_and_expected_cow(
            b"abcd",
            &unknown_pipeline(1),
            1,
            0b1,
            Some(4),
        )
        .unwrap();
        assert!(matches!(out, Cow::Borrowed(b"abcd")));
    }

    #[test]
    fn shuffle_noop_reverse_borrows_input_internally() {
        let out = apply_pipeline_reverse_with_mask_and_expected_cow(
            b"abcd",
            &shuffle_pipeline(4),
            1,
            0,
            Some(4),
        )
        .unwrap();
        assert!(matches!(out, Cow::Borrowed(b"abcd")));
    }

    #[test]
    fn nbit_noop_reverse_borrows_input_internally() {
        let out = apply_pipeline_reverse_with_mask_and_expected_cow(
            b"abcd",
            &nbit_noop_pipeline(),
            1,
            0,
            Some(4),
        )
        .unwrap();
        assert!(matches!(out, Cow::Borrowed(b"abcd")));
    }

    #[test]
    fn expected_length_accepts_exact_filter_output() {
        let compressed = deflate_compress(b"abcd", 4);
        let out =
            apply_pipeline_reverse_with_mask_expected(&compressed, &deflate_pipeline(), 1, 0, 4)
                .unwrap();
        assert_eq!(out, b"abcd");
    }

    #[test]
    fn deflate_expected_length_includes_active_fletcher32_checksums() {
        let data = b"abcdefgh";
        let checksum = FilterDesc {
            id: FILTER_FLETCHER32,
            name: Some("fletcher32".into()),
            flags: 0,
            client_data: Vec::new(),
        };
        let mut pipeline = shuffle_pipeline(2);
        pipeline.filters.push(checksum.clone());
        pipeline.filters.push(checksum);
        pipeline.filters.extend(deflate_pipeline().filters);

        for filter_mask in [0, 0b010, 0b100, 0b110] {
            let mut stored = vec![0; data.len()];
            shuffle::shuffle_into(data, 2, &mut stored).unwrap();
            for index in 1..=2 {
                if filter_mask & (1 << index) == 0 {
                    fletcher32::append_checksum_in_place(&mut stored).unwrap();
                }
            }
            let stored = deflate_compress(&stored, 4);

            let read = apply_pipeline_reverse_with_mask_expected(
                &stored,
                &pipeline,
                2,
                filter_mask,
                data.len(),
            )
            .unwrap();
            assert_eq!(read, data);

            let mut read_into = Vec::new();
            apply_pipeline_reverse_with_mask_expected_into(
                &stored,
                &pipeline,
                2,
                filter_mask,
                data.len(),
                &mut read_into,
            )
            .unwrap();
            assert_eq!(read_into, data);
        }
    }

    #[test]
    fn expected_length_rejects_filter_output_mismatch() {
        let compressed = deflate_compress(b"abcd", 4);
        let err =
            apply_pipeline_reverse_with_mask_expected(&compressed, &deflate_pipeline(), 1, 0, 3)
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("filter pipeline output length mismatch")
                || err
                    .to_string()
                    .contains("deflate decompression produced more bytes than expected"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn expected_length_allocation_failure_returns_error() {
        let compressed = deflate_compress(b"abcd", 4);
        let err = apply_pipeline_reverse_with_mask_expected(
            &compressed,
            &deflate_pipeline(),
            1,
            0,
            usize::MAX,
        )
        .unwrap_err();
        // Rejected before any allocation: 12 compressed bytes can't expand
        // to usize::MAX.
        assert!(
            err.to_string().contains("cannot decode to"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn expected_length_allocation_failure_preserves_caller_output() {
        let compressed = deflate_compress(b"abcd", 4);
        let mut out = b"stale".to_vec();
        let err = apply_pipeline_reverse_with_mask_expected_into(
            &compressed,
            &deflate_pipeline(),
            1,
            0,
            usize::MAX,
            &mut out,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("deflate decompression output allocation failed"),
            "unexpected error: {err}"
        );
        assert_eq!(out, b"stale");
    }

    #[test]
    fn reverse_pipeline_into_preserves_output_on_validation_errors() {
        let pipeline = deflate_pipeline();
        let compressed = deflate_compress(b"abcd", 4);
        let mut out = b"stale".to_vec();

        let err = apply_pipeline_reverse_with_mask_expected_into(
            &compressed,
            &pipeline,
            1,
            0,
            3,
            &mut out,
        )
        .expect_err("expected-length mismatch should fail");
        assert!(
            err.to_string()
                .contains("filter pipeline output length mismatch")
                || err
                    .to_string()
                    .contains("deflate decompression produced more bytes than expected"),
            "unexpected error: {err}"
        );
        assert_eq!(out, b"stale");

        let err = apply_pipeline_reverse_with_mask_into(b"abcd", &pipeline, 1, 0b10, &mut out)
            .expect_err("filter mask outside pipeline should fail");
        assert!(err.to_string().contains("filter mask"));
        assert_eq!(out, b"stale");

        let err =
            apply_pipeline_reverse_with_mask_into(b"abcd", &shuffle_pipeline(0), 4, 0, &mut out)
                .expect_err("invalid shuffle client data should fail");
        assert!(err
            .to_string()
            .contains("shuffle filter element size is zero"));
        assert_eq!(out, b"stale");
    }

    #[test]
    fn masked_unknown_optional_filter_is_skipped() {
        let out = apply_pipeline_reverse_with_mask(b"abcd", &unknown_pipeline(1), 1, 0b1).unwrap();
        assert_eq!(out, b"abcd");
    }

    #[test]
    fn unmasked_unknown_optional_filter_fails() {
        let err =
            apply_pipeline_reverse_with_mask(b"abcd", &unknown_pipeline(1), 1, 0).unwrap_err();
        assert!(
            err.to_string().contains("filter 32099 not implemented"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn unmasked_unknown_required_filter_fails() {
        let err =
            apply_pipeline_reverse_with_mask(b"abcd", &unknown_pipeline(0), 1, 0).unwrap_err();
        assert!(
            err.to_string().contains("filter 32099 not implemented"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn shuffle_uses_filter_client_element_size() {
        let data = [1u8, 5, 2, 6, 3, 7, 4, 8];
        let out = apply_pipeline_reverse_with_mask(&data, &shuffle_pipeline(4), 1, 0).unwrap();
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn multi_filter_reverse_into_reuses_caller_output() {
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut shuffled = vec![0; data.len()];
        shuffle::shuffle_into(&data, 4, &mut shuffled).unwrap();
        let mut encoded = Vec::new();
        fletcher32::append_checksum_into(&shuffled, &mut encoded).unwrap();

        let pipeline = FilterPipelineMessage {
            version: 2,
            filters: vec![
                FilterDesc {
                    id: FILTER_SHUFFLE,
                    name: Some("shuffle".into()),
                    flags: 0,
                    client_data: vec![4],
                },
                FilterDesc {
                    id: FILTER_FLETCHER32,
                    name: Some("fletcher32".into()),
                    flags: 0,
                    client_data: Vec::new(),
                },
            ],
        };
        let mut out = Vec::with_capacity(data.len());
        apply_pipeline_reverse_with_mask_expected_into(
            &encoded,
            &pipeline,
            1,
            0,
            data.len(),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn shuffle_rejects_zero_client_element_size() {
        let err = apply_pipeline_reverse_with_mask(b"abcd", &shuffle_pipeline(0), 4, 0)
            .expect_err("zero-sized shuffle parameter should fail");
        assert!(err
            .to_string()
            .contains("shuffle filter element size is zero"));
    }
}
