use std::borrow::Cow;
use std::io::{Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::chunk_grid::DONT_FILTER_PARTIAL_BOUND_CHUNKS;
use crate::format::object_header::MSG_LAYOUT;
use crate::hl::dataset::{Dataset, DatasetInfo};
use crate::io::reader::{is_undef_addr, UNDEF_ADDR};

use super::chunk_fill::ALLOC_TIME_EARLY;
use super::MutableFile;

impl MutableFile {
    pub(super) fn resize_single_chunk(
        &mut self,
        dataset_addr: u64,
        info: &DatasetInfo,
        new_dims: &[u64],
    ) -> Result<bool> {
        let chunk_addr = info
            .layout
            .chunk_index_addr
            .ok_or_else(|| Error::InvalidFormat("single chunk has no layout address".into()))?;
        let chunk_dims = Self::chunk_data_dims(info)?;
        let old_dims = &info.dataspace.dims;
        // Native HDF5 can retain the address of a freed single chunk in the
        // layout message after shrinking to an empty extent.
        let old_payload =
            (!old_dims.contains(&0) && !is_undef_addr(chunk_addr)).then_some(chunk_addr);
        let new_empty = new_dims.contains(&0);
        let allocate = old_payload.is_none()
            && !new_empty
            && info
                .fill_value
                .as_ref()
                .is_some_and(|fill| fill.alloc_time == ALLOC_TIME_EARLY);
        if old_payload.is_none() && !allocate && is_undef_addr(chunk_addr) {
            return Ok(false);
        }
        let shrinks = old_dims.iter().zip(new_dims).any(|(old, new)| old > new);
        let skip_partial_filters =
            info.layout.chunk_flags.unwrap_or(0) & DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0;
        let skips_filters = |dims: &[u64]| {
            skip_partial_filters && chunk_dims.iter().zip(dims).any(|(chunk, dim)| chunk > dim)
        };
        let new_skips_filters = skips_filters(new_dims);
        let has_filters = info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty());
        if old_payload.is_some()
            && !shrinks
            && (!has_filters || skips_filters(old_dims) == new_skips_filters)
        {
            return Ok(false);
        }

        let message = self.find_message_in_oh(dataset_addr, MSG_LAYOUT)?;
        let mut layout = vec![0; message.msg_data_len];
        {
            let mut guard = self.inner.lock();
            guard.reader.seek(message.msg_data_offset)?;
            guard.reader.read_bytes_into(&mut layout)?;
        }
        let [4, 2, _, rank, width, ..] = layout.as_slice() else {
            return Err(Error::InvalidFormat("invalid single-chunk layout".into()));
        };
        let index_type_at = 5 + usize::from(*rank) * usize::from(*width);
        if layout.get(index_type_at) != Some(&1) {
            return Err(Error::InvalidFormat(
                "invalid single-chunk index type".into(),
            ));
        }
        let metadata_at = index_type_at + 1;
        let size_width = usize::from(self.superblock.sizeof_size);
        let address_width = usize::from(self.superblock.sizeof_addr);
        let size_and_mask_width = if info.layout.single_chunk_filtered_size.is_some() {
            size_width + 4
        } else {
            0
        };
        let address_at = metadata_at + size_and_mask_width;
        let metadata_end = address_at + address_width;
        if metadata_end > layout.len() {
            return Err(Error::InvalidFormat("truncated single-chunk layout".into()));
        }
        let layout_offset = self.physical_addr(message.msg_data_offset, "single-chunk layout")?;

        let mut fill_heaps = Vec::new();
        let updated_addr = if new_empty || (old_payload.is_none() && !allocate) {
            layout[metadata_at..address_at].fill(0);
            UNDEF_ADDR
        } else {
            let retained = if shrinks && old_payload.is_some() {
                let retained = chunk_dims
                    .iter()
                    .zip(new_dims)
                    .map(|(&chunk_dim, &new_dim)| {
                        Self::u64_to_usize(chunk_dim.min(new_dim), "retained dimension")
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(retained)
            } else {
                None
            };
            let bytes = self.encode_resized_single_chunk_payload(
                info,
                old_payload,
                retained.as_deref(),
                new_skips_filters,
                &mut fill_heaps,
            )?;
            let chunk_size = Self::usize_to_u64(bytes.len(), "stored single-chunk size")?;
            if size_and_mask_width != 0 {
                Self::encode_uint_le_into(
                    chunk_size,
                    &mut layout[metadata_at..],
                    size_width,
                    "filtered single-chunk size",
                )?;
                layout[metadata_at + size_width..address_at].fill(0);
            }
            self.append_chunk_storage(&bytes, &fill_heaps, chunk_size)?
        };
        let address = &mut layout[address_at..metadata_end];
        if is_undef_addr(updated_addr) {
            Self::undefined_addr_bytes_into(address, address_width, "single-chunk address")?;
        } else {
            Self::encode_uint_le_into(
                updated_addr,
                address,
                address_width,
                "single-chunk address",
            )?;
        }
        self.write_handle.seek(SeekFrom::Start(layout_offset))?;
        self.write_handle.write_all(&layout)?;
        if let Some((header_addr, header_len)) = message.v2_checksum {
            self.rewrite_oh_checksum(header_addr, header_len)?;
        }
        Ok(true)
    }

    fn encode_resized_single_chunk_payload(
        &mut self,
        info: &DatasetInfo,
        chunk_addr: Option<u64>,
        retained: Option<&[usize]>,
        skip_filters: bool,
        fill_heaps: &mut Vec<u8>,
    ) -> Result<Vec<u8>> {
        let chunk_dims = Self::chunk_data_dims(info)?;
        let chunk_bytes = Self::chunk_unfiltered_byte_len(info, chunk_dims)?;
        let element_size = Self::u64_to_usize(u64::from(info.datatype.size), "datatype size")?;
        if chunk_bytes == 0 || element_size == 0 {
            return Err(Error::InvalidFormat(
                "single chunk has zero byte size".into(),
            ));
        }
        let mut chunk = if let Some(chunk_addr) = chunk_addr {
            let mut guard = self.inner.lock();
            Dataset::read_single_chunk_payload(
                &mut guard.reader,
                info,
                chunk_addr,
                chunk_bytes,
                element_size,
            )?
        } else {
            let mut chunk = Vec::new();
            chunk.try_reserve_exact(chunk_bytes).map_err(|err| {
                Error::InvalidFormat(format!("single-chunk allocation failed: {err}"))
            })?;
            chunk.resize(chunk_bytes, 0);
            chunk
        };
        let fill = if retained.is_some() {
            Some(self.prepare_resize_chunk_fill(info, element_size)?)
        } else if chunk_addr.is_none() {
            self.prepare_early_storage_fill(info, element_size)?
        } else {
            None
        };
        if let Some(fill) = fill {
            let chunk_dims = chunk_dims
                .iter()
                .map(|&dim| Self::u64_to_usize(dim, "chunk dimension"))
                .collect::<Result<Vec<_>>>()?;
            let empty = vec![0; chunk_dims.len()];
            *fill_heaps = self.stage_resize_chunk_fill(
                &mut chunk,
                &chunk_dims,
                retained.unwrap_or(&empty),
                &fill,
            )?;
        }
        if skip_filters {
            return Ok(chunk);
        }
        let encoded = Self::encode_chunk_write_data(info, &chunk, element_size)?;
        Ok(match encoded {
            Cow::Borrowed(_) => chunk,
            Cow::Owned(bytes) => bytes,
        })
    }
}
