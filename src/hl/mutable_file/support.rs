use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::checksum::checksum_metadata;
use crate::format::chunk_grid::ChunkGrid;
use crate::format::object_header::ObjectHeaderMessageLocation;
use crate::format::superblock::Superblock;
use crate::hl::file::{FileInner, FileIntent};
use crate::io::reader::HdfReader;

use super::MutableFile;

impl MutableFile {
    pub(super) fn physical_addr(&self, logical_addr: u64, context: &str) -> Result<u64> {
        self.superblock
            .base_addr
            .checked_add(logical_addr)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} address overflow")))
    }

    pub(super) fn logical_addr_from_physical(
        &self,
        physical_addr: u64,
        context: &str,
    ) -> Result<u64> {
        physical_addr
            .checked_sub(self.superblock.base_addr)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} is before HDF5 base address")))
    }

    /// Recompute and rewrite the v2 OH checksum.
    pub(super) fn rewrite_oh_checksum(&mut self, oh_start: u64, check_len: usize) -> Result<()> {
        let mut guard = self.inner.lock();
        guard.reader.seek(oh_start)?;
        let mut oh_data = vec![0u8; check_len];
        guard.reader.read_bytes_into(&mut oh_data)?;
        drop(guard);

        let checksum = checksum_metadata(&oh_data);

        let check_len_u64 = Self::usize_to_u64(check_len, "object-header checksum length")?;
        let checksum_pos = oh_start
            .checked_add(check_len_u64)
            .ok_or_else(|| Error::InvalidFormat("object-header checksum offset overflow".into()))?;
        let checksum_pos = self.physical_addr(checksum_pos, "object-header checksum")?;
        self.write_handle.seek(SeekFrom::Start(checksum_pos))?;
        self.write_handle.write_all(&checksum.to_le_bytes())?;

        Ok(())
    }

    pub(super) fn encoded_object_header_nil_size(
        message: &ObjectHeaderMessageLocation,
        data_len: usize,
    ) -> Result<u16> {
        Self::usize_to_u16(
            data_len + message.trailing_gap,
            "null object-header message size",
        )
    }

    pub(super) fn remove_object_header_message(
        &mut self,
        message: &ObjectHeaderMessageLocation,
        null_len: u16,
    ) -> Result<()> {
        let Some((chunk_start, check_len)) = message.checksum else {
            let pos = self.physical_addr(message.type_offset, "object-header message")?;
            // Version 1 has a two-byte type and an eight-byte message header.
            let mut null_message = vec![0; 8 + usize::from(null_len)];
            null_message[2..4].copy_from_slice(&null_len.to_le_bytes());
            self.write_handle.seek(SeekFrom::Start(pos))?;
            self.write_handle.write_all(&null_message)?;
            return Ok(());
        };
        let pos = self.physical_addr(chunk_start, "object-header chunk")?;
        let mut header = vec![0; check_len];
        {
            let mut guard = self.inner.lock();
            guard.reader.seek(chunk_start)?;
            guard.reader.read_bytes_into(&mut header)?;
        }
        let start = usize::try_from(message.type_offset - chunk_start).map_err(|_| {
            Error::InvalidFormat("object-header message offset exceeds usize".into())
        })?;
        let data_start = usize::try_from(message.data_offset - chunk_start)
            .map_err(|_| Error::InvalidFormat("object-header data offset exceeds usize".into()))?;

        // Stock HDF5 disallows a trailing gap in a chunk with any NIL message.
        // Shift later messages just far enough for the new NIL to cover the gap.
        let messages_end = header.len() - message.trailing_gap;
        let null_end = data_start + usize::from(null_len);
        header.copy_within(null_end - message.trailing_gap..messages_end, null_end);
        header[start..null_end].fill(0);
        header[start + 1..start + 3].copy_from_slice(&null_len.to_le_bytes());

        header.extend_from_slice(&checksum_metadata(&header).to_le_bytes());
        self.write_handle.seek(SeekFrom::Start(pos))?;
        self.write_handle.write_all(&header)?;
        Ok(())
    }

    /// Run a multi-step mutation so that, if it fails, the file and this
    /// handle are left as they were before it began. Nested calls join the
    /// outer scope.
    pub(super) fn with_rollback<T>(
        &mut self,
        steps: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if self.write_handle.journaling() {
            return steps(self);
        }
        let superblock = self.superblock.clone();
        self.write_handle.begin()?;
        match steps(self) {
            Ok(value) => {
                self.write_handle.commit();
                Ok(value)
            }
            Err(err) => {
                self.write_handle.rollback()?;
                self.superblock = superblock;
                self.reopen_reader()?;
                Err(err)
            }
        }
    }

    /// Reopen the read handle to pick up file changes.
    pub(super) fn reopen_reader(&mut self) -> Result<()> {
        let read_file = fs::File::open(&self.path)?;
        let mut reader = HdfReader::new(BufReader::new(read_file));
        reader.set_write_intent(true);
        let superblock = Superblock::read(&mut reader)?;
        self.superblock = superblock.clone();
        let mut inner = self.inner.lock();
        let origins = inner.origins.clone();
        let open_guard = inner.open_guard.take();
        *inner = FileInner {
            reader,
            superblock,
            path: Some(self.path.clone()),
            origins,
            intent: FileIntent::ReadWrite,
            access_plist: inner.access_plist.clone(),
            dset_no_attrs_hint: false,
            open_objects: HashMap::new(),
            next_object_id: 1,
            open_guard,
        };
        Ok(())
    }

    pub(super) fn array_chunk_index(
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
    ) -> Result<usize> {
        Self::array_chunk_grid(info, chunk_dims)?.index(chunk_coords)
    }

    pub(super) fn array_chunk_grid(
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
    ) -> Result<ChunkGrid> {
        let max_dims = info
            .dataspace
            .max_dims
            .as_deref()
            .unwrap_or(&info.dataspace.dims);
        ChunkGrid::new(max_dims, chunk_dims)
    }

    pub(super) fn array_chunk_entry_format(
        &self,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
    ) -> Result<(bool, usize)> {
        let filtered = info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty());
        if !filtered {
            return Ok((false, 0));
        }
        let element_size = Self::u64_to_usize(u64::from(info.datatype.size), "datatype size")?;
        let chunk_bytes = Self::expected_chunk_len(chunk_dims, element_size)?;
        Ok((
            true,
            Self::filtered_chunk_size_len(
                info.layout.version,
                chunk_bytes,
                self.superblock.sizeof_size,
            ),
        ))
    }

    pub(super) fn clear_array_chunk_slots(
        &mut self,
        regions: BTreeMap<(u64, usize), Vec<u64>>,
        element_size: usize,
    ) -> Result<()> {
        if regions.is_empty() {
            return Ok(());
        }
        let address_width = usize::from(self.superblock.sizeof_addr);
        let mut undefined_address = [0; 8];
        let undefined_address = Self::undefined_addr_bytes_into(
            &mut undefined_address,
            address_width,
            "cleared array chunk address",
        )?;
        if element_size < address_width {
            return Err(Error::InvalidFormat(
                "array chunk entry is shorter than its address".into(),
            ));
        }

        self.write_handle.flush()?;
        let mut input = fs::File::open(&self.path)?;
        let mut updates = Vec::with_capacity(regions.len());
        for ((start, payload_size), elements) in regions {
            let physical = self.physical_addr(start, "array chunk index block")?;
            let len = payload_size.checked_add(4).ok_or_else(|| {
                Error::InvalidFormat("array chunk index block length overflow".into())
            })?;
            let mut image = vec![0; len];
            input.seek(SeekFrom::Start(physical))?;
            input.read_exact(&mut image)?;
            let (payload, checksum) = image.split_at_mut(payload_size);
            for element in elements {
                let offset = element.checked_sub(start).ok_or_else(|| {
                    Error::InvalidFormat("array chunk entry precedes its block".into())
                })?;
                let offset = Self::u64_to_usize(offset, "array chunk entry offset")?;
                let end = offset
                    .checked_add(element_size)
                    .ok_or_else(|| Error::InvalidFormat("array chunk entry end overflow".into()))?;
                let entry = payload.get_mut(offset..end).ok_or_else(|| {
                    Error::InvalidFormat("array chunk entry exceeds its block".into())
                })?;
                let (address, fields) = entry.split_at_mut(address_width);
                address.copy_from_slice(undefined_address);
                fields.fill(0);
            }
            checksum.copy_from_slice(&checksum_metadata(payload).to_le_bytes());
            updates.push((physical, image));
        }

        for (physical, image) in updates {
            self.write_handle.seek(SeekFrom::Start(physical))?;
            self.write_handle.write_all(&image)?;
        }
        Ok(())
    }

    pub(super) fn filtered_chunk_size_len(
        layout_version: u8,
        unfiltered_chunk_bytes: usize,
        sizeof_size: u8,
    ) -> usize {
        if layout_version > 4 {
            return usize::from(sizeof_size);
        }
        let bits = if unfiltered_chunk_bytes == 0 {
            0
        } else {
            usize::try_from(usize::BITS - unfiltered_chunk_bytes.leading_zeros())
                .unwrap_or(usize::MAX)
        };
        ((bits + 15) / 8).clamp(2, 8)
    }

    pub(super) fn write_uint_le(&mut self, value: u64, size: usize) -> Result<()> {
        let mut bytes = [0u8; 8];
        let bytes = Self::encode_uint_le_into(value, &mut bytes, size, "mutable metadata integer")?;
        self.write_handle.write_all(bytes)?;
        Ok(())
    }

    pub(super) fn encode_uint_le_into<'a>(
        value: u64,
        out: &'a mut [u8],
        size: usize,
        context: &str,
    ) -> Result<&'a [u8]> {
        Self::validate_uint_le(value, size, context)?;
        if out.len() < size {
            return Err(Error::InvalidFormat(format!(
                "{context} output buffer is too small"
            )));
        }
        out[..size].copy_from_slice(&value.to_le_bytes()[..size]);
        Ok(&out[..size])
    }

    fn validate_uint_le(value: u64, size: usize, context: &str) -> Result<()> {
        if !(1..=8).contains(&size) {
            return Err(Error::InvalidFormat(format!(
                "{context} integer width is invalid"
            )));
        }
        if size < 8 {
            let bits = size
                .checked_mul(8)
                .ok_or_else(|| Error::InvalidFormat(format!("{context} integer width overflow")))?;
            if value >= (1u64 << bits) {
                return Err(Error::InvalidFormat(format!(
                    "{context} value does not fit in {size} bytes"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn undefined_addr_bytes_into<'a>(
        out: &'a mut [u8],
        size: usize,
        context: &str,
    ) -> Result<&'a [u8]> {
        Self::validate_addr_size(size, context)?;
        if out.len() < size {
            return Err(Error::InvalidFormat(format!(
                "{context} output buffer is too small"
            )));
        }
        out[..size].fill(0xff);
        Ok(&out[..size])
    }

    fn validate_addr_size(size: usize, context: &str) -> Result<()> {
        if !(1..=8).contains(&size) {
            return Err(Error::InvalidFormat(format!(
                "{context} address width is invalid"
            )));
        }
        Ok(())
    }

    pub(super) fn usize_to_u16(value: usize, context: &str) -> Result<u16> {
        u16::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u16")))
    }

    pub(super) fn usize_to_u32(value: usize, context: &str) -> Result<u32> {
        u32::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u32")))
    }

    pub(super) fn usize_to_u64(value: usize, context: &str) -> Result<u64> {
        u64::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u64")))
    }

    pub(super) fn u64_to_usize(value: u64, context: &str) -> Result<usize> {
        usize::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds usize")))
    }

    pub(super) fn u64_to_u32(value: u64, context: &str) -> Result<u32> {
        u32::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u32")))
    }

    pub(super) fn read_fresh_bytes_into(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        let mut file = fs::File::open(&self.path)?;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(out)?;
        Ok(())
    }

    fn write_zeros(&mut self, mut size: usize) -> Result<()> {
        const ZERO_BLOCK: [u8; 8192] = [0; 8192];
        while size > 0 {
            let chunk = size.min(ZERO_BLOCK.len());
            self.write_handle.write_all(&ZERO_BLOCK[..chunk])?;
            size -= chunk;
        }
        Ok(())
    }

    pub(super) fn append_aligned_zeros(&mut self, size: usize, align: u64) -> Result<u64> {
        if align == 0 {
            return Err(Error::InvalidFormat("alignment cannot be zero".into()));
        }
        let mut pos = self.write_handle.seek(SeekFrom::End(0))?;
        let padding = (align - (pos % align)) % align;
        if padding != 0 {
            let padding = usize::try_from(padding)
                .map_err(|_| Error::InvalidFormat("alignment padding overflow".into()))?;
            self.write_zeros(padding)?;
            let padding_u64 = Self::usize_to_u64(padding, "alignment padding")?;
            pos = pos
                .checked_add(padding_u64)
                .ok_or_else(|| Error::InvalidFormat("aligned append offset overflow".into()))?;
        }
        self.write_zeros(size)?;
        Ok(pos)
    }

    pub(super) fn rewrite_superblock_eof(&mut self) -> Result<()> {
        // The superblock stores the physical end-of-address marker. Object
        // addresses elsewhere in the file remain relative to the base.
        let eof_addr = self.write_handle.seek(SeekFrom::End(0))?;
        if self.superblock.version >= 2 {
            let sb = crate::format::superblock::Superblock {
                eof_addr,
                ..self.superblock.clone()
            };
            let mut sb_bytes = Vec::new();
            sb.write_v2(&mut sb_bytes)?;
            self.write_handle
                .seek(SeekFrom::Start(self.superblock.base_addr))?;
            self.write_handle.write_all(&sb_bytes)?;
            self.superblock = sb;
            return Ok(());
        }

        let mut addr_start = 8usize
            .checked_add(1)
            .and_then(|value| value.checked_add(4))
            .and_then(|value| value.checked_add(2))
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(4))
            .and_then(|value| value.checked_add(4))
            .ok_or_else(|| Error::InvalidFormat("superblock EOF field offset overflow".into()))?;
        if self.superblock.version > 0 {
            addr_start = addr_start
                .checked_add(2)
                .and_then(|value| {
                    if self.superblock.version == 1 {
                        value.checked_add(2)
                    } else {
                        Some(value)
                    }
                })
                .ok_or_else(|| {
                    Error::InvalidFormat("superblock EOF field offset overflow".into())
                })?;
        }
        let eof_offset = addr_start
            .checked_add(
                2usize
                    .checked_mul(usize::from(self.superblock.sizeof_addr))
                    .ok_or_else(|| {
                        Error::InvalidFormat("superblock EOF field offset overflow".into())
                    })?,
            )
            .ok_or_else(|| Error::InvalidFormat("superblock EOF field offset overflow".into()))?;
        let mut bytes = [0u8; 8];
        let bytes = Self::encode_uint_le_into(
            eof_addr,
            &mut bytes,
            usize::from(self.superblock.sizeof_addr),
            "superblock EOF address",
        )?;
        let eof_pos = self
            .superblock
            .base_addr
            .checked_add(Self::usize_to_u64(
                eof_offset,
                "superblock EOF field offset",
            )?)
            .ok_or_else(|| Error::InvalidFormat("superblock EOF field position overflow".into()))?;
        self.write_handle.seek(SeekFrom::Start(eof_pos))?;
        self.write_handle.write_all(bytes)?;
        self.superblock.eof_addr = eof_addr;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_offset_addition_rejects_overflow() {
        let max_usize_as_u64 =
            u64::try_from(usize::MAX).expect("usize::MAX should fit in u64 on supported targets");
        let err = u64::MAX
            .checked_add(max_usize_as_u64)
            .ok_or_else(|| Error::InvalidFormat("object-header checksum offset overflow".into()))
            .unwrap_err();
        assert!(err.to_string().contains("checksum offset overflow"));
    }

    #[test]
    fn append_aligned_zeros_rejects_zero_alignment() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zero_alignment.h5");
        {
            let mut file = crate::WritableFile::create(&path).unwrap();
            file.flush().unwrap();
        }

        let mut file = MutableFile::open_rw(&path).unwrap();
        let err = file.append_aligned_zeros(1, 0).unwrap_err();
        assert!(
            err.to_string().contains("alignment cannot be zero"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn mutable_file_integer_helpers_reject_narrowing() {
        assert!(MutableFile::usize_to_u16(usize::from(u16::MAX) + 1, "record count").is_err());
        if let Ok(value) = usize::try_from(u64::from(u32::MAX) + 1) {
            assert!(MutableFile::usize_to_u32(value, "element size").is_err());
        }
        assert!(MutableFile::u64_to_u32(u64::from(u32::MAX) + 1, "chunk size").is_err());
        let mut out = [0u8; 8];
        assert!(MutableFile::encode_uint_le_into(256, &mut out, 1, "test integer").is_err());
        assert!(MutableFile::encode_uint_le_into(0, &mut out, 9, "test integer").is_err());
        assert_eq!(
            MutableFile::encode_uint_le_into(0x1234, &mut out, 2, "test integer").unwrap(),
            &[0x34, 0x12]
        );
        assert!(MutableFile::encode_uint_le_into(1, &mut out[..0], 1, "test integer").is_err());
        assert_eq!(
            MutableFile::undefined_addr_bytes_into(&mut out, 2, "test address").unwrap(),
            &[0xff, 0xff]
        );
        assert!(MutableFile::undefined_addr_bytes_into(&mut out[..1], 2, "test address").is_err());
    }
}
