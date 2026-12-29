use std::collections::BTreeMap;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::checksum::checksum_metadata;
use crate::format::extensible_array::hdr::read_header_core as read_extensible_array_header_core;
use crate::format::extensible_array::hdr::MAX_EXTENSIBLE_ARRAY_ELEMENTS;
use crate::format::extensible_array::{bit_is_set, page_init_bit_stride};
use crate::format::object_header::MSG_LAYOUT;
use crate::io::reader::{is_undef_addr, HdfReader};

use super::chunk_implicit::NewIndexChunks;
use super::MutableFile;

#[derive(Debug, Clone)]
pub(super) struct MutableExtensibleArrayHeader {
    pub(super) class_id: u8,
    pub(super) raw_element_size: usize,
    pub(super) index_block_elements: u8,
    pub(super) data_block_min_elements: usize,
    pub(super) max_data_block_page_elements: usize,
    pub(super) max_index_set: u64,
    pub(super) realized_elements: u64,
    pub(super) index_block_addr: u64,
    pub(super) array_offset_size: u8,
    pub(super) index_block_super_blocks: usize,
    pub(super) index_block_data_block_addrs: usize,
    pub(super) index_block_super_block_addrs: usize,
    pub(super) super_block_info: Vec<MutableExtensibleArraySuperBlockInfo>,
    pub(super) derived_super_block_count: usize,
    pub(super) super_block_count: u64,
    pub(super) super_block_size: u64,
    pub(super) data_block_count: u64,
    pub(super) data_block_size: u64,
    pub(super) checksum_pos: u64,
    pub(super) super_block_count_pos: u64,
    pub(super) super_block_size_pos: u64,
    pub(super) data_block_count_pos: u64,
    pub(super) data_block_size_pos: u64,
    pub(super) max_index_set_pos: u64,
    pub(super) realized_elements_pos: u64,
}

#[derive(Debug, Clone)]
pub(super) struct MutableExtensibleArraySuperBlockInfo {
    pub(super) data_blocks: usize,
    pub(super) data_block_elements: usize,
    pub(super) start_index: u64,
    pub(super) start_data_block: u64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ExtensibleArrayChunkWrite {
    pub(super) element_index: usize,
    pub(super) filtered: bool,
    pub(super) chunk_size_len: usize,
}

pub(super) struct NewExtensibleArrayChunkIndex {
    seed: Vec<u8>,
    header_len: usize,
    layout_addr_position: u64,
    layout_checksum: Option<(u64, usize)>,
    chunk_size_width: usize,
}

struct ExtensibleArrayDataBlockElement {
    data_block_addr: u64,
    data_block_elements: usize,
    element_in_block: usize,
    page_index: Option<usize>,
}

/// Allocates chunk-index blocks after the current end of the file being
/// modified and writes them in place.
struct AppendIndexSink<'a> {
    file: &'a mut MutableFile,
    /// Physical position of the next allocation.
    next: u64,
}

impl crate::engine::writer::ChunkIndexSink for AppendIndexSink<'_> {
    fn allocate(&mut self, size: u64, align: u64) -> Result<u64> {
        let align = align.max(1);
        let start = self
            .next
            .checked_add((align - self.next % align) % align)
            .ok_or_else(|| Error::InvalidFormat("chunk index allocation overflows".into()))?;
        self.next = start
            .checked_add(size)
            .ok_or_else(|| Error::InvalidFormat("chunk index allocation overflows".into()))?;
        self.file
            .logical_addr_from_physical(start, "extensible-array block address")
    }

    fn write_at(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        let physical = self.file.physical_addr(addr, "extensible-array block")?;
        self.file.write_handle.seek(SeekFrom::Start(physical))?;
        self.file.write_handle.write_all(data).map_err(Into::into)
    }
}

impl MutableFile {
    /// Write a chunk the in-place extensible-array update cannot place
    /// (sparse regions whose blocks or pages were never created): read
    /// every element, add this one, and write a complete new array after
    /// the end of the file with the block layout libhdf5 would have built
    /// (H5EA__lookup_elmt), then point the layout message at it. The old
    /// array's blocks are left as unreachable space. Only arrays with
    /// libhdf5's fixed chunk-index parameters (H5D__chunk_construct) are
    /// rebuilt, since the encoder writes exactly those.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rebuild_extensible_array_with_chunk(
        &mut self,
        dataset_addr: u64,
        index_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_data: &[u8],
        fill_heaps: &[u8],
    ) -> Result<()> {
        let (filtered, chunk_size_len) = self.array_chunk_entry_format(info, chunk_dims)?;
        let slot = Self::array_chunk_index(info, chunk_coords, chunk_dims)?;
        let mut elements = Vec::new();
        {
            let mut guard = self.inner.lock();
            let parsed = read_extensible_array_header_core(&mut guard.reader, index_addr)?;
            if parsed.index_block_elements != 4
                || parsed.data_block_min_elements != 16
                || parsed.data_block_page_elements != 1024
                || parsed.index_block_super_blocks != 4
                || parsed.derived_super_block_count != 29
            {
                return Err(Error::Unsupported(
                    "write_chunk can rebuild only extensible arrays with libhdf5's chunk-index \
                     parameters"
                        .into(),
                ));
            }
            crate::format::extensible_array::read_extensible_array_chunks_into(
                &mut guard.reader,
                index_addr,
                filtered,
                chunk_size_len,
                &mut elements,
            )?;
        }
        if Self::usize_to_u64(slot, "extensible-array element index")? >> 32 != 0 {
            return Err(Error::Unsupported(
                "extensible-array insert exceeds array geometry".into(),
            ));
        }
        let chunk_size = Self::usize_to_u64(chunk_data.len(), "stored chunk size")?;
        let chunk_size_u32 = u32::try_from(chunk_size)
            .map_err(|_| Error::InvalidFormat("chunk size must fit in 4 GiB".into()))?;
        if filtered {
            Self::encode_uint_le_into(
                chunk_size,
                &mut [0; 8],
                chunk_size_len,
                "stored chunk size",
            )?;
        }
        let entry = |child_addr, chunk_size, filter_mask| crate::engine::writer::ChunkBTreeEntry {
            coords: Vec::new(),
            chunk_size,
            filter_mask,
            child_addr,
        };
        let mut slots = Vec::new();
        for (index, element) in elements.iter().enumerate() {
            if index == slot || is_undef_addr(element.addr) {
                continue;
            }
            let size = u32::try_from(element.nbytes.unwrap_or(0)).map_err(|_| {
                Error::InvalidFormat("extensible-array chunk size exceeds 4 GiB".into())
            })?;
            slots.push((index, entry(element.addr, size, element.filter_mask)));
        }

        // Everything that can fail has been checked; now append.
        let chunk_addr = self.append_chunk_storage(chunk_data, fill_heaps, chunk_size)?;
        let at = slots.partition_point(|(index, _)| *index < slot);
        slots.insert(at, (slot, entry(chunk_addr, chunk_size_u32, 0)));
        let len = slots.last().map_or(0, |(index, _)| index + 1);
        let entries = crate::engine::writer::ChunkIndexEntries::SparseSlots { slots: &slots, len };
        let eof = self.write_handle.seek(SeekFrom::End(0))?;
        let (sizeof_addr, sizeof_size) = (self.superblock.sizeof_addr, self.superblock.sizeof_size);
        let mut sink = AppendIndexSink {
            file: self,
            next: eof,
        };
        let header_addr = crate::engine::writer::encode_extensible_array_chunk_index(
            &mut sink,
            sizeof_addr,
            sizeof_size,
            &entries,
            filtered,
            chunk_size_len,
        )?;
        let end = sink.next;
        if self.write_handle.metadata()?.len() < end {
            // Pages never written still belong to their data blocks.
            self.write_handle.set_len(end)?;
        }
        self.rewrite_extensible_array_layout_index_addr(dataset_addr, index_addr, header_addr)
    }

    /// Point a v4 extensible-array layout message at a new index header.
    fn rewrite_extensible_array_layout_index_addr(
        &mut self,
        dataset_addr: u64,
        old_index_addr: u64,
        new_index_addr: u64,
    ) -> Result<()> {
        let location = self.find_message_in_oh(dataset_addr, MSG_LAYOUT)?;
        let layout_pos = self.physical_addr(location.msg_data_offset, "data layout message")?;
        let mut layout = vec![0; location.msg_data_len];
        self.read_fresh_bytes_into(layout_pos, &mut layout)?;
        let [4, 2, _, rank, width, ..] = layout.as_slice() else {
            return Err(Error::InvalidFormat(
                "invalid extensible-array chunk layout".into(),
            ));
        };
        let index_type_at = 5 + usize::from(*rank) * usize::from(*width);
        if layout.get(index_type_at) != Some(&4) {
            return Err(Error::InvalidFormat(
                "invalid extensible-array chunk index type".into(),
            ));
        }
        let addr_offset = index_type_at + 6;
        let sa = usize::from(self.superblock.sizeof_addr);
        let mut encoded = [0; 8];
        let old = Self::encode_uint_le_into(
            old_index_addr,
            &mut encoded,
            sa,
            "extensible-array layout address",
        )?
        .to_vec();
        if layout.get(addr_offset..addr_offset + sa) != Some(old.as_slice()) {
            return Err(Error::InvalidFormat(
                "extensible-array layout address does not match the index".into(),
            ));
        }
        let address = Self::encode_uint_le_into(
            new_index_addr,
            &mut encoded,
            sa,
            "extensible-array layout address",
        )?;
        let position = layout_pos
            .checked_add(Self::usize_to_u64(addr_offset, "layout address offset")?)
            .ok_or_else(|| Error::InvalidFormat("layout address position overflow".into()))?;
        self.write_handle.seek(SeekFrom::Start(position))?;
        self.write_handle.write_all(address)?;
        if let Some((oh_start, oh_check_len)) = location.v2_checksum {
            self.rewrite_oh_checksum(oh_start, oh_check_len)?;
        }
        Ok(())
    }

    pub(super) fn prepare_new_extensible_array_chunk_index(
        &self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
        new_counts: &[u64],
    ) -> Result<NewExtensibleArrayChunkIndex> {
        let location = self.find_message_in_oh(dataset_addr, MSG_LAYOUT)?;
        let layout_pos = self.physical_addr(location.msg_data_offset, "data layout message")?;
        let mut layout = vec![0; location.msg_data_len];
        self.read_fresh_bytes_into(layout_pos, &mut layout)?;
        let [4, 2, _, rank, width, ..] = layout.as_slice() else {
            return Err(Error::InvalidFormat(
                "invalid extensible-array chunk layout".into(),
            ));
        };
        let index_type_at = 5 + usize::from(*rank) * usize::from(*width);
        let [4, max_bits, inline, min_super, min_data, page_bits] = layout
            .get(index_type_at..index_type_at + 6)
            .ok_or_else(|| {
                Error::InvalidFormat("truncated extensible-array layout parameters".into())
            })?
        else {
            return Err(Error::InvalidFormat(
                "invalid extensible-array chunk index type".into(),
            ));
        };
        let addr_offset = index_type_at + 6;
        let sa = usize::from(self.superblock.sizeof_addr);
        let ss = usize::from(self.superblock.sizeof_size);
        if !layout
            .get(addr_offset..addr_offset + sa)
            .is_some_and(|bytes| bytes.iter().all(|&byte| byte == u8::MAX))
        {
            return Err(Error::InvalidFormat(
                "expected an unallocated extensible-array layout address".into(),
            ));
        }
        let (filtered, chunk_size_width) = self.array_chunk_entry_format(info, chunk_dims)?;
        let raw_element_size = sa + if filtered { chunk_size_width + 4 } else { 0 };
        let class_id = u8::from(filtered);
        let mut seed = b"EAHD".to_vec();
        seed.extend_from_slice(&[
            0,
            class_id,
            u8::try_from(raw_element_size)
                .map_err(|_| Error::InvalidFormat("extensible-array element is too wide".into()))?,
            *max_bits,
            *inline,
            *min_data,
            *min_super,
            *page_bits,
        ]);
        // Empty statistics, then the realized capacity of the inline block.
        seed.resize(seed.len() + 5 * ss, 0);
        let mut encoded = [0; 8];
        seed.extend_from_slice(Self::encode_uint_le_into(
            u64::from(*inline),
            &mut encoded,
            ss,
            "extensible-array realized elements",
        )?);
        seed.extend_from_slice(&[0xff; 8][..sa]);
        seed.extend_from_slice(&checksum_metadata(&seed).to_le_bytes());
        let header_len = seed.len();

        let mut reader = HdfReader::new(Cursor::new(&seed));
        reader.set_sizeof_addr(self.superblock.sizeof_addr);
        reader.set_sizeof_size(self.superblock.sizeof_size);
        let mut header =
            Self::read_extensible_array_header(&mut reader, 0, filtered, chunk_size_width)?;
        let last_chunk = new_counts
            .iter()
            .zip(chunk_dims)
            .map(|(&count, &dim)| {
                count
                    .checked_sub(1)
                    .and_then(|last| last.checked_mul(dim))
                    .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let last_index = Self::array_chunk_index(info, &last_chunk, chunk_dims)?;
        if Self::usize_to_u64(last_index, "extensible-array element index")?
            .checked_shr(u32::from(*max_bits))
            .is_some_and(|high_bits| high_bits != 0)
        {
            return Err(Error::Unsupported(
                "extensible-array insert exceeds array geometry".into(),
            ));
        }
        Self::validate_extensible_array_growth(&mut header, last_index)?;
        Self::encode_uint_le_into(
            Self::usize_to_u64(last_index + 1, "extensible-array max index")?,
            &mut encoded,
            ss,
            "extensible-array max index",
        )?;

        seed.extend_from_slice(b"EAIB");
        seed.extend_from_slice(&[0, class_id]);
        seed.extend_from_slice(&[0xff; 8][..sa]);
        for _ in 0..*inline {
            seed.extend_from_slice(&[0xff; 8][..sa]);
            seed.resize(seed.len() + raw_element_size - sa, 0);
        }
        seed.resize(
            header_len + Self::extensible_array_index_checksum_len(&header, sa)?,
            0xff,
        );
        seed.extend_from_slice(&checksum_metadata(&seed[header_len..]).to_le_bytes());
        let layout_addr_position = layout_pos
            .checked_add(Self::usize_to_u64(
                addr_offset,
                "extensible-array layout address offset",
            )?)
            .ok_or_else(|| {
                Error::InvalidFormat("extensible-array layout address position overflow".into())
            })?;
        Ok(NewExtensibleArrayChunkIndex {
            seed,
            header_len,
            layout_addr_position,
            layout_checksum: location.v2_checksum,
            chunk_size_width,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn allocate_new_extensible_array_chunk_index(
        &mut self,
        mut index: NewExtensibleArrayChunkIndex,
        info: &crate::hl::dataset::DatasetInfo,
        chunks: NewIndexChunks<'_>,
        chunk_dims: &[u64],
        unfiltered_chunk_bytes: usize,
        mut allocate_chunk: impl FnMut(&mut Self, &[u64], usize) -> Result<(u64, u64)>,
    ) -> Result<()> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let eof = self.write_handle.seek(SeekFrom::End(0))?;
        let header_addr =
            self.logical_addr_from_physical(eof, "extensible-array header address")?;
        let index_addr = Self::checked_u64_add(
            header_addr,
            Self::usize_to_u64(index.header_len, "extensible-array header size")?,
            "extensible-array index block address",
        )?;
        let (header, block) = index.seed.split_at_mut(index.header_len);
        let mut encoded = [0; 8];
        let header_checksum_at = header.len() - 4;
        header[header_checksum_at - sa..header_checksum_at].copy_from_slice(
            Self::encode_uint_le_into(
                index_addr,
                &mut encoded,
                sa,
                "extensible-array index block address",
            )?,
        );
        let block_checksum_at = block.len() - 4;
        block[6..6 + sa].copy_from_slice(Self::encode_uint_le_into(
            header_addr,
            &mut encoded,
            sa,
            "extensible-array header address",
        )?);
        let header_checksum = checksum_metadata(&header[..header_checksum_at]);
        header[header_checksum_at..].copy_from_slice(&header_checksum.to_le_bytes());
        let block_checksum = checksum_metadata(&block[..block_checksum_at]);
        block[block_checksum_at..].copy_from_slice(&block_checksum.to_le_bytes());
        let seed_len = Self::usize_to_u64(index.seed.len(), "extensible-array index seed size")?;
        self.append_chunk_storage(&index.seed, &[], seed_len)?;
        self.reopen_reader()?;
        chunks.visit(chunk_dims, |offset| {
            let (addr, size) = allocate_chunk(self, offset, index.chunk_size_width)?;
            self.rewrite_extensible_array_chunk(
                header_addr,
                info,
                offset,
                chunk_dims,
                size,
                addr,
                unfiltered_chunk_bytes,
                true,
            )?;
            self.reopen_reader()
        })?;

        // No dataset metadata refers to the staged array until it is complete.
        let address = Self::encode_uint_le_into(
            header_addr,
            &mut encoded,
            sa,
            "extensible-array layout address",
        )?;
        self.write_handle
            .seek(SeekFrom::Start(index.layout_addr_position))?;
        self.write_handle.write_all(address)?;
        if let Some((oh_start, oh_check_len)) = index.layout_checksum {
            self.rewrite_oh_checksum(oh_start, oh_check_len)?;
        }
        Ok(())
    }

    pub(super) fn validate_extensible_array_chunk_write(
        &self,
        index_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        unfiltered_chunk_bytes: usize,
        allocating_extent: bool,
    ) -> Result<()> {
        if is_undef_addr(index_addr) {
            return Err(Error::Unsupported(
                "write_chunk cannot create a missing extensible-array header yet".into(),
            ));
        }
        let write = self.plan_extensible_array_chunk_write(
            info,
            chunk_coords,
            chunk_dims,
            unfiltered_chunk_bytes,
        )?;
        let mut guard = self.inner.lock();
        let reader = &mut guard.reader;
        let mut header = Self::read_extensible_array_header(
            reader,
            index_addr,
            write.filtered,
            write.chunk_size_len,
        )?;
        if is_undef_addr(header.index_block_addr) {
            return Err(Error::Unsupported(
                "write_chunk cannot create a missing extensible-array index block yet".into(),
            ));
        }
        let element_count =
            Self::u64_to_usize(header.max_index_set, "extensible array element count")?;
        let direct_count = usize::from(header.index_block_elements);
        if write.element_index < direct_count {
            if write.element_index > element_count && !allocating_extent {
                return Err(Error::Unsupported(
                    "write_chunk cannot allocate sparse extensible-array direct elements".into(),
                ));
            }
            Self::locate_extensible_array_element(
                reader,
                index_addr,
                &header,
                write.element_index,
            )?;
            return Ok(());
        }

        Self::ensure_mutable_extensible_array_super_block_info(&mut header)?;
        if allocating_extent {
            Self::validate_extensible_array_growth(&mut header, write.element_index)?;
            Self::locate_existing_extensible_array_data_block_element(
                reader,
                index_addr,
                &header,
                write.element_index,
                true,
            )?;
            return Ok(());
        }
        if write.element_index < element_count {
            Self::locate_existing_extensible_array_data_block_element(
                reader,
                index_addr,
                &header,
                write.element_index,
                false,
            )?;
            return Ok(());
        }

        Self::verify_extensible_array_index_block(reader, index_addr, &header)?;
        let spillover_index = write.element_index - direct_count;
        let (super_block_index, super_info) =
            Self::extensible_array_spillover_region(&header, spillover_index).ok_or_else(|| {
                Error::Unsupported(
                    "extensible-array append index exceeds supported array geometry".into(),
                )
            })?;
        if super_block_index < header.index_block_super_blocks {
            if super_info.data_block_elements > header.max_data_block_page_elements {
                return Err(Error::Unsupported(
                    "extensible-array index-block data pages require a super-block bitmap".into(),
                ));
            }
            return Ok(());
        }

        let super_start = Self::u64_to_usize(
            super_info.start_index,
            "extensible array super block start index",
        )?;
        let element_in_super = spillover_index - super_start;
        if element_in_super % super_info.data_block_elements == 0 {
            return Ok(());
        }
        let sizeof_addr = usize::from(reader.sizeof_addr());
        let super_block_addr_index = super_block_index - header.index_block_super_blocks;
        let super_block_addr =
            Self::read_extensible_array_super_block_addr(reader, &header, super_block_addr_index)?;
        if !is_undef_addr(super_block_addr) {
            let data_block_addr = Self::read_extensible_array_super_block_data_addr_from(
                reader,
                sizeof_addr,
                super_block_addr,
                &header,
                super_info,
                element_in_super / super_info.data_block_elements,
            )?;
            Self::validate_extensible_array_super_block_data_append(
                data_block_addr,
                element_in_super % super_info.data_block_elements,
            )?;
        }
        Ok(())
    }

    fn validate_extensible_array_growth(
        header: &mut MutableExtensibleArrayHeader,
        element_index: usize,
    ) -> Result<()> {
        if element_index >= MAX_EXTENSIBLE_ARRAY_ELEMENTS {
            return Err(Error::Unsupported(
                "extensible-array insert exceeds supported maximum index".into(),
            ));
        }
        let Some(spillover_index) =
            element_index.checked_sub(usize::from(header.index_block_elements))
        else {
            return Ok(());
        };
        Self::ensure_mutable_extensible_array_super_block_info(header)?;
        let (super_block_index, _) =
            Self::extensible_array_spillover_region(header, spillover_index).ok_or_else(|| {
                Error::Unsupported("extensible-array insert exceeds array geometry".into())
            })?;
        // Pages require an EASB bitmap. Reject even earlier direct regions
        // before any staged growth can reach an unrepresentable page.
        if header
            .super_block_info
            .iter()
            .take(header.index_block_super_blocks.min(super_block_index + 1))
            .any(|info| info.data_block_elements > header.max_data_block_page_elements)
        {
            return Err(Error::Unsupported(
                "extensible-array index-block data pages require a super-block bitmap".into(),
            ));
        }
        Ok(())
    }

    fn append_aligned_extensible_array_zeros(&mut self, size: usize) -> Result<u64> {
        let eof = self.write_handle.seek(SeekFrom::End(0))?;
        let padding = (8 - eof % 8) % 8;
        let new_eof =
            Self::checked_u64_add(eof, padding, "extensible-array alignment").and_then(|pos| {
                Self::checked_u64_add(
                    pos,
                    Self::usize_to_u64(size, "extensible-array metadata size")?,
                    "extensible-array end address",
                )
            })?;
        let mut encoded = [0; 8];
        let encoded = Self::encode_uint_le_into(
            new_eof,
            &mut encoded,
            usize::from(self.superblock.sizeof_addr),
            "extensible-array end address",
        )?;
        if encoded.iter().all(|&byte| byte == u8::MAX) {
            return Err(Error::InvalidFormat(
                "extensible-array end address exceeds file address range".into(),
            ));
        }
        self.append_aligned_zeros(size, 8)
    }

    pub(super) fn prune_extensible_array_chunks_outside_extent(
        &mut self,
        index_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        new_dims: &[u64],
        chunk_dims: &[u64],
    ) -> Result<()> {
        if is_undef_addr(index_addr) {
            return Ok(());
        }
        let (filtered, chunk_size_len) = self.array_chunk_entry_format(info, chunk_dims)?;
        let grid = Self::array_chunk_grid(info, chunk_dims)?;
        let mut guard = self.inner.lock();
        // Only stored elements matter here, so a sparse array is walked
        // for what it stores rather than one entry per index.
        let mut elements = Vec::new();
        crate::format::extensible_array::visit_extensible_array_stored_chunks(
            &mut guard.reader,
            index_addr,
            filtered,
            chunk_size_len,
            |index, element| {
                if !is_undef_addr(element.addr) {
                    elements.try_reserve(1).map_err(|err| {
                        Error::InvalidFormat(format!("chunk list allocation failed: {err}"))
                    })?;
                    elements.push((
                        Self::u64_to_usize(index, "extensible-array element index")?,
                        element,
                    ));
                }
                Ok(())
            },
        )?;
        if elements.is_empty() {
            return Ok(());
        }
        let mut header = Self::read_extensible_array_header(
            &mut guard.reader,
            index_addr,
            filtered,
            chunk_size_len,
        )?;
        let direct_count = usize::from(header.index_block_elements);
        let sa = usize::from(self.superblock.sizeof_addr);
        let inline_checksum_len = Self::extensible_array_index_checksum_len(&header, sa)?;
        let mut regions = BTreeMap::<_, Vec<_>>::new();
        let mut coords = Vec::new();
        for (index, _) in elements {
            grid.coords_into(index, &mut coords)?;
            if coords
                .iter()
                .zip(new_dims)
                .all(|(start, extent)| start < extent)
            {
                continue;
            }

            let (region, element_addr) = if index < direct_count {
                let element_addr = Self::locate_extensible_array_element(
                    &mut guard.reader,
                    index_addr,
                    &header,
                    index,
                )?;
                ((header.index_block_addr, inline_checksum_len), element_addr)
            } else {
                Self::ensure_mutable_extensible_array_super_block_info(&mut header)?;
                let element = Self::locate_existing_extensible_array_data_block_element(
                    &mut guard.reader,
                    index_addr,
                    &header,
                    index,
                    false,
                )?
                .ok_or_else(|| {
                    Error::InvalidFormat("allocated extensible-array element has no block".into())
                })?;
                self.extensible_array_data_slot(
                    &header,
                    element.data_block_addr,
                    element.data_block_elements,
                    element.element_in_block,
                    element.page_index,
                )?
            };
            regions.entry(region).or_default().push(element_addr);
        }
        drop(guard);
        self.clear_array_chunk_slots(regions, header.raw_element_size)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rewrite_extensible_array_chunk(
        &mut self,
        index_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_size: u64,
        chunk_addr: u64,
        unfiltered_chunk_bytes: usize,
        allocating_extent: bool,
    ) -> Result<()> {
        let write = self.plan_extensible_array_chunk_write(
            info,
            chunk_coords,
            chunk_dims,
            unfiltered_chunk_bytes,
        )?;

        let mut guard = self.inner.lock();
        let mut header = Self::read_extensible_array_header(
            &mut guard.reader,
            index_addr,
            write.filtered,
            write.chunk_size_len,
        )?;
        let element_count = usize::try_from(header.max_index_set).map_err(|_| {
            Error::InvalidFormat("extensible array element count does not fit usize".into())
        })?;
        let direct_count = usize::from(header.index_block_elements);
        if write.element_index < element_count {
            let direct_count = usize::from(header.index_block_elements);
            if write.element_index < direct_count {
                let element_pos = Self::locate_extensible_array_element(
                    &mut guard.reader,
                    index_addr,
                    &header,
                    write.element_index,
                )?;
                drop(guard);
                self.rewrite_existing_extensible_array_index_element(
                    &header,
                    element_pos,
                    chunk_addr,
                    chunk_size,
                    write.filtered,
                    write.chunk_size_len,
                )?;
                return Ok(());
            }

            Self::ensure_mutable_extensible_array_super_block_info(&mut header)?;
            let element = Self::locate_existing_extensible_array_data_block_element(
                &mut guard.reader,
                index_addr,
                &header,
                write.element_index,
                allocating_extent,
            )?;
            if let Some(element) = element {
                drop(guard);
                return self.rewrite_existing_extensible_array_data_block_element(
                    &header,
                    element.data_block_addr,
                    element.data_block_elements,
                    element.element_in_block,
                    chunk_addr,
                    chunk_size,
                    write.filtered,
                    write.chunk_size_len,
                    element.page_index,
                );
            }
        }
        if write.element_index > element_count {
            if write.element_index < direct_count {
                if !allocating_extent {
                    return Err(Error::Unsupported(
                        "write_chunk cannot allocate sparse extensible-array direct elements"
                            .into(),
                    ));
                }
            } else {
                Self::ensure_mutable_extensible_array_super_block_info(&mut header)?;
                Self::ensure_extensible_array_index_data_block_geometry(
                    &header,
                    write.element_index,
                )?;
            }
        }
        if write.element_index < direct_count {
            let element_pos = Self::locate_extensible_array_element(
                &mut guard.reader,
                index_addr,
                &header,
                write.element_index,
            )?;
            drop(guard);
            self.append_direct_extensible_array_element(
                index_addr,
                &header,
                write.element_index,
                element_pos,
                chunk_addr,
                chunk_size,
                write.filtered,
                write.chunk_size_len,
            )
        } else {
            Self::ensure_mutable_extensible_array_super_block_info(&mut header)?;
            drop(guard);
            self.append_extensible_array_spillover_element(
                index_addr,
                &header,
                write.element_index,
                chunk_addr,
                chunk_size,
                write.filtered,
                write.chunk_size_len,
                allocating_extent,
            )
        }
    }

    fn ensure_extensible_array_index_data_block_geometry(
        header: &MutableExtensibleArrayHeader,
        element_index: usize,
    ) -> Result<()> {
        let direct_count = usize::from(header.index_block_elements);
        let spillover_index = element_index.checked_sub(direct_count).ok_or_else(|| {
            Error::InvalidFormat("extensible array spillover index underflow".into())
        })?;
        if Self::extensible_array_spillover_region(header, spillover_index).is_some() {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "write_chunk can allocate sparse extensible-array chunks only inside existing index-block data-block geometry".into(),
            ))
        }
    }

    fn extensible_array_spillover_region(
        header: &MutableExtensibleArrayHeader,
        spillover_index: usize,
    ) -> Option<(usize, &MutableExtensibleArraySuperBlockInfo)> {
        header
            .super_block_info
            .iter()
            .enumerate()
            .find(|(_, info)| {
                let Ok(start) = usize::try_from(info.start_index).map_err(|_| ()) else {
                    return false;
                };
                let Ok(span) = info
                    .data_blocks
                    .checked_mul(info.data_block_elements)
                    .ok_or(())
                else {
                    return false;
                };
                let Ok(end) = start.checked_add(span).ok_or(()) else {
                    return false;
                };
                spillover_index >= start && spillover_index < end
            })
    }

    fn rewrite_existing_extensible_array_index_element(
        &mut self,
        header: &MutableExtensibleArrayHeader,
        element_pos: u64,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<()> {
        self.write_extensible_array_element(
            element_pos,
            chunk_addr,
            chunk_size,
            filtered,
            chunk_size_len,
        )?;
        self.rewrite_extensible_array_index_block_checksum(header, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_existing_extensible_array_data_block_element(
        &mut self,
        header: &MutableExtensibleArrayHeader,
        data_block_addr: u64,
        data_block_elements: usize,
        element_in_block: usize,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
        page_index: Option<usize>,
    ) -> Result<()> {
        self.write_extensible_array_data_block_element(
            data_block_addr,
            header,
            data_block_elements,
            element_in_block,
            chunk_addr,
            chunk_size,
            filtered,
            chunk_size_len,
            page_index,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_direct_extensible_array_element(
        &mut self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        element_index: usize,
        element_pos: u64,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<()> {
        let next_element_count = Self::checked_u64_add(
            Self::u64_from_usize(element_index, "extensible array element index")?,
            1,
            "extensible array max index count",
        )?;
        self.rewrite_existing_extensible_array_index_element(
            header,
            element_pos,
            chunk_addr,
            chunk_size,
            filtered,
            chunk_size_len,
        )?;
        self.rewrite_extensible_array_header_counts(
            header_addr,
            header,
            next_element_count,
            header.realized_elements.max(next_element_count),
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_extensible_array_spillover_element(
        &mut self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        element_index: usize,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
        allocating_extent: bool,
    ) -> Result<()> {
        if crate::io::reader::is_undef_addr(header.index_block_addr) {
            return Err(Error::Unsupported(
                "write_chunk cannot create a missing extensible-array index block yet".into(),
            ));
        }

        let direct_count = usize::from(header.index_block_elements);
        if element_index < direct_count {
            return Err(Error::InvalidFormat(
                "extensible-array spillover append called for index-block element".into(),
            ));
        }
        let spillover_index = element_index - direct_count;
        let Some((super_block_index, super_info)) =
            Self::extensible_array_spillover_region(header, spillover_index)
        else {
            return Err(Error::Unsupported(
                "extensible-array append index exceeds supported array geometry".into(),
            ));
        };

        let super_start = usize::try_from(super_info.start_index).map_err(|_| {
            Error::InvalidFormat(
                "extensible array super block start index does not fit usize".into(),
            )
        })?;
        let index_in_super = spillover_index.checked_sub(super_start).ok_or_else(|| {
            Error::InvalidFormat("extensible array super block index underflow".into())
        })?;
        let local_data_block_index = index_in_super / super_info.data_block_elements;
        let element_in_block = index_in_super % super_info.data_block_elements;
        let local_block_span = Self::u64_from_usize(
            local_data_block_index,
            "extensible array local data block index",
        )?
        .checked_mul(Self::u64_from_usize(
            super_info.data_block_elements,
            "extensible array data block elements",
        )?)
        .ok_or_else(|| Error::InvalidFormat("extensible array block offset overflow".into()))?;
        let block_offset = Self::checked_u64_add(
            Self::u64_from_usize(direct_count, "extensible array direct element count")?,
            super_info.start_index,
            "extensible array block offset",
        )
        .and_then(|value| {
            Self::checked_u64_add(value, local_block_span, "extensible array block offset")
        })?;

        if super_block_index < header.index_block_super_blocks {
            self.append_extensible_array_index_data_block_element(
                header_addr,
                header,
                super_info,
                local_data_block_index,
                element_in_block,
                block_offset,
                chunk_addr,
                chunk_size,
                filtered,
                chunk_size_len,
                allocating_extent,
            )
        } else {
            self.append_extensible_array_super_block_element(
                header_addr,
                header,
                super_block_index,
                super_info,
                local_data_block_index,
                element_in_block,
                block_offset,
                chunk_addr,
                chunk_size,
                filtered,
                chunk_size_len,
                allocating_extent,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn append_extensible_array_index_data_block_element(
        &mut self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        local_data_block_index: usize,
        element_in_block: usize,
        block_offset: u64,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
        allocating_extent: bool,
    ) -> Result<()> {
        let next_element_count = Self::checked_u64_add(
            block_offset,
            Self::checked_u64_add(
                Self::u64_from_usize(element_in_block, "extensible array element in block")?,
                1,
                "extensible array max index count",
            )?,
            "extensible array max index count",
        )?;
        let global_data_block_index = usize::try_from(super_info.start_data_block)
            .map_err(|_| {
                Error::InvalidFormat(
                    "extensible-array data-block start index does not fit usize".into(),
                )
            })
            .and_then(|start| {
                Self::checked_usize_add(
                    start,
                    local_data_block_index,
                    "extensible-array index data-block address index",
                )
            })?;
        if global_data_block_index >= header.index_block_data_block_addrs {
            return Err(Error::InvalidFormat(
                "extensible-array index data-block address is out of bounds".into(),
            ));
        }
        let sa = usize::from(self.superblock.sizeof_addr);
        let data_block_addr_pos = Self::extensible_array_index_data_block_addr_pos(
            header.index_block_addr,
            usize::from(header.index_block_elements),
            header.raw_element_size,
            sa,
            global_data_block_index,
        )?;

        let mut guard = self.inner.lock();
        guard.reader.seek(data_block_addr_pos)?;
        let data_block_addr = guard.reader.read_addr()?;
        drop(guard);

        let data_block_size =
            self.extensible_array_data_block_size(header, super_info.data_block_elements)?;
        if crate::io::reader::is_undef_addr(data_block_addr) {
            let stored_offset = if allocating_extent {
                let span = Self::checked_usize_mul(
                    global_data_block_index,
                    super_info.data_block_elements,
                    "extensible array data block span",
                )?;
                Self::checked_u64_add(
                    super_info.start_index,
                    Self::u64_from_usize(span, "extensible array data block span")?,
                    "extensible array block offset",
                )?
            } else {
                block_offset
            };
            let new_addr = self.create_extensible_array_data_block(
                header_addr,
                header,
                stored_offset,
                super_info.data_block_elements,
                Some((
                    element_in_block,
                    chunk_addr,
                    chunk_size,
                    filtered,
                    chunk_size_len,
                )),
                None,
            )?;
            let data_block_addr_pos =
                self.physical_addr(data_block_addr_pos, "extensible array data block pointer")?;
            self.write_handle
                .seek(SeekFrom::Start(data_block_addr_pos))?;
            let mut addr_bytes = [0u8; 8];
            let addr_bytes = Self::encode_uint_le_into(
                new_addr,
                &mut addr_bytes,
                sa,
                "extensible array data block address",
            )?;
            self.write_handle.write_all(addr_bytes)?;
            self.rewrite_extensible_array_index_block_checksum(
                header,
                Some((global_data_block_index, new_addr)),
                None,
            )?;
            self.rewrite_extensible_array_header_counts(
                header_addr,
                header,
                next_element_count,
                Self::checked_u64_add(
                    header.realized_elements,
                    Self::u64_from_usize(
                        super_info.data_block_elements,
                        "extensible array data block elements",
                    )?,
                    "extensible array realized element count",
                )?,
                Some((
                    Self::checked_u64_add(
                        header.data_block_count,
                        1,
                        "extensible array data block count",
                    )?,
                    Self::checked_u64_add(
                        header.data_block_size,
                        Self::u64_from_usize(
                            data_block_size,
                            "extensible array data block byte size",
                        )?,
                        "extensible array data block byte size",
                    )?,
                )),
                None,
            )?;
            return Ok(());
        }

        self.write_extensible_array_data_block_element(
            data_block_addr,
            header,
            super_info.data_block_elements,
            element_in_block,
            chunk_addr,
            chunk_size,
            filtered,
            chunk_size_len,
            None,
        )?;
        self.rewrite_extensible_array_header_counts(
            header_addr,
            header,
            next_element_count,
            header.realized_elements,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_extensible_array_super_block_element(
        &mut self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_block_index: usize,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        local_data_block_index: usize,
        element_in_block: usize,
        block_offset: u64,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
        allocating_extent: bool,
    ) -> Result<()> {
        let next_element_count = Self::checked_u64_add(
            block_offset,
            Self::checked_u64_add(
                Self::u64_from_usize(element_in_block, "extensible array element in block")?,
                1,
                "extensible array max index count",
            )?,
            "extensible array max index count",
        )?;
        let super_block_addr_index = super_block_index - header.index_block_super_blocks;
        if super_block_addr_index >= header.index_block_super_block_addrs {
            return Err(Error::InvalidFormat(
                "extensible-array super-block address is out of bounds".into(),
            ));
        }
        let sa = usize::from(self.superblock.sizeof_addr);
        let super_block_addr_pos = Self::extensible_array_index_super_block_addr_pos(
            header.index_block_addr,
            usize::from(header.index_block_elements),
            header.raw_element_size,
            header.index_block_data_block_addrs,
            sa,
            super_block_addr_index,
        )?;

        let mut guard = self.inner.lock();
        guard.reader.seek(super_block_addr_pos)?;
        let super_block_addr = guard.reader.read_addr()?;
        drop(guard);

        let super_block_size = self.extensible_array_super_block_size(header, super_info)?;
        let data_block_size =
            self.extensible_array_data_block_size(header, super_info.data_block_elements)?;
        let page_index = self.extensible_array_page_index(
            header,
            super_info.data_block_elements,
            element_in_block,
        );
        let stored_offset = if allocating_extent || page_index.is_some() {
            block_offset - u64::from(header.index_block_elements)
        } else {
            block_offset
        };
        if crate::io::reader::is_undef_addr(super_block_addr) {
            let (new_super_addr, new_data_addr) = self.create_extensible_array_super_block(
                header_addr,
                header,
                super_info,
                super_block_index,
                local_data_block_index,
                element_in_block,
                stored_offset,
                chunk_addr,
                chunk_size,
                filtered,
                chunk_size_len,
            )?;
            let super_block_addr_pos =
                self.physical_addr(super_block_addr_pos, "extensible array super block pointer")?;
            self.write_handle
                .seek(SeekFrom::Start(super_block_addr_pos))?;
            let mut addr_bytes = [0u8; 8];
            let addr_bytes = Self::encode_uint_le_into(
                new_super_addr,
                &mut addr_bytes,
                sa,
                "extensible array super block address",
            )?;
            self.write_handle.write_all(addr_bytes)?;
            self.rewrite_extensible_array_index_block_checksum(
                header,
                None,
                Some((super_block_addr_index, new_super_addr)),
            )?;
            let _ = new_data_addr;
            self.rewrite_extensible_array_header_counts(
                header_addr,
                header,
                next_element_count,
                Self::checked_u64_add(
                    header.realized_elements,
                    Self::u64_from_usize(
                        super_info.data_block_elements,
                        "extensible array data block elements",
                    )?,
                    "extensible array realized element count",
                )?,
                Some((
                    Self::checked_u64_add(
                        header.data_block_count,
                        1,
                        "extensible array data block count",
                    )?,
                    Self::checked_u64_add(
                        header.data_block_size,
                        Self::u64_from_usize(
                            data_block_size,
                            "extensible array data block byte size",
                        )?,
                        "extensible array data block byte size",
                    )?,
                )),
                Some((
                    Self::checked_u64_add(
                        header.super_block_count,
                        1,
                        "extensible array super block count",
                    )?,
                    Self::checked_u64_add(
                        header.super_block_size,
                        Self::u64_from_usize(
                            super_block_size,
                            "extensible array super block byte size",
                        )?,
                        "extensible array super block byte size",
                    )?,
                )),
            )?;
            return Ok(());
        }

        let data_block_addr = self.read_extensible_array_super_block_data_addr(
            super_block_addr,
            header,
            super_info,
            local_data_block_index,
        )?;
        if crate::io::reader::is_undef_addr(data_block_addr) {
            if !allocating_extent {
                Self::validate_extensible_array_super_block_data_append(
                    data_block_addr,
                    element_in_block,
                )?;
            }
            let new_data_addr = self.create_extensible_array_data_block(
                header_addr,
                header,
                stored_offset,
                super_info.data_block_elements,
                Some((
                    element_in_block,
                    chunk_addr,
                    chunk_size,
                    filtered,
                    chunk_size_len,
                )),
                page_index,
            )?;
            self.rewrite_extensible_array_super_block(
                super_block_addr,
                header,
                super_info,
                Some((local_data_block_index, new_data_addr)),
                page_index.map(|idx| (local_data_block_index, idx)),
            )?;
            self.rewrite_extensible_array_header_counts(
                header_addr,
                header,
                next_element_count,
                Self::checked_u64_add(
                    header.realized_elements,
                    Self::u64_from_usize(
                        super_info.data_block_elements,
                        "extensible array data block elements",
                    )?,
                    "extensible array realized element count",
                )?,
                Some((
                    Self::checked_u64_add(
                        header.data_block_count,
                        1,
                        "extensible array data block count",
                    )?,
                    Self::checked_u64_add(
                        header.data_block_size,
                        Self::u64_from_usize(
                            data_block_size,
                            "extensible array data block byte size",
                        )?,
                        "extensible array data block byte size",
                    )?,
                )),
                None,
            )?;
            return Ok(());
        }

        let new_page = if let Some(page) = page_index {
            let mut guard = self.inner.lock();
            (!Self::extensible_array_page_initialized(
                &mut guard.reader,
                super_block_addr,
                header,
                super_info,
                local_data_block_index,
                page,
            )?)
            .then_some(page)
        } else {
            None
        };
        if let Some(page) = new_page {
            self.write_extensible_array_page(
                data_block_addr,
                header,
                page,
                Some((
                    element_in_block % header.max_data_block_page_elements,
                    chunk_addr,
                    chunk_size,
                    filtered,
                    chunk_size_len,
                )),
            )?;
            self.rewrite_extensible_array_super_block(
                super_block_addr,
                header,
                super_info,
                None,
                Some((local_data_block_index, page)),
            )?;
        } else {
            self.write_extensible_array_data_block_element(
                data_block_addr,
                header,
                super_info.data_block_elements,
                element_in_block,
                chunk_addr,
                chunk_size,
                filtered,
                chunk_size_len,
                page_index,
            )?;
        }
        self.rewrite_extensible_array_header_counts(
            header_addr,
            header,
            next_element_count,
            header.realized_elements,
            None,
            None,
        )
    }

    fn validate_extensible_array_super_block_data_append(
        data_block_addr: u64,
        element_in_block: usize,
    ) -> Result<()> {
        if is_undef_addr(data_block_addr) && element_in_block != 0 {
            return Err(Error::Unsupported(
                "write_chunk cannot allocate a sparse extensible-array super-block data block"
                    .into(),
            ));
        }
        Ok(())
    }

    fn read_extensible_array_super_block_addr<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        header: &MutableExtensibleArrayHeader,
        super_block_addr_index: usize,
    ) -> Result<u64> {
        if super_block_addr_index >= header.index_block_super_block_addrs {
            return Err(Error::InvalidFormat(
                "extensible-array super-block address is out of bounds".into(),
            ));
        }
        let addr_pos = Self::extensible_array_index_super_block_addr_pos(
            header.index_block_addr,
            usize::from(header.index_block_elements),
            header.raw_element_size,
            header.index_block_data_block_addrs,
            usize::from(reader.sizeof_addr()),
            super_block_addr_index,
        )?;
        reader.seek(addr_pos)?;
        reader.read_addr()
    }

    fn extensible_array_super_block_size(
        &self,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
    ) -> Result<usize> {
        let page_init_size =
            Self::extensible_array_page_init_size(header, super_info.data_block_elements);
        let prefix = Self::checked_usize_add(
            4 + 1 + 1,
            usize::from(self.superblock.sizeof_addr),
            "extensible array super block size",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                usize::from(header.array_offset_size),
                "extensible array super block size",
            )
        })?;
        let page_init_bytes = Self::checked_usize_mul(
            super_info.data_blocks,
            page_init_size,
            "extensible array super block size",
        )?;
        let addr_bytes = Self::checked_usize_mul(
            super_info.data_blocks,
            usize::from(self.superblock.sizeof_addr),
            "extensible array super block size",
        )?;
        Self::checked_usize_add(prefix, page_init_bytes, "extensible array super block size")
            .and_then(|value| {
                Self::checked_usize_add(value, addr_bytes, "extensible array super block size")
            })
            .and_then(|value| {
                Self::checked_usize_add(value, 4, "extensible array super block size")
            })
    }

    fn extensible_array_page_index(
        &self,
        header: &MutableExtensibleArrayHeader,
        data_block_elements: usize,
        element_in_block: usize,
    ) -> Option<usize> {
        if Self::extensible_array_data_block_pages(header, data_block_elements) == 0 {
            None
        } else {
            Some(element_in_block / header.max_data_block_page_elements)
        }
    }

    fn extensible_array_page_initialized<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        super_block_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        block_index: usize,
        page_index: usize,
    ) -> Result<bool> {
        let prefix = Self::extensible_array_index_prefix_size(usize::from(reader.sizeof_addr()))?;
        reader.seek(Self::checked_u64_add(
            super_block_addr,
            Self::usize_to_u64(prefix, "extensible-array super-block offset")?,
            "extensible-array super-block offset",
        )?)?;
        let stored_offset = reader.read_uint(header.array_offset_size)?;
        let bitmap_start = reader.position()?;
        let bit = Self::extensible_array_super_block_page_bit(
            header,
            super_info,
            stored_offset,
            block_index,
            page_index,
        )?;
        reader.seek(Self::checked_u64_add(
            bitmap_start,
            Self::usize_to_u64(bit / 8, "extensible-array bitmap byte")?,
            "extensible-array bitmap address",
        )?)?;
        Ok(bit_is_set(&[reader.read_u8()?], bit % 8))
    }

    fn extensible_array_super_block_page_bit(
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        stored_offset: u64,
        block_index: usize,
        page_index: usize,
    ) -> Result<usize> {
        let pages = Self::extensible_array_data_block_pages(header, super_info.data_block_elements);
        if block_index >= super_info.data_blocks || page_index >= pages {
            return Err(Error::InvalidFormat(
                "extensible-array bitmap index is out of bounds".into(),
            ));
        }
        let stride = page_init_bit_stride(
            pages,
            stored_offset,
            super_info.start_index,
            header.index_block_elements,
        )?;
        let first =
            Self::checked_usize_mul(block_index, stride, "extensible-array page bitmap position")?;
        Self::checked_usize_add(first, page_index, "extensible-array page bitmap position")
    }

    #[allow(clippy::too_many_arguments)]
    fn create_extensible_array_super_block(
        &mut self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        _super_block_index: usize,
        local_data_block_index: usize,
        element_in_block: usize,
        block_offset: u64,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<(u64, u64)> {
        let page_index = self.extensible_array_page_index(
            header,
            super_info.data_block_elements,
            element_in_block,
        );
        let data_block_addr = self.create_extensible_array_data_block(
            header_addr,
            header,
            block_offset,
            super_info.data_block_elements,
            Some((
                element_in_block,
                chunk_addr,
                chunk_size,
                filtered,
                chunk_size_len,
            )),
            page_index,
        )?;

        let super_block_size = self.extensible_array_super_block_size(header, super_info)?;
        let super_block_physical = self.append_aligned_extensible_array_zeros(super_block_size)?;
        let super_block_addr =
            self.logical_addr_from_physical(super_block_physical, "extensible array super block")?;
        let mut block = Vec::with_capacity(super_block_size);
        self.encode_extensible_array_super_block_into(
            header_addr,
            header,
            super_info,
            local_data_block_index,
            page_index,
            data_block_addr,
            super_block_size,
            &mut block,
        )?;
        self.write_handle
            .seek(SeekFrom::Start(super_block_physical))?;
        self.write_handle.write_all(&block)?;
        Ok((super_block_addr, data_block_addr))
    }

    /// Pure encoder for an extensible-array super block (EASB magic +
    /// header-addr + offset + page-init bitmap + data-block addr table +
    /// checksum). Mirrors the serialize half of libhdf5's
    /// `H5EA__cache_sblock_serialize`.
    #[allow(clippy::too_many_arguments)]
    fn encode_extensible_array_super_block_into(
        &self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        local_data_block_index: usize,
        page_index: Option<usize>,
        data_block_addr: u64,
        super_block_size: usize,
        block: &mut Vec<u8>,
    ) -> Result<()> {
        let page_init_size =
            Self::extensible_array_page_init_size(header, super_info.data_block_elements);
        let sa = usize::from(self.superblock.sizeof_addr);
        let array_offset_size = usize::from(header.array_offset_size);
        block.clear();
        if block.capacity() < super_block_size {
            block.reserve(super_block_size);
        }
        block.extend_from_slice(b"EASB");
        block.push(0);
        block.push(header.class_id);
        let mut encoded = [0u8; 8];
        block.extend_from_slice(Self::encode_uint_le_into(
            header_addr,
            &mut encoded,
            sa,
            "extensible array super block header address",
        )?);
        block.extend_from_slice(Self::encode_uint_le_into(
            super_info.start_index,
            &mut encoded,
            array_offset_size,
            "extensible array super block offset",
        )?);
        let page_init_len = Self::checked_usize_mul(
            super_info.data_blocks,
            page_init_size,
            "extensible array super block page-init size",
        )?;
        let page_init_start = block.len();
        block.resize(page_init_start + page_init_len, 0);
        if let Some(page_index) = page_index {
            let bit = Self::extensible_array_super_block_page_bit(
                header,
                super_info,
                super_info.start_index,
                local_data_block_index,
                page_index,
            )?;
            Self::set_extensible_array_page_init_bit(&mut block[page_init_start..], bit)?;
        }
        let mut fill_addr = [0u8; 8];
        let fill_addr = Self::undefined_addr_bytes_into(
            &mut fill_addr,
            sa,
            "extensible array super block data address",
        )?;
        for idx in 0..super_info.data_blocks {
            if idx == local_data_block_index {
                block.extend_from_slice(Self::encode_uint_le_into(
                    data_block_addr,
                    &mut encoded,
                    sa,
                    "extensible array super block data address",
                )?);
            } else {
                block.extend_from_slice(fill_addr);
            }
        }
        let checksum = checksum_metadata(block);
        block.extend_from_slice(&checksum.to_le_bytes());
        Ok(())
    }

    fn read_extensible_array_super_block_data_addr(
        &mut self,
        super_block_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        local_data_block_index: usize,
    ) -> Result<u64> {
        let sizeof_addr = usize::from(self.superblock.sizeof_addr);
        let mut guard = self.inner.lock();
        Self::read_extensible_array_super_block_data_addr_from(
            &mut guard.reader,
            sizeof_addr,
            super_block_addr,
            header,
            super_info,
            local_data_block_index,
        )
    }

    fn read_extensible_array_super_block_data_addr_from<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        sizeof_addr: usize,
        super_block_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        local_data_block_index: usize,
    ) -> Result<u64> {
        let page_init_size =
            Self::extensible_array_page_init_size(header, super_info.data_block_elements);
        let prefix_size = Self::checked_usize_add(
            4 + 1 + 1,
            sizeof_addr,
            "extensible array super block address offset",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                usize::from(header.array_offset_size),
                "extensible array super block address offset",
            )
        })?;
        let page_init_bytes = Self::checked_usize_mul(
            super_info.data_blocks,
            page_init_size,
            "extensible array super block address offset",
        )?;
        let addr_index_bytes = Self::checked_usize_mul(
            local_data_block_index,
            sizeof_addr,
            "extensible array super block address offset",
        )?;
        let addr_offset = Self::checked_usize_add(
            prefix_size,
            page_init_bytes,
            "extensible array super block address offset",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                addr_index_bytes,
                "extensible array super block address offset",
            )
        })?;
        let addr_pos = Self::checked_u64_add(
            super_block_addr,
            Self::u64_from_usize(addr_offset, "extensible array super block address offset")?,
            "extensible array super block address",
        )?;
        reader.seek(addr_pos)?;
        reader.read_addr()
    }

    fn rewrite_extensible_array_super_block(
        &mut self,
        super_block_addr: u64,
        header: &MutableExtensibleArrayHeader,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        data_block_addr: Option<(usize, u64)>,
        page_init_bit: Option<(usize, usize)>,
    ) -> Result<()> {
        let block_size = self.extensible_array_super_block_size(header, super_info)?;
        let check_len = block_size.checked_sub(4).ok_or_else(|| {
            Error::InvalidFormat("extensible array super block checksum span overflow".into())
        })?;
        self.write_handle.flush()?;
        let mut block = vec![0u8; check_len];
        let super_block_physical =
            self.physical_addr(super_block_addr, "extensible array super block")?;
        self.read_fresh_bytes_into(super_block_physical, &mut block)?;

        let page_init_size =
            Self::extensible_array_page_init_size(header, super_info.data_block_elements);
        let page_init_start = Self::checked_usize_add(
            4 + 1 + 1,
            usize::from(self.superblock.sizeof_addr),
            "extensible array super block page-init offset",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                usize::from(header.array_offset_size),
                "extensible array super block page-init offset",
            )
        })?;
        if let Some((data_block_index, page_index)) = page_init_bit {
            let offset_width = usize::from(header.array_offset_size);
            let offset_bytes = block
                .get(page_init_start - offset_width..page_init_start)
                .ok_or_else(|| {
                    Error::InvalidFormat("extensible-array super-block offset is truncated".into())
                })?;
            let offset =
                HdfReader::new(Cursor::new(offset_bytes)).read_uint(header.array_offset_size)?;
            let bit = Self::extensible_array_super_block_page_bit(
                header,
                super_info,
                offset,
                data_block_index,
                page_index,
            )?;
            let end = Self::checked_usize_add(
                page_init_start,
                Self::checked_usize_mul(
                    super_info.data_blocks,
                    page_init_size,
                    "extensible-array page bitmap size",
                )?,
                "extensible-array page bitmap end",
            )?;
            Self::set_extensible_array_page_init_bit(
                block.get_mut(page_init_start..end).ok_or_else(|| {
                    Error::InvalidFormat("extensible array page-init slice out of bounds".into())
                })?,
                bit,
            )?;
        }
        if let Some((data_block_index, addr)) = data_block_addr {
            let addr_start = Self::checked_usize_add(
                page_init_start,
                Self::checked_usize_mul(
                    super_info.data_blocks,
                    page_init_size,
                    "extensible array super block address offset",
                )?,
                "extensible array super block address offset",
            )?;
            let pos = Self::checked_usize_add(
                addr_start,
                Self::checked_usize_mul(
                    data_block_index,
                    usize::from(self.superblock.sizeof_addr),
                    "extensible array super block address offset",
                )?,
                "extensible array super block address offset",
            )?;
            let end = Self::checked_usize_add(
                pos,
                usize::from(self.superblock.sizeof_addr),
                "extensible array super block address offset",
            )?;
            let mut encoded_addr = [0u8; 8];
            block
                .get_mut(pos..end)
                .ok_or_else(|| {
                    Error::InvalidFormat(
                        "extensible array super block address slice out of bounds".into(),
                    )
                })?
                .copy_from_slice(Self::encode_uint_le_into(
                    addr,
                    &mut encoded_addr,
                    usize::from(self.superblock.sizeof_addr),
                    "extensible array super block address",
                )?);
        }
        let checksum = checksum_metadata(&block);
        self.write_handle
            .seek(SeekFrom::Start(super_block_physical))?;
        self.write_handle.write_all(&block)?;
        self.write_handle.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }

    fn rewrite_extensible_array_index_block_checksum(
        &mut self,
        header: &MutableExtensibleArrayHeader,
        data_block_addr: Option<(usize, u64)>,
        super_block_addr: Option<(usize, u64)>,
    ) -> Result<()> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let index_prefix_size = Self::extensible_array_index_prefix_size(sa)?;
        let inline_bytes = Self::extensible_array_index_inline_bytes(
            usize::from(header.index_block_elements),
            header.raw_element_size,
        )?;
        let data_block_addr_bytes = Self::checked_usize_mul(
            header.index_block_data_block_addrs,
            sa,
            "extensible array index block checksum span",
        )?;
        let check_len = Self::extensible_array_index_checksum_len(header, sa)?;
        self.write_handle.flush()?;
        let mut index_bytes = vec![0u8; check_len];
        let index_block_physical =
            self.physical_addr(header.index_block_addr, "extensible array index block")?;
        self.read_fresh_bytes_into(index_block_physical, &mut index_bytes)?;
        if let Some((data_block_index, data_block_addr)) = data_block_addr {
            let data_block_addr_offset = Self::checked_usize_add(
                index_prefix_size,
                inline_bytes,
                "extensible array data block address offset",
            )
            .and_then(|value| {
                Self::checked_usize_add(
                    value,
                    Self::checked_usize_mul(
                        data_block_index,
                        sa,
                        "extensible array data block address offset",
                    )?,
                    "extensible array data block address offset",
                )
            })?;
            let end = Self::checked_usize_add(
                data_block_addr_offset,
                sa,
                "extensible array data block address offset",
            )?;
            let mut encoded_addr = [0u8; 8];
            index_bytes
                .get_mut(data_block_addr_offset..end)
                .ok_or_else(|| {
                    Error::InvalidFormat(
                        "extensible array data block address slice out of bounds".into(),
                    )
                })?
                .copy_from_slice(Self::encode_uint_le_into(
                    data_block_addr,
                    &mut encoded_addr,
                    sa,
                    "extensible array data block address",
                )?);
        }
        if let Some((super_block_index, super_block_addr)) = super_block_addr {
            let super_block_addr_offset = Self::checked_usize_add(
                index_prefix_size,
                inline_bytes,
                "extensible array super block address offset",
            )
            .and_then(|value| {
                Self::checked_usize_add(
                    value,
                    data_block_addr_bytes,
                    "extensible array super block address offset",
                )
            })
            .and_then(|value| {
                Self::checked_usize_add(
                    value,
                    Self::checked_usize_mul(
                        super_block_index,
                        sa,
                        "extensible array super block address offset",
                    )?,
                    "extensible array super block address offset",
                )
            })?;
            let end = Self::checked_usize_add(
                super_block_addr_offset,
                sa,
                "extensible array super block address offset",
            )?;
            let mut encoded_addr = [0u8; 8];
            index_bytes
                .get_mut(super_block_addr_offset..end)
                .ok_or_else(|| {
                    Error::InvalidFormat(
                        "extensible array super block address slice out of bounds".into(),
                    )
                })?
                .copy_from_slice(Self::encode_uint_le_into(
                    super_block_addr,
                    &mut encoded_addr,
                    sa,
                    "extensible array super block address",
                )?);
        }
        let checksum = checksum_metadata(&index_bytes);
        let checksum_addr = Self::checked_u64_add(
            index_block_physical,
            Self::u64_from_usize(check_len, "extensible array index block checksum span")?,
            "extensible array index block checksum address",
        )?;
        self.write_handle.seek(SeekFrom::Start(checksum_addr))?;
        self.write_handle.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }

    fn extensible_array_index_checksum_len(
        header: &MutableExtensibleArrayHeader,
        address_width: usize,
    ) -> Result<usize> {
        const CONTEXT: &str = "extensible array index block checksum span";
        let prefix = Self::extensible_array_index_prefix_size(address_width)?;
        let inline = Self::extensible_array_index_inline_bytes(
            usize::from(header.index_block_elements),
            header.raw_element_size,
        )?;
        let addresses = Self::checked_usize_add(
            header.index_block_data_block_addrs,
            header.index_block_super_block_addrs,
            CONTEXT,
        )?;
        let address_bytes = Self::checked_usize_mul(addresses, address_width, CONTEXT)?;
        Self::checked_usize_add(
            Self::checked_usize_add(prefix, inline, CONTEXT)?,
            address_bytes,
            CONTEXT,
        )
    }

    fn rewrite_extensible_array_header_counts(
        &mut self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        new_max_index_set: u64,
        new_realized_elements: u64,
        data_block_counts: Option<(u64, u64)>,
        super_block_counts: Option<(u64, u64)>,
    ) -> Result<()> {
        let ss = usize::from(self.superblock.sizeof_size);
        let check_len = header
            .checksum_pos
            .checked_sub(header_addr)
            .and_then(|span| usize::try_from(span).ok())
            .ok_or_else(|| {
                Error::InvalidFormat("extensible array header checksum span is too large".into())
            })?;
        self.write_handle.flush()?;
        let mut header_bytes = vec![0u8; check_len];
        let header_physical = self.physical_addr(header_addr, "extensible array header")?;
        self.read_fresh_bytes_into(header_physical, &mut header_bytes)?;
        if let Some((super_block_count, super_block_size)) = super_block_counts {
            let offset = Self::header_relative_offset(
                header.super_block_count_pos,
                header_addr,
                ss,
                header_bytes.len(),
                "extensible array super block count",
            )?;
            Self::patch_header_uint(
                &mut header_bytes,
                offset,
                ss,
                super_block_count,
                "extensible array super block count",
            )?;
            let offset = Self::header_relative_offset(
                header.super_block_size_pos,
                header_addr,
                ss,
                header_bytes.len(),
                "extensible array super block size",
            )?;
            Self::patch_header_uint(
                &mut header_bytes,
                offset,
                ss,
                super_block_size,
                "extensible array super block size",
            )?;
        }
        if let Some((data_block_count, data_block_size)) = data_block_counts {
            let offset = Self::header_relative_offset(
                header.data_block_count_pos,
                header_addr,
                ss,
                header_bytes.len(),
                "extensible array data block count",
            )?;
            Self::patch_header_uint(
                &mut header_bytes,
                offset,
                ss,
                data_block_count,
                "extensible array data block count",
            )?;
            let offset = Self::header_relative_offset(
                header.data_block_size_pos,
                header_addr,
                ss,
                header_bytes.len(),
                "extensible array data block size",
            )?;
            Self::patch_header_uint(
                &mut header_bytes,
                offset,
                ss,
                data_block_size,
                "extensible array data block size",
            )?;
        }
        let offset = Self::header_relative_offset(
            header.max_index_set_pos,
            header_addr,
            ss,
            header_bytes.len(),
            "extensible array max index",
        )?;
        Self::patch_header_uint(
            &mut header_bytes,
            offset,
            ss,
            header.max_index_set.max(new_max_index_set),
            "extensible array max index",
        )?;
        let offset = Self::header_relative_offset(
            header.realized_elements_pos,
            header_addr,
            ss,
            header_bytes.len(),
            "extensible array realized elements",
        )?;
        Self::patch_header_uint(
            &mut header_bytes,
            offset,
            ss,
            new_realized_elements,
            "extensible array realized elements",
        )?;
        let checksum = checksum_metadata(&header_bytes);
        self.write_handle.seek(SeekFrom::Start(header_physical))?;
        self.write_handle.write_all(&header_bytes)?;
        self.write_handle.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }

    pub(super) fn read_extensible_array_header<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        addr: u64,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<MutableExtensibleArrayHeader> {
        let parsed = read_extensible_array_header_core(reader, addr)?;
        let class_id = parsed.class_id;
        let expected_class = if filtered { 1 } else { 0 };
        if class_id != expected_class {
            return Err(Error::InvalidFormat(format!(
                "extensible array class {class_id} does not match filtered={filtered}"
            )));
        }
        let raw_element_size = parsed.raw_element_size;
        let expected_element_size = if filtered {
            Self::checked_usize_add(
                Self::checked_usize_add(
                    usize::from(reader.sizeof_addr()),
                    chunk_size_len,
                    "extensible array raw element size",
                )?,
                4,
                "extensible array raw element size",
            )?
        } else {
            usize::from(reader.sizeof_addr())
        };
        if raw_element_size != expected_element_size {
            return Err(Error::InvalidFormat(format!(
                "extensible array raw element size {raw_element_size} does not match expected {expected_element_size}"
            )));
        }
        Ok(MutableExtensibleArrayHeader {
            class_id,
            raw_element_size,
            index_block_elements: parsed.index_block_elements,
            data_block_min_elements: parsed.data_block_min_elements,
            max_data_block_page_elements: parsed.data_block_page_elements,
            max_index_set: parsed.max_index_set,
            realized_elements: parsed.realized_elements,
            index_block_addr: parsed.index_block_addr,
            array_offset_size: parsed.array_offset_size,
            index_block_super_blocks: parsed.index_block_super_blocks,
            index_block_data_block_addrs: parsed.index_block_data_block_addrs,
            index_block_super_block_addrs: parsed.index_block_super_block_addrs,
            super_block_info: Vec::new(),
            derived_super_block_count: parsed.derived_super_block_count,
            super_block_count: parsed.super_block_count,
            super_block_size: parsed.super_block_size,
            data_block_count: parsed.data_block_count,
            data_block_size: parsed.data_block_size,
            checksum_pos: parsed.checksum_pos,
            super_block_count_pos: parsed.super_block_count_pos,
            super_block_size_pos: parsed.super_block_size_pos,
            data_block_count_pos: parsed.data_block_count_pos,
            data_block_size_pos: parsed.data_block_size_pos,
            max_index_set_pos: parsed.max_index_set_pos,
            realized_elements_pos: parsed.realized_elements_pos,
        })
    }

    fn ensure_mutable_extensible_array_super_block_info(
        header: &mut MutableExtensibleArrayHeader,
    ) -> Result<()> {
        if header.super_block_info.len() == header.derived_super_block_count {
            return Ok(());
        }
        Self::build_mutable_extensible_array_super_block_info_into(
            header.derived_super_block_count,
            header.data_block_min_elements,
            &mut header.super_block_info,
        )
    }

    fn build_mutable_extensible_array_super_block_info_into(
        count: usize,
        min_data_block_elements: usize,
        infos: &mut Vec<MutableExtensibleArraySuperBlockInfo>,
    ) -> Result<()> {
        infos.clear();
        if infos.capacity() < count {
            infos.reserve(count);
        }
        let mut start_index = 0u64;
        let mut start_data_block = 0u64;
        for index in 0..count {
            let data_blocks = 1usize
                .checked_shl(u32::try_from(index / 2).map_err(|_| {
                    Error::InvalidFormat("extensible array data block shift overflow".into())
                })?)
                .ok_or_else(|| {
                    Error::InvalidFormat("extensible array data block count overflow".into())
                })?;
            let data_block_elements = min_data_block_elements
                .checked_mul(
                    1usize
                        .checked_shl(u32::try_from(index.div_ceil(2)).map_err(|_| {
                            Error::InvalidFormat(
                                "extensible array data block element shift overflow".into(),
                            )
                        })?)
                        .ok_or_else(|| {
                            Error::InvalidFormat(
                                "extensible array data block element count overflow".into(),
                            )
                        })?,
                )
                .ok_or_else(|| {
                    Error::InvalidFormat("extensible array data block size overflow".into())
                })?;
            infos.push(MutableExtensibleArraySuperBlockInfo {
                data_blocks,
                data_block_elements,
                start_index,
                start_data_block,
            });
            let index_span = Self::u64_from_usize(data_blocks, "extensible array data blocks")?
                .checked_mul(Self::u64_from_usize(
                    data_block_elements,
                    "extensible array data block elements",
                )?)
                .ok_or_else(|| {
                    Error::InvalidFormat("extensible array start index overflow".into())
                })?;
            start_index = start_index.checked_add(index_span).ok_or_else(|| {
                Error::InvalidFormat("extensible array start index overflow".into())
            })?;
            start_data_block = start_data_block
                .checked_add(Self::u64_from_usize(
                    data_blocks,
                    "extensible array data blocks",
                )?)
                .ok_or_else(|| {
                    Error::InvalidFormat("extensible array data block index overflow".into())
                })?;
        }
        Ok(())
    }

    pub(super) fn extensible_array_data_block_pages(
        header: &MutableExtensibleArrayHeader,
        data_block_elements: usize,
    ) -> usize {
        if data_block_elements > header.max_data_block_page_elements {
            data_block_elements.div_ceil(header.max_data_block_page_elements)
        } else {
            0
        }
    }

    pub(super) fn extensible_array_page_init_size(
        header: &MutableExtensibleArrayHeader,
        data_block_elements: usize,
    ) -> usize {
        let pages = Self::extensible_array_data_block_pages(header, data_block_elements);
        if pages > 0 {
            pages.div_ceil(8)
        } else {
            0
        }
    }

    pub(super) fn set_extensible_array_page_init_bit(bytes: &mut [u8], bit: usize) -> Result<()> {
        let Some(byte) = bytes.get_mut(bit / 8) else {
            return Err(Error::InvalidFormat(
                "extensible array page-init bit index out of bounds".into(),
            ));
        };
        *byte |= 0x80 >> (bit % 8);
        Ok(())
    }

    fn checked_usize_add(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
        lhs.checked_add(rhs)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
    }

    fn checked_usize_mul(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
        lhs.checked_mul(rhs)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
    }

    fn checked_u64_add(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
        lhs.checked_add(rhs)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
    }

    fn u64_from_usize(value: usize, context: &str) -> Result<u64> {
        u64::try_from(value)
            .map_err(|_| Error::InvalidFormat(format!("{context} does not fit in u64")))
    }

    fn header_relative_offset(
        field_pos: u64,
        header_addr: u64,
        field_len: usize,
        buffer_len: usize,
        context: &str,
    ) -> Result<usize> {
        let offset = field_pos
            .checked_sub(header_addr)
            .and_then(|span| usize::try_from(span).ok())
            .ok_or_else(|| Error::InvalidFormat(format!("{context} offset is out of range")))?;
        let end = Self::checked_usize_add(offset, field_len, context)?;
        if end > buffer_len {
            return Err(Error::InvalidFormat(format!(
                "{context} field exceeds extensible array header"
            )));
        }
        Ok(offset)
    }

    fn patch_header_uint(
        header_bytes: &mut [u8],
        offset: usize,
        len: usize,
        value: u64,
        context: &str,
    ) -> Result<()> {
        let end = Self::checked_usize_add(offset, len, context)?;
        let window = header_bytes
            .get_mut(offset..end)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} patch window is truncated")))?;
        let raw = value.to_le_bytes();
        let src = raw
            .get(..len)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} integer width is invalid")))?;
        window.copy_from_slice(src);
        Ok(())
    }

    fn extensible_array_index_prefix_size(sizeof_addr: usize) -> Result<usize> {
        Self::checked_usize_add(
            4 + 1 + 1,
            sizeof_addr,
            "extensible array index block prefix size",
        )
    }

    fn extensible_array_index_inline_bytes(
        index_block_elements: usize,
        raw_element_size: usize,
    ) -> Result<usize> {
        Self::checked_usize_mul(
            index_block_elements,
            raw_element_size,
            "extensible array index block inline element span",
        )
    }

    fn extensible_array_index_data_block_addr_pos(
        index_block_addr: u64,
        index_block_elements: usize,
        raw_element_size: usize,
        sizeof_addr: usize,
        data_block_index: usize,
    ) -> Result<u64> {
        let offset = Self::checked_usize_add(
            Self::extensible_array_index_prefix_size(sizeof_addr)?,
            Self::extensible_array_index_inline_bytes(index_block_elements, raw_element_size)?,
            "extensible array data block address offset",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                Self::checked_usize_mul(
                    data_block_index,
                    sizeof_addr,
                    "extensible array data block address offset",
                )?,
                "extensible array data block address offset",
            )
        })?;
        Self::checked_u64_add(
            index_block_addr,
            Self::u64_from_usize(offset, "extensible array data block address offset")?,
            "extensible array data block address",
        )
    }

    fn extensible_array_index_super_block_addr_pos(
        index_block_addr: u64,
        index_block_elements: usize,
        raw_element_size: usize,
        index_block_data_block_addrs: usize,
        sizeof_addr: usize,
        super_block_index: usize,
    ) -> Result<u64> {
        let offset = Self::checked_usize_add(
            Self::extensible_array_index_prefix_size(sizeof_addr)?,
            Self::extensible_array_index_inline_bytes(index_block_elements, raw_element_size)?,
            "extensible array super block address offset",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                Self::checked_usize_mul(
                    index_block_data_block_addrs,
                    sizeof_addr,
                    "extensible array super block address offset",
                )?,
                "extensible array super block address offset",
            )
        })
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                Self::checked_usize_mul(
                    super_block_index,
                    sizeof_addr,
                    "extensible array super block address offset",
                )?,
                "extensible array super block address offset",
            )
        })?;
        Self::checked_u64_add(
            index_block_addr,
            Self::u64_from_usize(offset, "extensible array super block address offset")?,
            "extensible array super block address",
        )
    }

    pub(super) fn locate_extensible_array_element<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        element_index: usize,
    ) -> Result<u64> {
        if crate::io::reader::is_undef_addr(header.index_block_addr) {
            return Err(Error::Unsupported(
                "cannot update extensible-array chunk entry without an index block".into(),
            ));
        }
        Self::verify_extensible_array_index_block(reader, header_addr, header)?;
        let direct_count = usize::from(header.index_block_elements);
        let index_prefix_size = Self::checked_usize_add(
            4 + 1 + 1,
            usize::from(reader.sizeof_addr()),
            "extensible array index block offset",
        )?;
        if element_index < direct_count {
            let element_offset = Self::checked_usize_add(
                index_prefix_size,
                Self::checked_usize_mul(
                    element_index,
                    header.raw_element_size,
                    "extensible array index block element offset",
                )?,
                "extensible array index block element offset",
            )?;
            return Self::checked_u64_add(
                header.index_block_addr,
                Self::u64_from_usize(
                    element_offset,
                    "extensible array index block element offset",
                )?,
                "extensible array index block element address",
            );
        }

        let data_block_index = element_index - direct_count;
        if data_block_index < header.data_block_min_elements {
            let data_block_addr_offset = Self::checked_usize_add(
                index_prefix_size,
                Self::checked_usize_mul(
                    direct_count,
                    header.raw_element_size,
                    "extensible array data block address offset",
                )?,
                "extensible array data block address offset",
            )?;
            let data_block_addr_pos = Self::checked_u64_add(
                header.index_block_addr,
                Self::u64_from_usize(
                    data_block_addr_offset,
                    "extensible array data block address offset",
                )?,
                "extensible array data block address",
            )?;
            reader.seek(data_block_addr_pos)?;
            let data_block_addr = reader.read_addr()?;
            if crate::io::reader::is_undef_addr(data_block_addr) {
                return Err(Error::Unsupported(
                    "cannot update unallocated extensible-array data block".into(),
                ));
            }
            return Self::locate_extensible_array_data_block_element(
                reader,
                header_addr,
                header,
                data_block_addr,
                header.data_block_min_elements,
                [0, u64::from(header.index_block_elements)],
                data_block_index,
            );
        }

        Err(Error::Unsupported(
            "write_chunk cannot update extensible-array super-block entries yet".into(),
        ))
    }

    fn locate_existing_extensible_array_data_block_element<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        element_index: usize,
        allow_missing: bool,
    ) -> Result<Option<ExtensibleArrayDataBlockElement>> {
        if crate::io::reader::is_undef_addr(header.index_block_addr) {
            return Err(Error::Unsupported(
                "cannot update extensible-array chunk entry without an index block".into(),
            ));
        }
        Self::verify_extensible_array_index_block(reader, header_addr, header)?;
        let direct_count = usize::from(header.index_block_elements);
        if element_index < direct_count {
            return Err(Error::InvalidFormat(
                "extensible-array data-block update called for index-block element".into(),
            ));
        }

        let spillover_index = element_index - direct_count;
        let Some((super_block_index, super_info)) =
            Self::extensible_array_spillover_region(header, spillover_index)
        else {
            return Err(Error::Unsupported(
                "extensible-array update index exceeds supported array geometry".into(),
            ));
        };

        let super_start = usize::try_from(super_info.start_index).map_err(|_| {
            Error::InvalidFormat(
                "extensible array super block start index does not fit usize".into(),
            )
        })?;
        let index_in_super = spillover_index.checked_sub(super_start).ok_or_else(|| {
            Error::InvalidFormat("extensible array super block index underflow".into())
        })?;
        let local_data_block_index = index_in_super / super_info.data_block_elements;
        let element_in_block = index_in_super % super_info.data_block_elements;
        let data_block_offset = |block_index| {
            let span = Self::checked_usize_mul(
                block_index,
                super_info.data_block_elements,
                "extensible array data block span",
            )?;
            Self::checked_u64_add(
                super_info.start_index,
                Self::u64_from_usize(span, "extensible array data block span")?,
                "extensible array block offset",
            )
        };
        let local_offset = data_block_offset(local_data_block_index)?;
        // Earlier Rust writers stored the logical array index, including inline
        // elements. HDF5 stores a block offset relative to the spillover tiers.
        let legacy_offset = Self::checked_u64_add(
            local_offset,
            u64::from(header.index_block_elements),
            "extensible array block offset",
        )?;

        let sizeof_addr = usize::from(reader.sizeof_addr());
        let (data_block_addr, reference_offset, super_block_addr) =
            if super_block_index < header.index_block_super_blocks {
                let global_data_block_index = usize::try_from(super_info.start_data_block)
                    .map_err(|_| {
                        Error::InvalidFormat(
                            "extensible-array data-block start index does not fit usize".into(),
                        )
                    })
                    .and_then(|start| {
                        Self::checked_usize_add(
                            start,
                            local_data_block_index,
                            "extensible-array index data-block address index",
                        )
                    })?;
                if global_data_block_index >= header.index_block_data_block_addrs {
                    return Err(Error::InvalidFormat(
                        "extensible-array index data-block address is out of bounds".into(),
                    ));
                }
                let data_block_addr_pos = Self::extensible_array_index_data_block_addr_pos(
                    header.index_block_addr,
                    direct_count,
                    header.raw_element_size,
                    sizeof_addr,
                    global_data_block_index,
                )?;
                reader.seek(data_block_addr_pos)?;
                (
                    reader.read_addr()?,
                    data_block_offset(global_data_block_index)?,
                    None,
                )
            } else {
                let super_block_addr_index = super_block_index - header.index_block_super_blocks;
                let super_block_addr = Self::read_extensible_array_super_block_addr(
                    reader,
                    header,
                    super_block_addr_index,
                )?;
                if crate::io::reader::is_undef_addr(super_block_addr) {
                    if allow_missing {
                        return Ok(None);
                    }
                    return Err(Error::Unsupported(
                        "cannot update unallocated extensible-array super block".into(),
                    ));
                }
                (
                    Self::read_extensible_array_super_block_data_addr_from(
                        reader,
                        sizeof_addr,
                        super_block_addr,
                        header,
                        super_info,
                        local_data_block_index,
                    )?,
                    local_offset,
                    Some(super_block_addr),
                )
            };
        if crate::io::reader::is_undef_addr(data_block_addr) {
            if allow_missing {
                return Ok(None);
            }
            return Err(Error::Unsupported(
                "cannot update unallocated extensible-array data block".into(),
            ));
        }

        let page_index = if super_info.data_block_elements > header.max_data_block_page_elements {
            let super_block_addr = super_block_addr.ok_or_else(|| {
                Error::Unsupported(
                    "extensible-array index-block data pages require a super-block bitmap".into(),
                )
            })?;
            Self::verify_extensible_array_data_block_header(
                reader,
                header_addr,
                header,
                data_block_addr,
                [reference_offset, legacy_offset],
            )?;
            if header.max_data_block_page_elements == 0 {
                return Err(Error::InvalidFormat(
                    "extensible array paged data block has zero page elements".into(),
                ));
            }
            let page = element_in_block / header.max_data_block_page_elements;
            if !Self::extensible_array_page_initialized(
                reader,
                super_block_addr,
                header,
                super_info,
                local_data_block_index,
                page,
            )? {
                return Ok(None);
            }
            Some(page)
        } else {
            let _element_pos = Self::locate_extensible_array_data_block_element(
                reader,
                header_addr,
                header,
                data_block_addr,
                super_info.data_block_elements,
                [reference_offset, legacy_offset],
                element_in_block,
            )?;
            None
        };
        Ok(Some(ExtensibleArrayDataBlockElement {
            data_block_addr,
            data_block_elements: super_info.data_block_elements,
            element_in_block,
            page_index,
        }))
    }

    fn locate_extensible_array_data_block_element<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        data_block_addr: u64,
        data_block_elements: usize,
        expected_offsets: [u64; 2],
        element_index: usize,
    ) -> Result<u64> {
        Self::verify_extensible_array_data_block_header(
            reader,
            header_addr,
            header,
            data_block_addr,
            expected_offsets,
        )?;
        if data_block_elements > header.max_data_block_page_elements {
            return Err(Error::Unsupported(
                "write_chunk cannot update paged extensible-array data blocks without page context"
                    .into(),
            ));
        }
        let prefix_size = Self::checked_usize_add(
            4 + 1 + 1,
            usize::from(reader.sizeof_addr()),
            "extensible array data block element offset",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                usize::from(header.array_offset_size),
                "extensible array data block element offset",
            )
        })?;
        let element_offset = Self::checked_usize_add(
            prefix_size,
            Self::checked_usize_mul(
                element_index,
                header.raw_element_size,
                "extensible array data block element offset",
            )?,
            "extensible array data block element offset",
        )?;
        Self::checked_u64_add(
            data_block_addr,
            Self::u64_from_usize(element_offset, "extensible array data block element offset")?,
            "extensible array data block element address",
        )
    }

    fn verify_extensible_array_data_block_header<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        data_block_addr: u64,
        expected_offsets: [u64; 2],
    ) -> Result<()> {
        reader.seek(data_block_addr)?;
        let mut magic = [0u8; 4];
        reader.read_bytes_into(&mut magic)?;
        if magic != *b"EADB" {
            return Err(Error::InvalidFormat(
                "invalid extensible array data block magic".into(),
            ));
        }
        let version = reader.read_u8()?;
        let class_id = reader.read_u8()?;
        let owner = reader.read_addr()?;
        let stored_offset = reader.read_uint(header.array_offset_size)?;
        if version != 0
            || class_id != header.class_id
            || owner != header_addr
            || !expected_offsets.contains(&stored_offset)
        {
            return Err(Error::InvalidFormat(
                "extensible array data block header does not match index".into(),
            ));
        }
        Ok(())
    }

    fn verify_extensible_array_index_block<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
    ) -> Result<()> {
        reader.seek(header.index_block_addr)?;
        let mut magic = [0u8; 4];
        reader.read_bytes_into(&mut magic)?;
        if magic != *b"EAIB" {
            return Err(Error::InvalidFormat(
                "invalid extensible array index block magic".into(),
            ));
        }
        let version = reader.read_u8()?;
        let class_id = reader.read_u8()?;
        let owner = reader.read_addr()?;
        if version != 0 || class_id != header.class_id || owner != header_addr {
            return Err(Error::InvalidFormat(
                "extensible array index block header does not match array header".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn plan_extensible_array_chunk_write(
        &self,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        unfiltered_chunk_bytes: usize,
    ) -> Result<ExtensibleArrayChunkWrite> {
        let element_index = Self::array_chunk_index(info, chunk_coords, chunk_dims)?;
        let filtered = info
            .filter_pipeline
            .as_ref()
            .map(|pipeline| !pipeline.filters.is_empty())
            .unwrap_or(false);
        let chunk_size_len = if filtered {
            Self::filtered_chunk_size_len(
                info.layout.version,
                unfiltered_chunk_bytes,
                self.superblock.sizeof_size,
            )
        } else {
            0
        };
        Ok(ExtensibleArrayChunkWrite {
            element_index,
            filtered,
            chunk_size_len,
        })
    }

    pub(super) fn extensible_array_data_block_size(
        &self,
        header: &MutableExtensibleArrayHeader,
        data_block_elements: usize,
    ) -> Result<usize> {
        let pages = Self::extensible_array_data_block_pages(header, data_block_elements);
        let prefix_size = Self::checked_usize_add(
            4 + 1 + 1,
            usize::from(self.superblock.sizeof_addr),
            "extensible array data block size",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                usize::from(header.array_offset_size),
                "extensible array data block size",
            )
        })
        .and_then(|value| Self::checked_usize_add(value, 4, "extensible array data block size"))?;
        if pages == 0 {
            let element_bytes = Self::checked_usize_mul(
                data_block_elements,
                header.raw_element_size,
                "extensible array data block size",
            )?;
            Self::checked_usize_add(
                prefix_size,
                element_bytes,
                "extensible array data block size",
            )
        } else {
            let page_payload = Self::checked_usize_mul(
                header.max_data_block_page_elements,
                header.raw_element_size,
                "extensible array data block size",
            )?;
            let page_size =
                Self::checked_usize_add(page_payload, 4, "extensible array data block size")?;
            let page_bytes =
                Self::checked_usize_mul(pages, page_size, "extensible array data block size")?;
            Self::checked_usize_add(prefix_size, page_bytes, "extensible array data block size")
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Pure encoder for the EADB prefix (+ inline elements when the block
    /// is not paginated). Mirrors the serialize half of libhdf5's
    /// `H5EA__cache_dblock_serialize`: no I/O, caller-provided bytes out.
    fn encode_extensible_array_data_block_prefix_into(
        &self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        block_offset: u64,
        data_block_elements: usize,
        initial: Option<(usize, u64, u64, bool, usize)>,
        prefix: &mut Vec<u8>,
    ) -> Result<()> {
        let pages = Self::extensible_array_data_block_pages(header, data_block_elements);
        let prefix_size = Self::checked_usize_add(
            4 + 1 + 1,
            usize::from(self.superblock.sizeof_addr),
            "extensible array data block prefix size",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                usize::from(header.array_offset_size),
                "extensible array data block prefix size",
            )
        })?;
        let inline_bytes = if pages == 0 {
            Self::checked_usize_mul(
                data_block_elements,
                header.raw_element_size,
                "extensible array data block prefix size",
            )?
        } else {
            0
        };
        let capacity = Self::checked_usize_add(
            prefix_size,
            inline_bytes,
            "extensible array data block prefix size",
        )?;
        let sa = usize::from(self.superblock.sizeof_addr);
        let array_offset_size = usize::from(header.array_offset_size);
        prefix.clear();
        if prefix.capacity() < capacity {
            prefix.reserve(capacity);
        }
        prefix.extend_from_slice(b"EADB");
        prefix.push(0);
        prefix.push(header.class_id);
        let mut encoded = [0u8; 8];
        prefix.extend_from_slice(Self::encode_uint_le_into(
            header_addr,
            &mut encoded,
            sa,
            "extensible array data block header address",
        )?);
        prefix.extend_from_slice(Self::encode_uint_le_into(
            block_offset,
            &mut encoded,
            array_offset_size,
            "extensible array data block offset",
        )?);

        if pages == 0 {
            let mut fill_addr = [0u8; 8];
            let fill_addr = Self::undefined_addr_bytes_into(
                &mut fill_addr,
                sa,
                "extensible array data block address",
            )?;
            for idx in 0..data_block_elements {
                if let Some((initial_idx, chunk_addr, chunk_size, filtered, chunk_size_len)) =
                    initial
                {
                    if idx == initial_idx {
                        prefix.extend_from_slice(Self::encode_uint_le_into(
                            chunk_addr,
                            &mut encoded,
                            sa,
                            "extensible array data block chunk address",
                        )?);
                        if filtered {
                            prefix.extend_from_slice(Self::encode_uint_le_into(
                                chunk_size,
                                &mut encoded,
                                chunk_size_len,
                                "extensible array data block chunk size",
                            )?);
                            prefix.extend_from_slice(&0u32.to_le_bytes());
                        }
                        continue;
                    }
                }
                prefix.extend_from_slice(fill_addr);
                if initial
                    .map(|(_, _, _, filtered, _)| filtered)
                    .unwrap_or(false)
                {
                    let chunk_size_len = initial.map(|(_, _, _, _, len)| len).unwrap_or(0);
                    prefix.extend_from_slice(&[0u8; 8][..chunk_size_len]);
                    prefix.extend_from_slice(&0u32.to_le_bytes());
                }
            }
        }
        let checksum = checksum_metadata(prefix);
        prefix.extend_from_slice(&checksum.to_le_bytes());
        Ok(())
    }

    /// Allocate + encode + write an extensible-array data block. Composes
    /// `encode_extensible_array_data_block_prefix_into` with file I/O. C-side
    /// analogue: `H5EA__dblock_create`.
    pub(super) fn create_extensible_array_data_block(
        &mut self,
        header_addr: u64,
        header: &MutableExtensibleArrayHeader,
        block_offset: u64,
        data_block_elements: usize,
        initial: Option<(usize, u64, u64, bool, usize)>,
        initialized_page: Option<usize>,
    ) -> Result<u64> {
        let data_block_size = self.extensible_array_data_block_size(header, data_block_elements)?;
        let data_block_physical = self.append_aligned_extensible_array_zeros(data_block_size)?;
        let data_block_addr =
            self.logical_addr_from_physical(data_block_physical, "extensible array data block")?;

        let mut prefix = Vec::new();
        self.encode_extensible_array_data_block_prefix_into(
            header_addr,
            header,
            block_offset,
            data_block_elements,
            initial,
            &mut prefix,
        )?;
        self.write_handle
            .seek(SeekFrom::Start(data_block_physical))?;
        self.write_handle.write_all(&prefix)?;

        let pages = Self::extensible_array_data_block_pages(header, data_block_elements);
        if pages > 0 {
            if let Some(page_index) = initialized_page {
                let Some((initial_idx, chunk_addr, chunk_size, filtered, chunk_size_len)) = initial
                else {
                    return Err(Error::InvalidFormat(
                        "initialized extensible-array page requires an initial element".into(),
                    ));
                };
                self.write_extensible_array_page(
                    data_block_addr,
                    header,
                    page_index,
                    Some((
                        initial_idx % header.max_data_block_page_elements,
                        chunk_addr,
                        chunk_size,
                        filtered,
                        chunk_size_len,
                    )),
                )?;
            }
        }

        Ok(data_block_addr)
    }

    /// Pure encoder for one extensible-array data-block page (element
    /// records + trailing checksum). Mirrors the per-page serialize path
    /// in libhdf5's `H5EA__cache_dblk_page_serialize`.
    fn encode_extensible_array_data_block_page_into(
        &self,
        header: &MutableExtensibleArrayHeader,
        initial: Option<(usize, u64, u64, bool, usize)>,
        page: &mut Vec<u8>,
    ) -> Result<()> {
        let page_payload = Self::checked_usize_mul(
            header.max_data_block_page_elements,
            header.raw_element_size,
            "extensible array data block page size",
        )?;
        let page_size =
            Self::checked_usize_add(page_payload, 4, "extensible array data block page size")?;
        page.clear();
        if page.capacity() < page_size {
            page.reserve(page_size);
        }
        let sa = usize::from(self.superblock.sizeof_addr);
        let mut fill_addr = [0u8; 8];
        let fill_addr = Self::undefined_addr_bytes_into(
            &mut fill_addr,
            sa,
            "extensible array data block page address",
        )?;
        let mut encoded = [0u8; 8];
        for idx in 0..header.max_data_block_page_elements {
            if let Some((initial_idx, chunk_addr, chunk_size, filtered, chunk_size_len)) = initial {
                if idx == initial_idx {
                    page.extend_from_slice(Self::encode_uint_le_into(
                        chunk_addr,
                        &mut encoded,
                        sa,
                        "extensible array data block page chunk address",
                    )?);
                    if filtered {
                        page.extend_from_slice(Self::encode_uint_le_into(
                            chunk_size,
                            &mut encoded,
                            chunk_size_len,
                            "extensible array data block page chunk size",
                        )?);
                        page.extend_from_slice(&0u32.to_le_bytes());
                    }
                    continue;
                }
            }
            page.extend_from_slice(fill_addr);
            if initial
                .map(|(_, _, _, filtered, _)| filtered)
                .unwrap_or(false)
            {
                let chunk_size_len = initial.map(|(_, _, _, _, len)| len).unwrap_or(0);
                page.extend_from_slice(&[0u8; 8][..chunk_size_len]);
                page.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        let checksum = checksum_metadata(page);
        page.extend_from_slice(&checksum.to_le_bytes());
        Ok(())
    }

    /// Encode + write one extensible-array data-block page.
    fn write_extensible_array_page(
        &mut self,
        data_block_addr: u64,
        header: &MutableExtensibleArrayHeader,
        page_index: usize,
        initial: Option<(usize, u64, u64, bool, usize)>,
    ) -> Result<()> {
        let page_payload = Self::checked_usize_mul(
            header.max_data_block_page_elements,
            header.raw_element_size,
            "extensible array data block page size",
        )?;
        let page_size =
            Self::checked_usize_add(page_payload, 4, "extensible array data block page size")?;
        let prefix_size = Self::checked_usize_add(
            4 + 1 + 1,
            usize::from(self.superblock.sizeof_addr),
            "extensible array data block page address",
        )
        .and_then(|value| {
            Self::checked_usize_add(
                value,
                usize::from(header.array_offset_size),
                "extensible array data block page address",
            )
        })
        .and_then(|value| {
            Self::checked_usize_add(value, 4, "extensible array data block page address")
        })?;
        let page_offset = Self::checked_usize_add(
            prefix_size,
            Self::checked_usize_mul(
                page_index,
                page_size,
                "extensible array data block page address",
            )?,
            "extensible array data block page address",
        )?;
        let page_addr = Self::checked_u64_add(
            data_block_addr,
            Self::u64_from_usize(page_offset, "extensible array data block page address")?,
            "extensible array data block page address",
        )?;
        let mut page = Vec::with_capacity(page_size);
        self.encode_extensible_array_data_block_page_into(header, initial, &mut page)?;
        let page_addr = self.physical_addr(page_addr, "extensible array data page")?;
        self.write_handle.seek(SeekFrom::Start(page_addr))?;
        self.write_handle.write_all(&page)?;
        Ok(())
    }

    fn extensible_array_data_slot(
        &self,
        header: &MutableExtensibleArrayHeader,
        data_block_addr: u64,
        data_block_elements: usize,
        element_in_block: usize,
        page_index: Option<usize>,
    ) -> Result<((u64, usize), u64)> {
        const CONTEXT: &str = "extensible array data block element";
        let prefix = Self::checked_usize_add(
            Self::extensible_array_index_prefix_size(usize::from(self.superblock.sizeof_addr))?,
            usize::from(header.array_offset_size),
            CONTEXT,
        )?;
        let (region_addr, region_prefix, element_count, index) = if let Some(page_index) =
            page_index
        {
            let page_elements = header.max_data_block_page_elements;
            let page_payload =
                Self::checked_usize_mul(page_elements, header.raw_element_size, CONTEXT)?;
            let page_stride = Self::checked_usize_add(page_payload, 4, CONTEXT)?;
            let pages_offset = Self::checked_usize_add(prefix, 4, CONTEXT)?;
            let page_offset = Self::checked_usize_add(
                pages_offset,
                Self::checked_usize_mul(page_index, page_stride, CONTEXT)?,
                CONTEXT,
            )?;
            let page_addr = Self::checked_u64_add(
                data_block_addr,
                Self::u64_from_usize(page_offset, CONTEXT)?,
                CONTEXT,
            )?;
            (
                page_addr,
                0,
                page_elements,
                element_in_block % page_elements,
            )
        } else {
            if data_block_elements > header.max_data_block_page_elements {
                return Err(Error::Unsupported(
                    "write_chunk cannot update an unpaged view of a paged extensible-array data block"
                        .into(),
                ));
            }
            (
                data_block_addr,
                prefix,
                data_block_elements,
                element_in_block,
            )
        };
        let payload = Self::checked_usize_mul(element_count, header.raw_element_size, CONTEXT)?;
        let checksum_len = Self::checked_usize_add(region_prefix, payload, CONTEXT)?;
        let offset = Self::checked_usize_add(
            region_prefix,
            Self::checked_usize_mul(index, header.raw_element_size, CONTEXT)?,
            CONTEXT,
        )?;
        let element_addr =
            Self::checked_u64_add(region_addr, Self::u64_from_usize(offset, CONTEXT)?, CONTEXT)?;
        Ok(((region_addr, checksum_len), element_addr))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_extensible_array_data_block_element(
        &mut self,
        data_block_addr: u64,
        header: &MutableExtensibleArrayHeader,
        data_block_elements: usize,
        element_in_block: usize,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
        page_index: Option<usize>,
    ) -> Result<()> {
        let ((checksum_start, checksum_len), element_pos) = self.extensible_array_data_slot(
            header,
            data_block_addr,
            data_block_elements,
            element_in_block,
            page_index,
        )?;
        self.write_extensible_array_element(
            element_pos,
            chunk_addr,
            chunk_size,
            filtered,
            chunk_size_len,
        )?;
        self.write_handle.flush()?;
        let mut bytes = vec![0; checksum_len];
        let checksum_start =
            self.physical_addr(checksum_start, "extensible array data block checksum")?;
        self.read_fresh_bytes_into(checksum_start, &mut bytes)?;
        let checksum = checksum_metadata(&bytes);
        let checksum_addr = Self::checked_u64_add(
            checksum_start,
            Self::u64_from_usize(checksum_len, "extensible array data block checksum span")?,
            "extensible array data block checksum address",
        )?;
        self.write_handle.seek(SeekFrom::Start(checksum_addr))?;
        self.write_handle.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }

    pub(super) fn write_extensible_array_element(
        &mut self,
        element_pos: u64,
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<()> {
        let element_pos = self.physical_addr(element_pos, "extensible array element")?;
        self.write_handle.seek(SeekFrom::Start(element_pos))?;
        let mut addr_bytes = [0u8; 8];
        let chunk_addr = Self::encode_uint_le_into(
            chunk_addr,
            &mut addr_bytes,
            usize::from(self.superblock.sizeof_addr),
            "extensible array chunk address",
        )?;
        self.write_handle.write_all(chunk_addr)?;
        if filtered {
            self.write_uint_le(chunk_size, chunk_size_len)?;
            self.write_handle.write_all(&0u32.to_le_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{MutableExtensibleArrayHeader, MutableFile};

    fn mutable_header(max_data_block_page_elements: usize) -> MutableExtensibleArrayHeader {
        MutableExtensibleArrayHeader {
            class_id: 1,
            raw_element_size: 8,
            index_block_elements: 0,
            data_block_min_elements: 1,
            max_data_block_page_elements,
            max_index_set: 0,
            realized_elements: 0,
            index_block_addr: 0,
            array_offset_size: 1,
            index_block_super_blocks: 0,
            index_block_data_block_addrs: 0,
            index_block_super_block_addrs: 0,
            super_block_info: Vec::new(),
            derived_super_block_count: 0,
            super_block_count: 0,
            super_block_size: 0,
            data_block_count: 0,
            data_block_size: 0,
            checksum_pos: 0,
            super_block_count_pos: 0,
            super_block_size_pos: 0,
            data_block_count_pos: 0,
            data_block_size_pos: 0,
            max_index_set_pos: 0,
            realized_elements_pos: 0,
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn mutable_super_block_info_rejects_start_index_product_overflow() {
        let mut infos = Vec::new();
        let err = MutableFile::build_mutable_extensible_array_super_block_info_into(
            3,
            usize::MAX / 4 + 1,
            &mut infos,
        )
        .unwrap_err();
        assert!(err.to_string().contains("start index overflow"));
    }

    #[test]
    fn mutable_checked_helpers_reject_overflow() {
        assert!(MutableFile::checked_usize_add(usize::MAX, 1, "ea add").is_err());
        assert!(MutableFile::checked_usize_mul(usize::MAX, 2, "ea mul").is_err());
        assert!(MutableFile::checked_u64_add(u64::MAX, 1, "ea addr").is_err());
    }

    #[test]
    fn mutable_data_block_pages_includes_partial_final_page() {
        let header = mutable_header(2);

        assert_eq!(
            MutableFile::extensible_array_data_block_pages(&header, 2),
            0
        );
        assert_eq!(
            MutableFile::extensible_array_data_block_pages(&header, 3),
            2
        );
        assert_eq!(MutableFile::extensible_array_page_init_size(&header, 17), 2);
    }

    #[test]
    fn mutable_index_address_helpers_reject_overflow() {
        assert!(
            MutableFile::extensible_array_index_data_block_addr_pos(0, usize::MAX, 8, 8, 0)
                .is_err()
        );
        assert!(MutableFile::extensible_array_index_super_block_addr_pos(
            0,
            4,
            8,
            usize::MAX,
            8,
            0
        )
        .is_err());
    }

    #[test]
    fn header_relative_offset_rejects_out_of_bounds_field() {
        let err = MutableFile::header_relative_offset(20, 10, 8, 12, "test ea header").unwrap_err();
        assert!(err.to_string().contains("field exceeds"));
    }

    #[test]
    fn patch_header_uint_rejects_invalid_integer_width() {
        let mut header = [0u8; 16];
        let err =
            MutableFile::patch_header_uint(&mut header, 0, 9, 1, "test ea header").unwrap_err();
        assert!(err.to_string().contains("integer width is invalid"));
    }
}
