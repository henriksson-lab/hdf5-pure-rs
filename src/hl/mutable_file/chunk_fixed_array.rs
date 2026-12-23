use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::checksum::checksum_metadata;
use crate::format::chunk_grid::ChunkGrid;
use crate::format::fixed_array::{
    locate_fixed_array_slot, FixedArrayElement, FixedArrayElementLocation,
    UninitializedFixedArrayPage,
};
use crate::format::object_header;
use crate::io::reader::{is_undef_addr, UNDEF_ADDR};

use super::chunk_implicit::NewIndexChunks;
use super::MutableFile;

impl MutableFile {
    pub(super) fn allocate_fixed_array_for_resize(
        &mut self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
        allocate: impl FnOnce(&mut Self, &mut [FixedArrayElement], usize) -> Result<()>,
    ) -> Result<()> {
        let max_dims = info.dataspace.max_dims.as_deref().ok_or_else(|| {
            Error::InvalidFormat("early fixed-array growth requires maximum dimensions".into())
        })?;
        let count = Self::fixed_array_chunk_count(max_dims, chunk_dims)?;
        let (filtered, chunk_size_len) = self.array_chunk_entry_format(info, chunk_dims)?;
        let mut elements = Self::empty_fixed_array_elements(count, filtered)?;
        let page_bits = self.fixed_array_page_bits_from_layout(dataset_addr)?;
        let index_addr = info.layout.chunk_index_addr.unwrap_or(UNDEF_ADDR);
        if !is_undef_addr(index_addr) {
            let mut reader = self.inner.lock();
            let mut index = 0;
            crate::format::fixed_array::visit_fixed_array_chunks(
                &mut reader.reader,
                index_addr,
                filtered,
                chunk_size_len,
                |element| {
                    *elements.get_mut(index).ok_or_else(|| {
                        Error::InvalidFormat(
                            "fixed-array storage exceeds its maximum extent".into(),
                        )
                    })? = element;
                    index += 1;
                    Ok(())
                },
            )?;
        }
        allocate(self, &mut elements, chunk_size_len)?;
        let replacement_addr =
            self.append_fixed_array_chunk_index(&elements, page_bits, filtered, chunk_size_len)?;
        self.rewrite_fixed_array_layout_index_addr(dataset_addr, index_addr, replacement_addr)
    }

    pub(super) fn rebuild_fixed_array_for_resize(
        &mut self,
        dataset_addr: u64,
        index_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        new_dims: &[u64],
        chunk_dims: &[u64],
    ) -> Result<()> {
        let old_count = Self::fixed_array_chunk_count(&info.dataspace.dims, chunk_dims)?;
        let new_count = Self::fixed_array_chunk_count(new_dims, chunk_dims)?;
        if new_count == 0 {
            if !is_undef_addr(index_addr) {
                self.rewrite_fixed_array_layout_index_addr(dataset_addr, index_addr, UNDEF_ADDR)?;
            }
            return Ok(());
        }
        if is_undef_addr(index_addr) && old_count > 0 {
            // A fill-only dataset can stay unallocated when its extent changes.
            return Ok(());
        }

        let (filtered, chunk_size_len) = self.array_chunk_entry_format(info, chunk_dims)?;
        let old_grid = ChunkGrid::new(&info.dataspace.dims, chunk_dims)?;
        let new_grid = ChunkGrid::new(new_dims, chunk_dims)?;
        let mut elements = Self::empty_fixed_array_elements(new_count, filtered)?;
        if !is_undef_addr(index_addr) {
            let mut reader = self.inner.lock();
            let mut coords = Vec::new();
            let mut index = 0usize;
            crate::format::fixed_array::visit_fixed_array_chunks(
                &mut reader.reader,
                index_addr,
                filtered,
                chunk_size_len,
                |element| {
                    if index < old_count && !is_undef_addr(element.addr) {
                        old_grid.coords_into(index, &mut coords)?;
                        if coords
                            .iter()
                            .zip(new_dims)
                            .all(|(start, extent)| start < extent)
                        {
                            let slot = new_grid.index(&coords)?;
                            *elements.get_mut(slot).ok_or_else(|| {
                                Error::InvalidFormat(
                                    "resized fixed-array slot is out of bounds".into(),
                                )
                            })? = element;
                        }
                    }
                    index += 1;
                    Ok(())
                },
            )?;
        }

        let page_bits = self.fixed_array_page_bits_from_layout(dataset_addr)?;
        let new_index_addr =
            self.append_fixed_array_chunk_index(&elements, page_bits, filtered, chunk_size_len)?;
        self.rewrite_fixed_array_layout_index_addr(dataset_addr, index_addr, new_index_addr)
    }

    /// Create the fixed array of a chunked dataset that has none yet
    /// (H5D__farray_idx_create on the first chunk write), holding `chunks`.
    /// It has one slot per chunk of the maximum extent.
    pub(super) fn allocate_new_fixed_array_chunk_index(
        &mut self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunks: NewIndexChunks<'_>,
        chunk_dims: &[u64],
        mut allocate_chunk: impl FnMut(&mut Self, &[u64], usize) -> Result<(u64, u64)>,
    ) -> Result<()> {
        let max_dims = info
            .dataspace
            .max_dims
            .as_deref()
            .unwrap_or(&info.dataspace.dims);
        let count = Self::fixed_array_chunk_count(max_dims, chunk_dims)?;
        let (filtered, chunk_size_len) = self.array_chunk_entry_format(info, chunk_dims)?;
        let page_bits = self.fixed_array_page_bits_from_layout(dataset_addr)?;
        let mut elements = Self::empty_fixed_array_elements(count, filtered)?;
        let grid = Self::array_chunk_grid(info, chunk_dims)?;
        chunks.visit(chunk_dims, |offset| {
            let slot = grid.index(offset)?;
            if slot >= elements.len() {
                return Err(Error::InvalidFormat(
                    "fixed-array chunk slot is out of bounds".into(),
                ));
            }
            let (addr, len) = allocate_chunk(self, offset, chunk_size_len)?;
            elements[slot] = FixedArrayElement {
                addr,
                nbytes: filtered.then_some(len),
                filter_mask: 0,
            };
            Ok(())
        })?;
        let index_addr =
            self.append_fixed_array_chunk_index(&elements, page_bits, filtered, chunk_size_len)?;
        self.rewrite_fixed_array_layout_index_addr(dataset_addr, UNDEF_ADDR, index_addr)
    }

    fn empty_fixed_array_elements(count: usize, filtered: bool) -> Result<Vec<FixedArrayElement>> {
        let mut elements = Vec::new();
        elements.try_reserve_exact(count).map_err(|err| {
            Error::InvalidFormat(format!("fixed-array chunk index allocation failed: {err}"))
        })?;
        elements.resize(
            count,
            FixedArrayElement {
                addr: UNDEF_ADDR,
                nbytes: filtered.then_some(0),
                filter_mask: 0,
            },
        );
        Ok(elements)
    }

    pub(super) fn prune_fixed_array_chunks_outside_extent(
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
        let mut coords = Vec::new();
        let mut element_index = 0usize;
        let mut removed = Vec::new();
        crate::format::fixed_array::visit_fixed_array_chunks(
            &mut guard.reader,
            index_addr,
            filtered,
            chunk_size_len,
            |element| {
                if !is_undef_addr(element.addr) {
                    grid.coords_into(element_index, &mut coords)?;
                    if coords
                        .iter()
                        .zip(new_dims)
                        .any(|(start, extent)| start >= extent)
                    {
                        removed.push(element_index);
                    }
                }
                element_index += 1;
                Ok(())
            },
        )?;
        let mut regions = BTreeMap::<_, Vec<_>>::new();
        for index in removed {
            let location = crate::format::fixed_array::locate_fixed_array_element_with_checksum(
                &mut guard.reader,
                index_addr,
                filtered,
                chunk_size_len,
                index,
            )?;
            regions
                .entry((location.checksum_start, location.checksum_len))
                .or_default()
                .push(location.element_addr);
        }
        drop(guard);
        let element_size = usize::from(self.superblock.sizeof_addr)
            + if filtered { chunk_size_len + 4 } else { 0 };
        self.clear_array_chunk_slots(regions, element_size)
    }

    pub(super) fn validate_fixed_array_chunk_index(
        &self,
        index_addr: u64,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        unfiltered_chunk_bytes: usize,
    ) -> Result<()> {
        if is_undef_addr(index_addr) {
            return Err(Error::Unsupported(
                "cannot update an unallocated fixed-array chunk index".into(),
            ));
        }
        let element_index = Self::array_chunk_index(info, chunk_coords, chunk_dims)?;
        let (filtered, chunk_size_len) =
            self.fixed_array_chunk_format(info, unfiltered_chunk_bytes);
        let mut guard = self.inner.lock();
        if info.dataspace.dims.len() == 1 {
            let element_count = crate::format::fixed_array::fixed_array_stored_element_count(
                &mut guard.reader,
                index_addr,
            )?;
            if element_index >= element_count {
                drop(guard);
                self.fixed_array_growth_geometry(
                    dataset_addr,
                    info,
                    chunk_dims,
                    element_index,
                    element_count,
                )?;
                return Ok(());
            }
        }
        let (location, vacant_page) = locate_fixed_array_slot(
            &mut guard.reader,
            index_addr,
            filtered,
            chunk_size_len,
            element_index,
        )?;
        drop(guard);
        self.physical_addr(location.checksum_addr, "fixed-array checksum")?;
        if let Some(page) = vacant_page {
            let checksum_end = self
                .physical_addr(location.checksum_addr, "fixed-array page checksum")?
                .checked_add(4)
                .ok_or_else(|| Error::InvalidFormat("fixed-array page end overflow".into()))?;
            if checksum_end > self.superblock.eof_addr {
                return Err(Error::InvalidFormat(
                    "uninitialized fixed-array page exceeds the file's allocated storage".into(),
                ));
            }
            self.physical_addr(page.prefix_addr, "fixed-array prefix")?;
        }
        Ok(())
    }

    fn fixed_array_chunk_format(
        &self,
        info: &crate::hl::dataset::DatasetInfo,
        unfiltered_chunk_bytes: usize,
    ) -> (bool, usize) {
        let filtered = info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty());
        let chunk_size_len = if filtered {
            Self::filtered_chunk_size_len(
                info.layout.version,
                unfiltered_chunk_bytes,
                self.superblock.sizeof_size,
            )
        } else {
            0
        };
        (filtered, chunk_size_len)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rewrite_fixed_array_chunk(
        &mut self,
        index_addr: u64,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_size: u64,
        chunk_addr: u64,
        unfiltered_chunk_bytes: usize,
    ) -> Result<()> {
        let element_index = Self::array_chunk_index(info, chunk_coords, chunk_dims)?;
        let (filtered, chunk_size_len) =
            self.fixed_array_chunk_format(info, unfiltered_chunk_bytes);

        let mut guard = self.inner.lock();
        if info.dataspace.dims.len() == 1
            && element_index
                >= crate::format::fixed_array::fixed_array_stored_element_count(
                    &mut guard.reader,
                    index_addr,
                )?
        {
            let mut elements = Vec::new();
            crate::format::fixed_array::read_fixed_array_chunks_into(
                &mut guard.reader,
                index_addr,
                filtered,
                chunk_size_len,
                &mut elements,
            )?;
            drop(guard);
            return self.rebuild_grown_1d_fixed_array_chunk_index(
                index_addr,
                info,
                chunk_dims,
                chunk_size,
                chunk_addr,
                filtered,
                chunk_size_len,
                element_index,
                dataset_addr,
                elements,
            );
        }
        let (element_location, vacant_page) = locate_fixed_array_slot(
            &mut guard.reader,
            index_addr,
            filtered,
            chunk_size_len,
            element_index,
        )?;
        drop(guard);
        if let Some(page) = vacant_page {
            return self.initialize_fixed_array_page(
                element_location,
                page,
                &FixedArrayElement {
                    addr: chunk_addr,
                    nbytes: filtered.then_some(chunk_size),
                    filter_mask: 0,
                },
                filtered,
                chunk_size_len,
            );
        }

        let element_pos =
            self.physical_addr(element_location.element_addr, "fixed-array chunk element")?;
        let checksum_start =
            self.physical_addr(element_location.checksum_start, "fixed-array checksum span")?;
        let checksum_addr =
            self.physical_addr(element_location.checksum_addr, "fixed-array checksum")?;
        let sa = usize::from(self.superblock.sizeof_addr);
        self.write_handle.seek(SeekFrom::Start(element_pos))?;
        let mut encoded_addr = [0u8; 8];
        let chunk_addr = Self::encode_uint_le_into(
            chunk_addr,
            &mut encoded_addr,
            sa,
            "fixed array chunk address",
        )?;
        self.write_handle.write_all(chunk_addr)?;
        if filtered {
            self.write_uint_le(chunk_size, chunk_size_len)?;
            self.write_handle.write_all(&0u32.to_le_bytes())?;
        }
        self.rewrite_fixed_array_element_checksum(
            checksum_start,
            element_location.checksum_len,
            checksum_addr,
        )?;
        Ok(())
    }

    fn initialize_fixed_array_page(
        &mut self,
        location: FixedArrayElementLocation,
        page: UninitializedFixedArrayPage,
        element: &FixedArrayElement,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<()> {
        let address_width = usize::from(self.superblock.sizeof_addr);
        let record_size = address_width + if filtered { chunk_size_len + 4 } else { 0 };
        let payload_len = location.checksum_len;
        let image_len = payload_len
            .checked_add(4)
            .ok_or_else(|| Error::InvalidFormat("fixed-array page length overflow".into()))?;
        let within_page = Self::u64_to_usize(
            location
                .element_addr
                .checked_sub(location.checksum_start)
                .ok_or_else(|| {
                    Error::InvalidFormat("fixed-array element precedes its page".into())
                })?,
            "fixed-array element offset",
        )?;
        let mut image = Vec::new();
        image.try_reserve_exact(image_len).map_err(|err| {
            Error::InvalidFormat(format!("fixed-array page allocation failed: {err}"))
        })?;
        image.resize(payload_len, 0);
        for record in image.chunks_exact_mut(record_size) {
            record[..address_width].fill(u8::MAX);
        }
        let mut encoded = Vec::with_capacity(record_size);
        self.append_fixed_array_element(&mut encoded, element, filtered, chunk_size_len)?;
        image[within_page..within_page + record_size].copy_from_slice(&encoded);
        image.extend_from_slice(&checksum_metadata(&image).to_le_bytes());

        let page_pos = self.physical_addr(location.checksum_start, "fixed-array page")?;
        let prefix_pos = self.physical_addr(page.prefix_addr, "fixed-array prefix")?;
        let mut prefix = vec![0; page.prefix_len];
        self.read_fresh_bytes_into(prefix_pos, &mut prefix)?;
        prefix[page.bitmap_byte] |= page.bitmap_mask;
        let checksum_at = prefix.len() - 4;
        let checksum = checksum_metadata(&prefix[..checksum_at]);
        prefix[checksum_at..].copy_from_slice(&checksum.to_le_bytes());

        self.write_handle.seek(SeekFrom::Start(page_pos))?;
        self.write_handle.write_all(&image)?;
        self.write_handle.seek(SeekFrom::Start(prefix_pos))?;
        self.write_handle.write_all(&prefix)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild_grown_1d_fixed_array_chunk_index(
        &mut self,
        old_index_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
        chunk_size: u64,
        chunk_addr: u64,
        filtered: bool,
        chunk_size_len: usize,
        element_index: usize,
        dataset_addr: u64,
        mut elements: Vec<FixedArrayElement>,
    ) -> Result<()> {
        let (new_element_count, page_bits) = self.fixed_array_growth_geometry(
            dataset_addr,
            info,
            chunk_dims,
            element_index,
            elements.len(),
        )?;
        elements.resize(
            new_element_count,
            FixedArrayElement {
                addr: UNDEF_ADDR,
                nbytes: if filtered { Some(0) } else { None },
                filter_mask: 0,
            },
        );
        elements[element_index] = FixedArrayElement {
            addr: chunk_addr,
            nbytes: if filtered { Some(chunk_size) } else { None },
            filter_mask: 0,
        };

        let new_index_addr =
            self.append_fixed_array_chunk_index(&elements, page_bits, filtered, chunk_size_len)?;
        self.rewrite_fixed_array_layout_index_addr(dataset_addr, old_index_addr, new_index_addr)?;
        Ok(())
    }

    fn fixed_array_growth_geometry(
        &self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
        element_index: usize,
        existing_count: usize,
    ) -> Result<(usize, u8)> {
        let new_count = Self::fixed_array_chunk_count(&info.dataspace.dims, chunk_dims)?;
        if element_index >= new_count {
            return Err(Error::InvalidFormat(
                "fixed-array chunk coordinate is outside resized extent".into(),
            ));
        }
        if new_count <= existing_count {
            return Err(Error::InvalidFormat(
                "fixed-array rebuild called without growth".into(),
            ));
        }
        let page_bits = self.fixed_array_page_bits_from_layout(dataset_addr)?;
        Self::fixed_array_page_elements(page_bits)?;
        Ok((new_count, page_bits))
    }

    fn fixed_array_chunk_count(shape: &[u64], chunk_dims: &[u64]) -> Result<usize> {
        if shape.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(
                "dataset rank does not match chunk rank".into(),
            ));
        }
        shape
            .iter()
            .zip(chunk_dims)
            .try_fold(1, |total: usize, (&extent, &chunk)| {
                if chunk == 0 {
                    return Err(Error::InvalidFormat("zero chunk dimension".into()));
                }
                let count = Self::u64_to_usize(extent.div_ceil(chunk), "fixed-array chunk count")?;
                total
                    .checked_mul(count)
                    .ok_or_else(|| Error::InvalidFormat("fixed-array chunk count overflow".into()))
            })
    }

    fn fixed_array_page_bits_from_layout(&self, dataset_addr: u64) -> Result<u8> {
        let location = self.find_message_in_oh(dataset_addr, object_header::MSG_LAYOUT)?;
        let mut layout = vec![0; location.msg_data_len];
        let layout_pos = self.physical_addr(location.msg_data_offset, "data layout message")?;
        self.read_fresh_bytes_into(layout_pos, &mut layout)?;
        let page_bits_offset = Self::fixed_array_layout_page_bits_offset(&layout)?;
        Ok(layout[page_bits_offset])
    }

    fn fixed_array_layout_page_bits_offset(layout: &[u8]) -> Result<usize> {
        if layout.len() < 7 || layout[0] != 4 || layout[1] != 2 {
            return Err(Error::InvalidFormat(
                "expected v4 chunked fixed-array layout message".into(),
            ));
        }
        let ndims = usize::from(layout[3]);
        let dim_width = usize::from(layout[4]);
        if ndims == 0 || dim_width == 0 || dim_width > 8 {
            return Err(Error::InvalidFormat(
                "invalid fixed-array layout dimension encoding".into(),
            ));
        }
        let index_type_offset = 5usize
            .checked_add(ndims.checked_mul(dim_width).ok_or_else(|| {
                Error::InvalidFormat("fixed-array layout dimension span overflow".into())
            })?)
            .ok_or_else(|| Error::InvalidFormat("fixed-array layout offset overflow".into()))?;
        if layout.get(index_type_offset).copied() != Some(3) {
            return Err(Error::InvalidFormat(
                "layout message is not a fixed-array chunk index".into(),
            ));
        }
        let page_bits_offset = index_type_offset
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("fixed-array layout offset overflow".into()))?;
        if page_bits_offset >= layout.len() {
            return Err(Error::InvalidFormat(
                "fixed-array layout message is truncated".into(),
            ));
        }
        Ok(page_bits_offset)
    }

    fn rewrite_fixed_array_layout_index_addr(
        &mut self,
        dataset_addr: u64,
        old_index_addr: u64,
        new_index_addr: u64,
    ) -> Result<()> {
        let location = self.find_message_in_oh(dataset_addr, object_header::MSG_LAYOUT)?;
        let mut layout = vec![0; location.msg_data_len];
        let layout_pos = self.physical_addr(location.msg_data_offset, "data layout message")?;
        self.read_fresh_bytes_into(layout_pos, &mut layout)?;
        let page_bits_offset = Self::fixed_array_layout_page_bits_offset(&layout)?;
        let addr_offset = page_bits_offset.checked_add(1).ok_or_else(|| {
            Error::InvalidFormat("fixed-array layout address offset overflow".into())
        })?;
        let sa = usize::from(self.superblock.sizeof_addr);
        let addr_end = addr_offset.checked_add(sa).ok_or_else(|| {
            Error::InvalidFormat("fixed-array layout address offset overflow".into())
        })?;
        if addr_end > layout.len() {
            return Err(Error::InvalidFormat(
                "fixed-array layout address field is truncated".into(),
            ));
        }
        let mut old_encoded = [0u8; 8];
        let old_encoded =
            Self::encode_fixed_array_layout_address(old_index_addr, &mut old_encoded, sa)?;
        if layout[addr_offset..addr_end] != *old_encoded {
            return Err(Error::InvalidFormat(
                "fixed-array layout address does not match current chunk index".into(),
            ));
        }

        let mut encoded = [0u8; 8];
        let encoded = Self::encode_fixed_array_layout_address(new_index_addr, &mut encoded, sa)?;
        self.write_handle.seek(SeekFrom::Start(
            layout_pos
                .checked_add(Self::usize_to_u64(
                    addr_offset,
                    "fixed-array layout address offset",
                )?)
                .ok_or_else(|| {
                    Error::InvalidFormat("fixed-array layout address position overflow".into())
                })?,
        ))?;
        self.write_handle.write_all(encoded)?;
        if let Some((oh_start, oh_check_len)) = location.v2_checksum {
            self.rewrite_oh_checksum(oh_start, oh_check_len)?;
        }
        Ok(())
    }

    fn encode_fixed_array_layout_address(
        addr: u64,
        out: &mut [u8; 8],
        width: usize,
    ) -> Result<&[u8]> {
        if is_undef_addr(addr) {
            Self::undefined_addr_bytes_into(out, width, "fixed-array layout address")
        } else {
            Self::encode_uint_le_into(addr, out, width, "fixed-array layout address")
        }
    }

    fn append_fixed_array_chunk_index(
        &mut self,
        elements: &[FixedArrayElement],
        page_bits: u8,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<u64> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let ss = usize::from(self.superblock.sizeof_size);
        let page_elements = Self::fixed_array_page_elements(page_bits)?;
        let raw_element_size = if filtered {
            sa.checked_add(chunk_size_len)
                .and_then(|value| value.checked_add(4))
                .ok_or_else(|| {
                    Error::InvalidFormat("fixed-array raw element size overflow".into())
                })?
        } else {
            sa
        };
        let class_id = if filtered { 1 } else { 0 };
        let header_len = 4usize
            .checked_add(1)
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(ss))
            .and_then(|value| value.checked_add(sa))
            .and_then(|value| value.checked_add(4))
            .ok_or_else(|| Error::InvalidFormat("fixed-array header size overflow".into()))?;
        let data_block = self.encode_fixed_array_data_block(
            elements,
            page_bits,
            page_elements,
            raw_element_size,
            class_id,
            filtered,
            chunk_size_len,
            0,
        )?;
        let header_physical = self.append_aligned_zeros(header_len, 8)?;
        let header_addr =
            self.logical_addr_from_physical(header_physical, "fixed-array header address")?;
        let data_physical = self.append_aligned_zeros(data_block.len(), 8)?;
        let data_addr =
            self.logical_addr_from_physical(data_physical, "fixed-array data block address")?;

        let data_block = self.encode_fixed_array_data_block(
            elements,
            page_bits,
            page_elements,
            raw_element_size,
            class_id,
            filtered,
            chunk_size_len,
            header_addr,
        )?;
        self.write_handle.seek(SeekFrom::Start(data_physical))?;
        self.write_handle.write_all(&data_block)?;

        let mut header = Vec::with_capacity(header_len);
        header.extend_from_slice(b"FAHD");
        header.push(0);
        header.push(class_id);
        header.push(
            u8::try_from(raw_element_size).map_err(|_| {
                Error::InvalidFormat("fixed-array raw element size exceeds u8".into())
            })?,
        );
        header.push(page_bits);
        self.append_uint_le_to_vec(
            &mut header,
            Self::usize_to_u64(elements.len(), "fixed-array element count")?,
            ss,
            "fixed-array element count",
        )?;
        self.append_uint_le_to_vec(&mut header, data_addr, sa, "fixed-array data block address")?;
        let checksum = checksum_metadata(&header);
        header.extend_from_slice(&checksum.to_le_bytes());
        self.write_handle.seek(SeekFrom::Start(header_physical))?;
        self.write_handle.write_all(&header)?;
        Ok(header_addr)
    }

    fn fixed_array_page_elements(page_bits: u8) -> Result<usize> {
        if page_bits == 0 {
            return Err(Error::InvalidFormat(
                "fixed-array chunk page bits must be positive".into(),
            ));
        }
        1usize
            .checked_shl(u32::from(page_bits))
            .ok_or_else(|| Error::InvalidFormat("fixed-array page element count overflow".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_fixed_array_data_block(
        &self,
        elements: &[FixedArrayElement],
        page_bits: u8,
        page_elements: usize,
        raw_element_size: usize,
        class_id: u8,
        filtered: bool,
        chunk_size_len: usize,
        header_addr: u64,
    ) -> Result<Vec<u8>> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let prefix_payload_len = 4usize
            .checked_add(1)
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(sa))
            .ok_or_else(|| Error::InvalidFormat("fixed-array data block prefix overflow".into()))?;
        let paginated = elements.len() > page_elements;
        let mut data = Vec::new();
        data.extend_from_slice(b"FADB");
        data.push(0);
        data.push(class_id);
        self.append_uint_le_to_vec(
            &mut data,
            header_addr,
            sa,
            "fixed-array data block owner address",
        )?;
        if paginated {
            let page_count = elements.len().div_ceil(page_elements);
            let page_init_len = page_count.div_ceil(8);
            let page_init_start = data.len();
            data.resize(page_init_start + page_init_len, 0);
            for page_index in 0..page_count {
                data[page_init_start + page_index / 8] |= 0x80 >> (page_index % 8);
            }
            let prefix_checksum = checksum_metadata(&data);
            data.extend_from_slice(&prefix_checksum.to_le_bytes());
            for page in elements.chunks(page_elements) {
                let page_start = data.len();
                for element in page {
                    self.append_fixed_array_element(&mut data, element, filtered, chunk_size_len)?;
                }
                let checksum = checksum_metadata(&data[page_start..]);
                data.extend_from_slice(&checksum.to_le_bytes());
            }
        } else {
            debug_assert_eq!(data.len(), prefix_payload_len);
            for element in elements {
                self.append_fixed_array_element(&mut data, element, filtered, chunk_size_len)?;
            }
            let checksum = checksum_metadata(&data);
            data.extend_from_slice(&checksum.to_le_bytes());
        }
        let expected_min = prefix_payload_len
            .checked_add(
                elements
                    .len()
                    .checked_mul(raw_element_size)
                    .ok_or_else(|| {
                        Error::InvalidFormat("fixed-array data block payload overflow".into())
                    })?,
            )
            .ok_or_else(|| Error::InvalidFormat("fixed-array data block size overflow".into()))?;
        if !paginated && data.len() != expected_min + 4 {
            return Err(Error::InvalidFormat(
                "fixed-array data block size accounting mismatch".into(),
            ));
        }
        let _ = page_bits;
        Ok(data)
    }

    fn append_fixed_array_element(
        &self,
        out: &mut Vec<u8>,
        element: &FixedArrayElement,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<()> {
        let sa = usize::from(self.superblock.sizeof_addr);
        self.append_uint_le_to_vec(out, element.addr, sa, "fixed-array chunk address")?;
        if filtered {
            self.append_uint_le_to_vec(
                out,
                element.nbytes.unwrap_or(0),
                chunk_size_len,
                "fixed-array filtered chunk size",
            )?;
            out.extend_from_slice(&element.filter_mask.to_le_bytes());
        }
        Ok(())
    }

    fn append_uint_le_to_vec(
        &self,
        out: &mut Vec<u8>,
        value: u64,
        size: usize,
        context: &str,
    ) -> Result<()> {
        let mut bytes = [0u8; 8];
        let bytes = Self::encode_uint_le_into(value, &mut bytes, size, context)?;
        out.extend_from_slice(bytes);
        Ok(())
    }

    fn rewrite_fixed_array_element_checksum(
        &mut self,
        checksum_start: u64,
        checksum_len: usize,
        checksum_addr: u64,
    ) -> Result<()> {
        self.write_handle.flush()?;
        let mut reader = std::fs::File::open(&self.path)?;
        reader.seek(SeekFrom::Start(checksum_start))?;
        let mut bytes = vec![0; checksum_len];
        reader.read_exact(&mut bytes)?;
        let checksum = checksum_metadata(&bytes);
        let checksum_end = checksum_addr
            .checked_add(4)
            .ok_or_else(|| Error::InvalidFormat("fixed array checksum address overflow".into()))?;
        let file_len = reader.metadata()?.len();
        if checksum_end > file_len {
            return Err(Error::InvalidFormat(
                "fixed array checksum address exceeds file size".into(),
            ));
        }
        self.write_handle.seek(SeekFrom::Start(checksum_addr))?;
        self.write_handle.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }
}
