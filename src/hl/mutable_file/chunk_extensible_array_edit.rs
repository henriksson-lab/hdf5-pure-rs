//! In-memory editing of an existing extensible-array chunk index.
//!
//! libhdf5 stores chunk addresses through `H5EA_set`, which finds (and with
//! `H5EA__LOOKUP_CREATE` creates) the index block, super block, data block
//! or data-block page holding the element, and lets the metadata cache write
//! each dirtied block back once. The editor does the same: every block it
//! touches is read from the file once, patched in memory, and written back
//! (with its checksum) by `finish_extensible_array_chunk_editor`. Blocks the
//! update needs are allocated at the end of the file when first needed.

use std::collections::BTreeMap;
use std::io::{Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::checksum::checksum_metadata;
use crate::format::chunk_grid::ChunkGrid;
use crate::io::reader::is_undef_addr;

use super::chunk_extensible_array::{
    MutableExtensibleArrayHeader, MutableExtensibleArraySuperBlockInfo,
};
use super::MutableFile;

/// One checksummed metadata block (or data-block page) held in memory:
/// the checksum covers all bytes but the trailing four, which hold it.
struct ExtensibleArrayRegion {
    bytes: Vec<u8>,
    dirty: bool,
}

/// Where an element lives: the region holding it and its byte offset there.
struct ExtensibleArrayElementSlot {
    region_addr: u64,
    offset: usize,
}

pub(super) struct ExtensibleArrayChunkEditor {
    header_addr: u64,
    header: MutableExtensibleArrayHeader,
    grid: ChunkGrid,
    filtered: bool,
    chunk_size_len: usize,
    /// Blocks and pages read or created so far, by logical address.
    regions: BTreeMap<u64, ExtensibleArrayRegion>,
    header_dirty: bool,
}

impl ExtensibleArrayChunkEditor {
    /// Width of the stored chunk size in a filtered element, else 0.
    pub(super) fn chunk_size_width(&self) -> usize {
        self.chunk_size_len
    }
}

impl MutableFile {
    /// Open the extensible array at `header_addr` for chunk updates
    /// (`H5EA_open`): read and check its header once.
    pub(super) fn open_extensible_array_chunk_editor(
        &mut self,
        header_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
        unfiltered_chunk_bytes: usize,
    ) -> Result<ExtensibleArrayChunkEditor> {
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
        let grid = Self::array_chunk_grid(info, chunk_dims)?;
        let mut header = {
            let mut guard = self.inner.lock();
            Self::read_extensible_array_header(
                &mut guard.reader,
                header_addr,
                filtered,
                chunk_size_len,
            )?
        };
        if is_undef_addr(header.index_block_addr) {
            return Err(Error::Unsupported(
                "write_chunk cannot create a missing extensible-array index block yet".into(),
            ));
        }
        Self::ensure_mutable_extensible_array_super_block_info(&mut header)?;
        Ok(ExtensibleArrayChunkEditor {
            header_addr,
            header,
            grid,
            filtered,
            chunk_size_len,
            regions: BTreeMap::new(),
            header_dirty: false,
        })
    }

    /// Store one chunk in the array at `header_addr`: open, set, finish.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn store_extensible_array_chunk(
        &mut self,
        header_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_size: u64,
        chunk_addr: u64,
        unfiltered_chunk_bytes: usize,
    ) -> Result<()> {
        let mut editor = self.open_extensible_array_chunk_editor(
            header_addr,
            info,
            chunk_dims,
            unfiltered_chunk_bytes,
        )?;
        self.set_extensible_array_chunk(&mut editor, chunk_coords, chunk_addr, chunk_size)?;
        self.finish_extensible_array_chunk_editor(editor)
    }

    /// Store a chunk's address (and stored size, for filtered chunks) as the
    /// array element for `chunk_coords`, creating the blocks it needs
    /// (`H5EA_set` through `H5EA__lookup_elmt` with `H5EA__LOOKUP_CREATE`).
    pub(super) fn set_extensible_array_chunk(
        &mut self,
        editor: &mut ExtensibleArrayChunkEditor,
        chunk_coords: &[u64],
        chunk_addr: u64,
        chunk_size: u64,
    ) -> Result<()> {
        let element_index = editor.grid.index(chunk_coords)?;
        Self::validate_extensible_array_growth(&mut editor.header, element_index)?;
        let slot = self.locate_or_create_extensible_array_element(editor, element_index)?;
        let sa = usize::from(self.superblock.sizeof_addr);
        let raw_element_size = editor.header.raw_element_size;
        let (filtered, chunk_size_len) = (editor.filtered, editor.chunk_size_len);
        let region = Self::extensible_array_region_mut(editor, slot.region_addr)?;
        let element = region
            .bytes
            .get_mut(slot.offset..slot.offset + raw_element_size)
            .ok_or_else(|| {
                Error::InvalidFormat("extensible-array element lies outside its block".into())
            })?;
        Self::encode_extensible_array_element_into(
            element,
            chunk_addr,
            chunk_size,
            filtered,
            chunk_size_len,
            sa,
        )?;
        region.dirty = true;
        let next = Self::usize_to_u64(element_index, "extensible-array element index")?
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("extensible-array max index overflow".into()))?;
        if next > editor.header.max_index_set {
            editor.header.max_index_set = next;
            editor.header_dirty = true;
        }
        Ok(())
    }

    /// Write every block the editor changed back to the file once, with
    /// its checksum, then the header if its statistics changed.
    pub(super) fn finish_extensible_array_chunk_editor(
        &mut self,
        editor: ExtensibleArrayChunkEditor,
    ) -> Result<()> {
        for (addr, region) in &editor.regions {
            if !region.dirty {
                continue;
            }
            let check_len = region.bytes.len().checked_sub(4).ok_or_else(|| {
                Error::InvalidFormat("extensible-array block is too small".into())
            })?;
            let checksum = checksum_metadata(&region.bytes[..check_len]);
            let physical = self.physical_addr(*addr, "extensible-array block")?;
            self.write_handle.seek(SeekFrom::Start(physical))?;
            self.write_handle.write_all(&region.bytes[..check_len])?;
            self.write_handle.write_all(&checksum.to_le_bytes())?;
        }
        if editor.header_dirty {
            let header = &editor.header;
            self.rewrite_extensible_array_header_counts(
                editor.header_addr,
                header,
                header.max_index_set,
                header.realized_elements,
                Some((header.data_block_count, header.data_block_size)),
                Some((header.super_block_count, header.super_block_size)),
            )?;
        }
        Ok(())
    }

    /// Traverse from the index block to the element's slot, creating the
    /// super block, data block or page on the way when missing.
    fn locate_or_create_extensible_array_element(
        &mut self,
        editor: &mut ExtensibleArrayChunkEditor,
        element_index: usize,
    ) -> Result<ExtensibleArrayElementSlot> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let index_block_addr = editor.header.index_block_addr;
        self.load_extensible_array_index_block(editor)?;
        let index_prefix = Self::extensible_array_index_prefix_size(sa)?;
        let direct_count = usize::from(editor.header.index_block_elements);
        if element_index < direct_count {
            return Ok(ExtensibleArrayElementSlot {
                region_addr: index_block_addr,
                offset: Self::checked_usize_add(
                    index_prefix,
                    Self::checked_usize_mul(
                        element_index,
                        editor.header.raw_element_size,
                        "extensible-array index block element offset",
                    )?,
                    "extensible-array index block element offset",
                )?,
            });
        }

        let spillover_index = element_index - direct_count;
        let (super_block_index, super_info) =
            Self::extensible_array_spillover_region(&editor.header, spillover_index)
                .map(|(index, info)| (index, info.clone()))
                .ok_or_else(|| {
                    Error::Unsupported("extensible-array insert exceeds array geometry".into())
                })?;
        let super_start = Self::u64_to_usize(
            super_info.start_index,
            "extensible-array super block start index",
        )?;
        let element_in_super = spillover_index - super_start;
        let inline_bytes = Self::extensible_array_index_inline_bytes(
            direct_count,
            editor.header.raw_element_size,
        )?;
        let index_addrs_start = Self::checked_usize_add(
            index_prefix,
            inline_bytes,
            "extensible-array index block address offset",
        )?;

        if super_block_index < editor.header.index_block_super_blocks {
            // The data block's address is in the index block.
            let data_block_index = Self::checked_usize_add(
                Self::u64_to_usize(
                    super_info.start_data_block,
                    "extensible-array data-block start index",
                )?,
                element_in_super / super_info.data_block_elements,
                "extensible-array index data-block address index",
            )?;
            if data_block_index >= editor.header.index_block_data_block_addrs {
                return Err(Error::InvalidFormat(
                    "extensible-array index data-block address is out of bounds".into(),
                ));
            }
            let addr_offset = Self::checked_usize_add(
                index_addrs_start,
                Self::checked_usize_mul(
                    data_block_index,
                    sa,
                    "extensible-array data block address offset",
                )?,
                "extensible-array data block address offset",
            )?;
            // libhdf5 stores start_idx + dblk_idx * dblk_nelmts with the
            // index block's (global) data-block index here.
            let block_offset = Self::checked_u64_add(
                super_info.start_index,
                Self::u64_from_usize(
                    Self::checked_usize_mul(
                        data_block_index,
                        super_info.data_block_elements,
                        "extensible-array data block offset",
                    )?,
                    "extensible-array data block offset",
                )?,
                "extensible-array data block offset",
            )?;
            let data_block_addr = self.child_extensible_array_data_block(
                editor,
                index_block_addr,
                addr_offset,
                &super_info,
                block_offset,
            )?;
            return Self::extensible_array_unpaged_slot(
                &editor.header,
                sa,
                data_block_addr,
                super_info.data_block_elements,
                element_in_super % super_info.data_block_elements,
            );
        }

        // The data block's address is in a super block.
        let super_slot = super_block_index - editor.header.index_block_super_blocks;
        if super_slot >= editor.header.index_block_super_block_addrs {
            return Err(Error::InvalidFormat(
                "extensible-array super-block address is out of bounds".into(),
            ));
        }
        let super_addr_offset = Self::checked_usize_add(
            index_addrs_start,
            Self::checked_usize_mul(
                Self::checked_usize_add(
                    editor.header.index_block_data_block_addrs,
                    super_slot,
                    "extensible-array super block address offset",
                )?,
                sa,
                "extensible-array super block address offset",
            )?,
            "extensible-array super block address offset",
        )?;
        let super_block_addr =
            self.child_extensible_array_super_block(editor, super_addr_offset, &super_info)?;

        let local_data_block = element_in_super / super_info.data_block_elements;
        let element_in_block = element_in_super % super_info.data_block_elements;
        let super_prefix = Self::extensible_array_block_prefix_size(&editor.header, sa)?;
        let page_init_bytes = Self::checked_usize_mul(
            super_info.data_blocks,
            Self::extensible_array_page_init_size(&editor.header, super_info.data_block_elements),
            "extensible-array super block page-init size",
        )?;
        let data_addr_offset = Self::checked_usize_add(
            Self::checked_usize_add(
                super_prefix,
                page_init_bytes,
                "extensible-array super block address offset",
            )?,
            Self::checked_usize_mul(
                local_data_block,
                sa,
                "extensible-array super block address offset",
            )?,
            "extensible-array super block address offset",
        )?;
        // Super-block data blocks store start_idx + local dblk_idx *
        // dblk_nelmts.
        let block_offset = Self::checked_u64_add(
            super_info.start_index,
            Self::u64_from_usize(
                Self::checked_usize_mul(
                    local_data_block,
                    super_info.data_block_elements,
                    "extensible-array data block offset",
                )?,
                "extensible-array data block offset",
            )?,
            "extensible-array data block offset",
        )?;
        let data_block_addr = self.child_extensible_array_data_block(
            editor,
            super_block_addr,
            data_addr_offset,
            &super_info,
            block_offset,
        )?;
        if Self::extensible_array_data_block_pages(&editor.header, super_info.data_block_elements)
            == 0
        {
            return Self::extensible_array_unpaged_slot(
                &editor.header,
                sa,
                data_block_addr,
                super_info.data_block_elements,
                element_in_block,
            );
        }

        let page_elements = editor.header.max_data_block_page_elements;
        let page_index = element_in_block / page_elements;
        let page_addr =
            Self::extensible_array_page_addr(&editor.header, sa, data_block_addr, page_index)?;
        self.ensure_extensible_array_page(
            editor,
            super_block_addr,
            &super_info,
            local_data_block,
            page_index,
            page_addr,
        )?;
        Ok(ExtensibleArrayElementSlot {
            region_addr: page_addr,
            offset: Self::checked_usize_mul(
                element_in_block % page_elements,
                editor.header.raw_element_size,
                "extensible-array page element offset",
            )?,
        })
    }

    /// Follow (or create) the data block whose address is at
    /// `addr_offset` in the block at `parent_addr`.
    fn child_extensible_array_data_block(
        &mut self,
        editor: &mut ExtensibleArrayChunkEditor,
        parent_addr: u64,
        addr_offset: usize,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        block_offset: u64,
    ) -> Result<u64> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let parent = Self::extensible_array_region_mut(editor, parent_addr)?;
        let addr = Self::decode_extensible_array_addr(&parent.bytes, addr_offset, sa)?;
        if !is_undef_addr(addr) {
            let size = self.extensible_array_data_block_load_size(
                &editor.header,
                super_info.data_block_elements,
            )?;
            self.load_extensible_array_region(editor, addr, size)?;
            Self::check_extensible_array_data_block_prefix(
                &editor.header,
                editor.header_addr,
                sa,
                &editor.regions[&addr].bytes,
                block_offset,
            )?;
            return Ok(addr);
        }

        // H5EA__dblock_create: allocate the whole block; a paged block
        // writes only its prefix, and each page when first used.
        let data_block_size =
            self.extensible_array_data_block_size(&editor.header, super_info.data_block_elements)?;
        let physical = self.append_aligned_extensible_array_zeros(data_block_size)?;
        let addr = self.logical_addr_from_physical(physical, "extensible-array data block")?;
        let mut image = Vec::new();
        self.encode_extensible_array_data_block_prefix_into(
            editor.header_addr,
            &editor.header,
            block_offset,
            super_info.data_block_elements,
            &mut image,
        )?;
        editor.regions.insert(
            addr,
            ExtensibleArrayRegion {
                bytes: image,
                dirty: true,
            },
        );
        let parent = Self::extensible_array_region_mut(editor, parent_addr)?;
        Self::encode_extensible_array_addr_into(&mut parent.bytes, addr_offset, addr, sa)?;
        parent.dirty = true;

        let header = &mut editor.header;
        header.data_block_count = Self::checked_u64_add(
            header.data_block_count,
            1,
            "extensible-array data block count",
        )?;
        header.data_block_size = Self::checked_u64_add(
            header.data_block_size,
            Self::u64_from_usize(data_block_size, "extensible-array data block size")?,
            "extensible-array data block size",
        )?;
        header.realized_elements = Self::checked_u64_add(
            header.realized_elements,
            Self::u64_from_usize(
                super_info.data_block_elements,
                "extensible-array data block elements",
            )?,
            "extensible-array realized element count",
        )?;
        editor.header_dirty = true;
        Ok(addr)
    }

    /// Follow (or create, `H5EA__sblock_create`) the super block whose
    /// address is at `addr_offset` in the index block.
    fn child_extensible_array_super_block(
        &mut self,
        editor: &mut ExtensibleArrayChunkEditor,
        addr_offset: usize,
        super_info: &MutableExtensibleArraySuperBlockInfo,
    ) -> Result<u64> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let index_block_addr = editor.header.index_block_addr;
        let super_block_size =
            self.extensible_array_super_block_size(&editor.header, super_info)?;
        let index_block = Self::extensible_array_region_mut(editor, index_block_addr)?;
        let addr = Self::decode_extensible_array_addr(&index_block.bytes, addr_offset, sa)?;
        if !is_undef_addr(addr) {
            self.load_extensible_array_region(editor, addr, super_block_size)?;
            Self::check_extensible_array_block_prefix(
                &editor.regions[&addr].bytes,
                b"EASB",
                editor.header.class_id,
                editor.header_addr,
                sa,
            )?;
            return Ok(addr);
        }

        let physical = self.append_aligned_extensible_array_zeros(super_block_size)?;
        let addr = self.logical_addr_from_physical(physical, "extensible-array super block")?;
        let mut image = Vec::new();
        self.encode_extensible_array_super_block_into(
            editor.header_addr,
            &editor.header,
            super_info,
            super_block_size,
            &mut image,
        )?;
        editor.regions.insert(
            addr,
            ExtensibleArrayRegion {
                bytes: image,
                dirty: true,
            },
        );
        let index_block = Self::extensible_array_region_mut(editor, index_block_addr)?;
        Self::encode_extensible_array_addr_into(&mut index_block.bytes, addr_offset, addr, sa)?;
        index_block.dirty = true;

        let header = &mut editor.header;
        header.super_block_count = Self::checked_u64_add(
            header.super_block_count,
            1,
            "extensible-array super block count",
        )?;
        header.super_block_size = Self::checked_u64_add(
            header.super_block_size,
            Self::u64_from_usize(super_block_size, "extensible-array super block size")?,
            "extensible-array super block size",
        )?;
        editor.header_dirty = true;
        Ok(addr)
    }

    /// Make the data-block page at `page_addr` available: load it when its
    /// "page init" bit is set, else create it filled
    /// (`H5EA__dblk_page_create`) and set the bit.
    fn ensure_extensible_array_page(
        &mut self,
        editor: &mut ExtensibleArrayChunkEditor,
        super_block_addr: u64,
        super_info: &MutableExtensibleArraySuperBlockInfo,
        local_data_block: usize,
        page_index: usize,
        page_addr: u64,
    ) -> Result<()> {
        if editor.regions.contains_key(&page_addr) {
            return Ok(());
        }
        let sa = usize::from(self.superblock.sizeof_addr);
        let super_prefix = Self::extensible_array_block_prefix_size(&editor.header, sa)?;
        let offset_width = usize::from(editor.header.array_offset_size);
        let header = &editor.header;
        let super_block = editor
            .regions
            .get_mut(&super_block_addr)
            .ok_or_else(|| Error::InvalidFormat("extensible-array block was not loaded".into()))?;
        let stored_offset = Self::decode_extensible_array_uint(
            &super_block.bytes,
            super_prefix - offset_width,
            offset_width,
        )?;
        let bit = Self::extensible_array_super_block_page_bit(
            header,
            super_info,
            stored_offset,
            local_data_block,
            page_index,
        )?;
        let page_size = Self::extensible_array_page_size(header)?;
        let page_init = super_block.bytes.get(super_prefix..).ok_or_else(|| {
            Error::InvalidFormat("extensible-array super block is truncated".into())
        })?;
        if crate::format::extensible_array::bit_is_set(
            page_init.get(bit / 8..).ok_or_else(|| {
                Error::InvalidFormat("extensible-array page bitmap is truncated".into())
            })?,
            bit % 8,
        ) {
            return self.load_extensible_array_region(editor, page_addr, page_size);
        }
        Self::set_extensible_array_page_init_bit(&mut super_block.bytes[super_prefix..], bit)?;
        super_block.dirty = true;
        let mut page = Vec::with_capacity(page_size);
        self.encode_extensible_array_data_block_page_into(&editor.header, &mut page)?;
        editor.regions.insert(
            page_addr,
            ExtensibleArrayRegion {
                bytes: page,
                dirty: true,
            },
        );
        Ok(())
    }

    fn load_extensible_array_index_block(
        &mut self,
        editor: &mut ExtensibleArrayChunkEditor,
    ) -> Result<()> {
        let addr = editor.header.index_block_addr;
        if editor.regions.contains_key(&addr) {
            return Ok(());
        }
        let sa = usize::from(self.superblock.sizeof_addr);
        let size = Self::checked_usize_add(
            Self::extensible_array_index_checksum_len(&editor.header, sa)?,
            4,
            "extensible-array index block size",
        )?;
        self.load_extensible_array_region(editor, addr, size)?;
        Self::check_extensible_array_block_prefix(
            &editor.regions[&addr].bytes,
            b"EAIB",
            editor.header.class_id,
            editor.header_addr,
            sa,
        )
    }

    /// Read `size` bytes at logical `addr` into the editor, once.
    fn load_extensible_array_region(
        &mut self,
        editor: &mut ExtensibleArrayChunkEditor,
        addr: u64,
        size: usize,
    ) -> Result<()> {
        if editor.regions.contains_key(&addr) {
            return Ok(());
        }
        let physical = self.physical_addr(addr, "extensible-array block")?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|err| {
            Error::InvalidFormat(format!("extensible-array block allocation failed: {err}"))
        })?;
        bytes.resize(size, 0);
        self.read_fresh_bytes_into(physical, &mut bytes)?;
        editor.regions.insert(
            addr,
            ExtensibleArrayRegion {
                bytes,
                dirty: false,
            },
        );
        Ok(())
    }

    fn extensible_array_region_mut(
        editor: &mut ExtensibleArrayChunkEditor,
        addr: u64,
    ) -> Result<&mut ExtensibleArrayRegion> {
        editor
            .regions
            .get_mut(&addr)
            .ok_or_else(|| Error::InvalidFormat("extensible-array block was not loaded".into()))
    }

    /// How much of a data block the editor holds: all of an unpaged block,
    /// only the prefix and its checksum of a paged one.
    fn extensible_array_data_block_load_size(
        &self,
        header: &MutableExtensibleArrayHeader,
        data_block_elements: usize,
    ) -> Result<usize> {
        if Self::extensible_array_data_block_pages(header, data_block_elements) == 0 {
            self.extensible_array_data_block_size(header, data_block_elements)
        } else {
            Self::checked_usize_add(
                Self::extensible_array_block_prefix_size(
                    header,
                    usize::from(self.superblock.sizeof_addr),
                )?,
                4,
                "extensible-array data block prefix size",
            )
        }
    }

    fn extensible_array_unpaged_slot(
        header: &MutableExtensibleArrayHeader,
        sizeof_addr: usize,
        data_block_addr: u64,
        data_block_elements: usize,
        element_in_block: usize,
    ) -> Result<ExtensibleArrayElementSlot> {
        if Self::extensible_array_data_block_pages(header, data_block_elements) != 0 {
            return Err(Error::Unsupported(
                "extensible-array index-block data pages require a super-block bitmap".into(),
            ));
        }
        Ok(ExtensibleArrayElementSlot {
            region_addr: data_block_addr,
            offset: Self::checked_usize_add(
                Self::extensible_array_block_prefix_size(header, sizeof_addr)?,
                Self::checked_usize_mul(
                    element_in_block,
                    header.raw_element_size,
                    "extensible-array data block element offset",
                )?,
                "extensible-array data block element offset",
            )?,
        })
    }

    /// Size of the common super-block / data-block prefix: signature,
    /// version, class, header address and block offset.
    pub(super) fn extensible_array_block_prefix_size(
        header: &MutableExtensibleArrayHeader,
        sizeof_addr: usize,
    ) -> Result<usize> {
        Self::checked_usize_add(
            Self::extensible_array_index_prefix_size(sizeof_addr)?,
            usize::from(header.array_offset_size),
            "extensible-array block prefix size",
        )
    }

    /// Bytes of one data-block page: its elements and checksum.
    pub(super) fn extensible_array_page_size(
        header: &MutableExtensibleArrayHeader,
    ) -> Result<usize> {
        Self::checked_usize_add(
            Self::checked_usize_mul(
                header.max_data_block_page_elements,
                header.raw_element_size,
                "extensible-array data block page size",
            )?,
            4,
            "extensible-array data block page size",
        )
    }

    fn extensible_array_page_addr(
        header: &MutableExtensibleArrayHeader,
        sizeof_addr: usize,
        data_block_addr: u64,
        page_index: usize,
    ) -> Result<u64> {
        const CONTEXT: &str = "extensible-array data block page address";
        let pages_start = Self::checked_usize_add(
            Self::extensible_array_block_prefix_size(header, sizeof_addr)?,
            4,
            CONTEXT,
        )?;
        let offset = Self::checked_usize_add(
            pages_start,
            Self::checked_usize_mul(
                page_index,
                Self::extensible_array_page_size(header)?,
                CONTEXT,
            )?,
            CONTEXT,
        )?;
        Self::checked_u64_add(
            data_block_addr,
            Self::u64_from_usize(offset, CONTEXT)?,
            CONTEXT,
        )
    }

    /// Check a block's signature, version, class and owning header.
    fn check_extensible_array_block_prefix(
        bytes: &[u8],
        magic: &[u8; 4],
        class_id: u8,
        header_addr: u64,
        sizeof_addr: usize,
    ) -> Result<()> {
        if bytes.get(..4) != Some(magic.as_slice())
            || bytes.get(4) != Some(&0)
            || bytes.get(5) != Some(&class_id)
            || Self::decode_extensible_array_addr(bytes, 6, sizeof_addr)? != header_addr
        {
            return Err(Error::InvalidFormat(format!(
                "extensible-array {} block does not match its header",
                String::from_utf8_lossy(magic)
            )));
        }
        Ok(())
    }

    fn check_extensible_array_data_block_prefix(
        header: &MutableExtensibleArrayHeader,
        header_addr: u64,
        sizeof_addr: usize,
        bytes: &[u8],
        block_offset: u64,
    ) -> Result<()> {
        Self::check_extensible_array_block_prefix(
            bytes,
            b"EADB",
            header.class_id,
            header_addr,
            sizeof_addr,
        )?;
        let width = usize::from(header.array_offset_size);
        let stored = Self::decode_extensible_array_uint(bytes, 6 + sizeof_addr, width)?;
        // Earlier writers of this crate stored the logical array index,
        // which includes the inline elements.
        let legacy = Self::checked_u64_add(
            block_offset,
            u64::from(header.index_block_elements),
            "extensible-array block offset",
        )?;
        if stored != block_offset && stored != legacy {
            return Err(Error::InvalidFormat(
                "extensible array data block header does not match index".into(),
            ));
        }
        Ok(())
    }

    fn decode_extensible_array_uint(bytes: &[u8], offset: usize, width: usize) -> Result<u64> {
        let field = bytes
            .get(offset..offset.saturating_add(width))
            .filter(|field| field.len() == width && width <= 8)
            .ok_or_else(|| Error::InvalidFormat("extensible-array field is truncated".into()))?;
        Ok(field
            .iter()
            .rev()
            .fold(0u64, |value, &byte| (value << 8) | u64::from(byte)))
    }

    /// Decode an address field, mapping the all-ones sentinel of any width
    /// to the undefined address.
    fn decode_extensible_array_addr(
        bytes: &[u8],
        offset: usize,
        sizeof_addr: usize,
    ) -> Result<u64> {
        let field = bytes
            .get(offset..offset.saturating_add(sizeof_addr))
            .filter(|field| field.len() == sizeof_addr)
            .ok_or_else(|| Error::InvalidFormat("extensible-array address is truncated".into()))?;
        if field.iter().all(|&byte| byte == u8::MAX) {
            return Ok(crate::io::reader::UNDEF_ADDR);
        }
        Self::decode_extensible_array_uint(bytes, offset, sizeof_addr)
    }

    fn encode_extensible_array_addr_into(
        bytes: &mut [u8],
        offset: usize,
        addr: u64,
        sizeof_addr: usize,
    ) -> Result<()> {
        let mut encoded = [0u8; 8];
        let encoded =
            Self::encode_uint_le_into(addr, &mut encoded, sizeof_addr, "extensible-array address")?;
        bytes
            .get_mut(offset..offset + sizeof_addr)
            .ok_or_else(|| Error::InvalidFormat("extensible-array address is truncated".into()))?
            .copy_from_slice(encoded);
        Ok(())
    }

    /// Encode one chunk element (`H5D__earray_encode` /
    /// `H5D__earray_filt_encode`): address, then for filtered chunks the
    /// stored size and a zero filter mask.
    fn encode_extensible_array_element_into(
        element: &mut [u8],
        chunk_addr: u64,
        chunk_size: u64,
        filtered: bool,
        chunk_size_len: usize,
        sizeof_addr: usize,
    ) -> Result<()> {
        let mut encoded = [0u8; 8];
        element[..sizeof_addr].copy_from_slice(Self::encode_uint_le_into(
            chunk_addr,
            &mut encoded,
            sizeof_addr,
            "extensible-array chunk address",
        )?);
        if filtered {
            let size_end = sizeof_addr + chunk_size_len;
            element[sizeof_addr..size_end].copy_from_slice(Self::encode_uint_le_into(
                chunk_size,
                &mut encoded,
                chunk_size_len,
                "extensible-array chunk size",
            )?);
            element[size_end..size_end + 4].copy_from_slice(&0u32.to_le_bytes());
        }
        Ok(())
    }
}
