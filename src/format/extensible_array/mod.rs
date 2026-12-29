//! Extensible array — top-level public API. Mirrors libhdf5's `H5EA.c`
//! (the file-spanning entry points). Per-component code lives in sibling
//! modules: `hdr` (header decode + checksum + super-block-info build),
//! `iblock` (index block decode + spillover descent), `sblock` (super
//! block decode + walk), `dblock` (data block decode + element walk;
//! absorbs `dblkpage` because the Rust port doesn't model pages as a
//! separate cache entry).

mod dblock;
pub(crate) mod hdr;
mod iblock;
mod sblock;

use std::fmt::{self, Write};
use std::io::{Read, Seek};
use std::slice;

use crate::error::{Error, Result};
use crate::io::reader::{is_undef_addr, HdfReader, UNDEF_ADDR};

use super::fixed_array;
use super::fixed_array::FixedArrayElement;
use hdr::{read_header, ExtensibleArrayHeader};
use iblock::read_index_block_into;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtensibleArrayStats {
    pub elements: usize,
    pub allocated_elements: usize,
    pub flush_dependencies: usize,
}

#[derive(Debug, Clone)]
pub struct ExtensibleArray {
    elements: Vec<FixedArrayElement>,
    flush_dependencies: usize,
    deleted: bool,
}

impl ExtensibleArray {
    /// Allocate and initialize an empty extensible array wrapper.
    pub fn new() -> Self {
        Self {
            elements: Vec::new(),
            flush_dependencies: 0,
            deleted: false,
        }
    }

    /// Create a new empty extensible array with the requested element capacity.
    pub fn create(capacity: usize) -> Self {
        Self {
            elements: Vec::with_capacity(capacity),
            flush_dependencies: 0,
            deleted: false,
        }
    }

    /// Open an existing extensible array around already-loaded elements.
    pub fn open(elements: Vec<FixedArrayElement>) -> Self {
        Self {
            elements,
            flush_dependencies: 0,
            deleted: false,
        }
    }

    /// Query the current number of elements in the array.
    pub fn get_nelmts(&self) -> usize {
        self.elements.len()
    }

    /// Borrow the elements currently held by the array.
    pub fn elements(&self) -> &[FixedArrayElement] {
        &self.elements
    }

    /// Iterate over the elements currently held by the array.
    pub fn iter(&self) -> slice::Iter<'_, FixedArrayElement> {
        self.elements.iter()
    }

    /// Consume the array and return its element storage.
    pub fn into_elements(self) -> Vec<FixedArrayElement> {
        self.elements
    }

    /// Retrieve a reference to the element at `index`.
    pub fn lookup_elmt(&self, index: usize) -> Result<&FixedArrayElement> {
        self.elements.get(index).ok_or_else(|| {
            Error::InvalidFormat(format!("extensible array index {index} out of bounds"))
        })
    }

    /// Set an element of the extensible array, growing it by one if `index`
    /// equals the current length. Sparse sets (gaps) are rejected.
    pub fn set(&mut self, index: usize, element: FixedArrayElement) -> Result<()> {
        if self.deleted {
            return Err(Error::InvalidFormat(
                "cannot set element in deleted extensible array".into(),
            ));
        }
        if index > self.elements.len() {
            return Err(Error::InvalidFormat(format!(
                "extensible array sparse set at index {index}"
            )));
        }
        if index == self.elements.len() {
            self.elements.push(element);
        } else {
            self.elements[index] = element;
        }
        Ok(())
    }

    /// Make a child flush dependency between this array and another data structure.
    /// Saturates on overflow.
    pub fn depend(&mut self) {
        let _ = self.depend_checked();
    }

    /// Checked variant of `depend` that returns an error on overflow.
    pub fn depend_checked(&mut self) -> Result<()> {
        self.flush_dependencies = self.flush_dependencies.checked_add(1).ok_or_else(|| {
            Error::InvalidFormat("extensible array flush dependency overflow".into())
        })?;
        Ok(())
    }

    /// Close the extensible array, consuming the handle.
    pub fn close(self) {}

    /// Delete the extensible array, clearing its elements and marking it deleted.
    pub fn delete(&mut self) {
        self.elements.clear();
        self.deleted = true;
    }

    /// Patch the on-disk address recorded for the element at `index`.
    pub fn patch_file(&mut self, index: usize, addr: u64) -> Result<()> {
        let element = self.elements.get_mut(index).ok_or_else(|| {
            Error::InvalidFormat(format!("extensible array index {index} out of bounds"))
        })?;
        element.addr = addr;
        Ok(())
    }

    /// Query the metadata statistics of the array.
    pub fn stats(&self) -> ExtensibleArrayStats {
        ExtensibleArrayStats {
            elements: self.elements.len(),
            allocated_elements: self.elements.capacity(),
            flush_dependencies: self.flush_dependencies,
        }
    }

    /// Create a flush dependency between two data-structure components.
    pub fn create_flush_depend(&mut self) {
        self.depend();
    }

    /// Checked variant of `create_flush_depend`.
    pub fn create_flush_depend_checked(&mut self) -> Result<()> {
        self.depend_checked()
    }

    /// Destroy a flush dependency between two data-structure components.
    pub fn destroy_flush_depend(&mut self) -> Result<()> {
        if self.flush_dependencies == 0 {
            return Err(Error::InvalidFormat(
                "extensible array flush dependency underflow".into(),
            ));
        }
        self.flush_dependencies -= 1;
        Ok(())
    }
}

impl Default for ExtensibleArray {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensibleArrayCreateParams {
    pub raw_element_size: usize,
    pub index_block_elements: u8,
    pub data_block_min_elements: usize,
    pub max_index_set: u64,
}

/// Destroy a client callback context (no-op for the test driver).
pub fn test_dst_context() {}

/// Encode the test creation parameters into a stable little-endian byte stream.
pub fn test_encode_into(params: &ExtensibleArrayCreateParams, out: &mut Vec<u8>) -> Result<()> {
    out.extend_from_slice(
        &u64_from_usize(params.raw_element_size, "extensible array raw element size")?
            .to_le_bytes(),
    );
    out.push(params.index_block_elements);
    out.extend_from_slice(
        &u64_from_usize(
            params.data_block_min_elements,
            "extensible array data block minimum elements",
        )?
        .to_le_bytes(),
    );
    out.extend_from_slice(&params.max_index_set.to_le_bytes());
    Ok(())
}

/// Display the test creation parameters for debugging.
pub fn write_test_debug<W: Write + ?Sized>(
    params: &ExtensibleArrayCreateParams,
    out: &mut W,
) -> fmt::Result {
    write!(
        out,
        "ExtensibleArrayCreateParams(raw_element_size={}, index_block_elements={}, data_block_min_elements={}, max_index_set={})",
        params.raw_element_size,
        params.index_block_elements,
        params.data_block_min_elements,
        params.max_index_set
    )
}

/// Create a debugging callback context with default extensible array parameters.
pub fn test_crt_dbg_context() -> ExtensibleArrayCreateParams {
    ExtensibleArrayCreateParams {
        raw_element_size: 8,
        index_block_elements: 4,
        data_block_min_elements: 4,
        max_index_set: 0,
    }
}

/// Destroy a debugging callback context.
pub fn test_dst_dbg_context(_params: ExtensibleArrayCreateParams) {}

/// Retrieve the parameters used to create the extensible array.
pub fn cparam_test(params: &ExtensibleArrayCreateParams) -> &ExtensibleArrayCreateParams {
    params
}

/// Compare two sets of extensible-array creation parameters for equality.
pub fn cmp_cparam_test(
    lhs: &ExtensibleArrayCreateParams,
    rhs: &ExtensibleArrayCreateParams,
) -> bool {
    lhs == rhs
}

/// Iterate over the elements of an extensible array, returning the decoded chunk records.
pub fn read_extensible_array_chunks_into<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    elements: &mut Vec<FixedArrayElement>,
) -> Result<()> {
    let header = read_header(reader, addr)?;
    let expected_class = if filtered { 1 } else { 0 };
    if header.class_id != expected_class {
        return Err(Error::InvalidFormat(format!(
            "extensible array class {} does not match filtered={filtered}",
            header.class_id
        )));
    }

    elements.clear();
    if is_undef_addr(header.index_block_addr) {
        return Ok(());
    }
    // This builds one entry per index up to `max_idx_set`, stored or not,
    // so bound it by what the file could plausibly hold: at least
    // MAX_EXTENSIBLE_ARRAY_ELEMENTS, or one element of `raw_element_size`
    // bytes per byte of file, whichever is larger. Readers that must accept
    // a sparse array of any extent use `visit_extensible_array_stored_chunks`
    // or `ExtensibleArrayLookup`, which cost only what is stored.
    let max_index_count = usize_from_u64(header.max_index_set, "extensible array max index")?;
    let file_len = reader.len()?;
    let file_bound =
        usize::try_from(file_len / header.raw_element_size as u64).unwrap_or(usize::MAX);
    if max_index_count > hdr::MAX_EXTENSIBLE_ARRAY_ELEMENTS.max(file_bound) {
        return Err(Error::InvalidFormat(format!(
            "extensible array max index {max_index_count} exceeds what a {file_len}-byte file can hold"
        )));
    }
    read_index_block_into(reader, addr, &header, filtered, chunk_size_len, elements)
}

/// Visit each stored chunk record of an extensible array with its element
/// index, in index order. Data blocks never allocated and pages never
/// written are skipped unread, so a huge, sparse array costs time and memory
/// for what it stores only (cf. `visit_fixed_array_stored_chunks`).
pub fn visit_extensible_array_stored_chunks<R, F>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    mut visitor: F,
) -> Result<()>
where
    R: Read + Seek,
    F: FnMut(u64, FixedArrayElement) -> Result<()>,
{
    let header = read_header(reader, addr)?;
    let expected_class = if filtered { 1 } else { 0 };
    if header.class_id != expected_class {
        return Err(Error::InvalidFormat(format!(
            "extensible array class {} does not match filtered={filtered}",
            header.class_id
        )));
    }
    if is_undef_addr(header.index_block_addr) {
        return Ok(());
    }
    iblock::visit_stored_index_block(
        reader,
        addr,
        &header,
        filtered,
        chunk_size_len,
        &mut visitor,
    )
}

/// An extensible array opened for repeated single-element reads. The header
/// and index block are decoded once, and super blocks and the last data
/// block (or page) read are kept, as libhdf5's metadata cache keeps them
/// across `H5EA_get` calls.
pub struct ExtensibleArrayLookup {
    header_addr: u64,
    header: ExtensibleArrayHeader,
    index_block: Option<iblock::ExtArrayIndexBlock>,
    super_blocks: std::collections::HashMap<usize, sblock::ExtArraySuperBlock>,
    filtered: bool,
    chunk_size_len: usize,
    block: dblock::ExtArrayBlockImage,
}

impl ExtensibleArrayLookup {
    /// Open the extensible array whose header is at `addr` (`H5EA_open`).
    pub fn open<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        addr: u64,
        filtered: bool,
        chunk_size_len: usize,
    ) -> Result<Self> {
        let header = read_header(reader, addr)?;
        let expected_class = if filtered { 1 } else { 0 };
        if header.class_id != expected_class {
            return Err(Error::InvalidFormat(format!(
                "extensible array class {} does not match filtered={filtered}",
                header.class_id
            )));
        }
        let index_block = if is_undef_addr(header.index_block_addr) {
            None
        } else {
            Some(iblock::decode_index_block(
                reader,
                addr,
                &header,
                filtered,
                chunk_size_len,
            )?)
        };
        Ok(Self {
            header_addr: addr,
            header,
            index_block,
            super_blocks: std::collections::HashMap::new(),
            filtered,
            chunk_size_len,
            block: dblock::ExtArrayBlockImage::default(),
        })
    }

    /// Read element `index` (`H5EA_get` via `H5EA__lookup_elmt`). `None`
    /// means it was never written: past `max_idx_set`, or in a block or
    /// page that was never allocated.
    pub fn get<R: Read + Seek>(
        &mut self,
        reader: &mut HdfReader<R>,
        index: u64,
    ) -> Result<Option<FixedArrayElement>> {
        let header = &self.header;
        if index >= header.max_index_set {
            return Ok(None);
        }
        let Some(index_block) = self.index_block.as_ref() else {
            return Ok(None);
        };
        let inline = u64::from(header.index_block_elements);
        if index < inline {
            let slot = usize_from_u64(index, "extensible array element index")?;
            return Ok(index_block.elements.get(slot).cloned());
        }
        let sblk_idx = dblock_super_block_index(header, index)?;
        let info = header.super_block_info.get(sblk_idx).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "extensible array index {index} is beyond the array's super blocks"
            ))
        })?;
        let elmt_idx = index
            .checked_sub(inline)
            .and_then(|value| value.checked_sub(info.start_index))
            .ok_or_else(|| {
                Error::InvalidFormat("extensible array super block start is inconsistent".into())
            })?;
        let dblk_nelmts = u64_from_usize(
            info.data_block_elements,
            "extensible array data block elements",
        )?;
        let local_dblk = usize_from_u64(elmt_idx / dblk_nelmts, "extensible array data block")?;
        let within = usize_from_u64(elmt_idx % dblk_nelmts, "extensible array element offset")?;

        if sblk_idx < header.index_block_super_blocks {
            let dblk_idx = usize_from_u64(
                info.start_data_block,
                "extensible array data block start index",
            )
            .and_then(|start| {
                checked_usize_add(start, local_dblk, "extensible array data block index")
            })?;
            let &data_block_addr = index_block.data_block_addrs.get(dblk_idx).ok_or_else(|| {
                Error::InvalidFormat(
                    "extensible array data block address index out of bounds".into(),
                )
            })?;
            if is_undef_addr(data_block_addr) {
                return Ok(None);
            }
            return dblock::lookup_data_block_element(
                reader,
                self.header_addr,
                header,
                self.filtered,
                self.chunk_size_len,
                data_block_addr,
                info.data_block_elements,
                None,
                within,
                &mut self.block,
            );
        }

        let sblk_off = sblk_idx - header.index_block_super_blocks;
        let &super_block_addr = index_block.super_block_addrs.get(sblk_off).ok_or_else(|| {
            Error::InvalidFormat("extensible array super block address index out of bounds".into())
        })?;
        if is_undef_addr(super_block_addr) {
            return Ok(None);
        }
        if !self.super_blocks.contains_key(&sblk_idx) {
            let decoded = sblock::decode_super_block(
                reader,
                self.header_addr,
                header,
                super_block_addr,
                info,
            )?;
            self.super_blocks.insert(sblk_idx, decoded);
        }
        let sblock = &self.super_blocks[&sblk_idx];
        let &data_block_addr = sblock.data_block_addrs.get(local_dblk).ok_or_else(|| {
            Error::InvalidFormat(
                "extensible array super block data block index out of bounds".into(),
            )
        })?;
        if is_undef_addr(data_block_addr) {
            return Ok(None);
        }
        let page_init = if sblock.page_init_size > 0 {
            let first_bit = checked_usize_mul(
                local_dblk,
                sblock.page_bit_stride,
                "extensible array super block page-init offset",
            )?;
            Some((sblock.page_init.as_slice(), first_bit))
        } else {
            None
        };
        dblock::lookup_data_block_element(
            reader,
            self.header_addr,
            header,
            self.filtered,
            self.chunk_size_len,
            data_block_addr,
            info.data_block_elements,
            page_init,
            within,
            &mut self.block,
        )
    }
}

/// Index of the super block holding element `index` (which must lie past
/// the index block's own elements). Mirrors `H5EA__dblock_sblk_idx`.
fn dblock_super_block_index(header: &ExtensibleArrayHeader, index: u64) -> Result<usize> {
    let min_elements = header
        .super_block_info
        .first()
        .map(|info| info.data_block_elements)
        .ok_or_else(|| Error::InvalidFormat("extensible array has no super blocks".into()))?;
    let relative = index
        .checked_sub(u64::from(header.index_block_elements))
        .ok_or_else(|| {
            Error::InvalidFormat("extensible array index is in the index block".into())
        })?;
    let scaled = relative / u64_from_usize(min_elements, "extensible array data block size")? + 1;
    Ok((63 - scaled.leading_zeros()) as usize)
}

/// Array index of the first element of data block `local_data_block` of the
/// super block described by `info`.
#[allow(private_interfaces)]
pub(super) fn data_block_first_index(
    header: &ExtensibleArrayHeader,
    info: &hdr::SuperBlockInfo,
    local_data_block: usize,
) -> Result<u64> {
    let offset = u64_from_usize(local_data_block, "extensible array data block index")?
        .checked_mul(u64_from_usize(
            info.data_block_elements,
            "extensible array data block elements",
        )?)
        .ok_or_else(|| Error::InvalidFormat("extensible array element index overflow".into()))?;
    u64::from(header.index_block_elements)
        .checked_add(info.start_index)
        .and_then(|value| value.checked_add(offset))
        .ok_or_else(|| Error::InvalidFormat("extensible array element index overflow".into()))
}

/// Visit each decoded chunk record in an extensible array.
pub fn visit_extensible_array_chunks<R, F>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    mut visitor: F,
) -> Result<()>
where
    R: Read + Seek,
    F: FnMut(FixedArrayElement) -> Result<()>,
{
    let mut elements = Vec::new();
    read_extensible_array_chunks_into(reader, addr, filtered, chunk_size_len, &mut elements)?;
    for element in elements {
        visitor(element)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal helpers shared across hdr/iblock/sblock/dblock. Mirrors libhdf5's
// `H5EAint.c` (the package-internal helper file).
// `unreachable_pub` is allowed because submodules need `pub(super)`
// visibility on these, even though the helpers operate on
// extensible-array-private types.
// ---------------------------------------------------------------------------

/// Append up to `count` fill elements (undefined-address sentinels) to the
/// running element list, capped at the header's `max_index_set`.
#[allow(private_interfaces)]
pub(super) fn append_fill_elements(
    header: &ExtensibleArrayHeader,
    count: usize,
    elements: &mut Vec<FixedArrayElement>,
) -> Result<()> {
    let max_index_set = usize_from_u64(header.max_index_set, "extensible array max index")?;
    let remaining = max_index_set.checked_sub(elements.len()).ok_or_else(|| {
        Error::InvalidFormat("extensible array element count exceeds max index set".into())
    })?;
    for _ in 0..count.min(remaining) {
        elements.push(FixedArrayElement {
            addr: UNDEF_ADDR,
            nbytes: None,
            filter_mask: 0,
        });
    }
    Ok(())
}

/// Compute the number of pages a data block of `data_block_elements` is split into,
/// or `0` if the block is unpaginated.
#[allow(private_interfaces)]
pub(super) fn data_block_pages(
    header: &ExtensibleArrayHeader,
    data_block_elements: usize,
) -> usize {
    if data_block_elements > header.data_block_page_elements {
        data_block_elements.div_ceil(header.data_block_page_elements)
    } else {
        0
    }
}

/// Test whether the given bit (MSB-first within a byte) is set in the bitmap.
pub(crate) fn bit_is_set(bytes: &[u8], bit: usize) -> bool {
    bytes
        .get(bit / 8)
        .map(|byte| (byte & (0x80 >> (bit % 8))) != 0)
        .unwrap_or(false)
}

/// Native EASBs pack page bits across blocks. Earlier Rust-created EASBs
/// used byte-aligned groups and stored the inline element count in the offset.
pub(crate) fn page_init_bit_stride(
    pages_per_block: usize,
    stored_offset: u64,
    start_index: u64,
    inline_elements: u8,
) -> Result<usize> {
    if stored_offset == start_index {
        Ok(pages_per_block)
    } else if start_index.checked_add(u64::from(inline_elements)) == Some(stored_offset) {
        checked_usize_mul(
            pages_per_block.div_ceil(8),
            8,
            "extensible-array page bitmap stride",
        )
    } else {
        Err(Error::InvalidFormat(
            "extensible-array page bitmap has an unknown super-block offset".into(),
        ))
    }
}

/// Return `log2(value)`, requiring `value` to be a positive power of two.
pub(super) fn log2_power2(value: u64) -> Result<usize> {
    if value == 0 || !value.is_power_of_two() {
        return Err(Error::InvalidFormat(format!(
            "extensible array value {value} is not a power of two"
        )));
    }
    usize::try_from(value.trailing_zeros())
        .map_err(|_| Error::InvalidFormat("extensible array log2 value is too large".into()))
}

/// Convert `u64` to `usize` with a contextual error on overflow.
pub(super) fn usize_from_u64(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::InvalidFormat(format!("{context} does not fit in usize")))
}

/// Add two `usize` values, returning an error on overflow.
pub(super) fn checked_usize_add(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_add(rhs)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
}

/// Multiply two `usize` values, returning an error on overflow.
pub(super) fn checked_usize_mul(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
}

/// Add two `u64` values, returning an error on overflow.
pub(super) fn checked_u64_add(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
}

/// Convert `usize` to `u64` with a contextual error on overflow.
pub(super) fn u64_from_usize(value: usize, context: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} does not fit in u64")))
}

#[cfg(test)]
mod tests {
    use super::{
        append_fill_elements, checked_u64_add, checked_usize_mul, u64_from_usize, ExtensibleArray,
        ExtensibleArrayHeader,
    };

    #[test]
    fn checked_helpers_reject_overflow() {
        assert!(checked_usize_mul(usize::MAX, 2, "ea size").is_err());
        assert!(checked_u64_add(u64::MAX, 1, "ea addr").is_err());

        let mut array = ExtensibleArray::create(0);
        array.flush_dependencies = usize::MAX;
        assert!(array.depend_checked().is_err());
        assert!(array.create_flush_depend_checked().is_err());
    }

    #[test]
    fn usize_to_u64_helper_accepts_normal_values() {
        assert_eq!(u64_from_usize(42, "ea value").unwrap(), 42);
    }

    #[test]
    fn append_fill_elements_rejects_overfilled_array() {
        let header = ExtensibleArrayHeader {
            class_id: 1,
            raw_element_size: 8,
            index_block_elements: 1,
            data_block_page_elements: 0,
            max_index_set: 1,
            index_block_addr: 0,
            array_offset_size: 1,
            index_block_super_blocks: 0,
            index_block_data_block_addrs: 0,
            index_block_super_block_addrs: 0,
            super_block_info: Vec::new(),
        };
        let mut elements = vec![
            super::fixed_array::FixedArrayElement {
                addr: 0,
                nbytes: None,
                filter_mask: 0,
            },
            super::fixed_array::FixedArrayElement {
                addr: 0,
                nbytes: None,
                filter_mask: 0,
            },
        ];

        let err = append_fill_elements(&header, 1, &mut elements).unwrap_err();
        assert!(
            err.to_string()
                .contains("extensible array element count exceeds max index set"),
            "unexpected error: {err}"
        );
    }
}
