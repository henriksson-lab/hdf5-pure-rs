//! Fixed array — top-level public API. Mirrors libhdf5's `H5FA.c` (the
//! file-spanning entry points). Per-component code lives in sibling
//! modules: `hdr` (header decode + checksum), `dblock` (data-block
//! decode + element iteration; absorbs `dblkpage` because the Rust port
//! doesn't model pages as a separate cache entry).

mod dblock;
mod hdr;

use std::fmt::{self, Write};
use std::io::{Read, Seek};
use std::slice;

use crate::error::{Error, Result};
use crate::io::reader::{is_undef_addr, HdfReader, UNDEF_ADDR};

use hdr::read_header;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedArrayElement {
    pub addr: u64,
    pub nbytes: Option<u64>,
    pub filter_mask: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FixedArrayStats {
    pub elements: usize,
    pub allocated_elements: usize,
    pub flush_dependencies: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedArrayElementLocation {
    pub element_addr: u64,
    pub checksum_start: u64,
    pub checksum_len: usize,
    pub checksum_addr: u64,
}

pub(crate) struct UninitializedFixedArrayPage {
    pub(crate) prefix_addr: u64,
    pub(crate) prefix_len: usize,
    pub(crate) bitmap_byte: usize,
    pub(crate) bitmap_mask: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedArray {
    elements: Vec<FixedArrayElement>,
    flush_dependencies: usize,
    deleted: bool,
}

impl FixedArray {
    /// Allocate and initialize a new fixed array wrapper.
    pub fn new() -> Self {
        Self {
            elements: Vec::new(),
            flush_dependencies: 0,
            deleted: false,
        }
    }

    /// Create a new fixed array of the given size, populated with fill elements.
    pub fn create(size: usize) -> Self {
        let mut elements = Vec::with_capacity(size);
        append_fill_elements(size, &mut elements);
        Self {
            elements,
            flush_dependencies: 0,
            deleted: false,
        }
    }

    /// Open an existing fixed array around already-loaded elements.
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

    /// Query the address of the element at `index`.
    pub fn get_addr(&self, index: usize) -> Result<u64> {
        Ok(self
            .elements
            .get(index)
            .ok_or_else(|| {
                Error::InvalidFormat(format!("fixed array index {index} out of bounds"))
            })?
            .addr)
    }

    /// Replace the element at `index`.
    pub fn set(&mut self, index: usize, element: FixedArrayElement) -> Result<()> {
        if self.deleted {
            return Err(Error::InvalidFormat(
                "cannot set element in deleted fixed array".into(),
            ));
        }
        let slot = self.elements.get_mut(index).ok_or_else(|| {
            Error::InvalidFormat(format!("fixed array index {index} out of bounds"))
        })?;
        *slot = element;
        Ok(())
    }

    /// Close the fixed array.
    pub fn close(self) {}

    /// Delete the fixed array, clearing its elements and marking it deleted.
    pub fn delete(&mut self) {
        self.elements.clear();
        self.deleted = true;
    }

    /// Make a child flush dependency with the fixed array. Saturates on overflow.
    pub fn depend(&mut self) {
        let _ = self.depend_checked();
    }

    /// Checked variant of `depend` that returns an error on overflow.
    pub fn depend_checked(&mut self) -> Result<()> {
        self.flush_dependencies = self
            .flush_dependencies
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("fixed array flush dependency overflow".into()))?;
        Ok(())
    }

    /// Patch the on-disk address recorded for the element at `index`.
    pub fn patch_file(&mut self, index: usize, addr: u64) -> Result<()> {
        let slot = self.elements.get_mut(index).ok_or_else(|| {
            Error::InvalidFormat(format!("fixed array index {index} out of bounds"))
        })?;
        slot.addr = addr;
        Ok(())
    }

    /// Query the metadata statistics of the array.
    pub fn stats(&self) -> FixedArrayStats {
        FixedArrayStats {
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
                "fixed array flush dependency underflow".into(),
            ));
        }
        self.flush_dependencies -= 1;
        Ok(())
    }
}

impl Default for FixedArray {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedArrayCreateParams {
    pub raw_element_size: usize,
    pub max_page_elements_bits: u8,
    pub elements: u64,
}

/// Create a client callback context with default fixed array parameters.
pub fn test_crt_context() -> FixedArrayCreateParams {
    FixedArrayCreateParams {
        raw_element_size: 8,
        max_page_elements_bits: 8,
        elements: 0,
    }
}

/// Destroy a client callback context.
pub fn test_dst_context(_params: FixedArrayCreateParams) {}

/// Fill a vector with `count` undefined-address fixed array elements ("missing" entries).
pub fn test_fill_into(count: usize, elements: &mut Vec<FixedArrayElement>) {
    append_fill_elements(count, elements);
}

/// Encode the test creation parameters into a stable little-endian byte stream.
pub fn test_encode_into(params: &FixedArrayCreateParams, out: &mut Vec<u8>) -> Result<()> {
    out.extend_from_slice(
        &u64_from_usize(params.raw_element_size, "fixed array raw element size")?.to_le_bytes(),
    );
    out.push(params.max_page_elements_bits);
    out.extend_from_slice(&params.elements.to_le_bytes());
    Ok(())
}

/// Decode a previously encoded creation-parameter byte stream.
pub fn test_decode(data: &[u8]) -> Result<FixedArrayCreateParams> {
    if data.len() < 17 {
        return Err(Error::InvalidFormat(
            "fixed array test params are truncated".into(),
        ));
    }
    let raw_element_size = usize_from_u64(
        read_u64_le_at(data, 0, "fixed array raw element size")?,
        "fixed array raw element size",
    )?;
    let max_page_elements_bits = data[8];
    let elements = read_u64_le_at(data, 9, "fixed array element count")?;
    Ok(FixedArrayCreateParams {
        raw_element_size,
        max_page_elements_bits,
        elements,
    })
}

/// Borrow a `[pos..pos+len]` slice from `data`, returning an error on overflow or truncation.
fn checked_window<'a>(data: &'a [u8], pos: usize, len: usize, context: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))?;
    data.get(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

/// Read a little-endian u64 at `pos` from `data` with bounds checks.
fn read_u64_le_at(data: &[u8], pos: usize, context: &str) -> Result<u64> {
    let bytes = checked_window(data, pos, 8, context)?;
    Ok(u64::from_le_bytes(bytes.try_into().map_err(|_| {
        Error::InvalidFormat(format!("{context} is truncated"))
    })?))
}

/// Format the test creation parameters for debug printing.
pub fn write_test_debug<W: Write + ?Sized>(
    params: &FixedArrayCreateParams,
    out: &mut W,
) -> fmt::Result {
    write!(
        out,
        "FixedArrayCreateParams(raw_element_size={}, max_page_elements_bits={}, elements={})",
        params.raw_element_size, params.max_page_elements_bits, params.elements
    )
}

/// Create a debugging callback context (aliases `test_crt_context`).
pub fn test_crt_dbg_context() -> FixedArrayCreateParams {
    test_crt_context()
}

/// Retrieve the parameters used to create the fixed array.
pub fn cparam_test(params: &FixedArrayCreateParams) -> &FixedArrayCreateParams {
    params
}

/// Compare two sets of fixed-array creation parameters for equality.
pub fn cmp_cparam_test(lhs: &FixedArrayCreateParams, rhs: &FixedArrayCreateParams) -> bool {
    lhs == rhs
}

/// Iterate over the elements of a fixed array, returning the decoded chunk records.
pub fn read_fixed_array_chunks_into<R: Read + Seek>(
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
            "fixed array class {} does not match filtered={filtered}",
            header.class_id
        )));
    }

    elements.clear();
    if is_undef_addr(header.data_block_addr) {
        return Ok(());
    }

    dblock::read_data_block_into(reader, addr, &header, filtered, chunk_size_len, elements)
}

pub(crate) fn fixed_array_stored_element_count<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
) -> Result<usize> {
    let header = read_header(reader, addr)?;
    if is_undef_addr(header.data_block_addr) {
        return Ok(0);
    }
    usize_from_u64(header.elements, "fixed array element count")
}

/// Visit each decoded chunk record in a fixed array.
pub fn visit_fixed_array_chunks<R, F>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    visitor: F,
) -> Result<()>
where
    R: Read + Seek,
    F: FnMut(FixedArrayElement) -> Result<()>,
{
    let header = read_header(reader, addr)?;
    let expected_class = if filtered { 1 } else { 0 };
    if header.class_id != expected_class {
        return Err(Error::InvalidFormat(format!(
            "fixed array class {} does not match filtered={filtered}",
            header.class_id
        )));
    }

    if is_undef_addr(header.data_block_addr) {
        return Ok(());
    }

    dblock::visit_data_block(reader, addr, &header, filtered, chunk_size_len, visitor)
}

/// Visit each stored chunk record of a fixed array with its element index.
/// Pages never written are skipped unread, so a huge, sparse array costs
/// time and memory for its written pages only.
pub fn visit_fixed_array_stored_chunks<R, F>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    visitor: F,
) -> Result<()>
where
    R: Read + Seek,
    F: FnMut(usize, FixedArrayElement) -> Result<()>,
{
    let header = read_header(reader, addr)?;
    let expected_class = if filtered { 1 } else { 0 };
    if header.class_id != expected_class {
        return Err(Error::InvalidFormat(format!(
            "fixed array class {} does not match filtered={filtered}",
            header.class_id
        )));
    }
    if is_undef_addr(header.data_block_addr) {
        return Ok(());
    }
    dblock::visit_stored_data_block(reader, addr, &header, filtered, chunk_size_len, visitor)
}

/// A fixed array opened for repeated single-element reads: the header and
/// data-block prefix are decoded once and the last page read is kept, as
/// libhdf5's metadata cache keeps them across `H5FA_get` calls.
pub struct FixedArrayLookup {
    header: hdr::FixedArrayHeader,
    prefix: Option<dblock::FixedArrayDataBlockPrefix>,
    filtered: bool,
    chunk_size_len: usize,
    page: dblock::FixedArrayPageImage,
}

impl FixedArrayLookup {
    /// Open the fixed array whose header is at `addr` (`H5FA_open`).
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
                "fixed array class {} does not match filtered={filtered}",
                header.class_id
            )));
        }
        let prefix = if is_undef_addr(header.data_block_addr) {
            None
        } else {
            Some(dblock::decode_data_block_prefix(
                reader,
                addr,
                &header,
                filtered,
                chunk_size_len,
            )?)
        };
        Ok(Self {
            header,
            prefix,
            filtered,
            chunk_size_len,
            page: dblock::FixedArrayPageImage::default(),
        })
    }

    /// Read element `index` (`H5FA_get`). `None` means it was never
    /// written: no data block yet, or its page is not initialized.
    pub fn get<R: Read + Seek>(
        &mut self,
        reader: &mut HdfReader<R>,
        index: usize,
    ) -> Result<Option<FixedArrayElement>> {
        let Some(prefix) = self.prefix.as_ref() else {
            let count = usize_from_u64(self.header.elements, "fixed array element count")?;
            if index >= count {
                return Err(Error::InvalidFormat(format!(
                    "fixed array element index {index} out of bounds for {count} elements"
                )));
            }
            return Ok(None);
        };
        dblock::lookup_data_block_element(
            reader,
            &self.header,
            prefix,
            self.filtered,
            self.chunk_size_len,
            index,
            &mut self.page,
        )
    }
}

/// Locate the file offset of an existing fixed-array element.
///
/// The returned offset points at the element address field. For filtered chunk
/// arrays, the filtered-size and filter-mask fields follow immediately.
pub fn locate_fixed_array_element<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    element_index: usize,
) -> Result<u64> {
    Ok(locate_fixed_array_element_with_checksum(
        reader,
        addr,
        filtered,
        chunk_size_len,
        element_index,
    )?
    .element_addr)
}

/// Compute the on-disk locations of a fixed-array element and the page (or
/// block) checksum that covers it. Used by chunk-update code paths that need
/// to rewrite a single element and refresh the surrounding checksum.
pub fn locate_fixed_array_element_with_checksum<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    element_index: usize,
) -> Result<FixedArrayElementLocation> {
    let (location, vacant_page) =
        locate_fixed_array_slot(reader, addr, filtered, chunk_size_len, element_index)?;
    if vacant_page.is_some() {
        return Err(Error::Unsupported(
            "cannot update uninitialized fixed-array chunk page".into(),
        ));
    }
    Ok(location)
}

pub(crate) fn locate_fixed_array_slot<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
    filtered: bool,
    chunk_size_len: usize,
    element_index: usize,
) -> Result<(
    FixedArrayElementLocation,
    Option<UninitializedFixedArrayPage>,
)> {
    let header = read_header(reader, addr)?;
    let expected_class = if filtered { 1 } else { 0 };
    if header.class_id != expected_class {
        return Err(Error::InvalidFormat(format!(
            "fixed array class {} does not match filtered={filtered}",
            header.class_id
        )));
    }
    let element_count = usize_from_u64(header.elements, "fixed array element count")?;
    if element_index >= element_count {
        return Err(Error::InvalidFormat(format!(
            "fixed array element index {element_index} out of bounds for {} elements",
            header.elements
        )));
    }
    if is_undef_addr(header.data_block_addr) {
        return Err(Error::Unsupported(
            "cannot update fixed-array chunk entry without a data block".into(),
        ));
    }

    let expected_element_size = if filtered {
        checked_usize_add(
            checked_usize_add(
                usize::from(reader.sizeof_addr()),
                chunk_size_len,
                "fixed array raw element size",
            )?,
            4,
            "fixed array raw element size",
        )?
    } else {
        usize::from(reader.sizeof_addr())
    };
    if header.raw_element_size != expected_element_size {
        return Err(Error::InvalidFormat(format!(
            "fixed array raw element size {} does not match expected {}",
            header.raw_element_size, expected_element_size
        )));
    }

    let page_elements = 1usize
        .checked_shl(u32::from(header.max_page_elements_bits))
        .ok_or_else(|| Error::InvalidFormat("fixed array page size overflow".into()))?;
    let data_prefix_size = checked_usize_add(
        4 + 1 + 1,
        usize::from(reader.sizeof_addr()),
        "fixed array data block prefix size",
    )?;

    if element_count > page_elements {
        let prefix =
            dblock::decode_data_block_prefix(reader, addr, &header, filtered, chunk_size_len)?;
        let page_index = element_index / page_elements;
        let vacant_page =
            (!bit_is_set(&prefix.page_init, page_index)).then_some(UninitializedFixedArrayPage {
                prefix_addr: header.data_block_addr,
                prefix_len: prefix.prefix_size,
                bitmap_byte: data_prefix_size + page_index / 8,
                bitmap_mask: 0x80 >> (page_index % 8),
            });
        let within_page = element_index % page_elements;
        let page_payload = dblock::dblk_page_payload_len(
            element_count,
            page_elements,
            header.raw_element_size,
            page_index,
        )?;
        let page_offset =
            dblock::dblk_page_offset(page_elements, header.raw_element_size, page_index)?;
        let element_offset = checked_usize_mul(
            within_page,
            header.raw_element_size,
            "fixed array data block element offset",
        )?;
        let page_addr_offset = checked_usize_add(
            prefix.prefix_size,
            page_offset,
            "fixed array data block page offset",
        )?;
        let offset = checked_usize_add(
            page_addr_offset,
            element_offset,
            "fixed array data block element offset",
        )?;
        let element_addr = checked_u64_add(
            header.data_block_addr,
            u64_from_usize(offset, "fixed array data block element offset")?,
            "fixed array data block element address",
        )?;
        let page_addr = checked_u64_add(
            header.data_block_addr,
            u64_from_usize(page_addr_offset, "fixed array data block page offset")?,
            "fixed array data block page address",
        )?;
        let checksum_addr = checked_u64_add(
            page_addr,
            u64_from_usize(page_payload, "fixed array data block page checksum offset")?,
            "fixed array data block page checksum address",
        )?;
        Ok((
            FixedArrayElementLocation {
                element_addr,
                checksum_start: page_addr,
                checksum_len: page_payload,
                checksum_addr,
            },
            vacant_page,
        ))
    } else {
        let element_offset = checked_usize_mul(
            element_index,
            header.raw_element_size,
            "fixed array data block element offset",
        )?;
        let offset = checked_usize_add(
            data_prefix_size,
            element_offset,
            "fixed array data block element offset",
        )?;
        let element_addr = checked_u64_add(
            header.data_block_addr,
            u64_from_usize(offset, "fixed array data block element offset")?,
            "fixed array data block element address",
        )?;
        let payload_len = checked_usize_mul(
            element_count,
            header.raw_element_size,
            "fixed array data block payload size",
        )?;
        let checksum_offset = checked_usize_add(
            data_prefix_size,
            payload_len,
            "fixed array data block checksum offset",
        )?;
        let checksum_addr = checked_u64_add(
            header.data_block_addr,
            u64_from_usize(checksum_offset, "fixed array data block checksum offset")?,
            "fixed array data block checksum address",
        )?;
        Ok((
            FixedArrayElementLocation {
                element_addr,
                checksum_start: header.data_block_addr,
                checksum_len: checksum_offset,
                checksum_addr,
            },
            None,
        ))
    }
}

// ---------------------------------------------------------------------------
// Internal helpers — shared across `hdr` and `dblock`. Mirrors libhdf5's
// `H5FAint.c` (the package-internal helper file).
// ---------------------------------------------------------------------------

/// Append `count` fill elements (undefined-address sentinels) to the running element list.
pub(super) fn append_fill_elements(count: usize, elements: &mut Vec<FixedArrayElement>) {
    for _ in 0..count {
        elements.push(FixedArrayElement {
            addr: UNDEF_ADDR,
            nbytes: None,
            filter_mask: 0,
        });
    }
}

/// Convert `u64` to `usize` with a contextual error on overflow.
pub(super) fn usize_from_u64(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::InvalidFormat(format!("{context} does not fit in usize")))
}

/// Convert `usize` to `u64` with a contextual error on overflow.
pub(super) fn u64_from_usize(value: usize, context: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} does not fit in u64")))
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

/// Test whether the given bit (MSB-first within a byte) is set in the bitmap.
pub(super) fn bit_is_set(bytes: &[u8], bit: usize) -> bool {
    bytes
        .get(bit / 8)
        .map(|byte| (byte & (0x80 >> (bit % 8))) != 0)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::{checked_u64_add, checked_usize_mul, FixedArray};

    #[test]
    fn fixed_array_checked_helpers_reject_overflow() {
        assert!(checked_usize_mul(usize::MAX, 2, "fixed array size").is_err());
        assert!(checked_u64_add(u64::MAX, 1, "fixed array address").is_err());

        let mut array = FixedArray::create(0);
        array.flush_dependencies = usize::MAX;
        assert!(array.depend_checked().is_err());
        assert!(array.create_flush_depend_checked().is_err());
    }
}
