use std::collections::{HashMap, HashSet};
use std::io::{Seek, SeekFrom, Write};

use crate::engine::allocator::FileAllocator;
use crate::error::{Error, Result};
use crate::format::checksum::{checksum_metadata, MetadataChecksumSuffix};
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::object_header::*;
use crate::format::superblock::Superblock;
use crate::io::reader::UNDEF_ADDR;

const MAX_DATASPACE_RANK: usize = 32;
const OBJECT_HEADER_CHUNK_DATA_LIMIT: usize = 128 * 1024;
const DATASET_REFCOUNT_MESSAGE_LEN: usize = 9;
/// H5D_FARRAY_MAX_DBLK_PAGE_NELMTS_BITS (H5Dpkg.h:53): 1024 elements per
/// fixed-array data block page.
const FIXED_ARRAY_CHUNK_PAGE_BITS: u8 = 10;
const BTREE_V2_CHUNK_NODE_SIZE: usize = 512;
const BTREE_V2_CHUNK_SPLIT_PERCENT: u8 = 100;
const BTREE_V2_CHUNK_MERGE_PERCENT: u8 = 40;
/// libhdf5's extensible-array creation parameters for chunk indexes
/// (H5D__chunk_construct, H5Dchunk.c:977-982; values H5Dpkg.h:57-61).
const EA_MAX_NELMTS_BITS: u8 = 32;
const EA_IDX_BLK_ELMTS: u8 = 4;
const EA_SUP_BLK_MIN_DATA_PTRS: u8 = 4;
const EA_DATA_BLK_MIN_ELMTS: u8 = 16;
const EA_MAX_DBLK_PAGE_NELMTS_BITS: u8 = 10;
const SHARED_MESSAGE_MAX_LIST_SIZE: u32 = 5000;
const SHARED_MESSAGE_TYPE_FLAGS: u32 = (1 << MSG_DATASPACE)
    | (1 << MSG_DATATYPE)
    | (1 << MSG_FILL_VALUE)
    | (1 << MSG_FILTER_PIPELINE)
    | (1 << MSG_ATTRIBUTE);
const WRITER_MANAGED_HEAP_MIN_SIZE_BITS: u16 = 32;
const WRITER_MANAGED_HEAP_TABLE_WIDTH: u16 = 4;
const WRITER_MANAGED_HEAP_INDIRECT_THRESHOLD: usize = 4096;
const WRITER_MANAGED_HEAP_DEFLATE_LEVEL: u32 = 6;

/// A writable HDF5 file under construction.
pub struct HdfFileWriter<W: Write + Seek> {
    writer: W,
    allocator: FileAllocator,
    base_addr: u64,
    superblock_version: u8,
    sizeof_addr: u8,
    sizeof_size: u8,
    file_space_strategy: u8,
    file_space_persist: bool,
    file_space_threshold: u64,
    file_space_page_size: u64,
    shared_mesg_indexes: Vec<SharedMessageIndexConfig>,
    shared_mesg_phase_change: (u32, u32),
    /// `H5F_libver_t` high bound (0..=5) limiting emitted format versions.
    libver_high_bound: u8,
    /// Map of group paths to their original object-header allocations.
    groups: HashMap<String, GroupHeaderSlot>,
    /// Pending links: (parent_path, child_name, child_addr).
    links: Vec<(String, String, u64)>,
    /// Pending hard-link aliases: (parent_path, link_name, target_addr).
    hard_links: Vec<(String, String, u64)>,
    dataset_refcount_slots: HashMap<u64, DatasetRefcountSlot>,
    /// Pending pre-encoded attribute messages for the root group.
    pending_root_attrs: Vec<(u16, Vec<u8>)>,
    /// Pending root attributes added through the typed writer API.
    pending_root_attr_specs: Vec<OwnedAttrSpec>,
    /// Pending group attributes added through the typed writer API.
    pending_group_attr_specs: HashMap<String, Vec<OwnedAttrSpec>>,
    /// Pre-encoded link messages (for soft/external links): (parent_path, child_name, encoded_link_msg).
    special_links: Vec<(String, String, Vec<u8>)>,
}

#[derive(Clone, Copy)]
struct GroupHeaderSlot {
    addr: u64,
    chunk0_len: usize,
}

struct DatasetRefcountSlot {
    addr: u64,
    checksum: MetadataChecksumSuffix<DATASET_REFCOUNT_MESSAGE_LEN>,
}

/// Describes an attribute to attach.
pub struct AttrSpec<'a> {
    pub name: &'a str,
    pub shape: &'a [u64],
    pub dtype: DtypeSpec,
    pub data: &'a [u8],
}

#[derive(Clone)]
struct OwnedAttrSpec {
    name: String,
    shape: Vec<u64>,
    dtype: DtypeSpec,
    data: Vec<u8>,
}

struct EncodedLinkRecord {
    name: String,
    compact_message: Vec<u8>,
    dense_message: Vec<u8>,
}

#[derive(Clone, Copy)]
struct ManagedHeapIndirectEntry {
    addr: u64,
    filtered_size: u64,
    filter_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedMessageIndexConfig {
    pub message_type_flags: u32,
    pub minimum_message_size: u32,
}

impl OwnedAttrSpec {
    /// Borrow this owned attribute spec as a non-owning [`AttrSpec`].
    fn as_attr_spec(&self) -> AttrSpec<'_> {
        AttrSpec {
            name: &self.name,
            shape: &self.shape,
            dtype: self.dtype.clone(),
            data: &self.data,
        }
    }
}

/// Describes a dataset to create.
pub struct DatasetSpec<'a> {
    pub name: &'a str,
    pub shape: &'a [u64],
    pub max_shape: Option<&'a [u64]>,
    pub dtype: DtypeSpec,
    pub data: &'a [u8],
}

/// One already materialized chunk to write into a chunked dataset.
pub struct ChunkWriteSpec<'a> {
    pub coords: &'a [u64],
    pub data: &'a [u8],
}

/// Which chunk index a chunked dataset written from streamed chunks gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkIndexChoice {
    /// What libhdf5 1.10+ picks with the latest format bounds: a single-chunk
    /// or fixed-array index (layout message v4) for fixed-size datasets.
    #[default]
    Auto,
    /// A version-1 B-tree chunk index with a version-3 layout message: the
    /// only chunk index HDF5 1.8 readers understand, and what libhdf5 writes
    /// under `H5Pset_libver_bounds(V18, V18)`.
    BTreeV1,
}

/// A chunk payload that is already in the file: where it is, how many
/// (filtered) bytes it has, and which chunk of the dataset it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenChunk {
    /// Element offset of the chunk's first element, one value per dataset
    /// dimension, aligned to the chunk dimensions.
    pub coords: Vec<u64>,
    /// File address of the (filtered) payload.
    pub addr: u64,
    /// Size of the (filtered) payload in bytes.
    pub size: u32,
    /// Filters skipped for this chunk (bit i set = filter i not applied).
    pub filter_mask: u32,
}

/// Run the chunk filter pipeline (shuffle, deflate, Fletcher32, in that
/// order) over one full chunk of raw element bytes, as
/// [`HdfFileWriter::create_chunked_dataset_from_chunks_with_attrs_and_fill`]
/// does. A pure function, so callers can encode chunks on several threads and
/// hand the payloads to [`HdfFileWriter::append_raw_chunk`] in any order.
pub fn encode_chunk_filters(
    data: &[u8],
    element_size: usize,
    compression_level: Option<u32>,
    shuffle: bool,
    fletcher32: bool,
) -> Result<Vec<u8>> {
    validate_deflate_level(compression_level)?;
    encode_chunk_payload(data, element_size, compression_level, shuffle, fletcher32)
}

/// Entries per v1 chunk B-tree node: `2 * K` with libhdf5's default chunk
/// B-tree K of 32 (`HDF5_BTREE_CHUNK_IK_DEF`). A v2/v3 superblock does not
/// record K, so readers assume exactly this value.
const BTREE_V1_CHUNK_NODE_ENTRIES: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct ChunkBTreeEntry {
    pub(crate) coords: Vec<u64>,
    pub(crate) chunk_size: u32,
    pub(crate) filter_mask: u32,
    pub(crate) child_addr: u64,
}

pub(crate) enum ChunkIndexEntries<'a> {
    Materialized(&'a [ChunkBTreeEntry]),
    /// Chunks by index slot, sorted by slot, in an index of `len` slots;
    /// other slots are empty. Lookups cost a binary search, so a huge,
    /// sparse chunk grid needs memory only for its chunks.
    SparseSlots {
        slots: &'a [(usize, ChunkBTreeEntry)],
        len: usize,
    },
    Sequential {
        first_addr: u64,
        chunk_size: u32,
        filter_mask: u32,
        count: usize,
    },
}

/// Chunks by index slot, sorted, and the index's slot count.
type SlotEntries = (Vec<(usize, ChunkBTreeEntry)>, usize);

/// Index-array slot order for chunks written in the current extent's
/// row-major order. A fixed array holds one element per chunk of the
/// *maximum* dimensions (H5D__farray_idx_create, H5Dfarray.c:851, nelmts =
/// max_nchunks) and a chunk's element is its row-major index in that grid
/// (H5D__farray_idx_get_addr, H5Dfarray.c:1108-1109, max_down_chunks from
/// H5D__chunk_set_info_real, H5Dchunk.c:744-765). An extensible array uses
/// the same grid with the unlimited dimension moved first
/// (H5D__earray_idx_get_addr, swizzled_max_down_chunks; [`ChunkGrid`]) and
/// holds elements up to the highest one set. Returns the chunks of
/// `entries` (in current row-major order) by slot, sorted, with the index's
/// slot count; `None` when the two orders coincide. Memory follows the
/// chunks, not the slots: a large maximum extent costs nothing here.
///
/// [`ChunkGrid`]: crate::format::chunk_grid::ChunkGrid
fn chunk_slot_entries(
    entries: &ChunkIndexEntries<'_>,
    max_shape: &[u64],
    chunk_dims: &[u64],
    n_chunks_per_dim: &[usize],
    fixed_array: bool,
) -> Result<Option<SlotEntries>> {
    let grid = crate::format::chunk_grid::ChunkGrid::new(max_shape, chunk_dims)?;
    let total: usize = n_chunks_per_dim.iter().product();
    let mut slots = Vec::new();
    slots.try_reserve_exact(total).map_err(|err| {
        Error::InvalidFormat(format!("chunk slot table allocation failed: {err}"))
    })?;
    let mut in_order = true;
    for i in 0..total {
        let coords = chunk_coords_from_linear_index(n_chunks_per_dim, chunk_dims, i)?;
        let slot = grid.index(&coords)?;
        in_order &= slot == i;
        let (child_addr, chunk_size, filter_mask) = entries.entry_at(i)?;
        if child_addr != UNDEF_ADDR {
            slots.push((
                slot,
                ChunkBTreeEntry {
                    coords: Vec::new(),
                    chunk_size,
                    filter_mask,
                    child_addr,
                },
            ));
        }
    }
    let len = if fixed_array {
        usize::try_from(
            max_shape
                .iter()
                .zip(chunk_dims)
                .map(|(&m, &c)| m.div_ceil(c))
                .try_fold(1u64, |acc, n| acc.checked_mul(n))
                .ok_or_else(|| Error::InvalidFormat("fixed-array element count overflow".into()))?,
        )
        .map_err(|_| Error::InvalidFormat("fixed-array element count exceeds usize".into()))?
    } else {
        slots.iter().map(|(slot, _)| slot + 1).max().unwrap_or(0)
    };
    if len == total && in_order {
        return Ok(None);
    }
    slots.sort_unstable_by_key(|(slot, _)| *slot);
    if slots.last().is_some_and(|(slot, _)| *slot >= len) {
        return Err(Error::InvalidFormat("chunk slot exceeds index size".into()));
    }
    Ok(Some((slots, len)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriterChunkIndexType {
    SingleChunk,
    Implicit,
    FixedArray,
    ExtensibleArray,
    BTreeV2,
}

impl<'a> ChunkIndexEntries<'a> {
    /// The first slot at or after `from` (and before `end`) holding a chunk.
    fn next_set_slot(&self, from: usize, end: usize) -> Result<Option<usize>> {
        let end = end.min(self.len());
        if let Self::SparseSlots { slots, .. } = self {
            let at = slots.partition_point(|(slot, _)| *slot < from);
            return Ok(slots
                .get(at)
                .map(|(slot, _)| *slot)
                .filter(|&slot| slot < end));
        }
        for index in from..end {
            if self.entry_at(index)?.0 != UNDEF_ADDR {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    fn len(&self) -> usize {
        match self {
            Self::Materialized(entries) => entries.len(),
            Self::SparseSlots { len, .. } => *len,
            Self::Sequential { count, .. } => *count,
        }
    }

    fn entry_at(&self, index: usize) -> Result<(u64, u32, u32)> {
        match self {
            Self::Materialized(entries) => {
                let entry = entries.get(index).ok_or_else(|| {
                    Error::InvalidFormat("chunk index entry out of bounds".into())
                })?;
                Ok((entry.child_addr, entry.chunk_size, entry.filter_mask))
            }
            Self::SparseSlots { slots, len } => {
                if index >= *len {
                    return Err(Error::InvalidFormat(
                        "sparse chunk index slot out of bounds".into(),
                    ));
                }
                match slots.binary_search_by_key(&index, |(slot, _)| *slot) {
                    Ok(at) => {
                        let entry = &slots[at].1;
                        Ok((entry.child_addr, entry.chunk_size, entry.filter_mask))
                    }
                    Err(_) => Ok((UNDEF_ADDR, 0, 0)),
                }
            }
            Self::Sequential {
                first_addr,
                chunk_size,
                filter_mask,
                count,
            } => {
                if index >= *count {
                    return Err(Error::InvalidFormat(
                        "sequential chunk index entry out of bounds".into(),
                    ));
                }
                let byte_offset = u64::try_from(index)
                    .map_err(|_| Error::InvalidFormat("chunk index exceeds u64".into()))?
                    .checked_mul(u64::from(*chunk_size))
                    .ok_or_else(|| Error::InvalidFormat("chunk address offset overflow".into()))?;
                let addr = first_addr
                    .checked_add(byte_offset)
                    .ok_or_else(|| Error::InvalidFormat("chunk address overflow".into()))?;
                Ok((addr, *chunk_size, *filter_mask))
            }
        }
    }
}

/// Describes the dataset fill-value message to write.
#[derive(Debug, Clone, Copy)]
pub struct FillValueSpec<'a> {
    pub alloc_time: u8,
    pub fill_time: u8,
    pub value: Option<&'a [u8]>,
}

impl<'a> FillValueSpec<'a> {
    /// Fill value with no payload (corresponds to `H5P_DEFAULT`).
    pub fn undefined(alloc_time: u8, fill_time: u8) -> Self {
        Self {
            alloc_time,
            fill_time,
            value: None,
        }
    }

    /// Fill value initialized to the provided bytes (mirrors `H5P_set_fill_value`).
    pub fn with_value(alloc_time: u8, fill_time: u8, value: &'a [u8]) -> Self {
        Self {
            alloc_time,
            fill_time,
            value: Some(value),
        }
    }
}

/// Describes a compound datatype field.
#[derive(Debug, Clone)]
pub struct CompoundFieldSpec {
    pub name: String,
    pub offset: u32,
    pub dtype: DtypeSpec,
}

/// Describes a datatype.
#[derive(Debug, Clone)]
pub enum DtypeSpec {
    F64,
    F32,
    I128,
    I64,
    I32,
    I16,
    I8,
    U128,
    U64,
    U32,
    U16,
    U8,
    FixedAsciiString {
        len: u32,
        padding: u8,
    },
    FixedUtf8String {
        len: u32,
        padding: u8,
    },
    VarLenUtf8String,
    Compound {
        size: u32,
        fields: Vec<CompoundFieldSpec>,
    },
    Enum {
        base: Box<DtypeSpec>,
        members: Vec<(String, u64)>,
    },
    Opaque {
        size: u32,
        tag: String,
    },
    Array {
        dims: Vec<u32>,
        base: Box<DtypeSpec>,
    },
}

impl DtypeSpec {
    pub(crate) fn contains_vlen(&self) -> bool {
        match self {
            Self::VarLenUtf8String => true,
            Self::Compound { fields, .. } => fields.iter().any(|field| field.dtype.contains_vlen()),
            Self::Array { base, .. } | Self::Enum { base, .. } => base.contains_vlen(),
            _ => false,
        }
    }

    /// Encoded byte size of one element of this datatype (mirrors `H5O__dtype_size`).
    pub fn size(&self) -> u32 {
        match self {
            DtypeSpec::I128 | DtypeSpec::U128 => 16,
            DtypeSpec::F64 | DtypeSpec::I64 | DtypeSpec::U64 => 8,
            DtypeSpec::F32 | DtypeSpec::I32 | DtypeSpec::U32 => 4,
            DtypeSpec::I16 | DtypeSpec::U16 => 2,
            DtypeSpec::I8 | DtypeSpec::U8 => 1,
            DtypeSpec::FixedAsciiString { len, .. } | DtypeSpec::FixedUtf8String { len, .. } => {
                *len
            }
            DtypeSpec::VarLenUtf8String => 16,
            DtypeSpec::Compound { size, .. } => *size,
            DtypeSpec::Enum { base, .. } => base.size(),
            DtypeSpec::Opaque { size, .. } => *size,
            DtypeSpec::Array { .. } => self.checked_size().unwrap_or(u32::MAX),
        }
    }

    /// Encode as HDF5 datatype message bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.encode_into(&mut buf)?;
        Ok(buf)
    }

    /// Append this datatype as HDF5 datatype message bytes.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.encode_with_padding_into(out, true)
    }

    /// Append without top-level alignment padding for use inside other messages.
    fn encode_embedded_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.encode_with_padding_into(out, false)
    }

    /// Append optionally adding top-level 8-byte alignment padding.
    fn encode_with_padding_into(&self, out: &mut Vec<u8>, pad_top_level: bool) -> Result<()> {
        let start = out.len();
        let result = (|| {
            match self {
                DtypeSpec::F32 | DtypeSpec::F64 => self.encode_floating_point_into(out),
                DtypeSpec::FixedAsciiString { len, padding } => {
                    Self::encode_fixed_string_into(out, *len, *padding, false)?
                }
                DtypeSpec::FixedUtf8String { len, padding } => {
                    Self::encode_fixed_string_into(out, *len, *padding, true)?
                }
                DtypeSpec::VarLenUtf8String => Self::encode_vlen_utf8_string_into(out, self.size()),
                DtypeSpec::Compound { size, fields } => {
                    Self::encode_compound_into(out, *size, fields)?
                }
                DtypeSpec::Enum { base, members } => Self::encode_enum_into(out, base, members)?,
                DtypeSpec::Opaque { size, tag } => Self::encode_opaque_into(out, *size, tag)?,
                DtypeSpec::Array { dims, base } => {
                    Self::encode_array_into(out, self.checked_size()?, dims, base)?
                }
                _ => self.encode_fixed_point_into(out),
            }

            DatatypeMessage::decode(&out[start..])?;

            if pad_top_level
                && matches!(
                    self,
                    DtypeSpec::Compound { .. }
                        | DtypeSpec::Enum { .. }
                        | DtypeSpec::Opaque { .. }
                        | DtypeSpec::Array { .. }
                        | DtypeSpec::VarLenUtf8String
                )
            {
                while out.len() % 8 != 0 {
                    out.push(0);
                }
            }

            Ok(())
        })();
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Compute the byte size with overflow checking.
    fn checked_size(&self) -> Result<u32> {
        match self {
            DtypeSpec::Array { dims, base } => {
                if dims.is_empty() {
                    return Err(Error::InvalidFormat(
                        "array datatype rank must be positive".into(),
                    ));
                }
                dims.iter().try_fold(base.checked_size()?, |acc, dim| {
                    if *dim == 0 {
                        return Err(Error::InvalidFormat(
                            "array datatype dimension must be positive".into(),
                        ));
                    }
                    acc.checked_mul(*dim).ok_or_else(|| {
                        Error::InvalidFormat("array datatype byte size overflow".into())
                    })
                })
            }
            DtypeSpec::FixedAsciiString { len, .. } | DtypeSpec::FixedUtf8String { len, .. } => {
                Ok(*len)
            }
            DtypeSpec::Compound { size, .. } | DtypeSpec::Opaque { size, .. } => Ok(*size),
            DtypeSpec::Enum { base, .. } => base.checked_size(),
            _ => Ok(self.size()),
        }
    }

    /// Append an IEEE float datatype message.
    fn encode_floating_point_into(&self, buf: &mut Vec<u8>) {
        let size = self.size();
        let class_and_version = 0x11u8;
        buf.push(class_and_version);
        if size == 4 {
            buf.extend_from_slice(&[0x20, 31, 0x00]);
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&32u16.to_le_bytes());
            buf.push(23);
            buf.push(8);
            buf.push(0);
            buf.push(23);
            buf.extend_from_slice(&127u32.to_le_bytes());
        } else {
            buf.extend_from_slice(&[0x20, 63, 0x00]);
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&64u16.to_le_bytes());
            buf.push(52);
            buf.push(11);
            buf.push(0);
            buf.push(52);
            buf.extend_from_slice(&1023u32.to_le_bytes());
        }
    }

    /// Append a fixed-length string datatype message.
    fn encode_fixed_string_into(
        buf: &mut Vec<u8>,
        len: u32,
        padding: u8,
        utf8: bool,
    ) -> Result<()> {
        if padding > 2 {
            return Err(Error::InvalidFormat(format!(
                "fixed-length string padding {padding} is invalid"
            )));
        }
        buf.push(0x13);
        buf.push(padding | if utf8 { 0x10 } else { 0x00 });
        buf.extend_from_slice(&[0x00, 0x00]);
        buf.extend_from_slice(&len.to_le_bytes());
        Ok(())
    }

    /// Append a variable-length UTF-8 string datatype message.
    fn encode_vlen_utf8_string_into(buf: &mut Vec<u8>, descriptor_size: u32) {
        buf.push(0x19);
        buf.extend_from_slice(&[0x01, 0x01, 0x00]);
        buf.extend_from_slice(&descriptor_size.to_le_bytes());
        buf.extend_from_slice(&[
            0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ]);
    }

    /// Append a compound datatype message.
    fn encode_compound_into(
        buf: &mut Vec<u8>,
        size: u32,
        fields: &[CompoundFieldSpec],
    ) -> Result<()> {
        Self::encode_compound_header_into(buf, size, fields.len())?;
        for field in fields {
            Self::encode_compound_field(buf, field, size)?;
        }
        Ok(())
    }

    /// Append the leading bytes of a compound datatype message.
    fn encode_compound_header_into(buf: &mut Vec<u8>, size: u32, field_count: usize) -> Result<()> {
        let field_count = u16::try_from(field_count).map_err(|_| {
            Error::InvalidFormat("compound datatype member count exceeds u16".into())
        })?;
        // Version 3: this writer's files have the HDF5 1.8 low bound (v2
        // superblock and object headers), under which H5T_set_version
        // (H5T.c:7284-7300, H5O_dtype_ver_bounds at H5T.c:738-746) upgrades
        // compound, enum and array types to H5O_DTYPE_VERSION_3
        // (H5T__upgrade_version_cb, H5T.c:7198-7214).
        buf.push(0x36);
        buf.extend_from_slice(&field_count.to_le_bytes());
        buf.push(0);
        buf.extend_from_slice(&size.to_le_bytes());
        Ok(())
    }

    /// Append one compound field record to `buf` (version 3,
    /// H5O__dtype_encode_helper, H5Odtype.c:1279-1296): the name unpadded,
    /// the offset in the fewest bytes that hold the compound's size.
    fn encode_compound_field(
        buf: &mut Vec<u8>,
        field: &CompoundFieldSpec,
        size: u32,
    ) -> Result<()> {
        validate_dtype_name(&field.name, "compound datatype member name")?;
        buf.extend_from_slice(field.name.as_bytes());
        buf.push(0);
        // H5VM_limit_enc_size (H5VMprivate.h:448-451).
        let offset_nbytes = (31usize.saturating_sub(size.leading_zeros() as usize)) / 8 + 1;
        buf.extend_from_slice(&field.offset.to_le_bytes()[..offset_nbytes]);
        field.dtype.encode_embedded_into(buf)?;
        Ok(())
    }

    /// Append an enumeration datatype message.
    fn encode_enum_into(
        buf: &mut Vec<u8>,
        base: &DtypeSpec,
        members: &[(String, u64)],
    ) -> Result<()> {
        let mut base_bytes = Vec::new();
        base.encode_embedded_into(&mut base_bytes)?;
        let base_size = base.checked_size()?;
        Self::encode_enum_header_into(buf, base_size, members.len(), &base_bytes)?;
        Self::encode_enum_names(buf, members)?;
        let base_size = usize::try_from(base_size)
            .map_err(|_| Error::InvalidFormat("enum datatype base size exceeds usize".into()))?;
        Self::encode_enum_values(buf, base_size, members)?;
        Ok(())
    }

    /// Append the leading bytes of an enum datatype message.
    fn encode_enum_header_into(
        buf: &mut Vec<u8>,
        base_size: u32,
        member_count: usize,
        base_bytes: &[u8],
    ) -> Result<()> {
        let member_count = u16::try_from(member_count)
            .map_err(|_| Error::InvalidFormat("enum datatype member count exceeds u16".into()))?;
        buf.push(0x38); // version 3, see encode_compound_header_into
        buf.extend_from_slice(&member_count.to_le_bytes());
        buf.push(0);
        buf.extend_from_slice(&base_size.to_le_bytes());
        buf.extend_from_slice(base_bytes);
        Ok(())
    }

    /// Append the padded member names of an enum datatype.
    fn encode_enum_names(buf: &mut Vec<u8>, members: &[(String, u64)]) -> Result<()> {
        // Version 3 names are not padded (H5Odtype.c:1355-1364).
        for (name, _) in members {
            validate_dtype_name(name, "enum datatype member name")?;
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
        }
        Ok(())
    }

    /// Append the binary values of an enum datatype.
    fn encode_enum_values(
        buf: &mut Vec<u8>,
        value_size: usize,
        members: &[(String, u64)],
    ) -> Result<()> {
        for (_, value) in members {
            let encoded = value.to_le_bytes();
            buf.extend_from_slice(&encoded[..value_size.min(encoded.len())]);
            if value_size > encoded.len() {
                let padded_len = buf
                    .len()
                    .checked_add(value_size - encoded.len())
                    .ok_or_else(|| {
                        Error::InvalidFormat("enum datatype value padding overflow".into())
                    })?;
                buf.resize(padded_len, 0);
            }
        }
        Ok(())
    }

    /// Append an opaque datatype message.
    fn encode_opaque_into(buf: &mut Vec<u8>, size: u32, tag: &str) -> Result<()> {
        validate_dtype_name(tag, "opaque datatype tag")?;
        Self::encode_opaque_header_into(buf, size, tag)?;
        // The tag is padded to a multiple of eight bytes of its own length
        // (H5O__dtype_encode_helper), not to an absolute buffer offset:
        // inside a compound or array the type does not start aligned.
        let tag_start = buf.len();
        buf.extend_from_slice(tag.as_bytes());
        buf.push(0);
        while (buf.len() - tag_start) % 8 != 0 {
            buf.push(0);
        }
        Ok(())
    }

    /// Append the leading bytes of an opaque datatype message.
    fn encode_opaque_header_into(buf: &mut Vec<u8>, size: u32, tag: &str) -> Result<()> {
        buf.push(0x15);
        let tag_with_null = tag
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("opaque datatype tag length overflow".into()))?;
        let padded_tag_len = tag_with_null
            .checked_add(7)
            .ok_or_else(|| Error::InvalidFormat("opaque datatype tag length overflow".into()))?
            & !7;
        let padded_tag_len = u8::try_from(padded_tag_len).map_err(|_| {
            Error::InvalidFormat("opaque datatype tag padded length exceeds u8".into())
        })?;
        buf.extend_from_slice(&[padded_tag_len, 0x00, 0x00]);
        buf.extend_from_slice(&size.to_le_bytes());
        Ok(())
    }

    /// Append an array datatype message.
    fn encode_array_into(
        buf: &mut Vec<u8>,
        size: u32,
        dims: &[u32],
        base: &DtypeSpec,
    ) -> Result<()> {
        Self::encode_array_header_into(buf, size, dims)?;
        base.encode_embedded_into(buf)?;
        Ok(())
    }

    /// Append the leading bytes of an array datatype message.
    fn encode_array_header_into(buf: &mut Vec<u8>, size: u32, dims: &[u32]) -> Result<()> {
        if dims.is_empty() {
            return Err(Error::InvalidFormat(
                "array datatype rank must be positive".into(),
            ));
        }
        let rank = u8::try_from(dims.len())
            .map_err(|_| Error::InvalidFormat("array datatype rank exceeds u8".into()))?;
        if dims.contains(&0) {
            return Err(Error::InvalidFormat(
                "array datatype dimension must be positive".into(),
            ));
        }
        // Version 3 (see encode_compound_header_into); version 3 and later
        // drop the reserved bytes and permutation (H5Odtype.c:1389-1420).
        buf.push(0x3a);
        buf.extend_from_slice(&[0x00, 0x00, 0x00]);
        buf.extend_from_slice(&size.to_le_bytes());
        buf.push(rank);
        for dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        Ok(())
    }

    /// Append a fixed-point (integer) datatype message.
    fn encode_fixed_point_into(&self, buf: &mut Vec<u8>) {
        let size = self.size();
        let is_signed = matches!(
            self,
            DtypeSpec::I8 | DtypeSpec::I16 | DtypeSpec::I32 | DtypeSpec::I64 | DtypeSpec::I128
        );
        let bf0 = if is_signed { 0x08u8 } else { 0x00u8 };
        buf.push(0x10u8);
        buf.extend_from_slice(&[bf0, 0x00, 0x00]);
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        let bit_precision = u16::try_from(size).unwrap_or(u16::MAX).saturating_mul(8);
        buf.extend_from_slice(&bit_precision.to_le_bytes());
    }
}

/// Reject NUL bytes embedded inside a datatype name string.
fn validate_dtype_name(name: &str, context: &str) -> Result<()> {
    if name.as_bytes().contains(&0) {
        return Err(Error::InvalidFormat(format!("{context} contains NUL byte")));
    }
    Ok(())
}

/// Pick the link-name size-flag value for the given name length.
fn link_name_size_flag(name_len: usize) -> Result<u8> {
    if u8::try_from(name_len).is_ok() {
        Ok(0)
    } else if u16::try_from(name_len).is_ok() {
        Ok(1)
    } else if u32::try_from(name_len).is_ok() {
        Ok(2)
    } else if u64::try_from(name_len).is_ok() {
        Ok(3)
    } else {
        Err(Error::InvalidFormat(format!(
            "link name is {name_len} bytes, maximum is {}",
            u64::MAX
        )))
    }
}

/// Encode the link-name length field using the right width.
fn encode_link_name_len(out: &mut Vec<u8>, name_len: usize, size_flag: u8) -> Result<()> {
    match size_flag {
        0 => out
            .push(u8::try_from(name_len).map_err(|_| {
                Error::InvalidFormat("link name length exceeds u8 encoding".into())
            })?),
        1 => out.extend_from_slice(
            &u16::try_from(name_len)
                .map_err(|_| Error::InvalidFormat("link name length exceeds u16 encoding".into()))?
                .to_le_bytes(),
        ),
        2 => out.extend_from_slice(
            &u32::try_from(name_len)
                .map_err(|_| Error::InvalidFormat("link name length exceeds u32 encoding".into()))?
                .to_le_bytes(),
        ),
        3 => out.extend_from_slice(
            &u64::try_from(name_len)
                .map_err(|_| Error::InvalidFormat("link name length exceeds u64 encoding".into()))?
                .to_le_bytes(),
        ),
        _ => {
            return Err(Error::InvalidFormat(
                "link name length size flag is invalid".into(),
            ))
        }
    }
    Ok(())
}

/// Append a file address using the given offset width.
fn append_encoded_addr(out: &mut Vec<u8>, value: u64, sizeof_addr: u8) -> Result<()> {
    if sizeof_addr == 0 || sizeof_addr > 8 {
        return Err(Error::InvalidFormat(format!(
            "address field width {sizeof_addr} is invalid"
        )));
    }
    let max = encoded_width_max(sizeof_addr);
    let encoded = if value == UNDEF_ADDR {
        max
    } else {
        if value > max {
            return Err(Error::InvalidFormat(format!(
                "address value {value:#x} does not fit in {sizeof_addr} bytes"
            )));
        }
        value
    };
    out.extend_from_slice(&encoded.to_le_bytes()[..usize::from(sizeof_addr)]);
    Ok(())
}

/// Append a length value using the given length width.
fn append_encoded_size(out: &mut Vec<u8>, value: u64, sizeof_size: u8) -> Result<()> {
    if sizeof_size == 0 || sizeof_size > 8 {
        return Err(Error::InvalidFormat(format!(
            "size field width {sizeof_size} is invalid"
        )));
    }
    let max = encoded_width_max(sizeof_size);
    if value > max {
        return Err(Error::InvalidFormat(format!(
            "size value {value:#x} does not fit in {sizeof_size} bytes"
        )));
    }
    out.extend_from_slice(&value.to_le_bytes()[..usize::from(sizeof_size)]);
    Ok(())
}

/// Append an unsigned integer using an arbitrary 1..=8 byte little-endian width.
fn append_encoded_uint(out: &mut Vec<u8>, value: u64, width: usize, context: &str) -> Result<()> {
    if width == 0 || width > 8 {
        return Err(Error::InvalidFormat(format!(
            "{context} field width {width} is invalid"
        )));
    }
    let max = encoded_width_max(u8::try_from(width).unwrap_or(8));
    if value > max {
        return Err(Error::InvalidFormat(format!(
            "{context} value {value:#x} does not fit in {width} bytes"
        )));
    }
    out.extend_from_slice(&value.to_le_bytes()[..width]);
    Ok(())
}

/// Maximum representable value for a given encoded width in bytes.
fn encoded_width_max(width: u8) -> u64 {
    if width == 8 {
        u64::MAX
    } else {
        (1u64 << (u32::from(width) * 8)) - 1
    }
}

fn filtered_chunk_size_len_v4(unfiltered_chunk_bytes: usize) -> usize {
    let bits = if unfiltered_chunk_bytes == 0 {
        0
    } else {
        usize::try_from(usize::BITS - unfiltered_chunk_bytes.leading_zeros()).unwrap_or(usize::MAX)
    };
    ((bits + 15) / 8).clamp(2, 8)
}

/// Append a dataspace message.
fn encode_dataspace_into(out: &mut Vec<u8>, shape: &[u64], sizeof_size: u8) -> Result<()> {
    if shape.len() > MAX_DATASPACE_RANK {
        return Err(Error::InvalidFormat(format!(
            "dataspace rank {} exceeds supported maximum {MAX_DATASPACE_RANK}",
            shape.len()
        )));
    }
    encode_dataspace_impl_into(out, shape, None, sizeof_size)
}

/// Append the dataspace for a dataset spec, including max-shape.
fn encode_dataspace_for_spec_into(
    out: &mut Vec<u8>,
    spec: &DatasetSpec<'_>,
    sizeof_size: u8,
) -> Result<()> {
    if spec.shape.len() > MAX_DATASPACE_RANK {
        return Err(Error::InvalidFormat(format!(
            "dataspace rank {} exceeds supported maximum {MAX_DATASPACE_RANK}",
            spec.shape.len()
        )));
    }
    if let Some(max_shape) = spec.max_shape {
        if max_shape.len() != spec.shape.len() {
            return Err(Error::InvalidFormat(format!(
                "max shape rank {} does not match dataset rank {}",
                max_shape.len(),
                spec.shape.len()
            )));
        }
        for (idx, (&dim, &max_dim)) in spec.shape.iter().zip(max_shape.iter()).enumerate() {
            if max_dim != u64::MAX && dim > max_dim {
                return Err(Error::InvalidFormat(format!(
                    "dataset dimension {idx} size {dim} exceeds max dimension {max_dim}"
                )));
            }
        }
    }
    encode_dataspace_impl_into(out, spec.shape, spec.max_shape, sizeof_size)
}

/// Append a dataspace from a shape and optional max-shape.
fn encode_dataspace_impl_into(
    buf: &mut Vec<u8>,
    shape: &[u64],
    max_shape: Option<&[u64]>,
    sizeof_size: u8,
) -> Result<()> {
    if shape.is_empty() {
        // Scalar
        buf.push(2); // version 2
        buf.push(0); // ndims
        buf.push(0); // flags
        buf.push(0); // type = scalar
    } else {
        let ndims = u8::try_from(shape.len())
            .map_err(|_| Error::InvalidFormat("dataspace rank exceeds u8".into()))?;
        buf.push(2); // version 2
        buf.push(ndims); // ndims

        // Maximum dimensions are always stored (equal to the dimensions
        // when none are given), as libhdf5 does for H5Screate_simple.
        buf.push(0x01); // flags: max dims present
        buf.push(1); // type = simple
        for &d in shape {
            append_encoded_size(buf, d, sizeof_size)?;
        }
        for &d in max_shape.unwrap_or(shape) {
            append_encoded_size(buf, d, sizeof_size)?;
        }
    }

    Ok(())
}

/// Encode a dense hard link message. Libhdf5 stores ASCII dense-link
/// names without the optional character-set field when possible.
fn encode_dense_link_message(name: &str, target_addr: u64, sizeof_addr: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let name_bytes = name.as_bytes();
    buf.push(1);
    let size_flag = link_name_size_flag(name_bytes.len())?;
    buf.push(size_flag);
    encode_link_name_len(&mut buf, name_bytes.len(), size_flag)?;
    buf.extend_from_slice(name_bytes);
    append_encoded_addr(&mut buf, target_addr, sizeof_addr)?;
    Ok(buf)
}

/// Encode a link message (v1, hard link).
fn encode_link_message(name: &str, target_addr: u64, sizeof_addr: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::new();

    let name_bytes = name.as_bytes();
    let size_flag = link_name_size_flag(name_bytes.len())?;

    // Version
    buf.push(1);

    // An ASCII name is stored as libhdf5 stores it by default (no
    // character-set field, i.e. H5T_CSET_ASCII); others are marked UTF-8.
    if name.is_ascii() {
        buf.push(size_flag);
    } else {
        buf.push(size_flag | 0x10);
        buf.push(1);
    }

    // Name length
    encode_link_name_len(&mut buf, name_bytes.len(), size_flag)?;

    // Name
    buf.extend_from_slice(name_bytes);

    // Hard link target address
    append_encoded_addr(&mut buf, target_addr, sizeof_addr)?;

    Ok(buf)
}

/// Encode a soft link message (v1).
fn encode_soft_link_message(name: &str, target_path: &str) -> Result<Vec<u8>> {
    validate_link_value("soft link target", target_path)?;
    let mut buf = Vec::new();
    let name_bytes = name.as_bytes();
    let target_bytes = target_path.as_bytes();
    let target_len = u16::try_from(target_bytes.len()).map_err(|_| {
        Error::InvalidFormat(format!(
            "soft link target is {} bytes, maximum is {}",
            target_bytes.len(),
            u16::MAX
        ))
    })?;

    let size_flag = link_name_size_flag(name_bytes.len())?;

    buf.push(1); // version
    buf.push(size_flag | 0x08 | 0x10); // flags: size_flag + has_link_type + has_char_encoding

    buf.push(1); // link type = soft
    buf.push(1); // char encoding = UTF-8

    encode_link_name_len(&mut buf, name_bytes.len(), size_flag)?;
    buf.extend_from_slice(name_bytes);

    // Soft link value: target_length(2) + target_path
    buf.extend_from_slice(&target_len.to_le_bytes());
    buf.extend_from_slice(target_bytes);

    Ok(buf)
}

/// Encode an external link message (v1).
fn encode_external_link_message(name: &str, filename: &str, obj_path: &str) -> Result<Vec<u8>> {
    validate_link_value("external link file name", filename)?;
    validate_link_value("external link object path", obj_path)?;
    let mut buf = Vec::new();
    let name_bytes = name.as_bytes();
    let size_flag = link_name_size_flag(name_bytes.len())?;

    buf.push(1); // version
    buf.push(size_flag | 0x08 | 0x10); // flags: size_flag + has_link_type + has_char_encoding

    buf.push(64); // link type = external
    buf.push(1); // char encoding = UTF-8

    encode_link_name_len(&mut buf, name_bytes.len(), size_flag)?;
    buf.extend_from_slice(name_bytes);

    // External link value: info_length(2) + version(1) + filename(null-term) + obj_path(null-term)
    // Version 0: no flags byte
    let info_len = 1usize
        .checked_add(filename.len())
        .and_then(|len| len.checked_add(1))
        .and_then(|len| len.checked_add(obj_path.len()))
        .and_then(|len| len.checked_add(1))
        .ok_or_else(|| Error::InvalidFormat("external link info length overflow".into()))?;
    let info_len = u16::try_from(info_len).map_err(|_| {
        Error::InvalidFormat(format!(
            "external link info is {info_len} bytes, maximum is {}",
            u16::MAX
        ))
    })?;
    buf.extend_from_slice(&info_len.to_le_bytes());
    buf.push(0); // ext version = 0 (no flags byte)
    buf.extend_from_slice(filename.as_bytes());
    buf.push(0); // null terminator
    buf.extend_from_slice(obj_path.as_bytes());
    buf.push(0); // null terminator

    Ok(buf)
}

/// Append a data layout message (v3, contiguous).
fn encode_contiguous_layout_into(
    buf: &mut Vec<u8>,
    data_addr: u64,
    data_size: u64,
    sizeof_addr: u8,
    sizeof_size: u8,
) -> Result<()> {
    buf.push(3); // version 3
    buf.push(1); // layout class = contiguous

    append_encoded_addr(buf, data_addr, sizeof_addr)?;

    append_encoded_size(buf, data_size, sizeof_size)?;

    Ok(())
}

/// Append a data layout message (v3, chunked, v1 B-tree chunk index).
///
/// Dimensionality is the dataset rank plus one; the trailing dimension is the
/// element size in bytes. Every dimension is a 4-byte value.
fn encode_btree_v1_chunk_layout_v3_into(
    buf: &mut Vec<u8>,
    btree_addr: u64,
    chunk_dims: &[u64],
    element_size: u32,
    sizeof_addr: u8,
) -> Result<()> {
    let ndims = u8::try_from(chunk_dims.len() + 1)
        .map_err(|_| Error::InvalidFormat("chunked layout rank exceeds u8".into()))?;
    buf.push(3); // version 3
    buf.push(2); // layout class = chunked
    buf.push(ndims);
    append_encoded_addr(buf, btree_addr, sizeof_addr)?;
    for &dim in chunk_dims {
        let dim = u32::try_from(dim).map_err(|_| {
            Error::InvalidFormat("v3 chunk dimension does not fit in 4 bytes".into())
        })?;
        buf.extend_from_slice(&dim.to_le_bytes());
    }
    buf.extend_from_slice(&element_size.to_le_bytes());
    Ok(())
}

/// Append a data layout message (v4, single chunk).
fn encode_single_chunk_layout_v4_into(
    buf: &mut Vec<u8>,
    chunk_addr: u64,
    chunk_dims: &[u64],
    element_size: u32,
    filtered_size: Option<u64>,
    filter_mask: u32,
    sizeof_addr: u8,
    sizeof_size: u8,
) -> Result<()> {
    buf.push(4); // version 4
    buf.push(2); // layout class = chunked

    let flags = if filtered_size.is_some() { 0x02 } else { 0 };
    buf.push(flags);

    let encoded_ndims = chunk_dims
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::InvalidFormat("chunked layout rank overflow".into()))?;
    let ndims = u8::try_from(encoded_ndims)
        .map_err(|_| Error::InvalidFormat("chunked layout rank exceeds u8".into()))?;
    if ndims == 0 {
        return Err(Error::InvalidFormat(
            "chunked layout rank must be positive".into(),
        ));
    }
    buf.push(ndims);

    let max_dim = chunk_dims
        .iter()
        .copied()
        .chain(std::iter::once(u64::from(element_size)))
        .max()
        .unwrap_or(0);
    let enc_bytes_per_dim = (1usize..=8)
        .find(|width| u128::from(max_dim) < (1u128 << (width * 8)))
        .unwrap_or(8);
    buf.push(u8::try_from(enc_bytes_per_dim).unwrap_or(8));
    for &dim in chunk_dims {
        if dim == 0 {
            return Err(Error::InvalidFormat(
                "chunk dimension must be positive".into(),
            ));
        }
        buf.extend_from_slice(&dim.to_le_bytes()[..enc_bytes_per_dim]);
    }
    if element_size == 0 {
        return Err(Error::InvalidFormat(
            "chunk element size must be positive".into(),
        ));
    }
    buf.extend_from_slice(&u64::from(element_size).to_le_bytes()[..enc_bytes_per_dim]);

    buf.push(1); // chunk index type = single chunk
    if let Some(size) = filtered_size {
        append_encoded_size(buf, size, sizeof_size)?;
        buf.extend_from_slice(&filter_mask.to_le_bytes());
    }
    append_encoded_addr(buf, chunk_addr, sizeof_addr)?;

    Ok(())
}

/// Append a data layout message (v4, fixed-array chunk index).
fn encode_fixed_array_chunk_layout_v4_into(
    buf: &mut Vec<u8>,
    fixed_array_addr: u64,
    chunk_dims: &[u64],
    element_size: u32,
    page_bits: u8,
    sizeof_addr: u8,
) -> Result<()> {
    if page_bits == 0 {
        return Err(Error::InvalidFormat(
            "fixed-array chunk page bits must be positive".into(),
        ));
    }

    buf.push(4); // version 4
    buf.push(2); // layout class = chunked
    buf.push(0); // flags

    let encoded_ndims = chunk_dims
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::InvalidFormat("chunked layout rank overflow".into()))?;
    let ndims = u8::try_from(encoded_ndims)
        .map_err(|_| Error::InvalidFormat("chunked layout rank exceeds u8".into()))?;
    if ndims == 0 {
        return Err(Error::InvalidFormat(
            "chunked layout rank must be positive".into(),
        ));
    }
    buf.push(ndims);

    let max_dim = chunk_dims
        .iter()
        .copied()
        .chain(std::iter::once(u64::from(element_size)))
        .max()
        .unwrap_or(0);
    let enc_bytes_per_dim = (1usize..=8)
        .find(|width| u128::from(max_dim) < (1u128 << (width * 8)))
        .unwrap_or(8);
    buf.push(u8::try_from(enc_bytes_per_dim).unwrap_or(8));
    for &dim in chunk_dims {
        if dim == 0 {
            return Err(Error::InvalidFormat(
                "chunk dimension must be positive".into(),
            ));
        }
        buf.extend_from_slice(&dim.to_le_bytes()[..enc_bytes_per_dim]);
    }
    if element_size == 0 {
        return Err(Error::InvalidFormat(
            "chunk element size must be positive".into(),
        ));
    }
    buf.extend_from_slice(&u64::from(element_size).to_le_bytes()[..enc_bytes_per_dim]);

    buf.push(3); // chunk index type = fixed array
    buf.push(page_bits);
    append_encoded_addr(buf, fixed_array_addr, sizeof_addr)?;

    Ok(())
}

/// Append a data layout message (v4, implicit ("none") chunk index): the
/// chunks of the maximum extent lie contiguously at `chunks_addr`, in
/// row-major order of the maximum chunk grid (H5Dnone.c).
fn encode_implicit_chunk_layout_v4_into(
    buf: &mut Vec<u8>,
    chunks_addr: u64,
    chunk_dims: &[u64],
    element_size: u32,
    sizeof_addr: u8,
) -> Result<()> {
    // Same prefix as the fixed-array layout, then index type 2 and no
    // index parameters (H5O__layout_encode, H5Olayout.c).
    let mut tmp = Vec::new();
    encode_fixed_array_chunk_layout_v4_into(
        &mut tmp,
        chunks_addr,
        chunk_dims,
        element_size,
        1,
        sizeof_addr,
    )?;
    let addr_len = usize::from(sizeof_addr);
    let index_pos = tmp.len() - addr_len - 2;
    buf.extend_from_slice(&tmp[..index_pos]);
    buf.push(2); // chunk index type = implicit
    buf.extend_from_slice(&tmp[tmp.len() - addr_len..]);
    Ok(())
}

/// Append a data layout message (v4, extensible-array chunk index).
#[allow(clippy::too_many_arguments)]
/// The extensible-array layout message with libhdf5's fixed creation
/// parameters (H5Dchunk.c:977-982), encoded as H5O__layout_encode
/// (H5Olayout.c:703-707).
fn encode_extensible_array_default_layout_v4_into(
    buf: &mut Vec<u8>,
    extensible_array_addr: u64,
    chunk_dims: &[u64],
    element_size: u32,
    sizeof_addr: u8,
) -> Result<()> {
    encode_extensible_array_chunk_layout_v4_into(
        buf,
        extensible_array_addr,
        chunk_dims,
        element_size,
        EA_MAX_NELMTS_BITS,
        EA_IDX_BLK_ELMTS,
        EA_SUP_BLK_MIN_DATA_PTRS,
        EA_DATA_BLK_MIN_ELMTS,
        EA_MAX_DBLK_PAGE_NELMTS_BITS,
        sizeof_addr,
    )
}

fn encode_extensible_array_chunk_layout_v4_into(
    buf: &mut Vec<u8>,
    extensible_array_addr: u64,
    chunk_dims: &[u64],
    element_size: u32,
    max_elements_bits: u8,
    index_block_elements: u8,
    super_block_min_data_ptrs: u8,
    data_block_min_elements: u8,
    max_data_block_page_elements_bits: u8,
    sizeof_addr: u8,
) -> Result<()> {
    for (value, context) in [
        (max_elements_bits, "extensible-array max elements bits"),
        (
            index_block_elements,
            "extensible-array index block elements",
        ),
        (
            super_block_min_data_ptrs,
            "extensible-array super block min data pointers",
        ),
        (
            data_block_min_elements,
            "extensible-array data block min elements",
        ),
        (
            max_data_block_page_elements_bits,
            "extensible-array max data block page elements bits",
        ),
    ] {
        if value == 0 {
            return Err(Error::InvalidFormat(format!("{context} must be positive")));
        }
    }

    buf.push(4); // version 4
    buf.push(2); // layout class = chunked
    buf.push(0); // flags

    let encoded_ndims = chunk_dims
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::InvalidFormat("chunked layout rank overflow".into()))?;
    let ndims = u8::try_from(encoded_ndims)
        .map_err(|_| Error::InvalidFormat("chunked layout rank exceeds u8".into()))?;
    if ndims == 0 {
        return Err(Error::InvalidFormat(
            "chunked layout rank must be positive".into(),
        ));
    }
    buf.push(ndims);

    let max_dim = chunk_dims
        .iter()
        .copied()
        .chain(std::iter::once(u64::from(element_size)))
        .max()
        .unwrap_or(0);
    let enc_bytes_per_dim = (1usize..=8)
        .find(|width| u128::from(max_dim) < (1u128 << (width * 8)))
        .unwrap_or(8);
    buf.push(u8::try_from(enc_bytes_per_dim).unwrap_or(8));
    for &dim in chunk_dims {
        if dim == 0 {
            return Err(Error::InvalidFormat(
                "chunk dimension must be positive".into(),
            ));
        }
        buf.extend_from_slice(&dim.to_le_bytes()[..enc_bytes_per_dim]);
    }
    if element_size == 0 {
        return Err(Error::InvalidFormat(
            "chunk element size must be positive".into(),
        ));
    }
    buf.extend_from_slice(&u64::from(element_size).to_le_bytes()[..enc_bytes_per_dim]);

    buf.push(4); // chunk index type = extensible array
    buf.push(max_elements_bits);
    buf.push(index_block_elements);
    buf.push(super_block_min_data_ptrs);
    buf.push(data_block_min_elements);
    buf.push(max_data_block_page_elements_bits);
    append_encoded_addr(buf, extensible_array_addr, sizeof_addr)?;

    Ok(())
}

/// Append a data layout message (v4, v2 B-tree chunk index).
fn encode_btree_v2_chunk_layout_v4_into(
    buf: &mut Vec<u8>,
    btree_addr: u64,
    chunk_dims: &[u64],
    element_size: u32,
    node_size: usize,
    split_percent: u8,
    merge_percent: u8,
    sizeof_addr: u8,
) -> Result<()> {
    let node_size = u32::try_from(node_size)
        .map_err(|_| Error::InvalidFormat("v2 B-tree chunk node size exceeds u32".into()))?;
    if node_size == 0 {
        return Err(Error::InvalidFormat(
            "v2 B-tree chunk node size must be positive".into(),
        ));
    }
    for (percent, context) in [
        (split_percent, "v2 B-tree chunk split percent"),
        (merge_percent, "v2 B-tree chunk merge percent"),
    ] {
        if percent == 0 || percent > 100 {
            return Err(Error::InvalidFormat(format!(
                "{context} must be in 1..=100"
            )));
        }
    }

    buf.push(4); // version 4
    buf.push(2); // layout class = chunked
    buf.push(0); // flags

    let encoded_ndims = chunk_dims
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::InvalidFormat("chunked layout rank overflow".into()))?;
    let ndims = u8::try_from(encoded_ndims)
        .map_err(|_| Error::InvalidFormat("chunked layout rank exceeds u8".into()))?;
    if ndims == 0 {
        return Err(Error::InvalidFormat(
            "chunked layout rank must be positive".into(),
        ));
    }
    buf.push(ndims);

    let max_dim = chunk_dims
        .iter()
        .copied()
        .chain(std::iter::once(u64::from(element_size)))
        .max()
        .unwrap_or(0);
    let enc_bytes_per_dim = (1usize..=8)
        .find(|width| u128::from(max_dim) < (1u128 << (width * 8)))
        .unwrap_or(8);
    buf.push(u8::try_from(enc_bytes_per_dim).unwrap_or(8));
    for &dim in chunk_dims {
        if dim == 0 {
            return Err(Error::InvalidFormat(
                "chunk dimension must be positive".into(),
            ));
        }
        buf.extend_from_slice(&dim.to_le_bytes()[..enc_bytes_per_dim]);
    }
    if element_size == 0 {
        return Err(Error::InvalidFormat(
            "chunk element size must be positive".into(),
        ));
    }
    buf.extend_from_slice(&u64::from(element_size).to_le_bytes()[..enc_bytes_per_dim]);

    buf.push(5); // chunk index type = v2 B-tree
    buf.extend_from_slice(&node_size.to_le_bytes());
    buf.push(split_percent);
    buf.push(merge_percent);
    append_encoded_addr(buf, btree_addr, sizeof_addr)?;

    Ok(())
}

/// Append a filter pipeline message.
fn encode_filter_pipeline_into(
    buf: &mut Vec<u8>,
    compression_level: Option<u32>,
    shuffle: bool,
    fletcher32: bool,
    element_size: usize,
) -> Result<()> {
    let filter_count =
        u8::from(shuffle) + u8::from(compression_level.is_some()) + u8::from(fletcher32);
    if filter_count == 0 {
        return Ok(());
    }

    buf.push(2); // version 2
    buf.push(filter_count); // number of filters

    if shuffle {
        let element_size = u32::try_from(element_size)
            .map_err(|_| Error::InvalidFormat("shuffle element size exceeds u32".into()))?;
        encode_filter_pipeline_entry_into(buf, 2, &[element_size])?;
    }
    if let Some(level) = compression_level {
        encode_filter_pipeline_entry_into(buf, 1, &[level])?;
    }
    if fletcher32 {
        encode_filter_pipeline_entry_into(buf, 3, &[])?;
    }

    Ok(())
}

/// Append one known-filter pipeline entry.
fn encode_filter_pipeline_entry_into(buf: &mut Vec<u8>, id: u16, params: &[u32]) -> Result<()> {
    buf.extend_from_slice(&id.to_le_bytes()); // filter ID
                                              // v2: skip name_length for known filter IDs (< 256)
    buf.extend_from_slice(&0u16.to_le_bytes()); // flags
    buf.extend_from_slice(
        &u16::try_from(params.len())
            .map_err(|_| Error::InvalidFormat("filter client-data value count exceeds u16".into()))?
            .to_le_bytes(),
    ); // number of client data values
    for &p in params {
        buf.extend_from_slice(&p.to_le_bytes());
    }
    Ok(())
}

/// Append an attribute message (v3).
fn encode_attribute_message_into(
    buf: &mut Vec<u8>,
    name: &str,
    dtype: &DtypeSpec,
    shape: &[u64],
    data: &[u8],
    sizeof_size: u8,
) -> Result<()> {
    validate_attr_payload(name, dtype, shape, data)?;
    let mut dtype_bytes = Vec::new();
    dtype.encode_into(&mut dtype_bytes)?;
    let mut ds_bytes = Vec::new();
    encode_dataspace_into(&mut ds_bytes, shape, sizeof_size)?;
    let name_bytes = name.as_bytes();
    let name_with_null = name_bytes.len() + 1; // include null terminator
    let name_with_null = u16::try_from(name_with_null).map_err(|_| {
        Error::InvalidFormat(format!(
            "attribute name encodes to {} bytes, maximum is {}",
            name_bytes.len() + 1,
            u16::MAX
        ))
    })?;
    let dtype_len = u16::try_from(dtype_bytes.len()).map_err(|_| {
        Error::InvalidFormat(format!(
            "attribute datatype message is {} bytes, maximum is {}",
            dtype_bytes.len(),
            u16::MAX
        ))
    })?;
    let ds_len = u16::try_from(ds_bytes.len()).map_err(|_| {
        Error::InvalidFormat(format!(
            "attribute dataspace message is {} bytes, maximum is {}",
            ds_bytes.len(),
            u16::MAX
        ))
    })?;

    buf.push(3); // version 3
    buf.push(0); // flags
    buf.extend_from_slice(&name_with_null.to_le_bytes());
    buf.extend_from_slice(&dtype_len.to_le_bytes());
    buf.extend_from_slice(&ds_len.to_le_bytes());
    buf.push(0); // character encoding: ASCII

    buf.extend_from_slice(name_bytes);
    buf.push(0); // null terminator

    buf.extend_from_slice(&dtype_bytes);
    buf.extend_from_slice(&ds_bytes);
    buf.extend_from_slice(data);

    Ok(())
}

/// Append a link-info message (mirrors `H5O__linfo_encode`).
fn encode_link_info_message_into(
    buf: &mut Vec<u8>,
    heap_addr: u64,
    name_btree_addr: u64,
    sizeof_addr: u8,
) -> Result<()> {
    buf.push(0);
    buf.push(0);
    append_encoded_addr(buf, heap_addr, sizeof_addr)?;
    append_encoded_addr(buf, name_btree_addr, sizeof_addr)?;
    Ok(())
}

/// Append an attribute-info message (mirrors `H5O__ainfo_encode`).
fn encode_attr_info_message_into(
    buf: &mut Vec<u8>,
    heap_addr: u64,
    name_btree_addr: u64,
    sizeof_addr: u8,
) -> Result<()> {
    buf.push(0);
    buf.push(0);
    append_encoded_addr(buf, heap_addr, sizeof_addr)?;
    append_encoded_addr(buf, name_btree_addr, sizeof_addr)?;
    Ok(())
}

fn attrs_need_dense_storage(attrs: &[AttrSpec<'_>], sizeof_size: u8) -> Result<bool> {
    if attrs.len() > 8 {
        return Ok(true);
    }

    for attr in attrs {
        let mut attr_bytes = Vec::new();
        encode_attribute_message_into(
            &mut attr_bytes,
            attr.name,
            &attr.dtype,
            attr.shape,
            attr.data,
            sizeof_size,
        )?;
        if u16::try_from(attr_bytes.len()).is_err() {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Compute the Jenkins lookup3 hash of a link name (mirrors `H5_checksum_lookup3`).
fn dense_name_hash(name: &str) -> u32 {
    crate::format::checksum::checksum_lookup3(name.as_bytes(), 0)
}

/// `H5D_ALLOC_TIME_EARLY`, `LATE` and `INCR` as stored in a fill-value message.
const ALLOC_TIME_EARLY: u8 = 1;
const ALLOC_TIME_LATE: u8 = 2;
const ALLOC_TIME_INCR: u8 = 3;
/// `H5D_FILL_TIME_IFSET`.
const FILL_TIME_IFSET: u8 = 2;
const FILL_TIME_NEVER: u8 = 1;

/// Message flags as libhdf5 sets them when it creates the message:
/// datatype and fill value (H5Dint.c:1015,1019), filter pipeline
/// (H5Dlayout.c:310) and group info (H5Gobj.c:259) are constant; the layout
/// message only when `layout_constant` (H5Dlayout.c:380-385); attribute info
/// is "don't share" (H5Oattribute.c:295).
fn message_flags(msg_type: u16, layout_constant: bool) -> u8 {
    const CONSTANT: u8 = 0x01;
    const DONTSHARE: u8 = 0x04;
    match msg_type {
        MSG_DATATYPE | MSG_FILL_VALUE | MSG_FILTER_PIPELINE | MSG_GROUP_INFO => CONSTANT,
        MSG_LAYOUT if layout_constant => CONSTANT,
        MSG_ATTR_INFO => DONTSHARE,
        _ => 0,
    }
}

/// H5D__layout_oh_create (H5Dlayout.c:380-385): the layout message is
/// constant only for early allocation, a non-compact layout, no filters and
/// a non-empty dataspace. libhdf5 has allocated the storage by then
/// (H5D__alloc_storage); storage left unallocated (a resizable dataset with
/// no chunks written) must stay changeable, or H5Dset_extent cannot record
/// the storage it allocates.
fn layout_message_is_constant(messages: &[(u16, &[u8])], sizeof_addr: u8, sizeof_size: u8) -> bool {
    let find = |t: u16| messages.iter().find(|(m, _)| *m == t).map(|(_, d)| *d);
    let (Some(layout), Some(fill), Some(space)) =
        (find(MSG_LAYOUT), find(MSG_FILL_VALUE), find(MSG_DATASPACE))
    else {
        return false;
    };
    let early = fill.first() == Some(&3) && fill.get(1).is_some_and(|f| f & 0x03 == 1);
    let compact = layout.get(1) == Some(&0);
    let filtered = find(MSG_FILTER_PIPELINE).is_some();
    if !(early && !compact && !filtered && dataspace_has_points(space)) {
        return false;
    }
    let Ok(decoded) = crate::format::messages::data_layout::DataLayoutMessage::decode(
        layout,
        sizeof_addr,
        sizeof_size,
    ) else {
        return false;
    };
    decoded
        .chunk_index_addr
        .or(decoded.contiguous_addr)
        .is_some_and(|addr| !crate::io::reader::is_undef_addr(addr))
}

/// True unless a version-2 simple dataspace has a zero dimension (scalar
/// dataspaces have one point, null ones none).
fn dataspace_has_points(space: &[u8]) -> bool {
    match (space.first(), space.get(1), space.get(3)) {
        (Some(2), Some(&rank), Some(1)) => {
            let rank = usize::from(rank);
            let width = (space.len() - 4) / rank.max(1) / if space[2] & 1 != 0 { 2 } else { 1 };
            (0..rank).all(|i| {
                space[4 + i * width..4 + (i + 1) * width]
                    .iter()
                    .any(|&b| b != 0)
            })
        }
        (Some(2), _, Some(2)) => false,
        _ => true,
    }
}

/// First-chunk data size libhdf5 gives a dataset header (H5D_MINHDR_SIZE,
/// H5Dpkg.h:42, plus compact raw data, H5Dint.c:986-988); `None` for
/// headers that are not datasets.
fn dataset_chunk0_size(messages: &[(u16, &[u8])]) -> Option<usize> {
    const H5D_MINHDR_SIZE: usize = 256;
    let layout = messages.iter().find(|(t, _)| *t == MSG_LAYOUT)?.1;
    // Version-3 compact layout: version, class 0, 2-byte size, data.
    let compact = if layout.first() == Some(&3) && layout.get(1) == Some(&0) && layout.len() >= 4 {
        usize::from(u16::from_le_bytes([layout[2], layout[3]]))
    } else {
        0
    };
    Some(H5D_MINHDR_SIZE + compact)
}

/// Append a new-style fill-value message (mirrors `H5O__fill_new_encode`).
///
/// Without an explicit fill, the message is libhdf5's default for the
/// layout: fill time "if set" and the layout's default allocation time
/// (`H5D_ALLOC_TIME_EARLY` compact, `LATE` contiguous, `INCR` chunked).
fn encode_fill_value_message_into(
    buf: &mut Vec<u8>,
    fill: Option<FillValueSpec<'_>>,
    default_alloc_time: u8,
    contains_vlen: bool,
) -> Result<()> {
    // Variable-length data must be initialized, or reading never-written
    // elements dereferences garbage heap IDs (H5D__create, H5Dint.c).
    if contains_vlen && fill.is_some_and(|fill| fill.fill_time == FILL_TIME_NEVER) {
        return Err(Error::InvalidFormat(
            "fill time NEVER is not allowed for datatypes with variable-length data".into(),
        ));
    }
    let Some(fill) = fill else {
        buf.extend_from_slice(&[3u8, default_alloc_time | (FILL_TIME_IFSET << 2)]);
        return Ok(());
    };
    if fill.alloc_time > 3 {
        return Err(Error::InvalidFormat(format!(
            "fill allocation time {} exceeds 2-bit field",
            fill.alloc_time
        )));
    }
    if fill.fill_time > 3 {
        return Err(Error::InvalidFormat(format!(
            "fill write time {} exceeds 2-bit field",
            fill.fill_time
        )));
    }

    // 0 is H5D_ALLOC_TIME_DEFAULT, which the layout resolves.
    let alloc_time = if fill.alloc_time == 0 {
        default_alloc_time
    } else {
        fill.alloc_time
    };
    let mut flags = alloc_time | (fill.fill_time << 2);
    buf.push(3u8);
    if let Some(value) = fill.value {
        flags |= 0x20;
        buf.push(flags);
        buf.extend_from_slice(
            &u32::try_from(value.len())
                .map_err(|_| Error::InvalidFormat("fill-value payload length exceeds u32".into()))?
                .to_le_bytes(),
        );
        buf.extend_from_slice(value);
    } else {
        // No value is libhdf5's default (zeros), flagged neither as user
        // defined nor as undefined; "undefined" with fill time ALLOC is a
        // state H5D__init_space refuses (H5Dint.c).
        buf.push(flags);
    }
    Ok(())
}

/// Encode a global heap collection (mirrors `H5HG__cache_heap_serialize`).
const MAX_GLOBAL_HEAP_OBJECTS_PER_COLLECTION: usize = u16::MAX as usize;

pub(crate) fn encode_global_heap_collection<T: AsRef<[u8]>>(
    objects: &[T],
    sizeof_size: u8,
) -> Result<Vec<u8>> {
    if sizeof_size == 0 || sizeof_size > 8 {
        return Err(Error::InvalidFormat(format!(
            "global heap size field width {sizeof_size} is invalid"
        )));
    }
    if objects.len() > MAX_GLOBAL_HEAP_OBJECTS_PER_COLLECTION {
        return Err(Error::InvalidFormat(
            "too many global heap objects for vlen string dataset".into(),
        ));
    }

    let size_len = usize::from(sizeof_size);
    let heap_header_len = crate::format::global_heap::aligned_global_heap_header_len(sizeof_size)?;

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GCOL");
    buf.push(1);
    buf.extend_from_slice(&[0; 3]);
    append_encoded_size(&mut buf, 0, sizeof_size)?;
    buf.resize(heap_header_len, 0);

    for (idx, object) in objects.iter().enumerate() {
        let object = object.as_ref();
        let object_size = u64::try_from(object.len()).map_err(|_| {
            Error::InvalidFormat("global heap object length does not fit in u64".into())
        })?;
        let padded_size = object_size
            .checked_add(7)
            .map(|size| size & !7)
            .ok_or_else(|| Error::InvalidFormat("global heap object size overflow".into()))?;
        let padded_len = usize::try_from(padded_size).map_err(|_| {
            Error::InvalidFormat("global heap padded object length does not fit in usize".into())
        })?;

        let object_index = u16::try_from(idx + 1)
            .map_err(|_| Error::InvalidFormat("global heap object index exceeds u16".into()))?;
        let object_begin = buf.len();
        buf.extend_from_slice(&object_index.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&[0; 4]);
        append_encoded_size(&mut buf, object_size, sizeof_size)?;
        buf.resize(object_begin + heap_header_len, 0);
        buf.extend_from_slice(object);
        let padded_end = buf
            .len()
            .checked_add(padded_len - object.len())
            .ok_or_else(|| Error::InvalidFormat("global heap object padding overflow".into()))?;
        buf.resize(padded_end, 0);
    }

    let target_size =
        crate::format::global_heap::global_heap_collection_size(buf.len(), sizeof_size)?;
    let free_size = target_size
        .checked_sub(buf.len())
        .ok_or_else(|| Error::InvalidFormat("global heap free object size overflow".into()))?;
    if free_size >= heap_header_len {
        buf.extend_from_slice(&[0; 8]);
        let free_size = u64::try_from(free_size)
            .map_err(|_| Error::InvalidFormat("global heap free object size exceeds u64".into()))?;
        append_encoded_size(&mut buf, free_size, sizeof_size)?;
    }
    buf.resize(target_size, 0);

    let collection_size = u64::try_from(buf.len()).map_err(|_| {
        Error::InvalidFormat("global heap collection length does not fit in u64".into())
    })?;
    if collection_size > encoded_width_max(sizeof_size) {
        return Err(Error::InvalidFormat(format!(
            "global heap collection size {collection_size:#x} does not fit in {sizeof_size} bytes"
        )));
    }
    let encoded_collection_size = collection_size.to_le_bytes();
    checked_window_mut(&mut buf, 8, size_len, "global heap collection size")?
        .copy_from_slice(&encoded_collection_size[..size_len]);
    debug_assert!(buf.len() >= heap_header_len);
    Ok(buf)
}

/// Product of all shape dimensions (mirrors `H5S_get_simple_extent_npoints`).
fn shape_element_count(shape: &[u64]) -> Result<u64> {
    if shape.is_empty() {
        return Ok(1);
    }
    shape.iter().try_fold(1u64, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::InvalidFormat("dataset shape element count overflow".into()))
    })
}

/// Ceiling division by a non-zero divisor, erroring on overflow.
fn ceil_div_nonzero_u64(value: u64, divisor: u64, context: &str) -> Result<u64> {
    if divisor == 0 {
        return Err(Error::InvalidFormat(format!("{context} divisor is zero")));
    }
    if value == 0 {
        return Ok(0);
    }
    value
        .checked_sub(1)
        .and_then(|v| v.checked_div(divisor))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
}

/// Convert a `u64` to `usize`, surfacing `context` on overflow.
fn usize_from_u64_writer(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::InvalidFormat(format!("{context} does not fit in usize")))
}

/// Convert a `usize` to `u64`, surfacing `context` on overflow.
fn u64_from_usize_writer(value: usize, context: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u64")))
}

/// Round `value` up to the next power of two, erroring on overflow.
fn checked_next_power_of_two(value: usize, context: &str) -> Result<usize> {
    value
        .checked_next_power_of_two()
        .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
}

/// Sum a slice of `usize` values, erroring on overflow.
fn checked_usize_sum_writer(parts: &[usize], context: &str) -> Result<usize> {
    parts.iter().try_fold(0usize, |acc, &part| {
        acc.checked_add(part)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
    })
}

/// Bounds-checked mutable subslice with `context` for error messages.
fn checked_window_mut<'a>(
    data: &'a mut [u8],
    pos: usize,
    len: usize,
    context: &str,
) -> Result<&'a mut [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))?;
    data.get_mut(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

/// Bounds-checked subslice with `context` for error messages.
#[cfg(test)]
fn checked_window<'a>(data: &'a [u8], pos: usize, len: usize, context: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))?;
    data.get(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

/// Read a little-endian `u64` from `data` at `pos`.
#[cfg(test)]
fn read_u64_le_at(data: &[u8], pos: usize, context: &str) -> Result<u64> {
    let bytes = checked_window(data, pos, 8, context)?;
    Ok(u64::from_le_bytes(bytes.try_into().map_err(|_| {
        Error::InvalidFormat(format!("{context} is truncated"))
    })?))
}

/// Read a little-endian encoded size field from `data` at `pos`.
#[cfg(test)]
fn read_encoded_size_le_at(data: &[u8], pos: usize, sizeof_size: u8, context: &str) -> Result<u64> {
    if sizeof_size == 0 || sizeof_size > 8 {
        return Err(Error::InvalidFormat(format!(
            "{context} width {sizeof_size} is invalid"
        )));
    }
    let bytes = checked_window(data, pos, usize::from(sizeof_size), context)?;
    let mut encoded = [0; 8];
    encoded[..bytes.len()].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(encoded))
}

fn dense_btree_leaf_capacity(node_size: usize, record_size: usize) -> Result<usize> {
    if record_size == 0 || node_size <= 10 {
        return Err(Error::InvalidFormat(
            "invalid dense B-tree node sizing".into(),
        ));
    }
    let capacity = (node_size - 10) / record_size;
    if capacity == 0 {
        return Err(Error::InvalidFormat(
            "dense B-tree leaf cannot hold any records".into(),
        ));
    }
    Ok(capacity)
}

fn dense_btree_internal_capacity(
    node_size: usize,
    record_size: usize,
    leaf_max_records: usize,
    child_all_nrec_size: usize,
    sizeof_addr: u8,
) -> Result<usize> {
    if record_size == 0 || leaf_max_records == 0 {
        return Err(Error::InvalidFormat(
            "invalid dense B-tree node sizing".into(),
        ));
    }
    let max_nrec_size = dense_btree_bytes_needed(u64_from_usize_writer(
        leaf_max_records,
        "dense B-tree leaf capacity",
    )?);
    let pointer_size = checked_usize_sum_writer(
        &[usize::from(sizeof_addr), max_nrec_size, child_all_nrec_size],
        "dense B-tree pointer size",
    )?;
    let prefix_and_pointer =
        checked_usize_sum_writer(&[10, pointer_size], "dense B-tree internal node prefix")?;
    if node_size <= prefix_and_pointer {
        return Err(Error::InvalidFormat(
            "dense B-tree internal node cannot hold records".into(),
        ));
    }
    let record_slot = record_size
        .checked_add(pointer_size)
        .ok_or_else(|| Error::InvalidFormat("dense B-tree internal record slot overflow".into()))?;
    let capacity = (node_size - prefix_and_pointer) / record_slot;
    if capacity == 0 {
        return Err(Error::InvalidFormat(
            "dense B-tree internal node cannot hold records".into(),
        ));
    }
    Ok(capacity)
}

#[derive(Debug, Clone, Copy)]
struct DenseBtreeLevelInfo {
    max_nrecords: usize,
    cumulative_max_records: u64,
    cumulative_max_record_size: usize,
}

#[derive(Debug, Clone, Copy)]
struct DenseBtreeChild {
    addr: u64,
    node_nrecords: usize,
    total_records: u64,
}

fn dense_btree_level_info(
    node_size: usize,
    record_size: usize,
    record_count: usize,
    sizeof_addr: u8,
) -> Result<Vec<DenseBtreeLevelInfo>> {
    let leaf_max_records = dense_btree_leaf_capacity(node_size, record_size)?;
    let leaf_max_records_u64 =
        u64_from_usize_writer(leaf_max_records, "dense B-tree leaf capacity")?;
    let target_count = u64_from_usize_writer(record_count, "dense B-tree record count")?;
    let mut levels = vec![DenseBtreeLevelInfo {
        max_nrecords: leaf_max_records,
        cumulative_max_records: leaf_max_records_u64,
        cumulative_max_record_size: 0,
    }];

    while levels
        .last()
        .map(|level| level.cumulative_max_records < target_count)
        .unwrap_or(false)
    {
        let child_level = *levels
            .last()
            .ok_or_else(|| Error::InvalidFormat("dense B-tree level info is empty".into()))?;
        let child_all_nrec_size = if levels.len() > 1 {
            child_level.cumulative_max_record_size
        } else {
            0
        };
        let max_nrecords = dense_btree_internal_capacity(
            node_size,
            record_size,
            leaf_max_records,
            child_all_nrec_size,
            sizeof_addr,
        )?;
        let max_nrecords_u64 =
            u64_from_usize_writer(max_nrecords, "dense B-tree internal capacity")?;
        let cumulative_max_records = max_nrecords_u64
            .checked_add(1)
            .and_then(|children| children.checked_mul(child_level.cumulative_max_records))
            .and_then(|child_records| child_records.checked_add(max_nrecords_u64))
            .ok_or_else(|| Error::InvalidFormat("dense B-tree capacity overflow".into()))?;
        levels.push(DenseBtreeLevelInfo {
            max_nrecords,
            cumulative_max_records,
            cumulative_max_record_size: dense_btree_bytes_needed(cumulative_max_records),
        });
    }

    Ok(levels)
}

fn dense_btree_bytes_needed(mut value: u64) -> usize {
    let mut bytes = 1usize;
    while value > 0xff {
        value >>= 8;
        bytes += 1;
    }
    bytes
}

fn append_dense_btree_var_uint(out: &mut Vec<u8>, value: u64, size: usize) -> Result<()> {
    if size == 0 || size > 8 {
        return Err(Error::InvalidFormat(format!(
            "invalid dense B-tree variable integer size {size}"
        )));
    }
    let max = if size == 8 {
        u64::MAX
    } else {
        (1u64 << (size * 8)) - 1
    };
    if value > max {
        return Err(Error::InvalidFormat(
            "dense B-tree variable integer value exceeds encoded width".into(),
        ));
    }
    out.extend_from_slice(&value.to_le_bytes()[..size]);
    Ok(())
}

fn dense_heap_id_len_for_payloads(
    payloads: &[Vec<u8>],
    offset_bytes: usize,
    min_heap_id_len: u16,
) -> Result<u16> {
    let max_payload_len = payloads.iter().map(Vec::len).max().unwrap_or(0);
    let length_bytes = dense_btree_bytes_needed(u64_from_usize_writer(
        max_payload_len,
        "dense heap payload length",
    )?);
    let heap_id_len =
        checked_usize_sum_writer(&[1, offset_bytes, length_bytes], "managed heap ID length")?;
    let heap_id_len = heap_id_len.max(usize::from(min_heap_id_len));
    u16::try_from(heap_id_len)
        .map_err(|_| Error::InvalidFormat("managed heap ID length exceeds u16".into()))
}

fn managed_heap_root_direct_block_size(payload_bytes: usize) -> Result<usize> {
    let needed_block_size = 25usize
        .checked_add(payload_bytes)
        .ok_or_else(|| Error::Unsupported("managed fractal heap needs indirect blocks".into()))?;
    match checked_next_power_of_two(needed_block_size, "managed heap root direct block") {
        Ok(block_size) => Ok(block_size),
        Err(err) => {
            if let Error::InvalidFormat(message) = &err {
                if message.contains("managed heap root direct block overflow") {
                    return Err(Error::Unsupported(
                        "managed fractal heap needs indirect blocks".into(),
                    ));
                }
            }
            Err(err)
        }
    }
}

fn managed_heap_direct_block_header_len(sizeof_addr: u8, offset_bytes: usize) -> Result<usize> {
    checked_usize_sum_writer(
        &[4, 1, usize::from(sizeof_addr), offset_bytes, 4],
        "fractal heap direct block header length",
    )
}

fn managed_heap_indirect_block_size(
    payloads: &[Vec<u8>],
    sizeof_addr: u8,
    offset_bytes: usize,
) -> Result<usize> {
    let payload_bytes = payloads.iter().try_fold(0usize, |acc, payload| {
        acc.checked_add(payload.len())
            .ok_or_else(|| Error::InvalidFormat("managed heap payload size overflow".into()))
    })?;
    let max_payload_len = payloads.iter().map(Vec::len).max().unwrap_or(0);
    let header_len = managed_heap_direct_block_header_len(sizeof_addr, offset_bytes)?;
    let width = usize::from(WRITER_MANAGED_HEAP_TABLE_WIDTH);
    let average_payload = payload_bytes.div_ceil(width);
    let required = header_len
        .checked_add(max_payload_len.max(average_payload))
        .ok_or_else(|| Error::InvalidFormat("managed heap direct block size overflow".into()))?;
    checked_next_power_of_two(required.max(512), "managed heap indirect direct block")
}

fn managed_heap_offset_bytes(max_heap_size_bits: u16) -> Result<usize> {
    let offset_bytes = usize::from(max_heap_size_bits).div_ceil(8);
    if offset_bytes == 0 || offset_bytes > 8 {
        return Err(Error::InvalidFormat(format!(
            "managed heap offset width uses {offset_bytes} bytes"
        )));
    }
    Ok(offset_bytes)
}

fn managed_heap_max_size_bits_for_block(block_size: usize) -> Result<u16> {
    let block_size = u64_from_usize_writer(block_size, "managed heap block size")?;
    let needed_bits = if block_size <= 1 {
        1
    } else {
        u64::BITS - (block_size - 1).leading_zeros()
    };
    u16::try_from(needed_bits.max(u32::from(WRITER_MANAGED_HEAP_MIN_SIZE_BITS)))
        .map_err(|_| Error::InvalidFormat("managed heap max size width exceeds u16".into()))
}

/// Verify a chunked dataset spec for consistency before writing.
fn validate_chunked_dataset_spec(
    spec: &DatasetSpec<'_>,
    chunk_dims: &[u64],
    element_size: usize,
) -> Result<usize> {
    let ndims = spec.shape.len();
    if ndims == 0 {
        return Err(Error::InvalidFormat(
            "chunked scalar datasets are not supported".into(),
        ));
    }
    if chunk_dims.len() != ndims {
        return Err(Error::InvalidFormat(format!(
            "chunk dimension rank {} does not match dataset rank {}",
            chunk_dims.len(),
            ndims
        )));
    }
    if u8::try_from(chunk_dims.len() + 1).is_err() {
        return Err(Error::InvalidFormat(format!(
            "chunked layout rank {} exceeds encoded maximum {}",
            chunk_dims.len() + 1,
            u8::MAX
        )));
    }
    for (idx, &dim) in chunk_dims.iter().enumerate() {
        if dim == 0 {
            return Err(Error::InvalidFormat(format!(
                "chunk dimension {idx} is zero"
            )));
        }
        if u32::try_from(dim).is_err() {
            return Err(Error::InvalidFormat(format!(
                "chunk dimension {idx} exceeds 32-bit layout field"
            )));
        }
        if usize::try_from(dim).is_err() {
            return Err(Error::InvalidFormat(format!(
                "chunk dimension {idx} does not fit in usize"
            )));
        }
    }
    for (idx, &dim) in spec.shape.iter().enumerate() {
        if usize::try_from(dim).is_err() {
            return Err(Error::InvalidFormat(format!(
                "dataset dimension {idx} does not fit in usize"
            )));
        }
    }
    // H5D__chunk_construct (H5Dchunk.c:1076-1084): a chunk may not exceed a
    // fixed maximum dimension (the current one when no maximum is given),
    // unless the dimension is empty.
    let max_shape = spec.max_shape.unwrap_or(spec.shape);
    for (idx, ((&dim, &max_dim), &chunk)) in
        spec.shape.iter().zip(max_shape).zip(chunk_dims).enumerate()
    {
        if dim != 0 && max_dim != u64::MAX && max_dim < chunk {
            return Err(Error::InvalidFormat(format!(
                "chunk size must be <= maximum dimension size for fixed-sized dimensions \
                 (dimension {idx}: chunk {chunk}, maximum {max_dim})"
            )));
        }
    }
    let chunk_elements_u64 = shape_element_count(chunk_dims)?;
    let chunk_elements = usize::try_from(chunk_elements_u64)
        .map_err(|_| Error::InvalidFormat("chunk element count exceeds usize".into()))?;
    if u32::try_from(element_size).is_err() {
        return Err(Error::InvalidFormat(
            "dataset element size exceeds 32-bit chunk-layout field".into(),
        ));
    }
    let chunk_raw_bytes = chunk_elements
        .checked_mul(element_size)
        .ok_or_else(|| Error::InvalidFormat("chunk byte size overflow".into()))?;
    // H5D__chunk_set_sizes: "chunk size must be < 4GB". Chunk sizes are
    // 32-bit in the indexes, so a larger chunk can't be read back.
    if u32::try_from(chunk_raw_bytes).is_err() {
        return Err(Error::InvalidFormat(format!(
            "chunk size must be < 4GB (chunk is {chunk_raw_bytes} bytes)"
        )));
    }
    Ok(chunk_raw_bytes)
}

fn chunk_grid_is_sequential_row_major(shape: &[u64], chunk_dims: &[u64]) -> bool {
    if shape.is_empty() || shape.len() != chunk_dims.len() || chunk_dims[0] == 0 {
        return false;
    }

    shape
        .iter()
        .zip(chunk_dims)
        .skip(1)
        .all(|(&dim, &chunk_dim)| dim == chunk_dim)
}

fn fill_chunk_padding(bytes: &mut [u8], fill_value: Option<&[u8]>) {
    match fill_value {
        None | Some([]) => bytes.fill(0),
        Some(&[byte]) => bytes.fill(byte),
        Some(value) => {
            for element in bytes.chunks_exact_mut(value.len()) {
                element.copy_from_slice(value);
            }
        }
    }
}

fn full_chunk_row_major_payload_slice<'a>(
    data: &'a [u8],
    shape: &[u64],
    chunk_start: &[u64],
    chunk_dims: &[u64],
    element_size: usize,
    chunk_raw_bytes: usize,
) -> Result<Option<&'a [u8]>> {
    let Some(src_range) =
        row_major_slab_payload_range(shape, chunk_start, chunk_dims, element_size)?
    else {
        return Ok(None);
    };
    if src_range.len() != chunk_raw_bytes {
        return Ok(None);
    }
    let src = data
        .get(src_range)
        .ok_or_else(|| Error::InvalidFormat("chunk source range exceeds data".into()))?;
    Ok(Some(src))
}

fn copy_row_major_slab_payload_into(
    data: &[u8],
    shape: &[u64],
    chunk_start: &[u64],
    chunk_dims: &[u64],
    element_size: usize,
    out: &mut [u8],
) -> Result<bool> {
    let Some(src_range) =
        row_major_slab_payload_range(shape, chunk_start, chunk_dims, element_size)?
    else {
        return Ok(false);
    };
    let src = data
        .get(src_range)
        .ok_or_else(|| Error::InvalidFormat("chunk source range exceeds data".into()))?;
    let dst = out
        .get_mut(..src.len())
        .ok_or_else(|| Error::InvalidFormat("chunk destination range exceeds output".into()))?;
    dst.copy_from_slice(src);
    Ok(true)
}

fn row_major_slab_payload_range(
    shape: &[u64],
    chunk_start: &[u64],
    chunk_dims: &[u64],
    element_size: usize,
) -> Result<Option<std::ops::Range<usize>>> {
    if shape.is_empty() || shape.len() != chunk_start.len() || shape.len() != chunk_dims.len() {
        return Err(Error::InvalidFormat(
            "chunk rank does not match dataset rank".into(),
        ));
    }
    if element_size == 0 {
        return Err(Error::InvalidFormat("chunk element size is zero".into()));
    }
    if chunk_dims.iter().any(|&dim| dim == 0) {
        return Err(Error::InvalidFormat("chunk dimension is zero".into()));
    }

    let _leading_end = chunk_start[0]
        .checked_add(chunk_dims[0])
        .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
    if chunk_start[0] >= shape[0] {
        return Ok(None);
    }
    for dim in 1..shape.len() {
        if chunk_start[dim] != 0 || chunk_dims[dim] != shape[dim] {
            return Ok(None);
        }
    }

    let leading_start = usize_from_u64_writer(chunk_start[0], "chunk start")?;
    let leading_copy = usize_from_u64_writer(
        chunk_dims[0].min(shape[0].saturating_sub(chunk_start[0])),
        "chunk leading copy",
    )?;
    let trailing_elements = shape.iter().skip(1).try_fold(1usize, |acc, &dim| {
        let dim = usize_from_u64_writer(dim, "dataset dimension")?;
        acc.checked_mul(dim)
            .ok_or_else(|| Error::InvalidFormat("chunk source stride overflow".into()))
    })?;
    let src_start = leading_start
        .checked_mul(trailing_elements)
        .and_then(|value| value.checked_mul(element_size))
        .ok_or_else(|| Error::InvalidFormat("chunk source byte offset overflow".into()))?;
    let src_end = src_start
        .checked_add(
            leading_copy
                .checked_mul(trailing_elements)
                .and_then(|value| value.checked_mul(element_size))
                .ok_or_else(|| Error::InvalidFormat("chunk copy byte count overflow".into()))?,
        )
        .ok_or_else(|| Error::InvalidFormat("chunk source byte offset overflow".into()))?;
    Ok(Some(src_start..src_end))
}

struct ChunkExtractionPlan {
    shape: Vec<usize>,
    shape_strides: Vec<usize>,
    chunk_dims: Vec<usize>,
    chunk_elements: usize,
    element_size: usize,
}

struct ChunkExtractionScratch {
    chunk_start: Vec<usize>,
    chunk_idx: Vec<usize>,
}

impl ChunkExtractionPlan {
    fn new(shape: &[u64], chunk_dims: &[u64], element_size: usize) -> Result<Self> {
        if shape.is_empty() || shape.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(
                "chunk rank does not match dataset rank".into(),
            ));
        }
        if element_size == 0 {
            return Err(Error::InvalidFormat("chunk element size is zero".into()));
        }
        let shape = shape
            .iter()
            .map(|&dim| usize_from_u64_writer(dim, "dataset dimension"))
            .collect::<Result<Vec<_>>>()?;
        let chunk_dims = chunk_dims
            .iter()
            .map(|&dim| {
                if dim == 0 {
                    return Err(Error::InvalidFormat("chunk dimension is zero".into()));
                }
                usize_from_u64_writer(dim, "chunk dimension")
            })
            .collect::<Result<Vec<_>>>()?;
        let chunk_elements = chunk_dims.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| Error::InvalidFormat("chunk element count overflow".into()))
        })?;
        let mut shape_strides = vec![1usize; shape.len()];
        for d in (0..shape.len().saturating_sub(1)).rev() {
            shape_strides[d] = shape_strides[d + 1]
                .checked_mul(shape[d + 1])
                .ok_or_else(|| Error::InvalidFormat("chunk source stride overflow".into()))?;
        }
        Ok(Self {
            shape,
            shape_strides,
            chunk_dims,
            chunk_elements,
            element_size,
        })
    }

    fn scratch(&self) -> ChunkExtractionScratch {
        ChunkExtractionScratch {
            chunk_start: vec![0usize; self.shape.len()],
            chunk_idx: vec![0usize; self.shape.len()],
        }
    }

    fn copy_into(
        &self,
        data: &[u8],
        chunk_start: &[u64],
        out: &mut [u8],
        scratch: &mut ChunkExtractionScratch,
    ) -> Result<()> {
        if chunk_start.len() != self.shape.len()
            || scratch.chunk_start.len() != self.shape.len()
            || scratch.chunk_idx.len() != self.shape.len()
        {
            return Err(Error::InvalidFormat(
                "chunk rank does not match dataset rank".into(),
            ));
        }
        let expected_len = self
            .chunk_elements
            .checked_mul(self.element_size)
            .ok_or_else(|| Error::InvalidFormat("chunk byte size overflow".into()))?;
        if out.len() < expected_len {
            return Err(Error::InvalidFormat(
                "chunk extraction output is smaller than chunk size".into(),
            ));
        }
        for (dst, &coord) in scratch.chunk_start.iter_mut().zip(chunk_start) {
            *dst = usize_from_u64_writer(coord, "chunk start")?;
        }

        for elem in 0..self.chunk_elements {
            let mut rem = elem;
            for d in (0..self.chunk_dims.len()).rev() {
                scratch.chunk_idx[d] = rem % self.chunk_dims[d];
                rem /= self.chunk_dims[d];
            }

            let mut in_bounds = true;
            let mut src_linear = 0usize;
            for d in (0..self.shape.len()).rev() {
                let global = scratch.chunk_start[d]
                    .checked_add(scratch.chunk_idx[d])
                    .ok_or_else(|| {
                        Error::InvalidFormat("chunk global coordinate overflow".into())
                    })?;
                if global >= self.shape[d] {
                    in_bounds = false;
                    break;
                }
                let contribution = global.checked_mul(self.shape_strides[d]).ok_or_else(|| {
                    Error::InvalidFormat("chunk source linear offset overflow".into())
                })?;
                src_linear = src_linear.checked_add(contribution).ok_or_else(|| {
                    Error::InvalidFormat("chunk source linear offset overflow".into())
                })?;
            }

            if in_bounds {
                let src_offset = src_linear.checked_mul(self.element_size).ok_or_else(|| {
                    Error::InvalidFormat("chunk source byte offset overflow".into())
                })?;
                let dst_offset = elem.checked_mul(self.element_size).ok_or_else(|| {
                    Error::InvalidFormat("chunk destination byte offset overflow".into())
                })?;
                let src_end = src_offset.checked_add(self.element_size).ok_or_else(|| {
                    Error::InvalidFormat("chunk source byte offset overflow".into())
                })?;
                let dst_end = dst_offset.checked_add(self.element_size).ok_or_else(|| {
                    Error::InvalidFormat("chunk destination byte offset overflow".into())
                })?;
                let src = data.get(src_offset..src_end).ok_or_else(|| {
                    Error::InvalidFormat("chunk source range exceeds data".into())
                })?;
                let dst = out.get_mut(dst_offset..dst_end).ok_or_else(|| {
                    Error::InvalidFormat("chunk destination range exceeds output".into())
                })?;
                dst.copy_from_slice(src);
            }
        }
        Ok(())
    }
}

/// The chunk index libhdf5 chooses for a new chunked dataset under 1.10+
/// format bounds (layout message version 4), H5D__chunk_construct
/// (H5Dchunk.c:951-1040):
/// - any unlimited maximum dimension: an extensible array for exactly one
///   (H5Dchunk.c:969-972), a version-2 B-tree for more (H5Dchunk.c:992-995);
/// - otherwise a single-chunk index when the current dimensions equal the
///   maximum and the chunk dimensions on every axis (H5Dchunk.c:962-964,
///   1012-1016); the implicit ("none") index for unfiltered datasets with
///   early allocation (H5Dchunk.c:1024-1030); a fixed array for the rest
///   (H5Dchunk.c:1033-1038).
/// A missing maximum is the current extent (H5S_set_extent_simple,
/// H5S.c:1290-1298).
fn h5d_chunk_idx_type_for_writer(
    shape: &[u64],
    max_shape: Option<&[u64]>,
    chunk_dims: &[u64],
    filtered: bool,
    early_alloc: bool,
) -> Result<WriterChunkIndexType> {
    let max_shape = max_shape.unwrap_or(shape);
    if max_shape.len() != shape.len() || chunk_dims.len() != shape.len() {
        return Err(Error::InvalidFormat(
            "max shape rank does not match dataset rank".into(),
        ));
    }
    let mut unlim_count = 0usize;
    let mut single = true;
    for (idx, ((&dim, &max_dim), &chunk)) in shape.iter().zip(max_shape).zip(chunk_dims).enumerate()
    {
        if max_dim != u64::MAX && max_dim < dim {
            return Err(Error::InvalidFormat(format!(
                "dataset dimension {idx} size {dim} exceeds max dimension {max_dim}"
            )));
        }
        if max_dim == u64::MAX {
            unlim_count += 1;
        }
        if dim != max_dim || dim != chunk {
            single = false;
        }
    }
    Ok(if unlim_count == 1 {
        WriterChunkIndexType::ExtensibleArray
    } else if unlim_count > 1 {
        WriterChunkIndexType::BTreeV2
    } else if single {
        WriterChunkIndexType::SingleChunk
    } else if !filtered && early_alloc {
        WriterChunkIndexType::Implicit
    } else {
        WriterChunkIndexType::FixedArray
    })
}

/// Reject invalid deflate compression levels.
fn validate_deflate_level(compression_level: Option<u32>) -> Result<()> {
    if let Some(level) = compression_level {
        if level > 9 {
            return Err(Error::InvalidFormat(format!(
                "deflate compression level {level} exceeds maximum 9"
            )));
        }
    }
    Ok(())
}

fn validate_chunk_write_coords(shape: &[u64], chunk_dims: &[u64], coords: &[u64]) -> Result<()> {
    if coords.len() != shape.len() || chunk_dims.len() != shape.len() {
        return Err(Error::InvalidFormat(
            "chunk coordinate rank does not match dataset rank".into(),
        ));
    }
    for (idx, ((&coord, &chunk_dim), &dim)) in coords.iter().zip(chunk_dims).zip(shape).enumerate()
    {
        if chunk_dim == 0 {
            return Err(Error::InvalidFormat(format!(
                "chunk dimension {idx} is zero"
            )));
        }
        if coord >= dim {
            return Err(Error::InvalidFormat(format!(
                "chunk coordinate {idx}={coord} exceeds dataset dimension {dim}"
            )));
        }
        if coord % chunk_dim != 0 {
            return Err(Error::InvalidFormat(format!(
                "chunk coordinate {idx}={coord} is not aligned to chunk dimension {chunk_dim}"
            )));
        }
    }
    Ok(())
}

fn chunk_grid_counts(shape: &[u64], chunk_dims: &[u64]) -> Result<(Vec<usize>, usize)> {
    if shape.len() != chunk_dims.len() {
        return Err(Error::InvalidFormat(
            "chunk grid rank does not match dataset rank".into(),
        ));
    }
    let mut n_chunks_per_dim = Vec::with_capacity(shape.len());
    for (&dim, &chunk_dim) in shape.iter().zip(chunk_dims) {
        let chunks = ceil_div_nonzero_u64(dim, chunk_dim, "chunk count")?;
        n_chunks_per_dim.push(
            usize::try_from(chunks)
                .map_err(|_| Error::InvalidFormat("chunk count does not fit in usize".into()))?,
        );
    }
    let total_chunks = n_chunks_per_dim.iter().try_fold(1usize, |acc, &count| {
        acc.checked_mul(count)
            .ok_or_else(|| Error::InvalidFormat("total chunk count overflow".into()))
    })?;
    Ok((n_chunks_per_dim, total_chunks))
}

fn chunk_linear_index_from_coords(
    n_chunks_per_dim: &[usize],
    chunk_dims: &[u64],
    coords: &[u64],
) -> Result<usize> {
    if n_chunks_per_dim.len() != chunk_dims.len() || coords.len() != chunk_dims.len() {
        return Err(Error::InvalidFormat(
            "chunk coordinate rank does not match chunk grid rank".into(),
        ));
    }
    let mut index = 0usize;
    for ((&coord, &chunk_dim), &chunks) in coords.iter().zip(chunk_dims).zip(n_chunks_per_dim) {
        if chunk_dim == 0 {
            return Err(Error::InvalidFormat("chunk dimension is zero".into()));
        }
        let chunk_coord = coord / chunk_dim;
        let chunk_coord = usize_from_u64_writer(chunk_coord, "chunk coordinate index")?;
        if chunk_coord >= chunks {
            return Err(Error::InvalidFormat(
                "chunk coordinate index exceeds chunk grid".into(),
            ));
        }
        index = index
            .checked_mul(chunks)
            .and_then(|value| value.checked_add(chunk_coord))
            .ok_or_else(|| Error::InvalidFormat("chunk linear index overflow".into()))?;
    }
    Ok(index)
}

fn chunk_coords_from_linear_index(
    n_chunks_per_dim: &[usize],
    chunk_dims: &[u64],
    mut index: usize,
) -> Result<Vec<u64>> {
    if n_chunks_per_dim.len() != chunk_dims.len() {
        return Err(Error::InvalidFormat(
            "chunk grid rank does not match chunk dimensions".into(),
        ));
    }
    let mut coords = vec![0u64; chunk_dims.len()];
    for d in (0..chunk_dims.len()).rev() {
        let chunks = n_chunks_per_dim[d];
        if chunks == 0 {
            return Err(Error::InvalidFormat("chunk grid dimension is zero".into()));
        }
        let chunk_coord = u64::try_from(index % chunks)
            .map_err(|_| Error::InvalidFormat("chunk coordinate index exceeds u64".into()))?;
        coords[d] = chunk_coord
            .checked_mul(chunk_dims[d])
            .ok_or_else(|| Error::InvalidFormat("chunk coordinate offset overflow".into()))?;
        index /= chunks;
    }
    Ok(coords)
}

fn encode_chunk_payload(
    data: &[u8],
    element_size: usize,
    compression_level: Option<u32>,
    shuffle: bool,
    fletcher32: bool,
) -> Result<Vec<u8>> {
    let mut filtered = data.to_vec();
    if shuffle {
        let mut shuffled = vec![0u8; filtered.len()];
        crate::filters::shuffle::shuffle_into(&filtered, element_size, &mut shuffled)?;
        filtered = shuffled;
    }
    if let Some(level) = compression_level {
        let mut compressed = Vec::new();
        crate::filters::deflate::compress_into(&filtered, level, &mut compressed)?;
        filtered = compressed;
    }
    if fletcher32 {
        crate::filters::fletcher32::append_checksum_in_place(&mut filtered)?;
    }
    Ok(filtered)
}

fn encode_filtered_managed_heap_direct_block(direct: &[u8]) -> Result<Vec<u8>> {
    let mut filtered = Vec::new();
    crate::filters::deflate::compress_into(
        direct,
        WRITER_MANAGED_HEAP_DEFLATE_LEVEL,
        &mut filtered,
    )?;
    Ok(filtered)
}

fn encode_managed_heap_filter_pipeline() -> Result<Vec<u8>> {
    let mut pipeline = Vec::new();
    encode_filter_pipeline_into(
        &mut pipeline,
        Some(WRITER_MANAGED_HEAP_DEFLATE_LEVEL),
        false,
        false,
        1,
    )?;
    Ok(pipeline)
}

/// Verify the data buffer matches the dataset shape times element size.
fn validate_dataset_data_len(spec: &DatasetSpec<'_>) -> Result<()> {
    validate_dtype_spec(&spec.dtype)?;
    let dtype_size = usize::try_from(spec.dtype.size())
        .map_err(|_| Error::InvalidFormat("dataset datatype size exceeds usize".into()))?;
    validate_dataset_data_len_with_element_size(spec, dtype_size)
}

fn validate_dataset_data_len_with_element_size(
    spec: &DatasetSpec<'_>,
    dtype_size: usize,
) -> Result<()> {
    if dtype_size == 0 {
        return Err(Error::InvalidFormat(
            "dataset datatype size must be nonzero".into(),
        ));
    }
    let expected_count = shape_element_count(spec.shape)?;
    let expected_bytes = usize::try_from(expected_count)
        .map_err(|_| Error::InvalidFormat("dataset element count exceeds usize".into()))?
        .checked_mul(dtype_size)
        .ok_or_else(|| Error::InvalidFormat("dataset byte size overflow".into()))?;
    if expected_bytes != spec.data.len() {
        return Err(Error::InvalidFormat(format!(
            "dataset byte length {} does not match shape element count {expected_count} * datatype size {dtype_size}",
            spec.data.len()
        )));
    }
    Ok(())
}

struct TypedVlenStrings<'a> {
    fill: Option<&'a str>,
}

/// Reject empty or NUL-containing child names.
fn validate_child_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidFormat("link name must not be empty".into()));
    }
    if name.contains('/') {
        return Err(Error::InvalidFormat(format!(
            "link name '{name}' must not contain '/'"
        )));
    }
    // libhdf5 takes names as C strings (a NUL would end the name) and
    // resolves "." to the group itself, so neither can name a child.
    if name.contains('\0') {
        return Err(Error::InvalidFormat(
            "link name must not contain NUL".into(),
        ));
    }
    if name == "." {
        return Err(Error::InvalidFormat("link name must not be '.'".into()));
    }
    Ok(())
}

/// Check enum members as H5Tenum_insert does (names and values unique) and
/// that each value fits the base type instead of being silently truncated.
/// A signed base accepts either the raw bit pattern or the sign-extended
/// value.
fn validate_enum_members(base: &DtypeSpec, members: &[(String, u64)]) -> Result<()> {
    let bits = base.size() * 8;
    let signed = matches!(
        base,
        DtypeSpec::I8 | DtypeSpec::I16 | DtypeSpec::I32 | DtypeSpec::I64
    );
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut seen_names = std::collections::HashSet::with_capacity(members.len());
    let mut seen_values = std::collections::HashSet::with_capacity(members.len());
    for (name, value) in members {
        let fits = *value <= mask
            || (signed && {
                let shift = 64 - bits;
                ((*value as i64) << shift >> shift) as u64 == *value
            });
        if !fits {
            return Err(Error::InvalidFormat(format!(
                "enum member '{name}' value {value} does not fit the {bits}-bit base type"
            )));
        }
        if !seen_names.insert(name.as_str()) {
            return Err(Error::InvalidFormat(format!(
                "enum member name '{name}' is defined twice"
            )));
        }
        if !seen_values.insert(*value & mask) {
            return Err(Error::InvalidFormat(format!(
                "enum member '{name}' repeats value {}",
                *value & mask
            )));
        }
    }
    Ok(())
}

/// H5D__contig_construct / H5D__compact_construct: only chunked datasets
/// may have a maximum dimension larger than the current one.
fn validate_not_extendible(shape: &[u64], max_shape: Option<&[u64]>, layout: &str) -> Result<()> {
    if let Some(max_shape) = max_shape {
        if max_shape.len() != shape.len() || shape.iter().zip(max_shape).any(|(dim, max)| max > dim)
        {
            return Err(Error::InvalidFormat(format!(
                "extendible {layout} dataset not allowed; use chunked storage"
            )));
        }
    }
    Ok(())
}

/// A userblock must be 0 or a power of two of at least 512 bytes
/// (H5Pset_userblock); other sizes make files libhdf5 can't open.
pub(crate) fn validate_userblock_size(size: u64) -> Result<()> {
    if size == 0 || (size >= 512 && size.is_power_of_two()) {
        Ok(())
    } else {
        Err(Error::InvalidFormat(format!(
            "userblock size {size} must be 0 or a power of two of at least 512"
        )))
    }
}

/// Reject an empty or NUL-containing link value (H5Lcreate_soft and
/// H5Lcreate_external refuse empty targets; values are C strings).
pub(crate) fn validate_link_value(what: &str, value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(Error::InvalidFormat(format!("{what} must not be empty")));
    }
    if value.contains('\0') {
        return Err(Error::InvalidFormat(format!("{what} must not contain NUL")));
    }
    Ok(())
}

/// Reject an attribute name libhdf5 would refuse (H5Acreate: empty) or
/// truncate (NUL).
pub(crate) fn validate_attribute_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidFormat(
            "attribute name must not be empty".into(),
        ));
    }
    if name.contains('\0') {
        return Err(Error::InvalidFormat(
            "attribute name must not contain NUL".into(),
        ));
    }
    Ok(())
}

/// Verify an attribute payload size matches the shape and datatype.
fn validate_attr_payload(name: &str, dtype: &DtypeSpec, shape: &[u64], data: &[u8]) -> Result<()> {
    validate_dtype_spec(dtype)?;
    validate_attribute_name(name)?;
    if name.len() == usize::MAX {
        return Err(Error::InvalidFormat(
            "attribute name length overflow".into(),
        ));
    }
    let dtype_size = usize::try_from(dtype.size())
        .map_err(|_| Error::InvalidFormat("attribute datatype size exceeds usize".into()))?;
    if dtype_size == 0 {
        return Err(Error::InvalidFormat(
            "attribute datatype size must be nonzero".into(),
        ));
    }
    let expected_count = shape_element_count(shape)?;
    let expected_bytes = usize::try_from(expected_count)
        .map_err(|_| Error::InvalidFormat("attribute element count exceeds usize".into()))?
        .checked_mul(dtype_size)
        .ok_or_else(|| Error::InvalidFormat("attribute byte size overflow".into()))?;
    if expected_bytes != data.len() {
        return Err(Error::InvalidFormat(format!(
            "attribute byte length {} does not match shape element count {expected_count} * datatype size {dtype_size}",
            data.len()
        )));
    }
    Ok(())
}

/// Verify a list of attributes has no duplicate names.
fn validate_unique_attr_names(attrs: &[AttrSpec<'_>]) -> Result<()> {
    let mut names = HashSet::with_capacity(attrs.len());
    for attr in attrs {
        if !names.insert(attr.name) {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' already exists",
                attr.name
            )));
        }
    }
    Ok(())
}

/// Recursively validate a datatype spec.
fn validate_dtype_spec(dtype: &DtypeSpec) -> Result<()> {
    match dtype {
        DtypeSpec::Compound { size, fields } => {
            if u16::try_from(fields.len()).is_err() {
                return Err(Error::InvalidFormat(format!(
                    "compound datatype has {} fields, maximum is {}",
                    fields.len(),
                    u16::MAX
                )));
            }
            let mut ranges = Vec::with_capacity(fields.len());
            for field in fields {
                // H5Tinsert (H5Tcompound.c) refuses an empty member name.
                if field.name.is_empty() {
                    return Err(Error::InvalidFormat(
                        "compound datatype member has no name".into(),
                    ));
                }
                let field_end = field
                    .offset
                    .checked_add(field.dtype.size())
                    .ok_or_else(|| Error::InvalidFormat("compound field offset overflow".into()))?;
                if field_end > *size {
                    return Err(Error::InvalidFormat(format!(
                        "compound field '{}' ends at byte {field_end}, beyond compound size {size}",
                        field.name
                    )));
                }
                validate_dtype_spec(&field.dtype)?;
                ranges.push((field.offset, field_end, field.name.as_str()));
            }
            // H5Tinsert: member names are unique and members don't overlap.
            let mut names: Vec<&str> = fields.iter().map(|field| field.name.as_str()).collect();
            names.sort_unstable();
            if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
                return Err(Error::InvalidFormat(format!(
                    "compound member name '{}' is not unique",
                    pair[0]
                )));
            }
            ranges.sort_unstable();
            if let Some(pair) = ranges.windows(2).find(|pair| pair[1].0 < pair[0].1) {
                return Err(Error::InvalidFormat(format!(
                    "compound member '{}' overlaps member '{}'",
                    pair[1].2, pair[0].2
                )));
            }
        }
        DtypeSpec::Enum { base, members } => {
            if u16::try_from(members.len()).is_err() {
                return Err(Error::InvalidFormat(format!(
                    "enum datatype has {} members, maximum is {}",
                    members.len(),
                    u16::MAX
                )));
            }
            // H5Tenum_insert (H5Tenum.c) refuses an empty member name.
            if members.iter().any(|(name, _)| name.is_empty()) {
                return Err(Error::InvalidFormat(
                    "enum datatype member has no name".into(),
                ));
            }
            validate_dtype_spec(base)?;
            if !matches!(
                base.as_ref(),
                DtypeSpec::I8
                    | DtypeSpec::I16
                    | DtypeSpec::I32
                    | DtypeSpec::I64
                    | DtypeSpec::U8
                    | DtypeSpec::U16
                    | DtypeSpec::U32
                    | DtypeSpec::U64
            ) {
                return Err(Error::Unsupported(
                    "enum writer supports only integer base datatypes up to 8 bytes".into(),
                ));
            }
            validate_enum_members(base, members)?;
        }
        DtypeSpec::Opaque { tag, .. } => {
            let padded_tag_len = tag
                .len()
                .checked_add(1)
                .and_then(|len| len.checked_add(7))
                .map(|len| len & !7)
                .ok_or_else(|| Error::InvalidFormat("opaque tag length overflow".into()))?;
            if u8::try_from(padded_tag_len).is_err() {
                return Err(Error::InvalidFormat(format!(
                    "opaque tag encodes to {padded_tag_len} bytes, maximum is {}",
                    u8::MAX
                )));
            }
        }
        DtypeSpec::Array { dims, base } => {
            if dims.is_empty() {
                return Err(Error::InvalidFormat(
                    "array datatype must have at least one dimension".into(),
                ));
            }
            if u8::try_from(dims.len()).is_err() {
                return Err(Error::InvalidFormat(format!(
                    "array datatype rank {} exceeds maximum {}",
                    dims.len(),
                    u8::MAX
                )));
            }
            for (idx, &dim) in dims.iter().enumerate() {
                if dim == 0 {
                    return Err(Error::InvalidFormat(format!(
                        "array datatype dimension {idx} is zero"
                    )));
                }
            }
            let _size = dtype.checked_size()?;
            validate_dtype_spec(base)?;
        }
        _ => {}
    }
    Ok(())
}

impl<W: Write + Seek> HdfFileWriter<W> {
    /// Create a new HDF5 file writer.
    pub fn new(writer: W) -> Self {
        Self::new_with_base_addr(writer, 0)
    }

    /// Create a new HDF5 file writer whose logical address zero starts at
    /// `base_addr`, leaving any leading bytes as a userblock.
    pub fn new_with_base_addr(writer: W, base_addr: u64) -> Self {
        Self {
            writer,
            allocator: FileAllocator::new(0),
            base_addr,
            superblock_version: 2,
            sizeof_addr: 8,
            sizeof_size: 8,
            // H5F_FILE_SPACE_STRATEGY_DEF (H5Fpublic.h) is FSM_AGGR.
            file_space_strategy: 0,
            file_space_persist: false,
            file_space_threshold: 1,
            file_space_page_size: 4096,
            shared_mesg_indexes: Vec::new(),
            shared_mesg_phase_change: (50, 40),
            libver_high_bound: 5,
            groups: HashMap::new(),
            links: Vec::new(),
            hard_links: Vec::new(),
            dataset_refcount_slots: HashMap::new(),
            pending_root_attrs: Vec::new(),
            pending_root_attr_specs: Vec::new(),
            pending_group_attr_specs: HashMap::new(),
            special_links: Vec::new(),
        }
    }

    /// Set the library-version high bound (`H5F_libver_t` value, 0..=5)
    /// that limits the format versions this writer may emit.
    pub fn set_libver_high_bound(&mut self, high: u8) {
        self.libver_high_bound = high;
    }

    /// libhdf5 picks a version-1 B-tree chunk index (layout version 3) when
    /// the high bound is below 1.10 (`H5D__layout_set_version`); do the same
    /// for an automatic index choice.
    fn chunk_index_for_bounds(&self, index: ChunkIndexChoice) -> ChunkIndexChoice {
        if index == ChunkIndexChoice::Auto && self.libver_high_bound < 2 {
            ChunkIndexChoice::BTreeV1
        } else {
            index
        }
    }

    /// Chunked datasets are written with layout message version 4, which
    /// needs the 1.10 format (`H5O_layout_ver_bounds`, H5Dlayout.c). Only the
    /// streamed-chunk path can emit version-3 (v1 B-tree) layouts, so the
    /// other paths refuse a lower high bound rather than producing a file
    /// the bound excludes.
    fn ensure_chunked_layout_allowed(&self) -> Result<()> {
        if self.libver_high_bound < 2 {
            return Err(Error::Unsupported(
                "chunked datasets need layout version 4 (1.10 file format), which exceeds \
                 the library version high bound; write it through the chunk stream with \
                 ChunkIndexChoice::BTreeV1 for a version-3 layout"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Set the v2/v3 superblock version used for newly encoded files.
    pub fn set_superblock_version(&mut self, version: u8) -> Result<()> {
        if !matches!(version, 2 | 3) {
            return Err(Error::Unsupported(format!(
                "writer can only emit v2/v3 superblocks, not version {version}"
            )));
        }
        self.superblock_version = version;
        Ok(())
    }

    /// Set file address and length field widths for newly encoded metadata.
    pub fn set_file_size_widths(&mut self, sizeof_addr: u8, sizeof_size: u8) -> Result<()> {
        Superblock {
            sizeof_addr,
            sizeof_size,
            ..Default::default()
        }
        .write_v2(&mut Vec::new())?;
        self.sizeof_addr = sizeof_addr;
        self.sizeof_size = sizeof_size;
        Ok(())
    }

    /// Set shared-message FCPL fields encoded into the superblock extension.
    pub fn set_shared_message_info(
        &mut self,
        indexes: &[SharedMessageIndexConfig],
        phase_change: (u32, u32),
    ) -> Result<()> {
        if indexes.len() > 8 {
            return Err(Error::InvalidFormat(format!(
                "shared-message index count {} exceeds format maximum 8",
                indexes.len()
            )));
        }
        let (max_list, min_btree) = phase_change;
        if max_list > SHARED_MESSAGE_MAX_LIST_SIZE || min_btree > SHARED_MESSAGE_MAX_LIST_SIZE {
            return Err(Error::InvalidFormat(
                "shared-message phase-change thresholds exceed libhdf5's list size limit".into(),
            ));
        }
        if min_btree > max_list + 1 {
            return Err(Error::InvalidFormat(
                "shared-message B-tree cutoff exceeds the list cutoff plus one".into(),
            ));
        }
        let mut assigned_flags = 0;
        for (index, config) in indexes.iter().enumerate() {
            let flags = config.message_type_flags;
            if flags & !SHARED_MESSAGE_TYPE_FLAGS != 0 {
                return Err(Error::InvalidFormat(format!(
                    "shared-message index {index} has unrecognized type flags"
                )));
            }
            if flags & assigned_flags != 0 {
                return Err(Error::InvalidFormat(format!(
                    "shared-message index {index} repeats types assigned to another index"
                )));
            }
            assigned_flags |= flags;
        }
        self.shared_mesg_indexes = indexes.to_vec();
        self.shared_mesg_phase_change = (max_list, if max_list == 0 { 0 } else { min_btree });
        Ok(())
    }

    /// Set file-space strategy fields encoded into the superblock extension.
    pub fn set_file_space_info(
        &mut self,
        strategy: u8,
        persist: bool,
        threshold: u64,
        page_size: u64,
    ) -> Result<()> {
        if strategy > 3 {
            return Err(Error::InvalidFormat(format!(
                "file-space strategy {strategy} is invalid"
            )));
        }
        // H5Pset_file_space_page_size (H5Pfcpl.c) refuses sizes below
        // H5F_FILE_SPACE_PAGE_SIZE_MIN (512); the upper bound mirrors the
        // reader's H5F_FILE_SPACE_PAGE_SIZE_MAX check.
        if !(512..=1024 * 1024 * 1024).contains(&page_size) {
            return Err(Error::InvalidFormat(format!(
                "file-space page size {page_size} is invalid"
            )));
        }
        append_encoded_size(&mut Vec::new(), threshold, self.sizeof_size)?;
        append_encoded_size(&mut Vec::new(), page_size, self.sizeof_size)?;
        self.file_space_strategy = strategy;
        self.file_space_persist = persist;
        self.file_space_threshold = threshold;
        self.file_space_page_size = page_size;
        Ok(())
    }

    /// libhdf5 omits the file-space info message only for the default
    /// settings (H5Fsuper.c `non_default_fs_settings`): FSM_AGGR, not
    /// persisted, threshold 1, page size 4096.
    fn should_write_file_space_info(&self) -> bool {
        self.file_space_strategy != 0
            || self.file_space_persist
            || self.file_space_threshold != 1
            || self.file_space_page_size != 4096
    }

    fn encode_file_space_info_message(&self, pre_fsm_eoa: u64) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.push(1);
        out.push(self.file_space_strategy);
        out.push(u8::from(self.file_space_persist));
        append_encoded_size(&mut out, self.file_space_threshold, self.sizeof_size)?;
        append_encoded_size(&mut out, self.file_space_page_size, self.sizeof_size)?;
        out.extend_from_slice(&0u16.to_le_bytes());
        append_encoded_addr(&mut out, pre_fsm_eoa, self.sizeof_addr)?;
        if self.file_space_persist {
            for _ in 0..12 {
                append_encoded_addr(&mut out, UNDEF_ADDR, self.sizeof_addr)?;
            }
        }
        Ok(out)
    }

    fn should_write_shared_message_info(&self) -> bool {
        !self.shared_mesg_indexes.is_empty()
    }

    fn encode_shared_message_table(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(b"SMTB");
        let max_list = u16::try_from(self.shared_mesg_phase_change.0)
            .map_err(|_| Error::InvalidFormat("shared-message list cutoff exceeds u16".into()))?;
        let min_btree = u16::try_from(self.shared_mesg_phase_change.1)
            .map_err(|_| Error::InvalidFormat("shared-message B-tree cutoff exceeds u16".into()))?;
        for (index, config) in self.shared_mesg_indexes.iter().enumerate() {
            let flags = u16::try_from(config.message_type_flags).map_err(|_| {
                Error::InvalidFormat(format!(
                    "shared-message index {index} type flags exceed u16"
                ))
            })?;
            out.push(0); // Index header version.
            out.push(u8::from(max_list == 0)); // Initial index kind, before any allocations.
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&config.minimum_message_size.to_le_bytes());
            out.extend_from_slice(&max_list.to_le_bytes());
            out.extend_from_slice(&min_btree.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // Number of messages.
            append_encoded_addr(&mut out, UNDEF_ADDR, self.sizeof_addr)?;
            append_encoded_addr(&mut out, UNDEF_ADDR, self.sizeof_addr)?;
        }
        let checksum = checksum_metadata(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    fn encode_shared_message_table_message(&self, table_addr: u64) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.push(0);
        append_encoded_addr(&mut out, table_addr, self.sizeof_addr)?;
        let nindexes = u8::try_from(self.shared_mesg_indexes.len())
            .map_err(|_| Error::InvalidFormat("shared-message index count exceeds u8".into()))?;
        out.push(nindexes);
        Ok(out)
    }

    /// Write the initial file structure: superblock placeholder.
    /// Call finalize() when done to write the superblock with correct EOF.
    pub fn begin(&mut self) -> Result<()> {
        validate_userblock_size(self.base_addr)?;
        // Reserve space for superblock (v2 with 8-byte addresses: 48 bytes)
        let sb_size = 4u64
            .checked_mul(u64::from(self.sizeof_addr))
            .and_then(|value| value.checked_add(16))
            .ok_or_else(|| Error::InvalidFormat("superblock placeholder size overflow".into()))?;
        self.allocator = FileAllocator::new(sb_size);

        // Write placeholder bytes for superblock
        let zeros = vec![
            0u8;
            usize::try_from(sb_size).map_err(|_| {
                Error::InvalidFormat("superblock placeholder size exceeds usize".into())
            })?
        ];
        self.write_at(0, &zeros)?;

        Ok(())
    }

    /// Return an error if `name` already exists under `parent`.
    fn ensure_child_name_available(&self, parent: &str, name: &str) -> Result<()> {
        validate_child_name(name)?;
        // finalize emits links only into known groups; a link under a
        // missing parent would be dropped while creation reported success.
        if !self.groups.contains_key(parent) {
            return Err(Error::InvalidFormat(format!(
                "parent group '{parent}' does not exist"
            )));
        }
        if self.child_name_exists(parent, name) {
            return Err(Error::InvalidFormat(format!(
                "link '{name}' already exists in group '{parent}'"
            )));
        }
        Ok(())
    }

    /// True if a group was created at `path` (absolute, `/`-separated).
    pub fn has_group(&self, path: &str) -> bool {
        self.groups.contains_key(&normalize_object_path(path))
    }

    /// True if `parent` already has a link, hard-link, or special-link named `name`.
    fn child_name_exists(&self, parent: &str, name: &str) -> bool {
        let path = child_path(parent, name);
        self.groups.contains_key(&path)
            || self
                .links
                .iter()
                .any(|(link_parent, link_name, _)| link_parent == parent && link_name == name)
            || self
                .hard_links
                .iter()
                .any(|(link_parent, link_name, _)| link_parent == parent && link_name == name)
            || self
                .special_links
                .iter()
                .any(|(link_parent, link_name, _)| link_parent == parent && link_name == name)
    }

    /// Encode, allocate, and write a v2 object header plus any continuation chunks.
    fn write_v2_object_header(&mut self, messages: &[(u16, &[u8])], flags: u8) -> Result<u64> {
        self.write_v2_object_header_with_slot(messages, flags, None, false)
    }

    fn write_dataset_object_header(&mut self, messages: &[(u16, &[u8])]) -> Result<u64> {
        self.write_v2_object_header_with_slot(messages, 0, None, true)
    }

    fn write_v2_object_header_with_slot(
        &mut self,
        messages: &[(u16, &[u8])],
        flags: u8,
        slot: Option<GroupHeaderSlot>,
        reserve_dataset_refcount: bool,
    ) -> Result<u64> {
        // Message order of H5D__update_oh_info (H5Dint.c:1011-1043) and
        // H5D__layout_oh_create (H5Dlayout.c:305-392): the filter pipeline
        // message precedes the layout message.
        let mut ordered: Vec<(u16, &[u8])> = messages.to_vec();
        if let (Some(layout), Some(pline)) = (
            ordered.iter().position(|(t, _)| *t == MSG_LAYOUT),
            ordered.iter().position(|(t, _)| *t == MSG_FILTER_PIPELINE),
        ) {
            if pline > layout {
                let message = ordered.remove(pline);
                ordered.insert(layout, message);
            }
        }
        // H5O__attr_create (H5Oattribute.c:218-303): the first attribute of
        // a version-2 object header appends an attribute-info message
        // (H5O_MSG_FLAG_DONTSHARE) ahead of the attribute message itself.
        let mut attr_info = Vec::new();
        if ordered.iter().any(|(t, _)| *t == MSG_ATTRIBUTE)
            && !ordered.iter().any(|(t, _)| *t == MSG_ATTR_INFO)
        {
            encode_attr_info_message_into(
                &mut attr_info,
                UNDEF_ADDR,
                UNDEF_ADDR,
                self.sizeof_addr,
            )?;
            let at = ordered
                .iter()
                .position(|(t, _)| *t == MSG_ATTRIBUTE)
                .unwrap_or(ordered.len());
            ordered.insert(at, (MSG_ATTR_INFO, attr_info.as_slice()));
        }
        let layout_constant =
            layout_message_is_constant(&ordered, self.sizeof_addr, self.sizeof_size);
        let mut message_refs: Vec<ObjectHeaderMessageRef<'_>> = ordered
            .iter()
            .map(|(msg_type, data)| ObjectHeaderMessageRef {
                msg_type: *msg_type,
                flags: message_flags(*msg_type, layout_constant),
                creation_index: None,
                data,
            })
            .collect();

        // H5D__update_oh_info (H5Dint.c:986-994) creates a dataset header
        // with a first chunk of H5D_MINHDR_SIZE (256) bytes, plus the raw
        // data of a compact dataset; space the messages leave is one NIL
        // message (H5O_apply_ohdr, H5Oint.c:509-516).
        let pad: Option<Vec<u8>> = dataset_chunk0_size(&ordered).and_then(|target| {
            let used = message_refs.iter().map(|m| 4 + m.data.len()).sum::<usize>()
                + if reserve_dataset_refcount {
                    DATASET_REFCOUNT_MESSAGE_LEN
                } else {
                    0
                };
            (used + 4 <= target).then(|| vec![0u8; target - used - 4])
        });
        if let Some(pad) = &pad {
            message_refs.push(ObjectHeaderMessageRef {
                msg_type: MSG_NIL,
                flags: 0,
                creation_index: None,
                data: pad,
            });
        }

        // H5O_CRT_OHDR_FLAGS_DEF = H5O_HDR_STORE_TIMES (H5Opkg.h:74,
        // H5Pocpl.c:133): version-2 headers store times, all set to the
        // creation time (H5O_apply_ohdr, H5Oint.c:437-440).
        let flags = flags | HDR_STORE_TIMES;
        let now = u32::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        )
        .unwrap_or(u32::MAX);
        let properties = V2ObjectHeaderProperties::new(flags, Some([now; 4]));

        if reserve_dataset_refcount {
            // Until an alias is finalized, the reserved bytes are a valid NIL
            // message. Making it the last message also keeps the checksum
            // patch bounded when the object header has continuation chunks.
            message_refs.push(ObjectHeaderMessageRef {
                msg_type: MSG_NIL,
                flags: 0,
                creation_index: None,
                data: &[0; DATASET_REFCOUNT_MESSAGE_LEN - 4],
            });
        }

        let sizeof_addr = self.sizeof_addr;
        let sizeof_size = self.sizeof_size;
        let encode = |addresses: &[u64]| {
            if let Some(slot) = slot {
                let continuation_limit = if sizeof_size == 2 {
                    usize::from(u16::MAX) - 8
                } else {
                    OBJECT_HEADER_CHUNK_DATA_LIMIT
                };
                encode_v2_with_fixed_chunk0(
                    &message_refs,
                    properties,
                    addresses,
                    slot.chunk0_len,
                    continuation_limit,
                    sizeof_addr,
                    sizeof_size,
                )
            } else {
                encode_v2_with_properties(
                    &message_refs,
                    properties,
                    addresses,
                    OBJECT_HEADER_CHUNK_DATA_LIMIT,
                    OBJECT_HEADER_CHUNK_DATA_LIMIT,
                    sizeof_addr,
                    sizeof_size,
                )
            }
        };
        let mut continuation_addrs = Vec::new();
        let encoded = loop {
            match encode(&continuation_addrs) {
                Ok(encoded) => break encoded,
                Err(err)
                    if err.to_string().contains("continuation addresses")
                        && continuation_addrs.len() < message_refs.len() =>
                {
                    continuation_addrs.push(0);
                }
                Err(err) => return Err(err),
            }
        };

        let oh_addr = match slot {
            Some(slot) => slot.addr,
            None => self.allocator.try_allocate(
                u64_from_usize_writer(encoded.prefix.len(), "object header size")?,
                8,
            )?,
        };
        let real_continuation_addrs = encoded
            .continuation_chunks
            .iter()
            .map(|(_, image)| {
                Ok(self.allocator.try_allocate(
                    u64_from_usize_writer(image.len(), "object header continuation chunk size")?,
                    8,
                )?)
            })
            .collect::<Result<Vec<_>>>()?;

        let encoded = encode(&real_continuation_addrs)?;
        if reserve_dataset_refcount {
            let (last_addr, last_image) = encoded
                .continuation_chunks
                .last()
                .map_or((oh_addr, encoded.prefix.as_slice()), |(addr, image)| {
                    (*addr, image.as_slice())
                });
            let suffix_offset = last_image
                .len()
                .checked_sub(DATASET_REFCOUNT_MESSAGE_LEN + 4)
                .ok_or_else(|| Error::InvalidFormat("dataset refcount slot is missing".into()))?;
            let metadata = &last_image[..suffix_offset + DATASET_REFCOUNT_MESSAGE_LEN];
            let addr = last_addr
                .checked_add(u64_from_usize_writer(
                    suffix_offset,
                    "dataset refcount offset",
                )?)
                .ok_or_else(|| Error::InvalidFormat("dataset refcount address overflow".into()))?;
            let checksum = MetadataChecksumSuffix::new(metadata)
                .ok_or_else(|| Error::InvalidFormat("dataset refcount slot is missing".into()))?;
            self.dataset_refcount_slots
                .insert(oh_addr, DatasetRefcountSlot { addr, checksum });
        }
        self.write_at(oh_addr, &encoded.prefix)?;
        for (addr, image) in encoded.continuation_chunks {
            self.write_at(addr, &image)?;
        }

        Ok(oh_addr)
    }

    /// Write a group header that remains valid if the group stays empty.
    ///
    /// As H5G__obj_create_real (H5Gobj.c:191-238) with the default group
    /// creation properties: the first chunk holds the link-info and
    /// group-info messages plus room for `est_num_entries` (4) link
    /// messages with `est_name_len` (8) byte names, and the messages are
    /// created link info first, then group info (H5Gobj.c:254-259).
    fn write_group_object_header(&mut self) -> Result<GroupHeaderSlot> {
        const EST_NUM_ENTRIES: usize = 4;
        const EST_NAME_LEN: usize = 8;
        let group_info = [0, 0];
        let mut link_info = Vec::new();
        encode_link_info_message_into(&mut link_info, UNDEF_ADDR, UNDEF_ADDR, self.sizeof_addr)?;
        // H5O_msg_size_f: raw size + 4-byte v2 message header. A hard link
        // with an empty name: version, flags, 1-byte name length, address
        // (H5O__link_size), plus the estimated name length.
        let link_size = 4 + 3 + usize::from(self.sizeof_addr) + EST_NAME_LEN;
        let chunk0_len =
            (4 + link_info.len()) + (4 + group_info.len()) + EST_NUM_ENTRIES * link_size;
        let used = (4 + link_info.len()) + (4 + group_info.len());
        let nil = vec![0u8; chunk0_len - used - 4];
        let messages = [
            (MSG_LINK_INFO, link_info.as_slice()),
            (MSG_GROUP_INFO, group_info.as_slice()),
            (MSG_NIL, nil.as_slice()),
        ];
        let addr = self.write_v2_object_header(&messages, 0)?;
        Ok(GroupHeaderSlot { addr, chunk0_len })
    }

    /// Create the root group.
    pub fn create_root_group(&mut self) -> Result<u64> {
        let slot = self.write_group_object_header()?;
        self.groups.insert("/".to_string(), slot);
        Ok(slot.addr)
    }

    /// Create a sub-group.
    pub fn create_group(&mut self, parent: &str, name: &str) -> Result<u64> {
        self.ensure_child_name_available(parent, name)?;
        let slot = self.write_group_object_header()?;
        let full_path = if parent == "/" {
            format!("/{name}")
        } else {
            format!("{parent}/{name}")
        };
        self.groups.insert(full_path, slot);
        self.links
            .push((parent.to_string(), name.to_string(), slot.addr));
        Ok(slot.addr)
    }

    /// Create a soft link in a group.
    pub fn create_soft_link(&mut self, parent: &str, name: &str, target_path: &str) -> Result<()> {
        self.ensure_child_name_available(parent, name)?;
        let msg = encode_soft_link_message(name, target_path)?;
        self.special_links
            .push((parent.to_string(), name.to_string(), msg));
        Ok(())
    }

    /// Create an external link in a group.
    pub fn create_external_link(
        &mut self,
        parent: &str,
        name: &str,
        filename: &str,
        obj_path: &str,
    ) -> Result<()> {
        self.ensure_child_name_available(parent, name)?;
        let msg = encode_external_link_message(name, filename, obj_path)?;
        self.special_links
            .push((parent.to_string(), name.to_string(), msg));
        Ok(())
    }

    /// Create a hard-link alias in a group.
    pub fn create_hard_link(&mut self, parent: &str, name: &str, target_path: &str) -> Result<()> {
        self.ensure_child_name_available(parent, name)?;
        let target_addr = self.object_addr_for_path(target_path).ok_or_else(|| {
            Error::InvalidFormat(format!("hard link target '{target_path}' not found"))
        })?;
        self.hard_links
            .push((parent.to_string(), name.to_string(), target_addr));
        Ok(())
    }

    /// Create a dataset with compact storage (data embedded in the object header).
    /// Best for small datasets (< ~64KB).
    pub fn create_compact_dataset(&mut self, parent: &str, spec: &DatasetSpec) -> Result<u64> {
        self.create_compact_dataset_with_fill(parent, spec, None)
    }

    /// Create a compact dataset with attributes.
    pub fn create_compact_dataset_with_attrs(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.create_compact_dataset_with_attrs_and_fill(parent, spec, attrs, None)
    }

    /// Like [`create_compact_dataset_with_attrs`] including a fill value.
    pub fn create_compact_dataset_with_attrs_and_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        attrs: &[AttrSpec],
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        self.ensure_child_name_available(parent, spec.name)?;
        validate_unique_attr_names(attrs)?;
        validate_dataset_data_len(spec)?;
        validate_not_extendible(spec.shape, spec.max_shape, "compact")?;
        let mut dtype_bytes = Vec::new();
        spec.dtype.encode_into(&mut dtype_bytes)?;
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec, self.sizeof_size)?;
        let compact_data_len = u16::try_from(spec.data.len()).map_err(|_| {
            Error::InvalidFormat(format!(
                "compact dataset payload is {} bytes, maximum is {}",
                spec.data.len(),
                u16::MAX
            ))
        })?;

        let mut layout_bytes = Vec::new();
        layout_bytes.push(3);
        layout_bytes.push(0);
        layout_bytes.extend_from_slice(&compact_data_len.to_le_bytes());
        layout_bytes.extend_from_slice(spec.data);

        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            fill,
            ALLOC_TIME_EARLY,
            spec.dtype.contains_vlen(),
        )?;
        let mut messages: Vec<(u16, Vec<u8>)> = vec![
            (MSG_DATASPACE, ds_bytes),
            (MSG_DATATYPE, dtype_bytes),
            (MSG_FILL_VALUE, fill_value_bytes),
            (MSG_LAYOUT, layout_bytes),
        ];

        if attrs_need_dense_storage(attrs, self.sizeof_size)? {
            let (heap_addr, btree_addr) = self.write_dense_attribute_storage(attrs)?;
            messages.push((MSG_ATTR_INFO, {
                let mut attr_info = Vec::new();
                encode_attr_info_message_into(
                    &mut attr_info,
                    heap_addr,
                    btree_addr,
                    self.sizeof_addr,
                )?;
                attr_info
            }));
        } else {
            for attr in attrs {
                messages.push((MSG_ATTRIBUTE, {
                    let mut attr_msg = Vec::new();
                    encode_attribute_message_into(
                        &mut attr_msg,
                        attr.name,
                        &attr.dtype,
                        attr.shape,
                        attr.data,
                        self.sizeof_size,
                    )?;
                    attr_msg
                }));
            }
        }

        let msg_refs: Vec<(u16, &[u8])> =
            messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
        let oh_addr = self.write_dataset_object_header(&msg_refs)?;

        self.links
            .push((parent.to_string(), spec.name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Like [`create_compact_dataset`] including a fill value.
    pub fn create_compact_dataset_with_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        self.ensure_child_name_available(parent, spec.name)?;
        validate_dataset_data_len(spec)?;
        validate_not_extendible(spec.shape, spec.max_shape, "compact")?;
        let mut dtype_bytes = Vec::new();
        spec.dtype.encode_into(&mut dtype_bytes)?;
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec, self.sizeof_size)?;
        let compact_data_len = u16::try_from(spec.data.len()).map_err(|_| {
            Error::InvalidFormat(format!(
                "compact dataset payload is {} bytes, maximum is {}",
                spec.data.len(),
                u16::MAX
            ))
        })?;

        // Compact layout: version 3, class 0, size(2) + data
        let mut layout_bytes = Vec::new();
        layout_bytes.push(3); // version 3
        layout_bytes.push(0); // class = compact
        layout_bytes.extend_from_slice(&compact_data_len.to_le_bytes());
        layout_bytes.extend_from_slice(spec.data);

        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            fill,
            ALLOC_TIME_EARLY,
            spec.dtype.contains_vlen(),
        )?;

        let messages: Vec<(u16, &[u8])> = vec![
            (MSG_DATASPACE, &ds_bytes),
            (MSG_DATATYPE, &dtype_bytes),
            (MSG_FILL_VALUE, &fill_value_bytes),
            (MSG_LAYOUT, &layout_bytes),
        ];

        let oh_addr = self.write_dataset_object_header(&messages)?;

        self.links
            .push((parent.to_string(), spec.name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Create a dataset with contiguous storage.
    pub fn create_dataset(&mut self, parent: &str, spec: &DatasetSpec) -> Result<u64> {
        self.create_dataset_with_fill(parent, spec, None)
    }

    /// Create a contiguous dataset with an explicit fill value (mirrors `H5D__create_named`).
    pub fn create_dataset_with_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        self.ensure_child_name_available(parent, spec.name)?;
        validate_dataset_data_len(spec)?;
        validate_not_extendible(spec.shape, spec.max_shape, "contiguous")?;
        let mut dtype_bytes = Vec::new();
        spec.dtype.encode_into(&mut dtype_bytes)?;
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec, self.sizeof_size)?;

        // Allocate space for the data
        let data_size = u64_from_usize_writer(spec.data.len(), "dataset data size")?;
        let data_addr = if data_size > 0 {
            let addr = self.allocator.try_allocate(data_size, 8)?;
            self.write_at(addr, spec.data)?;
            addr
        } else {
            UNDEF_ADDR
        };

        let mut layout_bytes = Vec::new();
        encode_contiguous_layout_into(
            &mut layout_bytes,
            data_addr,
            data_size,
            self.sizeof_addr,
            self.sizeof_size,
        )?;

        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            fill,
            ALLOC_TIME_LATE,
            spec.dtype.contains_vlen(),
        )?;

        let messages: Vec<(u16, &[u8])> = vec![
            (MSG_DATASPACE, &ds_bytes),
            (MSG_DATATYPE, &dtype_bytes),
            (MSG_FILL_VALUE, &fill_value_bytes),
            (MSG_LAYOUT, &layout_bytes),
        ];

        let oh_addr = self.write_dataset_object_header(&messages)?;

        self.links
            .push((parent.to_string(), spec.name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Create a contiguous variable-length UTF-8 string dataset backed by a global heap.
    pub fn create_vlen_utf8_string_dataset(
        &mut self,
        parent: &str,
        name: &str,
        shape: &[u64],
        strings: &[&str],
    ) -> Result<u64> {
        self.create_vlen_utf8_string_dataset_with_attrs(
            parent,
            name,
            shape,
            strings,
            None,
            None,
            &[],
        )
    }

    /// Variable-length UTF-8 string dataset with attached attributes.
    pub fn create_vlen_utf8_string_dataset_with_attrs(
        &mut self,
        parent: &str,
        name: &str,
        shape: &[u64],
        strings: &[&str],
        max_shape: Option<&[u64]>,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.create_vlen_utf8_string_dataset_with_attrs_and_vlen_fill(
            parent, name, shape, strings, max_shape, fill, None, attrs,
        )
    }

    /// Variable-length UTF-8 string dataset with attached attributes and optional string fill.
    pub(crate) fn create_vlen_utf8_string_dataset_with_attrs_and_vlen_fill(
        &mut self,
        parent: &str,
        name: &str,
        shape: &[u64],
        strings: &[&str],
        max_shape: Option<&[u64]>,
        fill: Option<FillValueSpec<'_>>,
        vlen_fill: Option<&str>,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.ensure_child_name_available(parent, name)?;
        validate_not_extendible(shape, max_shape, "contiguous")?;
        validate_unique_attr_names(attrs)?;

        let expected_count = shape_element_count(shape)?;
        let string_count = u64_from_usize_writer(strings.len(), "vlen string count")?;
        if expected_count != string_count {
            return Err(Error::InvalidFormat(format!(
                "vlen string data length {} does not match dataset shape element count {expected_count}",
                strings.len()
            )));
        }

        let data = self.prepare_vlen_utf8_string_data(strings.iter().copied())?;
        let vlen_payload_size = data.len();
        let data_addr = if vlen_payload_size == 0 {
            UNDEF_ADDR
        } else {
            let addr = self.allocator.try_allocate(
                u64::try_from(vlen_payload_size).map_err(|_| {
                    Error::InvalidFormat("vlen string descriptor payload too large".into())
                })?,
                8,
            )?;
            self.write_at(addr, &data)?;
            addr
        };

        let mut dtype_bytes = Vec::new();
        DtypeSpec::encode_vlen_utf8_string_into(
            &mut dtype_bytes,
            self.vlen_utf8_string_descriptor_size(),
        );
        let spec = DatasetSpec {
            name,
            shape,
            max_shape,
            dtype: DtypeSpec::VarLenUtf8String,
            data: &data,
        };
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, &spec, self.sizeof_size)?;
        let mut layout_bytes = Vec::new();
        encode_contiguous_layout_into(
            &mut layout_bytes,
            data_addr,
            u64::try_from(vlen_payload_size).map_err(|_| {
                Error::InvalidFormat("vlen string descriptor payload too large".into())
            })?,
            self.sizeof_addr,
            self.sizeof_size,
        )?;
        let mut vlen_fill_data = Vec::new();
        let effective_fill = self.prepare_vlen_utf8_fill(fill, vlen_fill, &mut vlen_fill_data)?;
        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            effective_fill,
            ALLOC_TIME_LATE,
            true,
        )?;

        let mut messages: Vec<(u16, Vec<u8>)> = vec![
            (MSG_DATASPACE, ds_bytes),
            (MSG_DATATYPE, dtype_bytes),
            (MSG_FILL_VALUE, fill_value_bytes),
            (MSG_LAYOUT, layout_bytes),
        ];

        if attrs_need_dense_storage(attrs, self.sizeof_size)? {
            let (heap_addr, btree_addr) = self.write_dense_attribute_storage(attrs)?;
            messages.push((MSG_ATTR_INFO, {
                let mut attr_info = Vec::new();
                encode_attr_info_message_into(
                    &mut attr_info,
                    heap_addr,
                    btree_addr,
                    self.sizeof_addr,
                )?;
                attr_info
            }));
        } else {
            for attr in attrs {
                let mut attr_bytes = Vec::new();
                encode_attribute_message_into(
                    &mut attr_bytes,
                    attr.name,
                    &attr.dtype,
                    attr.shape,
                    attr.data,
                    self.sizeof_size,
                )?;
                messages.push((MSG_ATTRIBUTE, attr_bytes));
            }
        }

        let msg_refs: Vec<(u16, &[u8])> =
            messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
        let oh_addr = self.write_dataset_object_header(&msg_refs)?;

        self.links
            .push((parent.to_string(), name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Chunked variable-length UTF-8 string dataset backed by a global heap.
    pub fn create_chunked_vlen_utf8_string_dataset_with_attrs(
        &mut self,
        parent: &str,
        name: &str,
        shape: &[u64],
        strings: &[&str],
        max_shape: Option<&[u64]>,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.create_chunked_vlen_utf8_string_dataset_with_attrs_and_vlen_fill(
            parent,
            name,
            shape,
            strings,
            max_shape,
            chunk_dims,
            compression_level,
            shuffle,
            fletcher32,
            fill,
            None,
            attrs,
        )
    }

    /// Chunked variable-length UTF-8 string dataset with optional string fill.
    pub(crate) fn create_chunked_vlen_utf8_string_dataset_with_attrs_and_vlen_fill(
        &mut self,
        parent: &str,
        name: &str,
        shape: &[u64],
        strings: &[&str],
        max_shape: Option<&[u64]>,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        vlen_fill: Option<&str>,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.ensure_child_name_available(parent, name)?;
        validate_unique_attr_names(attrs)?;

        let expected_count = shape_element_count(shape)?;
        let string_count = u64_from_usize_writer(strings.len(), "vlen string count")?;
        if expected_count != string_count {
            return Err(Error::InvalidFormat(format!(
                "vlen string data length {} does not match dataset shape element count {expected_count}",
                strings.len()
            )));
        }

        let data = self.prepare_vlen_utf8_string_data(strings.iter().copied())?;
        let mut vlen_fill_data = Vec::new();
        let effective_fill = self.prepare_vlen_utf8_fill(fill, vlen_fill, &mut vlen_fill_data)?;
        let spec = DatasetSpec {
            name,
            shape,
            max_shape,
            dtype: DtypeSpec::VarLenUtf8String,
            data: &data,
        };
        self.create_chunked_dataset_with_padding(
            parent,
            &spec,
            chunk_dims,
            compression_level,
            shuffle,
            fletcher32,
            effective_fill,
            attrs,
            Some(TypedVlenStrings { fill: vlen_fill }),
        )
    }

    pub(crate) fn vlen_utf8_string_descriptor_size(&self) -> u32 {
        u32::from(self.sizeof_addr) + 8
    }

    fn prepare_vlen_utf8_fill<'a>(
        &mut self,
        fill: Option<FillValueSpec<'a>>,
        typed_value: Option<&str>,
        storage: &'a mut Vec<u8>,
    ) -> Result<Option<FillValueSpec<'a>>> {
        if let Some(value) = fill.and_then(|fill| fill.value) {
            if typed_value.is_some() {
                return Err(Error::InvalidFormat(
                    "vlen UTF-8 fill value conflicts with raw fill-value bytes".into(),
                ));
            }
            let size = self.vlen_utf8_string_descriptor_size();
            if value.len() != size as usize {
                return Err(Error::InvalidFormat(format!(
                    "vlen UTF-8 fill descriptor has {} bytes, expected {size}",
                    value.len(),
                )));
            }
        }
        let Some(value) = typed_value else {
            return Ok(fill);
        };
        let alloc_time = fill.map(|fill| fill.alloc_time).unwrap_or(0);
        let fill_time = fill.map(|fill| fill.fill_time).unwrap_or(2);
        *storage = self.prepare_vlen_utf8_string_data(std::iter::once(value))?;
        Ok(Some(FillValueSpec::with_value(
            alloc_time, fill_time, storage,
        )))
    }

    fn prepare_vlen_utf8_string_data<'s>(
        &mut self,
        strings: impl ExactSizeIterator<Item = &'s str> + Clone,
    ) -> Result<Vec<u8>> {
        let mut heap_collections: Vec<Vec<&[u8]>> = Vec::new();
        let mut heap_refs = Vec::new();
        heap_refs.try_reserve_exact(strings.len()).map_err(|err| {
            Error::InvalidFormat(format!(
                "vlen string heap-reference allocation failed: {err}"
            ))
        })?;
        for value in strings.clone() {
            if heap_collections
                .last()
                .map(|objects| objects.len() == MAX_GLOBAL_HEAP_OBJECTS_PER_COLLECTION)
                .unwrap_or(true)
            {
                heap_collections.push(Vec::new());
            }
            let collection_index = heap_collections
                .len()
                .checked_sub(1)
                .ok_or_else(|| Error::InvalidFormat("missing global heap collection".into()))?;
            let objects = heap_collections.last_mut().ok_or_else(|| {
                Error::InvalidFormat("missing global heap collection for vlen string".into())
            })?;
            objects.push(value.as_bytes());
            let object_index = u32::try_from(objects.len())
                .map_err(|_| Error::InvalidFormat("global heap object index exceeds u32".into()))?;
            heap_refs.push((collection_index, object_index));
        }

        let mut heap_bytes = Vec::new();
        heap_bytes
            .try_reserve_exact(heap_collections.len())
            .map_err(|err| {
                Error::InvalidFormat(format!("global heap collection allocation failed: {err}"))
            })?;
        for objects in &heap_collections {
            heap_bytes.push(encode_global_heap_collection(objects, self.sizeof_size)?);
        }

        let vlen_descriptor_size = self.vlen_utf8_string_descriptor_size() as usize;
        let vlen_payload_size =
            strings
                .len()
                .checked_mul(vlen_descriptor_size)
                .ok_or_else(|| {
                    Error::InvalidFormat("vlen string descriptor payload size overflow".into())
                })?;

        let mut heap_addrs = Vec::new();
        heap_addrs
            .try_reserve_exact(heap_bytes.len())
            .map_err(|err| {
                Error::InvalidFormat(format!("global heap address allocation failed: {err}"))
            })?;
        for heap in &heap_bytes {
            heap_addrs.push(
                self.allocator.try_allocate(
                    u64::try_from(heap.len()).map_err(|_| {
                        Error::InvalidFormat("global heap collection too large".into())
                    })?,
                    8,
                )?,
            );
        }

        let mut data = Vec::new();
        data.try_reserve_exact(vlen_payload_size).map_err(|err| {
            Error::InvalidFormat(format!("vlen string descriptor allocation failed: {err}"))
        })?;
        for (value, (collection_index, object_index)) in strings.zip(heap_refs) {
            let len = u32::try_from(value.len())
                .map_err(|_| Error::InvalidFormat("vlen string length exceeds u32".into()))?;
            let heap_addr = heap_addrs.get(collection_index).copied().ok_or_else(|| {
                Error::InvalidFormat("missing global heap address for vlen string".into())
            })?;
            data.extend_from_slice(&len.to_le_bytes());
            append_encoded_addr(&mut data, heap_addr, self.sizeof_addr)?;
            data.extend_from_slice(&object_index.to_le_bytes());
        }

        for (heap_addr, heap) in heap_addrs.iter().copied().zip(&heap_bytes) {
            self.write_at(heap_addr, heap)?;
        }
        Ok(data)
    }

    /// Create a dataset with attributes.
    pub fn create_dataset_with_attrs(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.create_dataset_with_attrs_and_fill(parent, spec, attrs, None)
    }

    /// Like [`create_dataset_with_attrs`] including a fill value.
    pub fn create_dataset_with_attrs_and_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        attrs: &[AttrSpec],
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        self.ensure_child_name_available(parent, spec.name)?;
        validate_unique_attr_names(attrs)?;
        validate_dataset_data_len(spec)?;
        validate_not_extendible(spec.shape, spec.max_shape, "contiguous")?;
        let mut dtype_bytes = Vec::new();
        spec.dtype.encode_into(&mut dtype_bytes)?;
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec, self.sizeof_size)?;

        let data_size = u64_from_usize_writer(spec.data.len(), "dataset data size")?;
        let data_addr = if data_size > 0 {
            let addr = self.allocator.try_allocate(data_size, 8)?;
            self.write_at(addr, spec.data)?;
            addr
        } else {
            UNDEF_ADDR
        };

        let mut layout_bytes = Vec::new();
        encode_contiguous_layout_into(
            &mut layout_bytes,
            data_addr,
            data_size,
            self.sizeof_addr,
            self.sizeof_size,
        )?;
        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            fill,
            ALLOC_TIME_LATE,
            spec.dtype.contains_vlen(),
        )?;

        let mut messages: Vec<(u16, Vec<u8>)> = vec![
            (MSG_DATASPACE, ds_bytes),
            (MSG_DATATYPE, dtype_bytes),
            (MSG_FILL_VALUE, fill_value_bytes),
            (MSG_LAYOUT, layout_bytes),
        ];

        if attrs_need_dense_storage(attrs, self.sizeof_size)? {
            let (heap_addr, btree_addr) = self.write_dense_attribute_storage(attrs)?;
            messages.push((MSG_ATTR_INFO, {
                let mut attr_info = Vec::new();
                encode_attr_info_message_into(
                    &mut attr_info,
                    heap_addr,
                    btree_addr,
                    self.sizeof_addr,
                )?;
                attr_info
            }));
        } else {
            for attr in attrs {
                let mut attr_bytes = Vec::new();
                encode_attribute_message_into(
                    &mut attr_bytes,
                    attr.name,
                    &attr.dtype,
                    attr.shape,
                    attr.data,
                    self.sizeof_size,
                )?;
                messages.push((MSG_ATTRIBUTE, attr_bytes));
            }
        }

        let msg_refs: Vec<(u16, &[u8])> =
            messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
        let oh_addr = self.write_dataset_object_header(&msg_refs)?;

        self.links
            .push((parent.to_string(), spec.name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Add attributes to the root group (call before finalize).
    pub fn set_root_attrs(&mut self, attrs: Vec<(u16, Vec<u8>)>) {
        // Store as pending attribute messages for the root group
        // These will be included when finalize rewrites the root group
        for (msg_type, data) in attrs {
            self.pending_root_attrs.push((msg_type, data));
        }
    }

    /// Create a root group attribute from spec.
    pub fn add_root_attr(&mut self, attr: &AttrSpec) -> Result<()> {
        // Validate now: a bad spec found at finalize fails the whole flush.
        validate_attr_payload(attr.name, &attr.dtype, attr.shape, attr.data)?;
        if self
            .pending_root_attr_specs
            .iter()
            .any(|existing| existing.name == attr.name)
        {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' already exists",
                attr.name
            )));
        }
        self.pending_root_attr_specs.push(OwnedAttrSpec {
            name: attr.name.to_string(),
            shape: attr.shape.to_vec(),
            dtype: attr.dtype.clone(),
            data: attr.data.to_vec(),
        });
        Ok(())
    }

    /// Create a group attribute from spec.
    pub fn add_group_attr(&mut self, group_path: &str, attr: &AttrSpec) -> Result<()> {
        validate_attr_payload(attr.name, &attr.dtype, attr.shape, attr.data)?;
        let attrs = self
            .pending_group_attr_specs
            .entry(group_path.to_string())
            .or_default();
        if attrs.iter().any(|existing| existing.name == attr.name) {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' already exists",
                attr.name
            )));
        }
        attrs.push(OwnedAttrSpec {
            name: attr.name.to_string(),
            shape: attr.shape.to_vec(),
            dtype: attr.dtype.clone(),
            data: attr.data.to_vec(),
        });
        Ok(())
    }

    /// Create a chunked dataset with optional compression.
    pub fn create_chunked_dataset(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
    ) -> Result<u64> {
        self.create_chunked_dataset_with_filters(
            parent,
            spec,
            chunk_dims,
            compression_level,
            shuffle,
            false,
        )
    }

    /// Create a chunked dataset with optional deflate/shuffle/Fletcher32 filters.
    pub fn create_chunked_dataset_with_filters(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
    ) -> Result<u64> {
        self.create_chunked_dataset_with_filters_and_fill(
            parent,
            spec,
            chunk_dims,
            compression_level,
            shuffle,
            fletcher32,
            None,
        )
    }

    /// Chunked dataset with explicit fill value.
    pub fn create_chunked_dataset_with_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        self.create_chunked_dataset_with_filters_and_fill(
            parent,
            spec,
            chunk_dims,
            compression_level,
            shuffle,
            false,
            fill,
        )
    }

    /// Chunked dataset combining filters and fill value.
    pub fn create_chunked_dataset_with_filters_and_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        self.create_chunked_dataset_with_attrs_and_fill(
            parent,
            spec,
            chunk_dims,
            compression_level,
            shuffle,
            fletcher32,
            fill,
            &[],
        )
    }

    /// Chunked dataset combining filters, attributes, and fill value.
    pub fn create_chunked_dataset_with_attrs_and_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.create_chunked_dataset_with_padding(
            parent,
            spec,
            chunk_dims,
            compression_level,
            shuffle,
            fletcher32,
            fill,
            attrs,
            None,
        )
    }

    fn create_chunked_dataset_with_padding(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
        typed_vlen: Option<TypedVlenStrings<'_>>,
    ) -> Result<u64> {
        let contains_vlen = spec.dtype.contains_vlen() || typed_vlen.is_some();
        self.ensure_child_name_available(parent, spec.name)?;
        validate_unique_attr_names(attrs)?;
        let mut dtype_bytes = Vec::new();
        let element_size = if typed_vlen.is_some() {
            let size = self.vlen_utf8_string_descriptor_size();
            validate_dataset_data_len_with_element_size(spec, size as usize)?;
            DtypeSpec::encode_vlen_utf8_string_into(&mut dtype_bytes, size);
            size as usize
        } else {
            validate_dataset_data_len(spec)?;
            spec.dtype.encode_into(&mut dtype_bytes)?;
            usize::try_from(spec.dtype.size())
                .map_err(|_| Error::InvalidFormat("dataset element size exceeds usize".into()))?
        };
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec, self.sizeof_size)?;
        let ndims = spec.shape.len();
        validate_deflate_level(compression_level)?;
        let chunk_raw_bytes = validate_chunked_dataset_spec(spec, chunk_dims, element_size)?;
        // Fill at allocation (0) or when a value is set (2). Heap-backed
        // values need distinct heap objects for the stored elements.
        let padding_fill = fill
            .filter(|fill| matches!(fill.fill_time, 0 | 2))
            .and_then(|fill| fill.value);
        let chunk_fill = padding_fill.filter(|_| !spec.dtype.contains_vlen());
        let vlen_chunk_fill = typed_vlen
            .and_then(|typed| typed.fill)
            .filter(|_| padding_fill.is_some());
        if let Some(value) = chunk_fill {
            if value.len() != element_size {
                return Err(Error::InvalidFormat(format!(
                    "fill value size {} does not match element size {element_size}",
                    value.len(),
                )));
            }
        }

        // Split data into chunks, apply filters, write each chunk

        // Calculate number of chunks per dimension
        let mut n_chunks_per_dim = Vec::with_capacity(ndims);
        for i in 0..ndims {
            let chunks = ceil_div_nonzero_u64(spec.shape[i], chunk_dims[i], "chunk count")?;
            n_chunks_per_dim.push(
                usize::try_from(chunks).map_err(|_| {
                    Error::InvalidFormat("chunk count does not fit in usize".into())
                })?,
            );
        }
        let total_chunks = n_chunks_per_dim.iter().try_fold(1usize, |acc, &count| {
            acc.checked_mul(count)
                .ok_or_else(|| Error::InvalidFormat("total chunk count overflow".into()))
        })?;

        let has_filters = compression_level.is_some() || shuffle || fletcher32;
        let element_size_usize = element_size;
        let element_size = u32::try_from(element_size_usize)
            .map_err(|_| Error::InvalidFormat("chunk element size exceeds u32".into()))?;
        self.ensure_chunked_layout_allowed()?;
        let early_alloc = fill.is_some_and(|fill| fill.alloc_time == 1);
        let chunk_index_type = h5d_chunk_idx_type_for_writer(
            spec.shape,
            spec.max_shape,
            chunk_dims,
            has_filters,
            early_alloc,
        )?;
        // Implicit index: every chunk of the maximum extent at a fixed place
        // in one block (row-major in the maximum chunk grid).
        let implicit = if chunk_index_type == WriterChunkIndexType::Implicit {
            let max_shape = spec.max_shape.unwrap_or(spec.shape);
            let base = self.allocate_implicit_chunk_block(
                max_shape,
                chunk_dims,
                chunk_raw_bytes,
                chunk_fill,
            )?;
            Some((
                base,
                crate::format::chunk_grid::ChunkGrid::new(max_shape, chunk_dims)?,
            ))
        } else {
            None
        };

        let can_write_sequential_chunk_run = implicit.is_none()
            && !has_filters
            && total_chunks > 0
            && chunk_grid_is_sequential_row_major(spec.shape, chunk_dims);
        let sequential_chunk_run = if can_write_sequential_chunk_run {
            let allocated_bytes = total_chunks
                .checked_mul(chunk_raw_bytes)
                .ok_or_else(|| Error::InvalidFormat("chunk payload size overflow".into()))?;
            let addr = self.allocator.try_allocate(
                u64::try_from(allocated_bytes)
                    .map_err(|_| Error::InvalidFormat("chunk payload size exceeds u64".into()))?,
                1,
            )?;
            self.write_at(addr, spec.data)?;
            let padding = allocated_bytes
                .checked_sub(spec.data.len())
                .ok_or_else(|| {
                    Error::InvalidFormat("chunk payload is smaller than dataset data".into())
                })?;
            if padding > 0 {
                let block_size = if chunk_fill.is_some() || vlen_chunk_fill.is_some() {
                    (8192 / element_size_usize).max(1) * element_size_usize
                } else {
                    8192
                };
                let mut padded = vec![0u8; padding.min(block_size)];
                fill_chunk_padding(&mut padded, chunk_fill);
                let mut written = 0usize;
                let start = addr
                    .checked_add(u64::try_from(spec.data.len()).map_err(|_| {
                        Error::InvalidFormat("chunk payload offset exceeds u64".into())
                    })?)
                    .ok_or_else(|| Error::InvalidFormat("chunk payload offset overflow".into()))?;
                while written < padding {
                    let step = (padding - written).min(padded.len());
                    let offset = start
                        .checked_add(u64::try_from(written).map_err(|_| {
                            Error::InvalidFormat("chunk padding offset exceeds u64".into())
                        })?)
                        .ok_or_else(|| {
                            Error::InvalidFormat("chunk padding offset overflow".into())
                        })?;
                    if let Some(value) = vlen_chunk_fill {
                        let strings = std::iter::repeat_n(value, step / element_size_usize);
                        let descriptors = self.prepare_vlen_utf8_string_data(strings)?;
                        self.write_at(offset, &descriptors)?;
                    } else {
                        self.write_at(offset, &padded[..step])?;
                    }
                    written += step;
                }
            }
            Some(ChunkIndexEntries::Sequential {
                first_addr: addr,
                chunk_size: u32::try_from(chunk_raw_bytes)
                    .map_err(|_| Error::InvalidFormat("chunk size exceeds u32".into()))?,
                filter_mask: 0,
                count: total_chunks,
            })
        } else {
            None
        };

        // Write each chunk and collect entries for paths that cannot be represented
        // as one contiguous unfiltered chunk run.
        let mut chunk_entries: Vec<ChunkBTreeEntry> = Vec::new();
        let mut chunk_extract_buf: Option<Vec<u8>> = None;
        let chunk_extract_plan = if sequential_chunk_run.is_none() && ndims > 1 {
            Some(ChunkExtractionPlan::new(
                spec.shape,
                chunk_dims,
                element_size_usize,
            )?)
        } else {
            None
        };
        let mut chunk_extract_scratch = chunk_extract_plan
            .as_ref()
            .map(ChunkExtractionPlan::scratch);
        if sequential_chunk_run.is_none() {
            chunk_entries.reserve(total_chunks);
            for chunk_idx in 0..total_chunks {
                let coords =
                    chunk_coords_from_linear_index(&n_chunks_per_dim, chunk_dims, chunk_idx)?;
                let implicit_addr = match &implicit {
                    Some((base, grid)) => Some(
                        base + u64_from_usize_writer(grid.index(&coords)?, "chunk slot")?
                            * u64_from_usize_writer(chunk_raw_bytes, "chunk size")?,
                    ),
                    None => None,
                };

                let (addr, compressed_size) = if !has_filters && ndims == 1 {
                    let start = usize_from_u64_writer(coords[0], "chunk start")?;
                    let chunk_len = usize_from_u64_writer(chunk_dims[0], "chunk dimension")?;
                    let data_len = usize_from_u64_writer(spec.shape[0], "dataset dimension")?;
                    let remaining = data_len.checked_sub(start).ok_or_else(|| {
                        Error::InvalidFormat("chunk start exceeds dataset dimension".into())
                    })?;
                    let copy_len = chunk_len.min(remaining);
                    let copy_bytes = copy_len.checked_mul(element_size_usize).ok_or_else(|| {
                        Error::InvalidFormat("chunk copy byte count overflow".into())
                    })?;
                    let src_start = start.checked_mul(element_size_usize).ok_or_else(|| {
                        Error::InvalidFormat("chunk source offset overflow".into())
                    })?;
                    let src_end = src_start.checked_add(copy_bytes).ok_or_else(|| {
                        Error::InvalidFormat("chunk source offset overflow".into())
                    })?;
                    let src = spec.data.get(src_start..src_end).ok_or_else(|| {
                        Error::InvalidFormat("chunk source range exceeds data".into())
                    })?;
                    if copy_bytes == chunk_raw_bytes {
                        let addr = Self::chunk_slot_or_allocate(
                            &mut self.allocator,
                            implicit_addr,
                            u64::try_from(src.len()).map_err(|_| {
                                Error::InvalidFormat("chunk size exceeds u64".into())
                            })?,
                            1,
                        )?;
                        self.write_at(addr, src)?;
                        let compressed_size = u32::try_from(src.len())
                            .map_err(|_| Error::InvalidFormat("chunk size exceeds u32".into()))?;
                        (addr, compressed_size)
                    } else {
                        let mut chunk_buf = vec![0u8; chunk_raw_bytes];
                        let dst = chunk_buf.get_mut(..copy_bytes).ok_or_else(|| {
                            Error::InvalidFormat("chunk destination range exceeds output".into())
                        })?;
                        dst.copy_from_slice(src);
                        let padding = &mut chunk_buf[copy_bytes..];
                        if let Some(value) = vlen_chunk_fill {
                            let strings =
                                std::iter::repeat_n(value, padding.len() / element_size_usize);
                            padding.copy_from_slice(&self.prepare_vlen_utf8_string_data(strings)?);
                        } else {
                            fill_chunk_padding(padding, chunk_fill);
                        }
                        let addr = Self::chunk_slot_or_allocate(
                            &mut self.allocator,
                            implicit_addr,
                            u64::try_from(chunk_buf.len()).map_err(|_| {
                                Error::InvalidFormat("chunk size exceeds u64".into())
                            })?,
                            1,
                        )?;
                        self.write_at(addr, &chunk_buf)?;
                        let compressed_size = u32::try_from(chunk_buf.len())
                            .map_err(|_| Error::InvalidFormat("chunk size exceeds u32".into()))?;
                        (addr, compressed_size)
                    }
                } else {
                    let direct_payload = full_chunk_row_major_payload_slice(
                        spec.data,
                        spec.shape,
                        &coords,
                        chunk_dims,
                        element_size_usize,
                        chunk_raw_bytes,
                    )?;
                    let filtered = if let Some(chunk_data) = direct_payload {
                        encode_chunk_payload(
                            chunk_data,
                            element_size_usize,
                            compression_level,
                            shuffle,
                            fletcher32,
                        )?
                    } else {
                        let chunk_buf =
                            chunk_extract_buf.get_or_insert_with(|| vec![0u8; chunk_raw_bytes]);
                        let is_partial = coords.iter().zip(chunk_dims).zip(spec.shape).any(
                            |((&start, &chunk_dim), &extent)| {
                                chunk_dim > extent.saturating_sub(start)
                            },
                        );
                        if is_partial {
                            fill_chunk_padding(chunk_buf, chunk_fill);
                        }
                        if !copy_row_major_slab_payload_into(
                            spec.data,
                            spec.shape,
                            &coords,
                            chunk_dims,
                            element_size_usize,
                            chunk_buf,
                        )? {
                            let extraction_plan = chunk_extract_plan.as_ref().ok_or_else(|| {
                                Error::InvalidFormat(
                                    "chunk extraction plan is missing for multidimensional chunk"
                                        .into(),
                                )
                            })?;
                            let extraction_scratch =
                                chunk_extract_scratch.as_mut().ok_or_else(|| {
                                    Error::InvalidFormat(
                                        "chunk extraction scratch is missing for multidimensional chunk"
                                            .into(),
                                    )
                                })?;
                            self.extract_chunk(
                                spec.data,
                                &coords,
                                extraction_plan,
                                extraction_scratch,
                                chunk_buf,
                            )?;
                        }
                        if let Some(value) = vlen_chunk_fill.filter(|_| is_partial) {
                            // The typed UTF-8 writer assigns every explicit string a
                            // heap object, including empty strings. Only unwritten slots
                            // still contain the zero descriptor at this point.
                            let is_padding = |element: &[u8]| element.iter().all(|&byte| byte == 0);
                            let pad_count = chunk_buf
                                .chunks_exact(element_size_usize)
                                .filter(|element| is_padding(element))
                                .count();
                            let strings = std::iter::repeat_n(value, pad_count);
                            let descriptors = self.prepare_vlen_utf8_string_data(strings)?;
                            let slots = chunk_buf
                                .chunks_exact_mut(element_size_usize)
                                .filter(|element| is_padding(element));
                            for (slot, descriptor) in
                                slots.zip(descriptors.chunks_exact(element_size_usize))
                            {
                                slot.copy_from_slice(descriptor);
                            }
                        }
                        encode_chunk_payload(
                            chunk_buf,
                            element_size_usize,
                            compression_level,
                            shuffle,
                            fletcher32,
                        )?
                    };

                    let compressed_size = u32::try_from(filtered.len()).map_err(|_| {
                        Error::InvalidFormat("compressed chunk size exceeds u32".into())
                    })?;
                    let addr = Self::chunk_slot_or_allocate(
                        &mut self.allocator,
                        implicit_addr,
                        u64::try_from(filtered.len()).map_err(|_| {
                            Error::InvalidFormat("compressed chunk size exceeds u64".into())
                        })?,
                        1,
                    )?;
                    self.write_at(addr, &filtered)?;
                    (addr, compressed_size)
                };

                chunk_entries.push(ChunkBTreeEntry {
                    coords,
                    chunk_size: compressed_size,
                    filter_mask: 0,
                    child_addr: addr,
                });
            }
        } else if chunk_index_type == WriterChunkIndexType::BTreeV2 {
            let sequential_entries = sequential_chunk_run.as_ref().ok_or_else(|| {
                Error::InvalidFormat("sequential chunk index entries are missing".into())
            })?;
            chunk_entries.reserve(total_chunks);
            for chunk_idx in 0..total_chunks {
                let coords =
                    chunk_coords_from_linear_index(&n_chunks_per_dim, chunk_dims, chunk_idx)?;
                let (child_addr, chunk_size, filter_mask) =
                    sequential_entries.entry_at(chunk_idx)?;
                chunk_entries.push(ChunkBTreeEntry {
                    coords,
                    chunk_size,
                    filter_mask,
                    child_addr,
                });
            }
        }

        let materialized_chunk_entries;
        let chunk_index_entries = if let Some(entries) = sequential_chunk_run.as_ref() {
            entries
        } else {
            materialized_chunk_entries = ChunkIndexEntries::Materialized(&chunk_entries);
            &materialized_chunk_entries
        };

        let mut layout_bytes = Vec::new();
        if let Some((base, _)) = &implicit {
            encode_implicit_chunk_layout_v4_into(
                &mut layout_bytes,
                *base,
                chunk_dims,
                element_size,
                self.sizeof_addr,
            )?;
        } else if chunk_index_type == WriterChunkIndexType::SingleChunk {
            let (child_addr, chunk_size, filter_mask) =
                chunk_index_entries.entry_at(0).map_err(|_| {
                    Error::InvalidFormat("single-chunk dataset is missing chunk entry".into())
                })?;
            encode_single_chunk_layout_v4_into(
                &mut layout_bytes,
                child_addr,
                chunk_dims,
                element_size,
                has_filters.then_some(u64::from(chunk_size)),
                filter_mask,
                self.sizeof_addr,
                self.sizeof_size,
            )?;
        } else if chunk_index_type == WriterChunkIndexType::FixedArray {
            let order = chunk_slot_entries(
                chunk_index_entries,
                spec.max_shape.unwrap_or(spec.shape),
                chunk_dims,
                &n_chunks_per_dim,
                true,
            )?;
            let reordered;
            let chunk_index_entries = match &order {
                Some((slots, len)) => {
                    reordered = ChunkIndexEntries::SparseSlots { slots, len: *len };
                    &reordered
                }
                None => chunk_index_entries,
            };
            let fixed_array_addr = self.write_fixed_array_chunk_index(
                chunk_index_entries,
                FIXED_ARRAY_CHUNK_PAGE_BITS,
                has_filters,
                chunk_raw_bytes,
            )?;
            encode_fixed_array_chunk_layout_v4_into(
                &mut layout_bytes,
                fixed_array_addr,
                chunk_dims,
                element_size,
                FIXED_ARRAY_CHUNK_PAGE_BITS,
                self.sizeof_addr,
            )?;
        } else if chunk_index_type == WriterChunkIndexType::ExtensibleArray {
            let max_shape = spec.max_shape.unwrap_or(spec.shape);
            let order = chunk_slot_entries(
                chunk_index_entries,
                max_shape,
                chunk_dims,
                &n_chunks_per_dim,
                false,
            )?;
            let reordered_entries;
            let chunk_index_entries = match &order {
                Some((slots, len)) => {
                    reordered_entries = ChunkIndexEntries::SparseSlots { slots, len: *len };
                    &reordered_entries
                }
                None => chunk_index_entries,
            };
            let extensible_array_addr = self.write_extensible_array_chunk_index(
                chunk_index_entries,
                has_filters,
                chunk_raw_bytes,
            )?;
            encode_extensible_array_default_layout_v4_into(
                &mut layout_bytes,
                extensible_array_addr,
                chunk_dims,
                element_size,
                self.sizeof_addr,
            )?;
        } else if chunk_index_type == WriterChunkIndexType::BTreeV2 {
            let btree_addr = self.write_btree_v2_chunk_index(
                &chunk_entries,
                chunk_dims,
                has_filters,
                chunk_raw_bytes,
            )?;
            encode_btree_v2_chunk_layout_v4_into(
                &mut layout_bytes,
                btree_addr,
                chunk_dims,
                element_size,
                BTREE_V2_CHUNK_NODE_SIZE,
                BTREE_V2_CHUNK_SPLIT_PERCENT,
                BTREE_V2_CHUNK_MERGE_PERCENT,
                self.sizeof_addr,
            )?;
        }

        // Encode filter pipeline message
        let mut pipeline_bytes = Vec::new();
        encode_filter_pipeline_into(
            &mut pipeline_bytes,
            compression_level,
            shuffle,
            fletcher32,
            element_size_usize,
        )?;

        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            fill,
            ALLOC_TIME_INCR,
            contains_vlen,
        )?;

        let mut messages: Vec<(u16, Vec<u8>)> = vec![
            (MSG_DATASPACE, ds_bytes),
            (MSG_DATATYPE, dtype_bytes),
            (MSG_FILL_VALUE, fill_value_bytes),
            (MSG_LAYOUT, layout_bytes),
        ];
        if !pipeline_bytes.is_empty() {
            messages.push((MSG_FILTER_PIPELINE, pipeline_bytes));
        }

        if attrs_need_dense_storage(attrs, self.sizeof_size)? {
            let (heap_addr, btree_addr) = self.write_dense_attribute_storage(attrs)?;
            messages.push((MSG_ATTR_INFO, {
                let mut attr_info = Vec::new();
                encode_attr_info_message_into(
                    &mut attr_info,
                    heap_addr,
                    btree_addr,
                    self.sizeof_addr,
                )?;
                attr_info
            }));
        } else {
            for attr in attrs {
                messages.push((MSG_ATTRIBUTE, {
                    let mut attr_msg = Vec::new();
                    encode_attribute_message_into(
                        &mut attr_msg,
                        attr.name,
                        &attr.dtype,
                        attr.shape,
                        attr.data,
                        self.sizeof_size,
                    )?;
                    attr_msg
                }));
            }
        }

        let msg_refs: Vec<(u16, &[u8])> =
            messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
        let oh_addr = self.write_dataset_object_header(&msg_refs)?;

        self.links
            .push((parent.to_string(), spec.name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Chunked dataset from explicitly supplied full chunks.
    ///
    /// Only the supplied chunks are allocated and indexed. Missing chunks read
    /// as the fill value, matching sparse chunked HDF5 storage.
    pub fn create_chunked_dataset_from_chunks_with_attrs_and_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        chunks: &[ChunkWriteSpec<'_>],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        if chunks.is_empty() {
            return self.create_sparse_chunked_dataset_with_attrs_and_fill(
                parent,
                spec,
                chunk_dims,
                compression_level,
                shuffle,
                fletcher32,
                fill,
                attrs,
            );
        }

        // Validate everything the index and header need before any chunk
        // payload is written.
        self.ensure_child_name_available(parent, spec.name)?;
        validate_unique_attr_names(attrs)?;
        spec.dtype.encode_into(&mut Vec::new())?;
        encode_dataspace_for_spec_into(&mut Vec::new(), spec, self.sizeof_size)?;
        let element_size = usize::try_from(spec.dtype.size())
            .map_err(|_| Error::InvalidFormat("dataset element size exceeds usize".into()))?;
        validate_deflate_level(compression_level)?;
        let chunk_raw_bytes = validate_chunked_dataset_spec(spec, chunk_dims, element_size)?;
        chunk_grid_counts(spec.shape, chunk_dims)?;

        let mut seen = HashSet::with_capacity(chunks.len());
        let mut chunk_entries = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            validate_chunk_write_coords(spec.shape, chunk_dims, chunk.coords)?;
            if chunk.data.len() != chunk_raw_bytes {
                return Err(Error::InvalidFormat(format!(
                    "chunk at {:?} has {} bytes, expected {chunk_raw_bytes}",
                    chunk.coords,
                    chunk.data.len()
                )));
            }
            if !seen.insert(chunk.coords.to_vec()) {
                return Err(Error::InvalidFormat(format!(
                    "duplicate chunk coordinates {:?}",
                    chunk.coords
                )));
            }

            let filtered = encode_chunk_payload(
                chunk.data,
                element_size,
                compression_level,
                shuffle,
                fletcher32,
            )?;
            let compressed_size = u32::try_from(filtered.len())
                .map_err(|_| Error::InvalidFormat("compressed chunk size exceeds u32".into()))?;
            let addr = self.allocator.try_allocate(
                u64::try_from(filtered.len()).map_err(|_| {
                    Error::InvalidFormat("compressed chunk size exceeds u64".into())
                })?,
                1,
            )?;
            self.write_at(addr, &filtered)?;
            chunk_entries.push(ChunkBTreeEntry {
                coords: chunk.coords.to_vec(),
                chunk_size: compressed_size,
                filter_mask: 0,
                child_addr: addr,
            });
        }

        self.finish_chunked_dataset_from_entries(
            parent,
            spec,
            chunk_dims,
            chunk_entries,
            compression_level,
            shuffle,
            fletcher32,
            fill,
            attrs,
            ChunkIndexChoice::Auto,
        )
    }

    /// Append one already-filtered chunk payload (see [`encode_chunk_filters`])
    /// to the file and return its address.
    ///
    /// The payload is written immediately; nothing about it is kept in
    /// memory. Record the address in a [`WrittenChunk`] and pass the chunks to
    /// [`Self::finish_streamed_chunked_dataset`] once all are written.
    pub fn append_raw_chunk(&mut self, filtered: &[u8]) -> Result<u64> {
        u32::try_from(filtered.len())
            .map_err(|_| Error::InvalidFormat("compressed chunk size exceeds u32".into()))?;
        let len = u64::try_from(filtered.len())
            .map_err(|_| Error::InvalidFormat("compressed chunk size exceeds u64".into()))?;
        let addr = self.allocator.try_allocate(len, 1)?;
        self.write_at(addr, filtered)?;
        Ok(addr)
    }

    /// Create a chunked dataset over chunk payloads written earlier with
    /// [`Self::append_raw_chunk`]: writes the chunk index, the object header
    /// and the link. Chunks not listed read as the fill value. The filter
    /// settings must be the ones the payloads were encoded with.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_streamed_chunked_dataset(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        chunks: Vec<WrittenChunk>,
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
        index: ChunkIndexChoice,
    ) -> Result<u64> {
        let index = self.chunk_index_for_bounds(index);
        if chunks.is_empty() && index == ChunkIndexChoice::Auto {
            return self.create_sparse_chunked_dataset_with_attrs_and_fill(
                parent,
                spec,
                chunk_dims,
                compression_level,
                shuffle,
                fletcher32,
                fill,
                attrs,
            );
        }
        let mut seen = HashSet::with_capacity(chunks.len());
        let mut entries = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            validate_chunk_write_coords(spec.shape, chunk_dims, &chunk.coords)?;
            if !seen.insert(chunk.coords.clone()) {
                return Err(Error::InvalidFormat(format!(
                    "duplicate chunk coordinates {:?}",
                    chunk.coords
                )));
            }
            entries.push(ChunkBTreeEntry {
                coords: chunk.coords,
                chunk_size: chunk.size,
                filter_mask: chunk.filter_mask,
                child_addr: chunk.addr,
            });
        }
        self.finish_chunked_dataset_from_entries(
            parent,
            spec,
            chunk_dims,
            entries,
            compression_level,
            shuffle,
            fletcher32,
            fill,
            attrs,
            index,
        )
    }

    /// Write a version-1 B-tree chunk index over `entries` (sorted by
    /// coordinates) and return the root node's address.
    ///
    /// Nodes are built bottom-up, all leaves on level 0, at most
    /// [`BTREE_V1_CHUNK_NODE_ENTRIES`] children per node, every node
    /// allocated at its full `2K` size. Keys are element offsets plus a
    /// trailing zero; a node's last key is the upper bound of its last chunk
    /// (offset + chunk size on every dimension, element size on the trailing
    /// one), as libhdf5 writes it. Sibling addresses are linked on every
    /// level, because HDF5 1.8 walks leaves through them.
    fn write_btree_v1_chunk_index(
        &mut self,
        entries: &[ChunkBTreeEntry],
        chunk_dims: &[u64],
        element_size: u32,
    ) -> Result<u64> {
        // One node record as seen from its parent: first key, upper bound.
        struct NodeRef {
            first: ChunkBTreeEntry,
            upper: Vec<u64>,
        }
        let upper_of = |entry: &ChunkBTreeEntry| -> Result<Vec<u64>> {
            entry
                .coords
                .iter()
                .zip(chunk_dims)
                .map(|(&coord, &dim)| {
                    coord.checked_add(dim).ok_or_else(|| {
                        Error::InvalidFormat("chunk B-tree upper key overflow".into())
                    })
                })
                .collect()
        };
        let ndims = chunk_dims.len();
        let sizeof_addr = usize::from(self.sizeof_addr);
        let key_size = 8 + 8 * (ndims + 1);
        let node_size = 8
            + 2 * sizeof_addr
            + (BTREE_V1_CHUNK_NODE_ENTRIES + 1) * key_size
            + BTREE_V1_CHUNK_NODE_ENTRIES * sizeof_addr;

        let mut children: Vec<NodeRef> = entries
            .iter()
            .map(|entry| {
                Ok(NodeRef {
                    first: entry.clone(),
                    upper: upper_of(entry)?,
                })
            })
            .collect::<Result<_>>()?;
        let mut level: u8 = 0;
        let mut buf = Vec::with_capacity(node_size);
        loop {
            let node_count = children.len().div_ceil(BTREE_V1_CHUNK_NODE_ENTRIES).max(1);
            let base = children.len() / node_count;
            let extra = children.len() % node_count;
            let addrs: Vec<u64> = (0..node_count)
                .map(|_| self.allocator.try_allocate(node_size as u64, 8))
                .collect::<Result<_>>()?;
            let mut parents = Vec::with_capacity(node_count);
            let mut start = 0;
            for (node, &addr) in addrs.iter().enumerate() {
                let end = start + base + usize::from(node < extra);
                let members = &children[start..end];
                buf.clear();
                buf.extend_from_slice(b"TREE");
                buf.push(1); // node type: raw data chunks
                buf.push(level);
                buf.extend_from_slice(&(members.len() as u16).to_le_bytes());
                let left = if node == 0 {
                    UNDEF_ADDR
                } else {
                    addrs[node - 1]
                };
                let right = addrs.get(node + 1).copied().unwrap_or(UNDEF_ADDR);
                append_encoded_addr(&mut buf, left, self.sizeof_addr)?;
                append_encoded_addr(&mut buf, right, self.sizeof_addr)?;
                for member in members {
                    buf.extend_from_slice(&member.first.chunk_size.to_le_bytes());
                    buf.extend_from_slice(&member.first.filter_mask.to_le_bytes());
                    for &coord in &member.first.coords {
                        buf.extend_from_slice(&coord.to_le_bytes());
                    }
                    buf.extend_from_slice(&0u64.to_le_bytes());
                    append_encoded_addr(&mut buf, member.first.child_addr, self.sizeof_addr)?;
                }
                let last = members.last().ok_or_else(|| {
                    Error::InvalidFormat("cannot write an empty chunk B-tree node".into())
                })?;
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                for &coord in &last.upper {
                    buf.extend_from_slice(&coord.to_le_bytes());
                }
                buf.extend_from_slice(&u64::from(element_size).to_le_bytes());
                debug_assert!(buf.len() <= node_size);
                buf.resize(node_size, 0);
                self.write_at(addr, &buf)?;
                parents.push(NodeRef {
                    first: ChunkBTreeEntry {
                        child_addr: addr,
                        ..members[0].first.clone()
                    },
                    upper: last.upper.clone(),
                });
                start = end;
            }
            if parents.len() == 1 {
                return Ok(addrs[0]);
            }
            children = parents;
            level = level
                .checked_add(1)
                .ok_or_else(|| Error::InvalidFormat("chunk B-tree too deep".into()))?;
        }
    }

    /// Write the chunk index, the dataset object header and the parent link
    /// for a chunked dataset whose chunk payloads are already in the file.
    #[allow(clippy::too_many_arguments)]
    fn finish_chunked_dataset_from_entries(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        mut chunk_entries: Vec<ChunkBTreeEntry>,
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
        index: ChunkIndexChoice,
    ) -> Result<u64> {
        let index = self.chunk_index_for_bounds(index);
        self.ensure_child_name_available(parent, spec.name)?;
        validate_unique_attr_names(attrs)?;
        let mut dtype_bytes = Vec::new();
        spec.dtype.encode_into(&mut dtype_bytes)?;
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec, self.sizeof_size)?;
        let element_size = usize::try_from(spec.dtype.size())
            .map_err(|_| Error::InvalidFormat("dataset element size exceeds usize".into()))?;
        validate_deflate_level(compression_level)?;
        let chunk_raw_bytes = validate_chunked_dataset_spec(spec, chunk_dims, element_size)?;
        let (n_chunks_per_dim, _) = chunk_grid_counts(spec.shape, chunk_dims)?;

        chunk_entries.sort_by(|left, right| left.coords.cmp(&right.coords));

        let element_size_u32 = u32::try_from(element_size)
            .map_err(|_| Error::InvalidFormat("chunk element size exceeds u32".into()))?;

        let mut layout_bytes = Vec::new();
        let has_filters = compression_level.is_some() || shuffle || fletcher32;
        let chunk_index_type = h5d_chunk_idx_type_for_writer(
            spec.shape,
            spec.max_shape,
            chunk_dims,
            has_filters,
            fill.is_some_and(|fill| fill.alloc_time == 1),
        )?;
        if index != ChunkIndexChoice::BTreeV1 && chunk_index_type == WriterChunkIndexType::Implicit
        {
            // Chunks written ahead of the index cannot be placed in the
            // implicit index's single block.
            return Err(Error::InvalidFormat(
                "streamed chunks cannot use the implicit chunk index (early allocation without \
                 filters); use incremental allocation or a v1 B-tree index"
                    .into(),
            ));
        }

        if index == ChunkIndexChoice::BTreeV1 {
            // No chunks yet: like libhdf5 with late allocation, the index
            // address stays undefined until the first chunk is written.
            let btree_addr = if chunk_entries.is_empty() {
                UNDEF_ADDR
            } else {
                self.write_btree_v1_chunk_index(&chunk_entries, chunk_dims, element_size_u32)?
            };
            encode_btree_v1_chunk_layout_v3_into(
                &mut layout_bytes,
                btree_addr,
                chunk_dims,
                element_size_u32,
                self.sizeof_addr,
            )?;
        } else if chunk_index_type != WriterChunkIndexType::BTreeV2 {
            // Each chunk's slot in the index: its row-major index in the
            // maximum-dimension grid for a fixed array, with the unlimited
            // dimension moved first for an extensible array (see
            // `chunk_slot_order`). Only written chunks are held, so a huge,
            // sparse grid costs memory for its chunks alone.
            let max_shape = spec.max_shape.unwrap_or(spec.shape);
            let grid = crate::format::chunk_grid::ChunkGrid::new(max_shape, chunk_dims)?;
            let mut sparse_slots = chunk_entries
                .iter()
                .map(|entry| {
                    // Chunks must lie inside the current extent.
                    chunk_linear_index_from_coords(&n_chunks_per_dim, chunk_dims, &entry.coords)?;
                    Ok((grid.index(&entry.coords)?, entry.clone()))
                })
                .collect::<Result<Vec<_>>>()?;
            sparse_slots.sort_by_key(|(slot, _)| *slot);
            if sparse_slots.windows(2).any(|pair| pair[0].0 == pair[1].0) {
                return Err(Error::InvalidFormat("chunk written twice".into()));
            }
            let slot_count = match chunk_index_type {
                WriterChunkIndexType::ExtensibleArray => {
                    sparse_slots.last().map_or(0, |(slot, _)| slot + 1)
                }
                _ => usize::try_from(
                    max_shape
                        .iter()
                        .zip(chunk_dims)
                        .try_fold(1u64, |acc, (&dim, &chunk)| {
                            acc.checked_mul(dim.div_ceil(chunk))
                        })
                        .ok_or_else(|| Error::InvalidFormat("chunk grid size overflows".into()))?,
                )
                .map_err(|_| Error::InvalidFormat("chunk grid size exceeds usize".into()))?,
            };
            let linear_entries = ChunkIndexEntries::SparseSlots {
                slots: &sparse_slots,
                len: slot_count,
            };

            if chunk_index_type == WriterChunkIndexType::SingleChunk {
                let (child_addr, chunk_size, filter_mask) =
                    linear_entries.entry_at(0).map_err(|_| {
                        Error::InvalidFormat("single-chunk dataset is missing chunk entry".into())
                    })?;
                if child_addr == UNDEF_ADDR {
                    return Err(Error::InvalidFormat(
                        "single-chunk explicit dataset is missing its only chunk".into(),
                    ));
                }
                encode_single_chunk_layout_v4_into(
                    &mut layout_bytes,
                    child_addr,
                    chunk_dims,
                    element_size_u32,
                    has_filters.then_some(u64::from(chunk_size)),
                    filter_mask,
                    self.sizeof_addr,
                    self.sizeof_size,
                )?;
            } else if chunk_index_type == WriterChunkIndexType::FixedArray {
                let fixed_array_addr = self.write_fixed_array_chunk_index(
                    &linear_entries,
                    FIXED_ARRAY_CHUNK_PAGE_BITS,
                    has_filters,
                    chunk_raw_bytes,
                )?;
                encode_fixed_array_chunk_layout_v4_into(
                    &mut layout_bytes,
                    fixed_array_addr,
                    chunk_dims,
                    element_size_u32,
                    FIXED_ARRAY_CHUNK_PAGE_BITS,
                    self.sizeof_addr,
                )?;
            } else {
                debug_assert_eq!(chunk_index_type, WriterChunkIndexType::ExtensibleArray);
                let extensible_array_addr = self.write_extensible_array_chunk_index(
                    &linear_entries,
                    has_filters,
                    chunk_raw_bytes,
                )?;
                encode_extensible_array_default_layout_v4_into(
                    &mut layout_bytes,
                    extensible_array_addr,
                    chunk_dims,
                    element_size_u32,
                    self.sizeof_addr,
                )?;
            }
        } else {
            let btree_addr = self.write_btree_v2_chunk_index(
                &chunk_entries,
                chunk_dims,
                has_filters,
                chunk_raw_bytes,
            )?;
            encode_btree_v2_chunk_layout_v4_into(
                &mut layout_bytes,
                btree_addr,
                chunk_dims,
                element_size_u32,
                BTREE_V2_CHUNK_NODE_SIZE,
                BTREE_V2_CHUNK_SPLIT_PERCENT,
                BTREE_V2_CHUNK_MERGE_PERCENT,
                self.sizeof_addr,
            )?;
        }

        let mut pipeline_bytes = Vec::new();
        encode_filter_pipeline_into(
            &mut pipeline_bytes,
            compression_level,
            shuffle,
            fletcher32,
            element_size,
        )?;

        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            fill,
            ALLOC_TIME_INCR,
            spec.dtype.contains_vlen(),
        )?;

        let mut messages: Vec<(u16, Vec<u8>)> = vec![
            (MSG_DATASPACE, ds_bytes),
            (MSG_DATATYPE, dtype_bytes),
            (MSG_FILL_VALUE, fill_value_bytes),
            (MSG_LAYOUT, layout_bytes),
        ];
        if !pipeline_bytes.is_empty() {
            messages.push((MSG_FILTER_PIPELINE, pipeline_bytes));
        }

        if attrs_need_dense_storage(attrs, self.sizeof_size)? {
            let (heap_addr, btree_addr) = self.write_dense_attribute_storage(attrs)?;
            messages.push((MSG_ATTR_INFO, {
                let mut attr_info = Vec::new();
                encode_attr_info_message_into(
                    &mut attr_info,
                    heap_addr,
                    btree_addr,
                    self.sizeof_addr,
                )?;
                attr_info
            }));
        } else {
            for attr in attrs {
                messages.push((MSG_ATTRIBUTE, {
                    let mut attr_msg = Vec::new();
                    encode_attribute_message_into(
                        &mut attr_msg,
                        attr.name,
                        &attr.dtype,
                        attr.shape,
                        attr.data,
                        self.sizeof_size,
                    )?;
                    attr_msg
                }));
            }
        }

        let msg_refs: Vec<(u16, &[u8])> =
            messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
        let oh_addr = self.write_dataset_object_header(&msg_refs)?;

        self.links
            .push((parent.to_string(), spec.name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Create a chunked dataset with no allocated chunks.
    ///
    /// The chunk index address is left undefined so readers materialize the
    /// dataset from its fill value. This mirrors the sparse chunked layout
    /// libhdf5 writes before any chunks are allocated.
    pub fn create_sparse_chunked_dataset_with_attrs_and_fill(
        &mut self,
        parent: &str,
        spec: &DatasetSpec,
        chunk_dims: &[u64],
        compression_level: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
        fill: Option<FillValueSpec<'_>>,
        attrs: &[AttrSpec],
    ) -> Result<u64> {
        self.ensure_child_name_available(parent, spec.name)?;
        validate_unique_attr_names(attrs)?;
        let mut dtype_bytes = Vec::new();
        spec.dtype.encode_into(&mut dtype_bytes)?;
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec, self.sizeof_size)?;
        let element_size = usize::try_from(spec.dtype.size())
            .map_err(|_| Error::InvalidFormat("dataset element size exceeds usize".into()))?;
        validate_deflate_level(compression_level)?;
        validate_chunked_dataset_spec(spec, chunk_dims, element_size)?;
        chunk_grid_counts(spec.shape, chunk_dims)?;

        let element_size_u32 = u32::try_from(element_size)
            .map_err(|_| Error::InvalidFormat("chunk element size exceeds u32".into()))?;
        let mut layout_bytes = Vec::new();
        self.ensure_chunked_layout_allowed()?;
        let has_filters = compression_level.is_some() || shuffle || fletcher32;
        let chunk_index_type = h5d_chunk_idx_type_for_writer(
            spec.shape,
            spec.max_shape,
            chunk_dims,
            has_filters,
            fill.is_some_and(|fill| fill.alloc_time == 1),
        )?;
        match chunk_index_type {
            WriterChunkIndexType::Implicit => {
                let chunk_elements = chunk_dims
                    .iter()
                    .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
                    .ok_or_else(|| Error::InvalidFormat("chunk size overflow".into()))?;
                let chunk_bytes = usize_from_u64_writer(
                    chunk_elements
                        .checked_mul(u64::from(element_size_u32))
                        .ok_or_else(|| Error::InvalidFormat("chunk size overflow".into()))?,
                    "chunk size",
                )?;
                let fill_bytes = fill
                    .filter(|fill| matches!(fill.fill_time, 0 | 2))
                    .and_then(|fill| fill.value);
                if fill_bytes.is_some_and(|value| value.len() != element_size_u32 as usize) {
                    return Err(Error::InvalidFormat(
                        "fill value size does not match dataset element size".into(),
                    ));
                }
                let base = self.allocate_implicit_chunk_block(
                    spec.max_shape.unwrap_or(spec.shape),
                    chunk_dims,
                    chunk_bytes,
                    fill_bytes,
                )?;
                encode_implicit_chunk_layout_v4_into(
                    &mut layout_bytes,
                    base,
                    chunk_dims,
                    element_size_u32,
                    self.sizeof_addr,
                )?;
            }
            WriterChunkIndexType::SingleChunk => {
                encode_single_chunk_layout_v4_into(
                    &mut layout_bytes,
                    UNDEF_ADDR,
                    chunk_dims,
                    element_size_u32,
                    None,
                    0,
                    self.sizeof_addr,
                    self.sizeof_size,
                )?;
            }
            WriterChunkIndexType::FixedArray => {
                encode_fixed_array_chunk_layout_v4_into(
                    &mut layout_bytes,
                    UNDEF_ADDR,
                    chunk_dims,
                    element_size_u32,
                    FIXED_ARRAY_CHUNK_PAGE_BITS,
                    self.sizeof_addr,
                )?;
            }
            WriterChunkIndexType::ExtensibleArray => {
                encode_extensible_array_default_layout_v4_into(
                    &mut layout_bytes,
                    UNDEF_ADDR,
                    chunk_dims,
                    element_size_u32,
                    self.sizeof_addr,
                )?;
            }
            WriterChunkIndexType::BTreeV2 => {
                encode_btree_v2_chunk_layout_v4_into(
                    &mut layout_bytes,
                    UNDEF_ADDR,
                    chunk_dims,
                    element_size_u32,
                    BTREE_V2_CHUNK_NODE_SIZE,
                    BTREE_V2_CHUNK_SPLIT_PERCENT,
                    BTREE_V2_CHUNK_MERGE_PERCENT,
                    self.sizeof_addr,
                )?;
            }
        }

        let mut pipeline_bytes = Vec::new();
        encode_filter_pipeline_into(
            &mut pipeline_bytes,
            compression_level,
            shuffle,
            fletcher32,
            element_size,
        )?;

        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(
            &mut fill_value_bytes,
            fill,
            ALLOC_TIME_INCR,
            spec.dtype.contains_vlen(),
        )?;

        let mut messages: Vec<(u16, Vec<u8>)> = vec![
            (MSG_DATASPACE, ds_bytes),
            (MSG_DATATYPE, dtype_bytes),
            (MSG_FILL_VALUE, fill_value_bytes),
            (MSG_LAYOUT, layout_bytes),
        ];
        if !pipeline_bytes.is_empty() {
            messages.push((MSG_FILTER_PIPELINE, pipeline_bytes));
        }

        if attrs_need_dense_storage(attrs, self.sizeof_size)? {
            let (heap_addr, btree_addr) = self.write_dense_attribute_storage(attrs)?;
            messages.push((MSG_ATTR_INFO, {
                let mut attr_info = Vec::new();
                encode_attr_info_message_into(
                    &mut attr_info,
                    heap_addr,
                    btree_addr,
                    self.sizeof_addr,
                )?;
                attr_info
            }));
        } else {
            for attr in attrs {
                messages.push((MSG_ATTRIBUTE, {
                    let mut attr_msg = Vec::new();
                    encode_attribute_message_into(
                        &mut attr_msg,
                        attr.name,
                        &attr.dtype,
                        attr.shape,
                        attr.data,
                        self.sizeof_size,
                    )?;
                    attr_msg
                }));
            }
        }

        let msg_refs: Vec<(u16, &[u8])> =
            messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
        let oh_addr = self.write_dataset_object_header(&msg_refs)?;

        self.links
            .push((parent.to_string(), spec.name.to_string(), oh_addr));

        Ok(oh_addr)
    }

    /// Extract chunk data from a flat array.
    fn extract_chunk(
        &self,
        data: &[u8],
        chunk_start: &[u64],
        plan: &ChunkExtractionPlan,
        scratch: &mut ChunkExtractionScratch,
        out: &mut [u8],
    ) -> Result<()> {
        plan.copy_into(data, chunk_start, out, scratch)
    }

    /// Write a v4 v2-B-tree chunk index for explicitly materialized chunks.
    fn write_btree_v2_chunk_index(
        &mut self,
        entries: &[ChunkBTreeEntry],
        chunk_dims: &[u64],
        filtered: bool,
        unfiltered_chunk_bytes: usize,
    ) -> Result<u64> {
        if entries.is_empty() {
            // libhdf5 creates the index with the first chunk; until then the
            // layout's index address is undefined.
            return Ok(UNDEF_ADDR);
        }
        let chunk_size_len = if filtered {
            filtered_chunk_size_len_v4(unfiltered_chunk_bytes)
        } else {
            0
        };
        let sizeof_addr = usize::from(self.sizeof_addr);
        let tree_type = if filtered { 11 } else { 10 };
        let mut records = Vec::with_capacity(entries.len());
        for entry in entries {
            records.push(Self::encode_btree_v2_chunk_record(
                entry,
                chunk_dims,
                filtered,
                chunk_size_len,
                sizeof_addr,
            )?);
        }
        self.write_dense_name_btree(tree_type, &records)
    }

    fn encode_btree_v2_chunk_record(
        entry: &ChunkBTreeEntry,
        chunk_dims: &[u64],
        filtered: bool,
        chunk_size_len: usize,
        sizeof_addr: usize,
    ) -> Result<Vec<u8>> {
        if entry.coords.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(
                "chunk coordinate rank does not match chunk dimensions".into(),
            ));
        }
        let coord_bytes = chunk_dims
            .len()
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree chunk record size overflow".into()))?;
        let filtered_bytes = if filtered {
            chunk_size_len.checked_add(4).ok_or_else(|| {
                Error::InvalidFormat("v2 B-tree chunk record size overflow".into())
            })?
        } else {
            0
        };
        let record_size = checked_usize_sum_writer(
            &[sizeof_addr, filtered_bytes, coord_bytes],
            "v2 B-tree chunk record size",
        )?;
        if u16::try_from(record_size).is_err() {
            return Err(Error::InvalidFormat(
                "v2 B-tree chunk record size exceeds u16".into(),
            ));
        }

        let mut record = Vec::with_capacity(record_size);
        append_encoded_addr(&mut record, entry.child_addr, sizeof_addr as u8)?;
        if filtered {
            append_encoded_uint(
                &mut record,
                u64::from(entry.chunk_size),
                chunk_size_len,
                "v2 B-tree filtered chunk size",
            )?;
            record.extend_from_slice(&entry.filter_mask.to_le_bytes());
        }
        for (&coord, &chunk_dim) in entry.coords.iter().zip(chunk_dims) {
            if chunk_dim == 0 {
                return Err(Error::InvalidFormat("chunk dimension is zero".into()));
            }
            if coord % chunk_dim != 0 {
                return Err(Error::InvalidFormat(
                    "chunk coordinate is not aligned to chunk dimension".into(),
                ));
            }
            record.extend_from_slice(&(coord / chunk_dim).to_le_bytes());
        }
        Ok(record)
    }

    /// Write a v4 fixed-array chunk index for a full chunk grid.
    /// Allocate the contiguous chunk block of an implicit chunk index, one
    /// unfiltered chunk per chunk of the maximum extent, and write the fill
    /// value (zero when none is set) into all of it, as early allocation does
    /// (H5D__chunk_allocate, H5Dchunk.c).
    /// The chunk's place in an implicit index's block, or new file space.
    fn chunk_slot_or_allocate(
        allocator: &mut FileAllocator,
        slot: Option<u64>,
        size: u64,
        align: u64,
    ) -> Result<u64> {
        match slot {
            Some(addr) => Ok(addr),
            None => allocator.try_allocate(size, align),
        }
    }

    fn allocate_implicit_chunk_block(
        &mut self,
        max_shape: &[u64],
        chunk_dims: &[u64],
        chunk_bytes: usize,
        fill: Option<&[u8]>,
    ) -> Result<u64> {
        let slots = max_shape
            .iter()
            .zip(chunk_dims)
            .try_fold(1u64, |acc, (&m, &c)| {
                (c != 0)
                    .then(|| m.div_ceil(c))
                    .and_then(|n| acc.checked_mul(n))
            })
            .ok_or_else(|| Error::InvalidFormat("implicit chunk slot count overflow".into()))?;
        let total = slots
            .checked_mul(u64_from_usize_writer(chunk_bytes, "chunk size")?)
            .ok_or_else(|| Error::InvalidFormat("implicit chunk block size overflow".into()))?;
        let addr = self.allocator.try_allocate(total, 1)?;
        let element = fill.map_or(1, <[u8]>::len).max(1);
        // At least one element per write, or elements over 64 KiB would make
        // an empty block and the loop below would never advance.
        let mut block = vec![0u8; ((1 << 16) / element).max(1) * element];
        fill_chunk_padding(&mut block, fill);
        let mut written = 0u64;
        while written < total {
            let step = (total - written).min(block.len() as u64) as usize;
            self.write_at(addr + written, &block[..step])?;
            written += step as u64;
        }
        Ok(addr)
    }

    fn write_fixed_array_chunk_index(
        &mut self,
        entries: &ChunkIndexEntries<'_>,
        page_bits: u8,
        filtered: bool,
        unfiltered_chunk_bytes: usize,
    ) -> Result<u64> {
        let sa = usize::from(self.sizeof_addr);
        let ss = usize::from(self.sizeof_size);
        if page_bits == 0 {
            return Err(Error::InvalidFormat(
                "fixed-array chunk page bits must be positive".into(),
            ));
        }
        let page_elements = 1usize.checked_shl(u32::from(page_bits)).ok_or_else(|| {
            Error::InvalidFormat("fixed-array page element count overflow".into())
        })?;
        if u8::try_from(sa).is_err() {
            return Err(Error::InvalidFormat(
                "fixed-array address width exceeds raw element size field".into(),
            ));
        }
        let chunk_size_len = if filtered {
            filtered_chunk_size_len_v4(unfiltered_chunk_bytes)
        } else {
            0
        };
        let raw_element_size = if filtered {
            checked_usize_sum_writer(
                &[sa, chunk_size_len, 4],
                "fixed-array chunk raw element size",
            )?
        } else {
            sa
        };
        let class_id = if filtered { 1 } else { 0 };
        let raw_element_size_u8 = u8::try_from(raw_element_size)
            .map_err(|_| Error::InvalidFormat("fixed-array raw element size exceeds u8".into()))?;

        let header_len =
            checked_usize_sum_writer(&[4, 1, 1, 1, 1, ss, sa, 4], "fixed-array chunk header size")?;
        let prefix_payload_len =
            checked_usize_sum_writer(&[4, 1, 1, sa], "fixed-array chunk data block prefix size")?;
        let entry_count = entries.len();
        let paginated = entry_count > page_elements;
        // Every page but the last holds `page_elements` elements, each page
        // followed by its checksum (H5FA__dblock_alloc).
        let full_page_len = page_elements
            .checked_mul(raw_element_size)
            .and_then(|len| len.checked_add(4))
            .ok_or_else(|| Error::InvalidFormat("fixed-array chunk page size overflow".into()))?;
        let data_block_len = if paginated {
            let page_count = entry_count.div_ceil(page_elements);
            let page_init_len = page_count.div_ceil(8);
            let pages_len = entry_count
                .checked_mul(raw_element_size)
                .and_then(|len| len.checked_add(page_count.checked_mul(4)?))
                .ok_or_else(|| {
                    Error::InvalidFormat("fixed-array chunk page block size overflow".into())
                })?;
            checked_usize_sum_writer(
                &[prefix_payload_len, page_init_len, 4, pages_len],
                "fixed-array chunk data block size",
            )?
        } else {
            let payload_len = entry_count.checked_mul(raw_element_size).ok_or_else(|| {
                Error::InvalidFormat("fixed-array chunk payload size overflow".into())
            })?;
            checked_usize_sum_writer(
                &[prefix_payload_len, payload_len, 4],
                "fixed-array chunk data block size",
            )?
        };

        let header_addr = self.allocator.try_allocate(
            u64_from_usize_writer(header_len, "fixed-array chunk header size")?,
            8,
        )?;
        let data_block_addr = self.allocator.try_allocate(
            u64_from_usize_writer(data_block_len, "fixed-array chunk data block size")?,
            8,
        )?;

        let mut data_block = Vec::new();
        data_block.extend_from_slice(b"FADB");
        data_block.push(0); // version
        data_block.push(class_id);
        append_encoded_addr(&mut data_block, header_addr, self.sizeof_addr)?;
        if paginated {
            // As libhdf5 does, only pages holding a chunk are written and
            // marked in the init bitmap; untouched pages stay unwritten, and
            // each page is built and written on its own, so a large sparse
            // grid costs neither memory nor writes.
            let page_count = entry_count.div_ceil(page_elements);
            let page_init_len = page_count.div_ceil(8);
            let page_init_start = data_block.len();
            // The init bitmap has a bit per page; libhdf5 holds it in
            // memory too, and an array too large for that is refused.
            data_block.try_reserve_exact(page_init_len).map_err(|err| {
                Error::InvalidFormat(format!(
                    "fixed-array page bitmap of {page_init_len} bytes cannot be allocated: {err}"
                ))
            })?;
            data_block.resize(page_init_start + page_init_len, 0);
            let mut set_pages = Vec::new();
            let mut from = 0;
            while let Some(slot) = entries.next_set_slot(from, entry_count)? {
                let page_index = slot / page_elements;
                set_pages.push(page_index);
                data_block[page_init_start + page_index / 8] |= 0x80 >> (page_index % 8);
                from = (page_index + 1).saturating_mul(page_elements);
            }
            let prefix_checksum = checksum_metadata(&data_block);
            data_block.extend_from_slice(&prefix_checksum.to_le_bytes());
            self.write_at(data_block_addr, &data_block)?;

            // Only pages holding a chunk are written; page `p` starts
            // `p` full pages after the prefix.
            let pages_start = u64_from_usize_writer(data_block.len(), "fixed-array prefix")?;
            let mut page = Vec::new();
            for page_index in set_pages {
                let entry_start = page_index * page_elements;
                let entry_end = entry_start.saturating_add(page_elements).min(entry_count);
                page.clear();
                for entry_index in entry_start..entry_end {
                    let (child_addr, chunk_size, filter_mask) = entries.entry_at(entry_index)?;
                    append_encoded_addr(&mut page, child_addr, self.sizeof_addr)?;
                    if filtered {
                        append_encoded_uint(
                            &mut page,
                            u64::from(chunk_size),
                            chunk_size_len,
                            "fixed-array filtered chunk size",
                        )?;
                        page.extend_from_slice(&filter_mask.to_le_bytes());
                    }
                }
                let page_checksum = checksum_metadata(&page);
                page.extend_from_slice(&page_checksum.to_le_bytes());
                let page_offset = u64_from_usize_writer(page_index, "fixed-array page index")?
                    .checked_mul(u64_from_usize_writer(
                        full_page_len,
                        "fixed-array page size",
                    )?)
                    .and_then(|offset| offset.checked_add(pages_start))
                    .ok_or_else(|| {
                        Error::InvalidFormat("fixed-array page offset overflow".into())
                    })?;
                let page_addr = data_block_addr.checked_add(page_offset).ok_or_else(|| {
                    Error::InvalidFormat("fixed-array page address overflow".into())
                })?;
                self.write_at(page_addr, &page)?;
            }
        } else {
            data_block.reserve(data_block_len - data_block.len());
            for entry_index in 0..entry_count {
                let (child_addr, chunk_size, filter_mask) = entries.entry_at(entry_index)?;
                append_encoded_addr(&mut data_block, child_addr, self.sizeof_addr)?;
                if filtered {
                    append_encoded_uint(
                        &mut data_block,
                        u64::from(chunk_size),
                        chunk_size_len,
                        "fixed-array filtered chunk size",
                    )?;
                    data_block.extend_from_slice(&filter_mask.to_le_bytes());
                }
            }
            let data_checksum = checksum_metadata(&data_block);
            data_block.extend_from_slice(&data_checksum.to_le_bytes());
            self.write_at(data_block_addr, &data_block)?;
        }

        let mut header = Vec::with_capacity(header_len);
        header.extend_from_slice(b"FAHD");
        header.push(0); // version
        header.push(class_id);
        header.push(raw_element_size_u8);
        header.push(page_bits);
        append_encoded_size(
            &mut header,
            u64_from_usize_writer(entry_count, "fixed-array chunk element count")?,
            self.sizeof_size,
        )?;
        append_encoded_addr(&mut header, data_block_addr, self.sizeof_addr)?;
        let header_checksum = checksum_metadata(&header);
        header.extend_from_slice(&header_checksum.to_le_bytes());
        self.write_at(header_addr, &header)?;

        Ok(header_addr)
    }

    /// Write a v4 extensible-array chunk index (see
    /// [`encode_extensible_array_chunk_index`]).
    fn write_extensible_array_chunk_index(
        &mut self,
        entries: &ChunkIndexEntries<'_>,
        filtered: bool,
        unfiltered_chunk_bytes: usize,
    ) -> Result<u64> {
        let chunk_size_len = if filtered {
            filtered_chunk_size_len_v4(unfiltered_chunk_bytes)
        } else {
            0
        };
        let (sizeof_addr, sizeof_size) = (self.sizeof_addr, self.sizeof_size);
        encode_extensible_array_chunk_index(
            &mut WriterIndexSink(self),
            sizeof_addr,
            sizeof_size,
            entries,
            filtered,
            chunk_size_len,
        )
    }

    /// Write the fractal-heap and B-tree storage for dense links (mirrors `H5G__dense_create`).
    fn write_dense_link_storage(&mut self, links: &[(String, Vec<u8>)]) -> Result<(u64, u64)> {
        let payloads: Vec<Vec<u8>> = links
            .iter()
            .map(|(_, link_bytes)| link_bytes.clone())
            .collect();
        let (heap_addr, heap_ids) = self.write_managed_fractal_heap(&payloads, 7)?;
        let mut records = Vec::with_capacity(payloads.len());
        for ((name, _), heap_id) in links.iter().zip(heap_ids) {
            let record_len =
                checked_usize_sum_writer(&[4, heap_id.len()], "dense link record size")?;
            let mut record = Vec::with_capacity(record_len);
            let hash = dense_name_hash(name);
            record.extend_from_slice(&hash.to_le_bytes());
            record.extend_from_slice(&heap_id);
            records.push((hash, name.as_str(), record));
        }
        records.sort_unstable_by_key(|(hash, name, _)| (*hash, *name));
        let records: Vec<_> = records.into_iter().map(|(_, _, record)| record).collect();

        let btree_addr = self.write_dense_name_btree(5, &records)?;
        Ok((heap_addr, btree_addr))
    }

    /// Write the fractal-heap and B-tree storage for dense attributes (mirrors `H5A__dense_create`).
    fn write_dense_attribute_storage(&mut self, attrs: &[AttrSpec<'_>]) -> Result<(u64, u64)> {
        validate_unique_attr_names(attrs)?;
        let mut payloads = Vec::with_capacity(attrs.len());
        for attr in attrs {
            let mut attr_bytes = Vec::new();
            encode_attribute_message_into(
                &mut attr_bytes,
                attr.name,
                &attr.dtype,
                attr.shape,
                attr.data,
                self.sizeof_size,
            )?;
            payloads.push(attr_bytes);
        }

        let (heap_addr, heap_ids) = self.write_managed_fractal_heap(&payloads, 8)?;
        let mut records = Vec::with_capacity(payloads.len());
        for (creation_order, (attr, heap_id)) in attrs.iter().zip(heap_ids).enumerate() {
            let record_len =
                checked_usize_sum_writer(&[heap_id.len(), 9], "dense attribute record size")?;
            let mut record = Vec::with_capacity(record_len);
            record.extend_from_slice(&heap_id);
            record.push(0);
            record.extend_from_slice(
                &u32::try_from(creation_order)
                    .map_err(|_| {
                        Error::InvalidFormat("dense attribute creation order exceeds u32".into())
                    })?
                    .to_le_bytes(),
            );
            let hash = dense_name_hash(attr.name);
            record.extend_from_slice(&hash.to_le_bytes());
            records.push((hash, attr.name, record));
        }
        records.sort_unstable_by_key(|(hash, name, _)| (*hash, *name));
        let records: Vec<_> = records.into_iter().map(|(_, _, record)| record).collect();

        let btree_addr = self.write_dense_name_btree(8, &records)?;
        Ok((heap_addr, btree_addr))
    }

    /// Write a minimal managed fractal heap containing the given records.
    fn write_managed_fractal_heap(
        &mut self,
        payloads: &[Vec<u8>],
        min_heap_id_len: u16,
    ) -> Result<(u64, Vec<Vec<u8>>)> {
        let payload_bytes = payloads.iter().try_fold(0usize, |acc, payload| {
            acc.checked_add(payload.len())
                .ok_or_else(|| Error::InvalidFormat("managed heap payload size overflow".into()))
        })?;
        let max_payload_len = payloads.iter().map(Vec::len).max().unwrap_or(0);
        let block_size = managed_heap_root_direct_block_size(payload_bytes)?.max(512);
        if payloads.len() > 1 && block_size > WRITER_MANAGED_HEAP_INDIRECT_THRESHOLD {
            return self.write_managed_fractal_heap_indirect(payloads, min_heap_id_len);
        }
        let max_heap_size_bits = managed_heap_max_size_bits_for_block(block_size)?;
        let offset_bytes = managed_heap_offset_bytes(max_heap_size_bits)?;
        let heap_id_len = dense_heap_id_len_for_payloads(payloads, offset_bytes, min_heap_id_len)?;
        let offset_bytes_u16 = u16::try_from(offset_bytes)
            .map_err(|_| Error::InvalidFormat("managed heap ID offset width exceeds u16".into()))?;
        let length_bytes = usize::from(
            heap_id_len
                .checked_sub(1 + offset_bytes_u16)
                .ok_or_else(|| {
                    Error::InvalidFormat("managed heap ID length is too short".into())
                })?,
        );
        if length_bytes == 0 || length_bytes > 8 {
            return Err(Error::Unsupported(format!(
                "managed heap ID length {heap_id_len} leaves unsupported length byte count {length_bytes}"
            )));
        }
        let heap_header_len = self.minimal_fractal_heap_header_len()?;
        let heap_addr = self.allocator.try_allocate(
            u64_from_usize_writer(heap_header_len, "fractal heap header length")?,
            8,
        )?;
        let direct_addr = self.allocator.try_allocate(
            u64_from_usize_writer(block_size, "fractal heap direct block size")?,
            8,
        )?;

        let mut direct = self.begin_managed_direct_block(heap_addr, 0, block_size, offset_bytes)?;

        let mut heap_ids = Vec::with_capacity(payloads.len());
        for payload in payloads {
            let offset = u64_from_usize_writer(direct.len(), "managed heap object offset")?;
            direct.extend_from_slice(payload);
            let len = u64_from_usize_writer(payload.len(), "dense heap payload length")?;
            let max_len = if length_bytes == 8 {
                u64::MAX
            } else {
                (1u64 << (length_bytes * 8)) - 1
            };
            if len > max_len {
                return Err(Error::Unsupported(format!(
                    "dense heap payload length {len} exceeds {length_bytes}-byte managed heap ID length"
                )));
            }
            let mut heap_id = Vec::with_capacity(usize::from(heap_id_len));
            heap_id.push(0);
            heap_id.extend_from_slice(&offset.to_le_bytes()[..offset_bytes]);
            heap_id.extend_from_slice(&len.to_le_bytes()[..length_bytes]);
            heap_ids.push(heap_id);
        }
        self.finish_managed_direct_block(&mut direct, block_size, offset_bytes)?;
        self.write_at(direct_addr, &direct)?;

        let heap = self.encode_minimal_fractal_heap(
            heap_id_len,
            payloads.len(),
            u64_from_usize_writer(max_payload_len, "managed heap max payload length")?,
            // A root direct block: space = allocated = the block, and the
            // iterator stays at 0 (H5HF__man_dblock_new).
            u64_from_usize_writer(block_size, "fractal heap direct block size")?,
            u64_from_usize_writer(block_size, "fractal heap direct block size")?,
            0,
            u64_from_usize_writer(block_size, "fractal heap start block size")?,
            u64_from_usize_writer(block_size.max(65536), "fractal heap max direct block size")?,
            max_heap_size_bits,
            direct_addr,
            1,
            0,
            None,
            None,
            0,
        )?;
        debug_assert_eq!(heap.len(), heap_header_len);
        self.write_at(heap_addr, &heap)?;
        Ok((heap_addr, heap_ids))
    }

    fn write_managed_fractal_heap_indirect(
        &mut self,
        payloads: &[Vec<u8>],
        min_heap_id_len: u16,
    ) -> Result<(u64, Vec<Vec<u8>>)> {
        let max_payload_len = payloads.iter().map(Vec::len).max().unwrap_or(0);
        let offset_bytes = managed_heap_offset_bytes(WRITER_MANAGED_HEAP_MIN_SIZE_BITS)?;
        let mut block_size =
            managed_heap_indirect_block_size(payloads, self.sizeof_addr, offset_bytes)?;
        let width = usize::from(WRITER_MANAGED_HEAP_TABLE_WIDTH);
        let header_len = managed_heap_direct_block_header_len(self.sizeof_addr, offset_bytes)?;
        let heap_id_len = dense_heap_id_len_for_payloads(payloads, offset_bytes, min_heap_id_len)?;
        let offset_bytes_u16 = u16::try_from(offset_bytes)
            .map_err(|_| Error::InvalidFormat("managed heap ID offset width exceeds u16".into()))?;
        let length_bytes = usize::from(
            heap_id_len
                .checked_sub(1 + offset_bytes_u16)
                .ok_or_else(|| {
                    Error::InvalidFormat("managed heap ID length is too short".into())
                })?,
        );
        if length_bytes == 0 || length_bytes > 8 {
            return Err(Error::Unsupported(format!(
                "managed heap ID length {heap_id_len} leaves unsupported length byte count {length_bytes}"
            )));
        }

        let block_layout = loop {
            let layout =
                Self::layout_managed_indirect_blocks(payloads, block_size, header_len, width)?;
            if layout.len() <= width {
                break layout;
            }
            block_size = block_size.checked_mul(2).ok_or_else(|| {
                Error::InvalidFormat("managed heap indirect direct block size overflow".into())
            })?;
        };

        let heap_span = block_size.checked_mul(width).ok_or_else(|| {
            Error::InvalidFormat("managed heap indirect address space overflow".into())
        })?;
        let max_heap_size_bits = managed_heap_max_size_bits_for_block(heap_span)?;
        // Each direct block covers `block_size` bytes of heap address space,
        // header included (H5HF__man_dblock_new), so block k starts at heap
        // offset k * block_size and objects sit at their byte position in
        // the block image.
        if block_size < header_len {
            return Err(Error::InvalidFormat(
                "managed heap filtered direct block capacity underflow".into(),
            ));
        }
        let filter_pipeline = encode_managed_heap_filter_pipeline()?;
        let heap_header_len =
            self.minimal_fractal_heap_header_len_with_filter(filter_pipeline.len())?;
        let heap_addr = self.allocator.try_allocate(
            u64_from_usize_writer(heap_header_len, "fractal heap header length")?,
            8,
        )?;
        let indirect_len = self.managed_indirect_block_len(1, true)?;
        let indirect_addr = self.allocator.try_allocate(
            u64_from_usize_writer(indirect_len, "fractal heap indirect block length")?,
            8,
        )?;

        let mut child_entries = Vec::with_capacity(width);
        let mut heap_ids = vec![Vec::new(); payloads.len()];
        for (block_index, payload_range) in block_layout.iter().enumerate() {
            let block_start = u64_from_usize_writer(
                block_index.checked_mul(block_size).ok_or_else(|| {
                    Error::InvalidFormat("managed heap indirect block offset overflow".into())
                })?,
                "managed heap indirect block offset",
            )?;
            let mut direct =
                self.begin_managed_direct_block(heap_addr, block_start, block_size, offset_bytes)?;
            for payload_index in payload_range.clone() {
                let payload = &payloads[payload_index];
                let local_offset =
                    u64_from_usize_writer(direct.len(), "managed heap object offset")?;
                direct.extend_from_slice(payload);
                let heap_offset = block_start.checked_add(local_offset).ok_or_else(|| {
                    Error::InvalidFormat("managed heap object offset overflow".into())
                })?;
                let len = u64_from_usize_writer(payload.len(), "dense heap payload length")?;
                let max_len = if length_bytes == 8 {
                    u64::MAX
                } else {
                    (1u64 << (length_bytes * 8)) - 1
                };
                if len > max_len {
                    return Err(Error::Unsupported(format!(
                        "dense heap payload length {len} exceeds {length_bytes}-byte managed heap ID length"
                    )));
                }
                let mut heap_id = Vec::with_capacity(usize::from(heap_id_len));
                heap_id.push(0);
                heap_id.extend_from_slice(&heap_offset.to_le_bytes()[..offset_bytes]);
                heap_id.extend_from_slice(&len.to_le_bytes()[..length_bytes]);
                heap_ids[payload_index] = heap_id;
            }
            self.finish_managed_direct_block(&mut direct, block_size, offset_bytes)?;
            let filtered = encode_filtered_managed_heap_direct_block(&direct)?;
            let block_addr = self.allocator.try_allocate(
                u64_from_usize_writer(filtered.len(), "filtered fractal heap direct block size")?,
                8,
            )?;
            child_entries.push(ManagedHeapIndirectEntry {
                addr: block_addr,
                filtered_size: u64_from_usize_writer(
                    filtered.len(),
                    "filtered fractal heap direct block size",
                )?,
                filter_mask: 0,
            });
            self.write_at(block_addr, &filtered)?;
        }
        child_entries.resize(
            width,
            ManagedHeapIndirectEntry {
                addr: UNDEF_ADDR,
                filtered_size: 0,
                filter_mask: 0,
            },
        );
        let indirect = self.encode_managed_indirect_block(heap_addr, 0, 1, &child_entries, true)?;
        debug_assert_eq!(indirect.len(), indirect_len);
        self.write_at(indirect_addr, &indirect)?;

        let managed_alloc_size = u64_from_usize_writer(
            block_layout.len().checked_mul(block_size).ok_or_else(|| {
                Error::InvalidFormat("fractal heap managed allocated size overflow".into())
            })?,
            "fractal heap managed allocated size",
        )?;
        let heap = self.encode_minimal_fractal_heap(
            heap_id_len,
            payloads.len(),
            u64_from_usize_writer(max_payload_len, "managed heap max payload length")?,
            // The root indirect block (one row) covers width * block_size of
            // heap space; the iterator sits after the last allocated block,
            // so libhdf5 places new blocks there instead of over existing
            // ones (an iterator of 0 made it allocate at offset 0 again).
            u64_from_usize_writer(heap_span, "fractal heap managed space")?,
            managed_alloc_size,
            managed_alloc_size,
            u64_from_usize_writer(block_size, "fractal heap start block size")?,
            // Leave room to grow the doubling table, as libhdf5's dense
            // storage does (64 KiB maximum direct blocks).
            u64_from_usize_writer(block_size.max(65536), "fractal heap max direct block size")?,
            max_heap_size_bits,
            indirect_addr,
            1,
            1,
            Some(&filter_pipeline),
            None,
            0,
        )?;
        debug_assert_eq!(heap.len(), heap_header_len);
        self.write_at(heap_addr, &heap)?;
        Ok((heap_addr, heap_ids))
    }

    fn layout_managed_indirect_blocks(
        payloads: &[Vec<u8>],
        block_size: usize,
        header_len: usize,
        width: usize,
    ) -> Result<Vec<std::ops::Range<usize>>> {
        if block_size <= header_len {
            return Err(Error::InvalidFormat(
                "managed heap direct block cannot hold objects".into(),
            ));
        }
        let mut ranges = Vec::new();
        let mut start = 0usize;
        let mut used = header_len;
        for (idx, payload) in payloads.iter().enumerate() {
            let needed = header_len.checked_add(payload.len()).ok_or_else(|| {
                Error::InvalidFormat("managed heap direct block payload overflow".into())
            })?;
            if needed > block_size {
                return Err(Error::Unsupported(
                    "managed heap payload requires huge-object storage".into(),
                ));
            }
            let next_used = used.checked_add(payload.len()).ok_or_else(|| {
                Error::InvalidFormat("managed heap direct block used size overflow".into())
            })?;
            if idx > start && next_used > block_size {
                ranges.push(start..idx);
                start = idx;
                used = header_len;
            }
            used = used.checked_add(payload.len()).ok_or_else(|| {
                Error::InvalidFormat("managed heap direct block used size overflow".into())
            })?;
        }
        if start < payloads.len() {
            ranges.push(start..payloads.len());
        }
        if ranges.len() > width {
            return Ok(ranges);
        }
        Ok(ranges)
    }

    fn begin_managed_direct_block(
        &self,
        heap_addr: u64,
        block_offset: u64,
        block_size: usize,
        offset_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut direct = Vec::with_capacity(block_size);
        direct.extend_from_slice(b"FHDB");
        direct.push(0);
        append_encoded_addr(&mut direct, heap_addr, self.sizeof_addr)?;
        direct.extend_from_slice(&block_offset.to_le_bytes()[..offset_bytes]);
        direct.extend_from_slice(&0u32.to_le_bytes());
        Ok(direct)
    }

    fn finish_managed_direct_block(
        &self,
        direct: &mut Vec<u8>,
        block_size: usize,
        offset_bytes: usize,
    ) -> Result<()> {
        if direct.len() > block_size {
            return Err(Error::InvalidFormat(
                "fractal heap direct block image exceeds block size".into(),
            ));
        }
        direct.resize(block_size, 0);
        let checksum_pos = managed_heap_direct_block_header_len(self.sizeof_addr, offset_bytes)?
            .checked_sub(4)
            .ok_or_else(|| {
                Error::InvalidFormat("fractal heap direct block checksum offset underflow".into())
            })?;
        let checksum = checksum_metadata(direct);
        checked_window_mut(
            direct,
            checksum_pos,
            4,
            "fractal heap direct block checksum",
        )?
        .copy_from_slice(&checksum.to_le_bytes());
        Ok(())
    }

    fn managed_indirect_block_len(&self, nrows: usize, filtered: bool) -> Result<usize> {
        let direct_entry_extra = if filtered {
            usize::from(self.sizeof_size)
                .checked_add(4)
                .ok_or_else(|| {
                    Error::InvalidFormat("fractal heap filtered entry overflow".into())
                })?
        } else {
            0
        };
        checked_usize_sum_writer(
            &[
                4,
                1,
                usize::from(self.sizeof_addr),
                managed_heap_offset_bytes(WRITER_MANAGED_HEAP_MIN_SIZE_BITS)?,
                nrows
                    .checked_mul(usize::from(WRITER_MANAGED_HEAP_TABLE_WIDTH))
                    .and_then(|entries| {
                        entries.checked_mul(
                            usize::from(self.sizeof_addr)
                                .checked_add(direct_entry_extra)
                                .unwrap_or(usize::MAX),
                        )
                    })
                    .ok_or_else(|| {
                        Error::InvalidFormat("fractal heap indirect block length overflow".into())
                    })?,
                4,
            ],
            "fractal heap indirect block length",
        )
    }

    fn encode_managed_indirect_block(
        &self,
        heap_addr: u64,
        block_offset: u64,
        nrows: usize,
        child_entries: &[ManagedHeapIndirectEntry],
        filtered: bool,
    ) -> Result<Vec<u8>> {
        let width = usize::from(WRITER_MANAGED_HEAP_TABLE_WIDTH);
        let expected = nrows.checked_mul(width).ok_or_else(|| {
            Error::InvalidFormat("fractal heap indirect child count overflow".into())
        })?;
        if child_entries.len() != expected {
            return Err(Error::InvalidFormat(
                "fractal heap indirect child count is inconsistent".into(),
            ));
        }
        let offset_bytes = managed_heap_offset_bytes(WRITER_MANAGED_HEAP_MIN_SIZE_BITS)?;
        let mut block = Vec::with_capacity(self.managed_indirect_block_len(nrows, filtered)?);
        block.extend_from_slice(b"FHIB");
        block.push(0);
        append_encoded_addr(&mut block, heap_addr, self.sizeof_addr)?;
        block.extend_from_slice(&block_offset.to_le_bytes()[..offset_bytes]);
        for entry in child_entries {
            append_encoded_addr(&mut block, entry.addr, self.sizeof_addr)?;
            if filtered {
                append_encoded_size(&mut block, entry.filtered_size, self.sizeof_size)?;
                block.extend_from_slice(&entry.filter_mask.to_le_bytes());
            }
        }
        let checksum = checksum_metadata(&block);
        block.extend_from_slice(&checksum.to_le_bytes());
        Ok(block)
    }

    /// Encoded size of the minimal fractal-heap header used by this writer.
    fn minimal_fractal_heap_header_len(&self) -> Result<usize> {
        self.minimal_fractal_heap_header_len_with_filter(0)
    }

    fn minimal_fractal_heap_header_len_with_filter(
        &self,
        filter_pipeline_len: usize,
    ) -> Result<usize> {
        let sa = usize::from(self.sizeof_addr);
        let ss = usize::from(self.sizeof_size);
        let fixed = 4usize + 1 + 2 + 2 + 1 + 4 + 2 + 2 + 2 + 2 + 4;
        let size_fields = ss
            .checked_mul(12)
            .ok_or_else(|| Error::InvalidFormat("fractal heap header size overflow".into()))?;
        let addr_fields = sa
            .checked_mul(3)
            .ok_or_else(|| Error::InvalidFormat("fractal heap header size overflow".into()))?;
        let filter_fields = if filter_pipeline_len == 0 {
            0
        } else {
            ss.checked_add(4)
                .and_then(|value| value.checked_add(filter_pipeline_len))
                .ok_or_else(|| Error::InvalidFormat("fractal heap header size overflow".into()))?
        };
        fixed
            .checked_add(size_fields)
            .and_then(|value| value.checked_add(addr_fields))
            .and_then(|value| value.checked_add(filter_fields))
            .ok_or_else(|| Error::InvalidFormat("fractal heap header size overflow".into()))
    }

    /// Encode the minimal fractal-heap header for dense storage.
    fn encode_minimal_fractal_heap(
        &self,
        heap_id_len: u16,
        managed_nobjs: usize,
        max_managed_obj_size: u64,
        managed_space: u64,
        managed_alloc_size: u64,
        iter_offset: u64,
        start_block_size: u64,
        max_direct_block_size: u64,
        max_heap_size_bits: u16,
        root_block_addr: u64,
        start_root_rows: u16,
        current_root_rows: u16,
        filter_pipeline_bytes: Option<&[u8]>,
        root_direct_filtered_size: Option<u64>,
        root_direct_filter_mask: u32,
    ) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        let free_space = 0u64;
        let managed_nobjs = u64_from_usize_writer(managed_nobjs, "managed heap object count")?;
        let max_managed_obj_size = u32::try_from(max_managed_obj_size.max(4096)).map_err(|_| {
            Error::Unsupported("managed heap payload exceeds u32 max object size".into())
        })?;

        buf.extend_from_slice(b"FRHP");
        buf.push(0);
        buf.extend_from_slice(&heap_id_len.to_le_bytes());
        let io_filter_len = filter_pipeline_bytes.map_or(Ok(0u16), |bytes| {
            u16::try_from(bytes.len()).map_err(|_| {
                Error::InvalidFormat("fractal heap filter pipeline length exceeds u16".into())
            })
        })?;
        buf.extend_from_slice(&io_filter_len.to_le_bytes());
        buf.push(0x02);
        buf.extend_from_slice(&max_managed_obj_size.to_le_bytes());
        append_encoded_size(&mut buf, 0, self.sizeof_size)?;
        append_encoded_addr(&mut buf, UNDEF_ADDR, self.sizeof_addr)?;
        append_encoded_size(&mut buf, free_space, self.sizeof_size)?;
        append_encoded_addr(&mut buf, UNDEF_ADDR, self.sizeof_addr)?;
        // man_size, man_alloc_size, man_iter_off (H5HF__hdr_serialize).
        append_encoded_size(&mut buf, managed_space, self.sizeof_size)?;
        append_encoded_size(&mut buf, managed_alloc_size, self.sizeof_size)?;
        append_encoded_size(&mut buf, iter_offset, self.sizeof_size)?;
        append_encoded_size(&mut buf, managed_nobjs, self.sizeof_size)?;
        append_encoded_size(&mut buf, 0, self.sizeof_size)?;
        append_encoded_size(&mut buf, 0, self.sizeof_size)?;
        append_encoded_size(&mut buf, 0, self.sizeof_size)?;
        append_encoded_size(&mut buf, 0, self.sizeof_size)?;
        buf.extend_from_slice(&4u16.to_le_bytes());
        append_encoded_size(&mut buf, start_block_size, self.sizeof_size)?;
        append_encoded_size(&mut buf, max_direct_block_size, self.sizeof_size)?;
        buf.extend_from_slice(&max_heap_size_bits.to_le_bytes());
        buf.extend_from_slice(&start_root_rows.to_le_bytes());
        append_encoded_addr(&mut buf, root_block_addr, self.sizeof_addr)?;
        buf.extend_from_slice(&current_root_rows.to_le_bytes());
        if let Some(pipeline) = filter_pipeline_bytes {
            append_encoded_size(
                &mut buf,
                root_direct_filtered_size.unwrap_or(0),
                self.sizeof_size,
            )?;
            buf.extend_from_slice(&root_direct_filter_mask.to_le_bytes());
            buf.extend_from_slice(pipeline);
        }
        let checksum = checksum_metadata(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        Ok(buf)
    }

    /// Write a v2 B-tree for dense links/attributes or chunk-index records.
    fn write_dense_name_btree(&mut self, tree_type: u8, records: &[Vec<u8>]) -> Result<u64> {
        const DENSE_BTREE_NODE_SIZE: usize = 512;

        let record_size = records
            .first()
            .map(|record| record.len())
            .ok_or_else(|| Error::InvalidFormat("cannot write empty dense name B-tree".into()))?;
        if records.iter().any(|record| record.len() != record_size) {
            return Err(Error::InvalidFormat(
                "dense name B-tree records have inconsistent sizes".into(),
            ));
        }

        let level_info = dense_btree_level_info(
            DENSE_BTREE_NODE_SIZE,
            record_size,
            records.len(),
            self.sizeof_addr,
        )?;
        let leaf_max_records = level_info[0].max_nrecords;
        let (root_addr, root_nrecords, depth, node_size) = if records.len() <= leaf_max_records {
            (
                self.write_dense_btree_leaf_node(tree_type, records, DENSE_BTREE_NODE_SIZE)?,
                records.len(),
                0u16,
                DENSE_BTREE_NODE_SIZE,
            )
        } else {
            let depth = u16::try_from(level_info.len() - 1)
                .map_err(|_| Error::Unsupported("dense name B-tree depth exceeds u16".into()))?;
            let root = self.write_dense_btree_subtree(
                tree_type,
                records,
                record_size,
                DENSE_BTREE_NODE_SIZE,
                &level_info,
                usize::from(depth),
            )?;
            (root.addr, root.node_nrecords, depth, DENSE_BTREE_NODE_SIZE)
        };

        let mut header = Vec::new();
        header.extend_from_slice(b"BTHD");
        header.push(0);
        header.push(tree_type);
        header.extend_from_slice(
            &u32::try_from(node_size)
                .map_err(|_| Error::InvalidFormat("dense B-tree node size exceeds u32".into()))?
                .to_le_bytes(),
        );
        header.extend_from_slice(
            &u16::try_from(record_size)
                .map_err(|_| Error::InvalidFormat("dense B-tree record size exceeds u16".into()))?
                .to_le_bytes(),
        );
        header.extend_from_slice(&depth.to_le_bytes());
        header.push(100);
        header.push(40);
        append_encoded_addr(&mut header, root_addr, self.sizeof_addr)?;
        header.extend_from_slice(
            &u16::try_from(root_nrecords)
                .map_err(|_| Error::InvalidFormat("dense B-tree record count exceeds u16".into()))?
                .to_le_bytes(),
        );
        let record_count = u64_from_usize_writer(records.len(), "dense B-tree record count")?;
        append_encoded_size(&mut header, record_count, self.sizeof_size)?;
        let checksum = checksum_metadata(&header);
        header.extend_from_slice(&checksum.to_le_bytes());
        let header_addr = self.allocator.try_allocate(
            u64_from_usize_writer(header.len(), "dense B-tree header size")?,
            8,
        )?;
        self.write_at(header_addr, &header)?;
        Ok(header_addr)
    }

    fn write_dense_btree_subtree(
        &mut self,
        tree_type: u8,
        records: &[Vec<u8>],
        record_size: usize,
        node_size: usize,
        level_info: &[DenseBtreeLevelInfo],
        depth: usize,
    ) -> Result<DenseBtreeChild> {
        if depth == 0 {
            let max_records = level_info
                .first()
                .ok_or_else(|| Error::InvalidFormat("dense B-tree level info is empty".into()))?
                .max_nrecords;
            if records.len() > max_records {
                return Err(Error::InvalidFormat(
                    "dense B-tree leaf receives too many records".into(),
                ));
            }
            let addr = self.write_dense_btree_leaf_node(tree_type, records, node_size)?;
            return Ok(DenseBtreeChild {
                addr,
                node_nrecords: records.len(),
                total_records: u64_from_usize_writer(records.len(), "dense B-tree leaf records")?,
            });
        }

        let level = level_info.get(depth).ok_or_else(|| {
            Error::InvalidFormat("dense B-tree subtree depth is out of range".into())
        })?;
        let child_level = level_info.get(depth - 1).ok_or_else(|| {
            Error::InvalidFormat("dense B-tree child depth is out of range".into())
        })?;
        let total_records = u64_from_usize_writer(records.len(), "dense B-tree subtree records")?;
        if total_records > level.cumulative_max_records {
            return Err(Error::InvalidFormat(
                "dense B-tree subtree receives too many records".into(),
            ));
        }

        let mut child_addrs = Vec::new();
        let mut child_nrecords = Vec::new();
        let mut child_total_records = Vec::new();
        let mut root_records: Vec<&[u8]> = Vec::new();
        // Spread records evenly: k = ceil((n + 1) / (cap + 1)) children
        // with k - 1 separators between them. Filling children greedily left
        // a lone trailing record as a separator with no right child (an
        // invalid node) or a nearly empty last leaf, which libhdf5 then
        // fails to merge when deleting.
        let child_capacity = usize::try_from(child_level.cumulative_max_records).map_err(|_| {
            Error::InvalidFormat("dense B-tree child capacity exceeds usize".into())
        })?;
        let child_count = records
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_add(child_capacity))
            .map(|n| n / (child_capacity + 1))
            .ok_or_else(|| Error::InvalidFormat("dense B-tree child count overflow".into()))?
            .max(1);
        let child_records_total = records.len() + 1 - child_count;
        let base = child_records_total / child_count;
        let extra = child_records_total % child_count;
        let mut start = 0usize;
        for child_index in 0..child_count {
            let child_len = base + usize::from(child_index < extra);
            let child_end = start
                .checked_add(child_len)
                .ok_or_else(|| Error::InvalidFormat("dense B-tree child range overflow".into()))?;
            let child = self.write_dense_btree_subtree(
                tree_type,
                &records[start..child_end],
                record_size,
                node_size,
                level_info,
                depth - 1,
            )?;
            child_addrs.push(child.addr);
            child_nrecords.push(child.node_nrecords);
            child_total_records.push(child.total_records);
            start = child_end;
            if child_index + 1 < child_count {
                root_records.push(records[start].as_slice());
                start += 1;
            }
        }
        debug_assert_eq!(start, records.len());

        let root_nrecords = root_records.len();
        if root_nrecords > level.max_nrecords {
            return Err(Error::Unsupported(
                "dense name B-tree node has too many separator records".into(),
            ));
        }
        let addr = self.write_dense_btree_internal_node(
            tree_type,
            record_size,
            level_info[0].max_nrecords,
            child_level.cumulative_max_record_size,
            node_size,
            &root_records,
            &child_addrs,
            &child_nrecords,
            &child_total_records,
        )?;
        Ok(DenseBtreeChild {
            addr,
            node_nrecords: root_nrecords,
            total_records,
        })
    }

    fn write_dense_btree_leaf_node(
        &mut self,
        tree_type: u8,
        records: &[Vec<u8>],
        node_size: usize,
    ) -> Result<u64> {
        let record_bytes = records.iter().try_fold(0usize, |acc, record| {
            acc.checked_add(record.len())
                .ok_or_else(|| Error::InvalidFormat("dense B-tree record bytes overflow".into()))
        })?;
        let leaf_len =
            checked_usize_sum_writer(&[6, record_bytes, 4], "dense B-tree leaf image length")?;
        if leaf_len > node_size {
            return Err(Error::InvalidFormat(
                "dense B-tree leaf image exceeds node size".into(),
            ));
        }
        let mut leaf = Vec::with_capacity(node_size);
        leaf.extend_from_slice(b"BTLF");
        leaf.push(0);
        leaf.push(tree_type);
        for record in records {
            leaf.extend_from_slice(record);
        }
        let leaf_checksum = checksum_metadata(&leaf);
        leaf.extend_from_slice(&leaf_checksum.to_le_bytes());
        leaf.resize(node_size, 0);
        let leaf_addr = self.allocator.try_allocate(
            u64_from_usize_writer(leaf.len(), "dense B-tree leaf size")?,
            8,
        )?;
        self.write_at(leaf_addr, &leaf)?;
        Ok(leaf_addr)
    }

    fn write_dense_btree_internal_node(
        &mut self,
        tree_type: u8,
        record_size: usize,
        leaf_max_records: usize,
        child_all_nrec_size: usize,
        node_size: usize,
        records: &[&[u8]],
        child_addrs: &[u64],
        child_nrecords: &[usize],
        child_total_records: &[u64],
    ) -> Result<u64> {
        if child_addrs.len() != records.len().saturating_add(1)
            || child_nrecords.len() != child_addrs.len()
            || child_total_records.len() != child_addrs.len()
        {
            return Err(Error::InvalidFormat(
                "dense B-tree internal child count is inconsistent".into(),
            ));
        }
        if records.iter().any(|record| record.len() != record_size) {
            return Err(Error::InvalidFormat(
                "dense B-tree internal records have inconsistent sizes".into(),
            ));
        }

        let max_nrec_size = dense_btree_bytes_needed(u64_from_usize_writer(
            leaf_max_records,
            "dense B-tree leaf capacity",
        )?);
        let pointer_size = checked_usize_sum_writer(
            &[
                usize::from(self.sizeof_addr),
                max_nrec_size,
                child_all_nrec_size,
            ],
            "dense B-tree pointer size",
        )?;
        let record_bytes = records.len().checked_mul(record_size).ok_or_else(|| {
            Error::InvalidFormat("dense B-tree internal record bytes overflow".into())
        })?;
        let child_bytes = child_addrs.len().checked_mul(pointer_size).ok_or_else(|| {
            Error::InvalidFormat("dense B-tree internal child bytes overflow".into())
        })?;
        let node_capacity = checked_usize_sum_writer(
            &[6, record_bytes, child_bytes, 4],
            "dense B-tree internal image length",
        )?;
        if node_capacity > node_size {
            return Err(Error::InvalidFormat(
                "dense B-tree internal image exceeds node size".into(),
            ));
        }

        let mut node = Vec::with_capacity(node_size);
        node.extend_from_slice(b"BTIN");
        node.push(0);
        node.push(tree_type);
        for record in records {
            node.extend_from_slice(record);
        }
        for ((&child_addr, &child_nrecords), &child_total_records) in child_addrs
            .iter()
            .zip(child_nrecords)
            .zip(child_total_records)
        {
            append_encoded_addr(&mut node, child_addr, self.sizeof_addr)?;
            append_dense_btree_var_uint(
                &mut node,
                u64_from_usize_writer(child_nrecords, "dense B-tree child record count")?,
                max_nrec_size,
            )?;
            if child_all_nrec_size > 0 {
                append_dense_btree_var_uint(&mut node, child_total_records, child_all_nrec_size)?;
            }
        }
        let checksum = checksum_metadata(&node);
        node.extend_from_slice(&checksum.to_le_bytes());
        node.resize(node_size, 0);
        let node_addr = self.allocator.try_allocate(
            u64_from_usize_writer(node.len(), "dense B-tree internal size")?,
            8,
        )?;
        self.write_at(node_addr, &node)?;
        Ok(node_addr)
    }

    /// Finalize the file: update root group with links and write superblock.
    pub fn finalize(&mut self) -> Result<()> {
        // All group addresses were allocated at creation, so aliases can be
        // emitted in any order even when their targets have yet to be finalized.
        let mut alias_counts = HashMap::new();
        for (parent, _, target_addr) in &self.hard_links {
            if self.groups.contains_key(parent) {
                let count = alias_counts.entry(*target_addr).or_insert(1u32);
                *count = count
                    .checked_add(1)
                    .ok_or_else(|| Error::InvalidFormat("object refcount overflow".into()))?;
            }
        }
        let mut group_paths: Vec<String> = self.groups.keys().cloned().collect();
        group_paths.sort_unstable();

        for path in group_paths {
            let slot = self.groups[&path];
            let refcount = alias_counts.get(&slot.addr).copied();
            let group_links: Vec<(String, u64)> = self
                .links
                .iter()
                .filter(|(parent, _, _)| *parent == path)
                .map(|(_, name, addr)| (name.clone(), *addr))
                .collect();

            let has_group_attrs = self
                .pending_group_attr_specs
                .get(&path)
                .is_some_and(|attrs| !attrs.is_empty());

            let mut link_records = Vec::new();
            for (name, addr) in &group_links {
                link_records.push(EncodedLinkRecord {
                    name: name.clone(),
                    compact_message: encode_link_message(name, *addr, self.sizeof_addr)?,
                    dense_message: encode_dense_link_message(name, *addr, self.sizeof_addr)?,
                });
            }

            for (parent, name, link_data) in &self.special_links {
                if *parent == path {
                    link_records.push(EncodedLinkRecord {
                        name: name.clone(),
                        compact_message: link_data.clone(),
                        dense_message: link_data.clone(),
                    });
                }
            }

            for (parent, name, target_addr) in &self.hard_links {
                if *parent == path {
                    link_records.push(EncodedLinkRecord {
                        name: name.clone(),
                        compact_message: encode_link_message(name, *target_addr, self.sizeof_addr)?,
                        dense_message: encode_dense_link_message(
                            name,
                            *target_addr,
                            self.sizeof_addr,
                        )?,
                    });
                }
            }

            if link_records.is_empty() && !has_group_attrs && refcount.is_none() && path != "/" {
                continue;
            }

            // Build messages: link info + link messages. Groups above the
            // compact threshold use dense link storage, backed by a v2 B-tree
            // name index and heap IDs that point directly at link payloads.
            let mut messages: Vec<(u16, Vec<u8>)> = Vec::new();

            if link_records.len() > 8 {
                let dense_links: Vec<(String, Vec<u8>)> = link_records
                    .iter()
                    .map(|link| (link.name.clone(), link.dense_message.clone()))
                    .collect();
                let (heap_addr, btree_addr) = self.write_dense_link_storage(&dense_links)?;
                let mut link_info = Vec::new();
                encode_link_info_message_into(
                    &mut link_info,
                    heap_addr,
                    btree_addr,
                    self.sizeof_addr,
                )?;
                messages.push((MSG_LINK_INFO, link_info));
                messages.push((MSG_GROUP_INFO, vec![0, 0]));
            } else {
                let mut link_info = Vec::new();
                encode_link_info_message_into(
                    &mut link_info,
                    UNDEF_ADDR,
                    UNDEF_ADDR,
                    self.sizeof_addr,
                )?;
                messages.push((MSG_LINK_INFO, link_info));
                messages.push((MSG_GROUP_INFO, vec![0, 0]));

                for link in &link_records {
                    messages.push((MSG_LINK, link.compact_message.clone()));
                }
            }

            // Add pending root attributes. Attributes added through the typed
            // API can spill to dense storage; pre-encoded messages remain compact.
            if path == "/" {
                for (msg_type, attr_data) in &self.pending_root_attrs {
                    messages.push((*msg_type, attr_data.clone()));
                }

                let root_attr_specs: Vec<AttrSpec<'_>> = self
                    .pending_root_attr_specs
                    .iter()
                    .map(OwnedAttrSpec::as_attr_spec)
                    .collect();
                if attrs_need_dense_storage(&root_attr_specs, self.sizeof_size)? {
                    let root_attrs = std::mem::take(&mut self.pending_root_attr_specs);
                    let result: Result<()> = (|| {
                        let attr_specs: Vec<AttrSpec<'_>> =
                            root_attrs.iter().map(OwnedAttrSpec::as_attr_spec).collect();
                        let (heap_addr, btree_addr) =
                            self.write_dense_attribute_storage(&attr_specs)?;
                        messages.push((MSG_ATTR_INFO, {
                            let mut attr_info = Vec::new();
                            encode_attr_info_message_into(
                                &mut attr_info,
                                heap_addr,
                                btree_addr,
                                self.sizeof_addr,
                            )?;
                            attr_info
                        }));
                        Ok(())
                    })();
                    self.pending_root_attr_specs = root_attrs;
                    result?;
                } else {
                    for attr in &self.pending_root_attr_specs {
                        let mut attr_bytes = Vec::new();
                        encode_attribute_message_into(
                            &mut attr_bytes,
                            &attr.name,
                            &attr.dtype,
                            &attr.shape,
                            &attr.data,
                            self.sizeof_size,
                        )?;
                        messages.push((MSG_ATTRIBUTE, attr_bytes));
                    }
                }
            }

            if let Some(group_attrs) = self.pending_group_attr_specs.remove(&path) {
                let result: Result<()> = (|| {
                    let attr_specs: Vec<AttrSpec<'_>> = group_attrs
                        .iter()
                        .map(OwnedAttrSpec::as_attr_spec)
                        .collect();
                    if attrs_need_dense_storage(&attr_specs, self.sizeof_size)? {
                        let (heap_addr, btree_addr) =
                            self.write_dense_attribute_storage(&attr_specs)?;
                        messages.push((MSG_ATTR_INFO, {
                            let mut attr_info = Vec::new();
                            encode_attr_info_message_into(
                                &mut attr_info,
                                heap_addr,
                                btree_addr,
                                self.sizeof_addr,
                            )?;
                            attr_info
                        }));
                    } else {
                        for attr in &group_attrs {
                            let mut attr_bytes = Vec::new();
                            encode_attribute_message_into(
                                &mut attr_bytes,
                                &attr.name,
                                &attr.dtype,
                                &attr.shape,
                                &attr.data,
                                self.sizeof_size,
                            )?;
                            messages.push((MSG_ATTRIBUTE, attr_bytes));
                        }
                    }
                    Ok(())
                })();
                self.pending_group_attr_specs
                    .insert(path.clone(), group_attrs);
                result?;
            }

            if let Some(refcount) = refcount {
                messages.retain(|(msg_type, _)| *msg_type != MSG_OBJ_REF_COUNT);
                let mut data = vec![0];
                data.extend_from_slice(&refcount.to_le_bytes());
                messages.push((MSG_OBJ_REF_COUNT, data));
            }
            let msg_refs: Vec<(u16, &[u8])> =
                messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
            self.write_v2_object_header_with_slot(&msg_refs, 0, Some(slot), false)?;
        }

        for (target_addr, refcount) in alias_counts {
            if let Some(slot) = self.dataset_refcount_slots.get(&target_addr) {
                let mut message = [0; DATASET_REFCOUNT_MESSAGE_LEN];
                message[0] = MSG_OBJ_REF_COUNT as u8;
                message[1..3].copy_from_slice(&5u16.to_le_bytes());
                message[5..].copy_from_slice(&refcount.to_le_bytes());

                let checksum = slot.checksum.checksum_with_suffix(&message);
                let mut patch = [0; DATASET_REFCOUNT_MESSAGE_LEN + 4];
                patch[..DATASET_REFCOUNT_MESSAGE_LEN].copy_from_slice(&message);
                patch[DATASET_REFCOUNT_MESSAGE_LEN..].copy_from_slice(&checksum.to_le_bytes());
                self.write_at(slot.addr, &patch)?;
            }
        }

        let shared_table_addr = if self.should_write_shared_message_info() {
            let table = self.encode_shared_message_table()?;
            let table_addr = self.allocator.try_allocate(
                u64_from_usize_writer(table.len(), "shared-message table size")?,
                8,
            )?;
            self.write_at(table_addr, &table)?;
            Some(table_addr)
        } else {
            None
        };

        let ext_addr = if self.should_write_file_space_info() || shared_table_addr.is_some() {
            let mut ext_messages: Vec<(u16, Vec<u8>)> = Vec::new();
            if let Some(table_addr) = shared_table_addr {
                ext_messages.push((
                    MSG_SHARED_MSG_TABLE,
                    self.encode_shared_message_table_message(table_addr)?,
                ));
            }
            if self.should_write_file_space_info() {
                let pre_fsm_eoa = self.allocator.eof();
                ext_messages.push((
                    MSG_FILE_SPACE_INFO,
                    self.encode_file_space_info_message(pre_fsm_eoa)?,
                ));
            }
            let ext_refs: Vec<(u16, &[u8])> = ext_messages
                .iter()
                .map(|(msg_type, data)| (*msg_type, data.as_slice()))
                .collect();
            self.write_v2_object_header(&ext_refs, 0)?
        } else {
            UNDEF_ADDR
        };

        // Write superblock
        let root_addr = self
            .groups
            .get("/")
            .ok_or_else(|| Error::Other("no root group".into()))?
            .addr;
        let eof = self.allocator.eof();

        let sb = Superblock {
            version: self.superblock_version,
            sizeof_addr: self.sizeof_addr,
            sizeof_size: self.sizeof_size,
            status_flags: 0,
            base_addr: self.base_addr,
            ext_addr,
            eof_addr: self
                .base_addr
                .checked_add(eof)
                .ok_or_else(|| Error::InvalidFormat("superblock EOF address overflow".into()))?,
            root_addr,
            ..Default::default()
        };

        let mut sb_bytes = Vec::new();
        sb.write_v2(&mut sb_bytes)?;
        self.write_at(0, &sb_bytes)?;

        // Space can be allocated but left unwritten (uninitialized
        // fixed-array pages); the file must still reach its EOF address or
        // libhdf5 reports it as truncated.
        let physical_eof = sb.eof_addr;
        if physical_eof > 0 && self.writer.seek(SeekFrom::End(0))? < physical_eof {
            self.writer.seek(SeekFrom::Start(physical_eof - 1))?;
            self.writer.write_all(&[0])?;
        }

        self.writer.flush()?;

        Ok(())
    }

    /// Write `data` at the given file offset (mirrors `H5FD_write`).
    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        let physical = self
            .base_addr
            .checked_add(offset)
            .ok_or_else(|| Error::InvalidFormat("writer physical address overflow".into()))?;
        self.writer.seek(SeekFrom::Start(physical))?;
        self.writer.write_all(data)?;
        Ok(())
    }

    /// Look up the object header address for a normalized group path.
    fn object_addr_for_path(&self, path: &str) -> Option<u64> {
        let path = normalize_object_path(path);
        if let Some(slot) = self.groups.get(&path) {
            return Some(slot.addr);
        }
        self.links
            .iter()
            .chain(&self.hard_links)
            .find(|(parent, name, _)| child_path(parent, name) == path)
            .map(|(_, _, addr)| *addr)
    }
}

/// Strip duplicate slashes and trailing slashes from an HDF5 object path.
fn normalize_object_path(path: &str) -> String {
    if path == "/" {
        return "/".to_string();
    }
    let trimmed = path.trim_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else {
        format!("/{trimmed}")
    }
}

/// Compose a child object path from a parent path and child name.
fn child_path(parent: &str, name: &str) -> String {
    if parent == "/" {
        format!("/{name}")
    } else {
        format!("{parent}/{name}")
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ceil_div_nonzero_u64, checked_next_power_of_two, checked_usize_sum_writer,
        chunk_grid_is_sequential_row_major, copy_row_major_slab_payload_into,
        encode_global_heap_collection, full_chunk_row_major_payload_slice,
        managed_heap_max_size_bits_for_block, managed_heap_offset_bytes,
        managed_heap_root_direct_block_size, read_encoded_size_le_at, read_u64_le_at,
        ChunkExtractionPlan, CompoundFieldSpec, DtypeSpec, FillValueSpec, HdfFileWriter,
    };
    use crate::format::btree_v2::{collect_all_records_into, BTreeV2Header};
    use crate::io::reader::HdfReader;
    use crate::io::reader::UNDEF_ADDR;
    use std::io::Cursor;

    #[test]
    fn narrow_files_read_legacy_sixteen_byte_vlen_string_descriptors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy_vlen.h5");
        let values = ["alpha", "", "猫"];
        {
            let mut writer = HdfFileWriter::new(std::fs::File::create(&path).unwrap());
            writer.set_file_size_widths(4, 8).unwrap();
            writer.begin().unwrap();
            writer.create_root_group().unwrap();
            let native = writer
                .prepare_vlen_utf8_string_data(values.into_iter())
                .unwrap();
            let mut legacy = Vec::new();
            for descriptor in native.chunks_exact(12) {
                legacy.extend_from_slice(&descriptor[..8]);
                legacy.extend_from_slice(&[0; 4]);
                legacy.extend_from_slice(&descriptor[8..]);
            }
            writer
                .create_dataset_with_attrs(
                    "/",
                    &super::DatasetSpec {
                        name: "strings",
                        shape: &[3],
                        max_shape: None,
                        dtype: DtypeSpec::VarLenUtf8String,
                        data: &legacy,
                    },
                    &[super::AttrSpec {
                        name: "labels",
                        shape: &[3],
                        dtype: DtypeSpec::VarLenUtf8String,
                        data: &legacy,
                    }],
                )
                .unwrap();
            writer
                .create_vlen_utf8_string_dataset_with_attrs(
                    "/",
                    "raw_fill",
                    &[3],
                    &values,
                    None,
                    Some(FillValueSpec::with_value(1, 2, &[0; 12])),
                    &[],
                )
                .unwrap();
            writer.finalize().unwrap();
        }

        let file = crate::File::open(&path).unwrap();
        let dataset = file.dataset("strings").unwrap();
        assert_eq!(dataset.info().unwrap().datatype.size, 16);
        assert_eq!(dataset.read_strings().unwrap(), values);
        assert_eq!(
            dataset.attr("labels").unwrap().read_strings().unwrap(),
            values
        );
        let raw_fill = file.dataset("raw_fill").unwrap();
        assert_eq!(raw_fill.read_strings().unwrap(), values);
        assert_eq!(raw_fill.fill_value().unwrap().unwrap(), [0; 12]);
    }

    #[test]
    fn ceil_div_nonzero_u64_rejects_zero_divisor() {
        let err = ceil_div_nonzero_u64(10, 0, "test ceil-div").unwrap_err();
        assert!(
            err.to_string().contains("test ceil-div divisor is zero"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn ceil_div_nonzero_u64_rounds_up_without_overflow() {
        assert_eq!(ceil_div_nonzero_u64(0, 4, "test ceil-div").unwrap(), 0);
        assert_eq!(ceil_div_nonzero_u64(1, 4, "test ceil-div").unwrap(), 1);
        assert_eq!(ceil_div_nonzero_u64(5, 4, "test ceil-div").unwrap(), 2);
        assert_eq!(
            ceil_div_nonzero_u64(u64::MAX, u64::MAX, "test ceil-div").unwrap(),
            1
        );
    }

    #[test]
    fn usize_from_u64_writer_accepts_normal_values() {
        assert_eq!(super::usize_from_u64_writer(42, "test value").unwrap(), 42);
    }

    #[test]
    fn checked_writer_metadata_sizing_rejects_overflow() {
        assert!(checked_next_power_of_two(usize::MAX, "test power").is_err());
        assert!(checked_usize_sum_writer(&[usize::MAX, 1], "test sum").is_err());
    }

    #[test]
    fn filter_pipeline_encoder_writes_shuffle_element_size() {
        let mut image = Vec::new();
        super::encode_filter_pipeline_into(&mut image, Some(4), true, false, 8).unwrap();
        let pipeline =
            crate::format::messages::filter_pipeline::FilterPipelineMessage::decode(&image)
                .unwrap();

        assert_eq!(pipeline.filters.len(), 2);
        assert_eq!(
            pipeline.filters[0].id,
            crate::format::messages::filter_pipeline::FILTER_SHUFFLE
        );
        assert_eq!(pipeline.filters[0].client_data, vec![8]);
        assert_eq!(
            pipeline.filters[1].id,
            crate::format::messages::filter_pipeline::FILTER_DEFLATE
        );
        assert_eq!(pipeline.filters[1].client_data, vec![4]);
    }

    #[test]
    fn filtered_chunk_size_len_matches_libhdf5_widths() {
        assert_eq!(super::filtered_chunk_size_len_v4(1), 2);
        assert_eq!(super::filtered_chunk_size_len_v4(64), 2);
        assert_eq!(super::filtered_chunk_size_len_v4(127), 2);
        assert_eq!(super::filtered_chunk_size_len_v4(128), 2);
        assert_eq!(super::filtered_chunk_size_len_v4(200), 2);
        assert_eq!(super::filtered_chunk_size_len_v4(255), 2);
        assert_eq!(super::filtered_chunk_size_len_v4(256), 3);
        assert_eq!(super::filtered_chunk_size_len_v4(65_535), 3);
        assert_eq!(super::filtered_chunk_size_len_v4(8192), 3);
    }

    #[test]
    fn sequential_chunk_index_entries_derive_addresses_without_materialized_chunks() {
        let entries = super::ChunkIndexEntries::Sequential {
            first_addr: 128,
            chunk_size: 32,
            filter_mask: 0,
            count: 3,
        };

        assert_eq!(entries.len(), 3);
        assert_eq!(entries.entry_at(0).unwrap(), (128, 32, 0));
        assert_eq!(entries.entry_at(1).unwrap(), (160, 32, 0));
        assert_eq!(entries.entry_at(2).unwrap(), (192, 32, 0));
        assert!(entries.entry_at(3).is_err());
    }

    #[test]
    fn sequential_chunk_run_accepts_only_row_major_slabs() {
        assert!(chunk_grid_is_sequential_row_major(&[6], &[2]));
        assert!(chunk_grid_is_sequential_row_major(&[5], &[2]));
        assert!(chunk_grid_is_sequential_row_major(&[6, 4], &[2, 4]));
        assert!(chunk_grid_is_sequential_row_major(&[5, 4], &[2, 4]));
        assert!(chunk_grid_is_sequential_row_major(&[6, 4, 5], &[2, 4, 5]));
        assert!(!chunk_grid_is_sequential_row_major(&[5], &[0]));
        assert!(!chunk_grid_is_sequential_row_major(&[6, 4], &[2, 2]));
        assert!(!chunk_grid_is_sequential_row_major(&[6, 4], &[6, 2]));
    }

    #[test]
    fn full_chunk_row_major_payload_slice_borrows_only_complete_slabs() {
        let data: Vec<u8> = (0..96).collect();

        let middle = full_chunk_row_major_payload_slice(&data, &[6, 4], &[2, 0], &[2, 4], 4, 32)
            .unwrap()
            .expect("middle row slab is contiguous");
        assert_eq!(middle, &data[32..64]);

        assert!(
            full_chunk_row_major_payload_slice(&data[..80], &[5, 4], &[4, 0], &[2, 4], 4, 32)
                .unwrap()
                .is_none()
        );
        assert!(
            full_chunk_row_major_payload_slice(&data, &[6, 4], &[0, 2], &[2, 2], 4, 16)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn row_major_slab_payload_copy_handles_partial_edge_without_nd_iteration() {
        let data: Vec<u8> = (0..80).collect();
        let mut out = vec![0u8; 32];

        assert!(
            copy_row_major_slab_payload_into(&data, &[5, 4], &[4, 0], &[2, 4], 4, &mut out)
                .unwrap()
        );
        assert_eq!(&out[..16], &data[64..80]);
        assert_eq!(&out[16..], &[0u8; 16]);

        assert!(
            !copy_row_major_slab_payload_into(&data, &[5, 4], &[0, 2], &[2, 2], 4, &mut out)
                .unwrap()
        );
    }

    #[test]
    fn chunk_extraction_plan_reuses_scratch_for_non_slab_multidim_chunks() {
        let data: Vec<u8> = (0..25).collect();
        let plan = ChunkExtractionPlan::new(&[5, 5], &[2, 3], 1).unwrap();
        let mut scratch = plan.scratch();
        let mut out = vec![0u8; 6];

        plan.copy_into(&data, &[0, 0], &mut out, &mut scratch)
            .unwrap();
        assert_eq!(out, vec![0, 1, 2, 5, 6, 7]);

        out.fill(0);
        plan.copy_into(&data, &[2, 3], &mut out, &mut scratch)
            .unwrap();
        assert_eq!(out, vec![13, 14, 0, 18, 19, 0]);
    }

    #[test]
    fn managed_heap_offset_width_tracks_declared_heap_size() {
        assert_eq!(managed_heap_offset_bytes(1).unwrap(), 1);
        assert_eq!(managed_heap_offset_bytes(32).unwrap(), 4);
        assert_eq!(managed_heap_offset_bytes(64).unwrap(), 8);
        assert!(managed_heap_offset_bytes(0).is_err());
        assert!(managed_heap_offset_bytes(65).is_err());
        assert_eq!(managed_heap_max_size_bits_for_block(512).unwrap(), 32);
        for (block_size, bits) in [(1_u64 << 32, 32), ((1_u64 << 32) + 1, 33)] {
            if let Ok(block_size) = usize::try_from(block_size) {
                assert_eq!(
                    managed_heap_max_size_bits_for_block(block_size).unwrap(),
                    bits
                );
            }
        }
    }

    #[test]
    fn managed_heap_root_direct_block_boundary_is_explicit() {
        assert_eq!(managed_heap_root_direct_block_size(0).unwrap(), 32);
        assert_eq!(
            managed_heap_root_direct_block_size(512usize.saturating_sub(25)).unwrap(),
            512
        );

        let boundary_payload = (usize::MAX / 2).saturating_sub(24);
        assert_eq!(
            managed_heap_root_direct_block_size(boundary_payload).unwrap(),
            usize::MAX / 2 + 1
        );

        let err = managed_heap_root_direct_block_size(boundary_payload + 1).unwrap_err();
        assert!(
            err.to_string()
                .contains("managed fractal heap needs indirect blocks"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn dense_name_btree_writer_round_trips_depth2_tree() {
        let mut records = Vec::new();
        for idx in 0..4096u32 {
            let mut record = Vec::new();
            record.extend_from_slice(&idx.to_le_bytes());
            record.push((idx & 0xff) as u8);
            records.push(record);
        }

        let mut writer = HdfFileWriter::new(Cursor::new(Vec::new()));
        let header_addr = writer.write_dense_name_btree(5, &records).unwrap();
        let bytes = writer.writer.get_ref().clone();
        let mut reader = HdfReader::new(Cursor::new(bytes));
        let header = BTreeV2Header::read_at(&mut reader, header_addr).unwrap();
        assert_eq!(header.depth, 2);
        assert_eq!(header.total_records, 4096);

        let mut decoded = Vec::new();
        collect_all_records_into(&mut reader, header_addr, &mut decoded).unwrap();
        assert_eq!(decoded, records);
    }

    #[test]
    fn global_heap_free_object_size_includes_header() {
        let heap =
            encode_global_heap_collection(&[b"alpha".to_vec(), vec![1, 2, 3], Vec::new()], 8)
                .unwrap();
        let collection_size = read_u64_le_at(&heap, 8, "test global heap collection size")
            .expect("collection size field should decode");
        let free_size = read_u64_le_at(&heap, 88, "test global heap free size")
            .expect("free size field should decode");

        assert_eq!(collection_size, 4096);
        assert_eq!(free_size, 4096 - 80);
    }

    #[test]
    fn global_heap_collection_uses_configured_size_width() {
        let heap =
            encode_global_heap_collection(&[b"alpha".to_vec(), vec![1, 2, 3], Vec::new()], 2)
                .unwrap();
        let collection_size =
            read_encoded_size_le_at(&heap, 8, 2, "test global heap collection size")
                .expect("collection size field should decode");
        let first_object_size =
            read_encoded_size_le_at(&heap, 24, 2, "test global heap first object size")
                .expect("object size field should decode");
        let free_size = read_encoded_size_le_at(&heap, 88, 2, "test global heap free size")
            .expect("free size field should decode");

        assert_eq!(collection_size, 4096);
        assert_eq!(first_object_size, 5);
        assert_eq!(free_size, 4096 - 80);
        assert_eq!(&heap[32..37], b"alpha");
    }

    #[test]
    fn global_heap_collection_rejects_too_narrow_size_width() {
        let err = encode_global_heap_collection(&[vec![0; 256]], 1).unwrap_err();
        assert!(
            err.to_string().contains("does not fit in 1 bytes"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn dtype_encoder_rejects_narrowing_and_invalid_metadata() {
        assert!(DtypeSpec::Array {
            dims: vec![u32::MAX, u32::MAX],
            base: Box::new(DtypeSpec::U64),
        }
        .encode()
        .is_err());
        assert!(DtypeSpec::Array {
            dims: vec![0],
            base: Box::new(DtypeSpec::U8),
        }
        .encode()
        .is_err());
        assert!(DtypeSpec::Array {
            dims: vec![1; 256],
            base: Box::new(DtypeSpec::U8),
        }
        .encode()
        .is_err());
        assert!(DtypeSpec::FixedAsciiString { len: 0, padding: 1 }
            .encode()
            .is_err());
        assert!(DtypeSpec::FixedUtf8String { len: 8, padding: 3 }
            .encode()
            .is_err());
        assert!(DtypeSpec::Opaque {
            size: 1,
            tag: "x".repeat(255),
        }
        .encode()
        .is_err());
        assert!(DtypeSpec::Opaque {
            size: 1,
            tag: "bad\0tag".into(),
        }
        .encode()
        .is_err());
        assert!(DtypeSpec::Compound {
            size: 1,
            fields: vec![CompoundFieldSpec {
                name: "bad\0field".into(),
                offset: 0,
                dtype: DtypeSpec::U8,
            }],
        }
        .encode()
        .is_err());
        assert!(DtypeSpec::Enum {
            base: Box::new(DtypeSpec::U8),
            members: vec![("bad\0member".into(), 0)],
        }
        .encode()
        .is_err());
    }

    #[test]
    fn writer_metadata_encoders_reject_narrowing() {
        assert!(super::append_encoded_addr(&mut Vec::new(), 0, 0).is_err());
        assert!(super::append_encoded_addr(&mut Vec::new(), 0, 9).is_err());
        assert!(super::append_encoded_addr(&mut Vec::new(), u64::from(u32::MAX) + 1, 4).is_err());
        let mut undefined_addr = Vec::new();
        super::append_encoded_addr(&mut undefined_addr, UNDEF_ADDR, 4).unwrap();
        assert_eq!(undefined_addr, vec![0xff; 4]);
        assert!(super::append_encoded_size(&mut Vec::new(), u64::from(u32::MAX) + 1, 4).is_err());
        assert!(super::encode_link_name_len(&mut Vec::new(), 256, 0).is_err());
        assert!(super::encode_link_name_len(&mut Vec::new(), 65_536, 1).is_err());
        if usize::BITS > u32::BITS {
            let eight_byte_len = usize::try_from(u64::from(u32::MAX) + 1)
                .expect("test value should fit on this target");
            assert_eq!(super::link_name_size_flag(eight_byte_len).unwrap(), 3);
            assert!(super::encode_link_name_len(&mut Vec::new(), eight_byte_len, 2).is_err());
            let mut encoded = Vec::new();
            super::encode_link_name_len(&mut encoded, eight_byte_len, 3).unwrap();
            assert_eq!(encoded, (u64::from(u32::MAX) + 1).to_le_bytes());
        }
        assert!(super::encode_link_name_len(&mut Vec::new(), 1, 4).is_err());
        assert!(super::encode_contiguous_layout_into(&mut Vec::new(), 0, 0, 8, 0).is_err());
        assert!(super::encode_contiguous_layout_into(&mut Vec::new(), 0, 0, 8, 9).is_err());
        assert!(super::encode_fill_value_message_into(
            &mut Vec::new(),
            Some(FillValueSpec {
                alloc_time: 4,
                fill_time: 0,
                value: None,
            }),
            super::ALLOC_TIME_LATE,
            false,
        )
        .is_err());
    }

    #[test]
    fn v4_chunk_layout_encoders_include_trailing_element_size_dimension() {
        let mut single = Vec::new();
        super::encode_single_chunk_layout_v4_into(
            &mut single,
            0x1122_3344_5566_7788,
            &[25],
            4,
            Some(64),
            0,
            8,
            8,
        )
        .unwrap();
        let decoded =
            crate::format::messages::data_layout::DataLayoutMessage::decode(&single, 8, 8).unwrap();
        assert_eq!(decoded.chunk_encoded_dims, Some(vec![25, 4]));
        assert_eq!(decoded.chunk_dims, Some(vec![25, 4]));
        assert_eq!(decoded.single_chunk_filtered_size, Some(64));

        let mut fixed = Vec::new();
        super::encode_fixed_array_chunk_layout_v4_into(
            &mut fixed,
            0x8877_6655_4433_2211,
            &[25],
            4,
            6,
            8,
        )
        .unwrap();
        let decoded =
            crate::format::messages::data_layout::DataLayoutMessage::decode(&fixed, 8, 8).unwrap();
        assert_eq!(decoded.chunk_encoded_dims, Some(vec![25, 4]));
        assert_eq!(decoded.chunk_dims, Some(vec![25, 4]));
        assert_eq!(
            decoded.chunk_index_type,
            Some(crate::format::messages::data_layout::ChunkIndexType::FixedArray)
        );

        let mut extensible = Vec::new();
        super::encode_extensible_array_chunk_layout_v4_into(
            &mut extensible,
            0x0102_0304_0506_0708,
            &[10],
            4,
            4,
            10,
            1,
            1,
            1,
            8,
        )
        .unwrap();
        let decoded =
            crate::format::messages::data_layout::DataLayoutMessage::decode(&extensible, 8, 8)
                .unwrap();
        assert_eq!(decoded.chunk_encoded_dims, Some(vec![10, 4]));
        assert_eq!(
            decoded.chunk_index_type,
            Some(crate::format::messages::data_layout::ChunkIndexType::ExtensibleArray)
        );

        let mut btree2 = Vec::new();
        super::encode_btree_v2_chunk_layout_v4_into(
            &mut btree2,
            0x1020_3040_5060_7080,
            &[10],
            4,
            512,
            100,
            40,
            8,
        )
        .unwrap();
        let decoded =
            crate::format::messages::data_layout::DataLayoutMessage::decode(&btree2, 8, 8).unwrap();
        assert_eq!(decoded.chunk_encoded_dims, Some(vec![10, 4]));
        assert_eq!(
            decoded.chunk_index_type,
            Some(crate::format::messages::data_layout::ChunkIndexType::BTreeV2)
        );
    }

    #[test]
    fn link_name_length_encoder_uses_hdf5_size_flags() {
        fn encoded_len(name_len: usize) -> Vec<u8> {
            let size_flag = super::link_name_size_flag(name_len).unwrap();
            let mut encoded = Vec::new();
            super::encode_link_name_len(&mut encoded, name_len, size_flag).unwrap();
            encoded
        }

        assert_eq!(super::link_name_size_flag(255).unwrap(), 0);
        assert_eq!(encoded_len(255), vec![0xff]);

        assert_eq!(super::link_name_size_flag(256).unwrap(), 1);
        assert_eq!(encoded_len(256), 256u16.to_le_bytes());
        assert_eq!(super::link_name_size_flag(65_535).unwrap(), 1);

        assert_eq!(super::link_name_size_flag(65_536).unwrap(), 2);
        assert_eq!(encoded_len(65_536), 65_536u32.to_le_bytes());
        assert_eq!(super::link_name_size_flag(u32::MAX as usize).unwrap(), 2);

        if usize::BITS > u32::BITS {
            let eight_byte_len = usize::try_from(u64::from(u32::MAX) + 1)
                .expect("test value should fit on this target");
            assert_eq!(super::link_name_size_flag(eight_byte_len).unwrap(), 3);
            assert_eq!(encoded_len(eight_byte_len), eight_byte_len.to_le_bytes());
        }
    }
}

/// Where a chunk index encoder allocates and writes its blocks: the file
/// writer's allocator, or the end of a file being modified in place.
pub(crate) trait ChunkIndexSink {
    fn allocate(&mut self, size: u64, align: u64) -> Result<u64>;
    fn write_at(&mut self, addr: u64, data: &[u8]) -> Result<()>;
}

struct WriterIndexSink<'a, W: Write + Seek>(&'a mut HdfFileWriter<W>);

impl<W: Write + Seek> ChunkIndexSink for WriterIndexSink<'_, W> {
    fn allocate(&mut self, size: u64, align: u64) -> Result<u64> {
        self.0.allocator.try_allocate(size, align)
    }

    fn write_at(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        self.0.write_at(addr, data)
    }
}

/// Append one v4 extensible-array chunk-index element.
fn append_extensible_array_chunk_element(
    out: &mut Vec<u8>,
    entries: &ChunkIndexEntries<'_>,
    entry_index: usize,
    filtered: bool,
    chunk_size_len: usize,
    sizeof_addr: u8,
) -> Result<()> {
    let (child_addr, chunk_size, filter_mask) = entries.entry_at(entry_index)?;
    append_encoded_addr(out, child_addr, sizeof_addr)?;
    if filtered {
        append_encoded_uint(
            out,
            u64::from(chunk_size),
            chunk_size_len,
            "extensible-array filtered chunk size",
        )?;
        out.extend_from_slice(&filter_mask.to_le_bytes());
    }
    Ok(())
}

/// Write a v4 extensible-array chunk index with libhdf5's fixed creation
/// parameters (H5D__chunk_construct, H5Dchunk.c:977-982; H5Dpkg.h:56-61)
/// and its block geometry: H5EA__hdr_init (H5EAhdr.c) for the super
/// block table, H5EA__iblock_alloc (H5EAiblock.c) for the index block,
/// and H5EA__lookup_elmt (H5EA.c) for which blocks and pages setting an
/// element creates. Element `i` of `entries` is array index `i`; entries
/// with an undefined address are not set. Blocks are allocated and
/// written through `sink`, so the file writer and the in-place mutator
/// share this encoder. Blocks are serialized as in
/// H5EAcache.c, statistics kept as in H5EA__iblock_create,
/// H5EA__sblock_create and H5EA__dblock_create.
pub(crate) fn encode_extensible_array_chunk_index(
    sink: &mut dyn ChunkIndexSink,
    sizeof_addr: u8,
    sizeof_size: u8,
    entries: &ChunkIndexEntries<'_>,
    filtered: bool,
    chunk_size_len: usize,
) -> Result<u64> {
    let sa = usize::from(sizeof_addr);
    let entry_count = entries.len();
    let mut set = Vec::new();
    let mut from = 0;
    while let Some(slot) = entries.next_set_slot(from, entry_count)? {
        set.push(slot);
        from = slot + 1;
    }
    let Some(&last_set) = set.last() else {
        // libhdf5 creates the index with the first chunk; until then the
        // layout's index address is undefined.
        return Ok(UNDEF_ADDR);
    };
    let raw = if filtered {
        sa + chunk_size_len + 4
    } else {
        sa
    };
    let raw_u8 = u8::try_from(raw)
        .map_err(|_| Error::InvalidFormat("extensible-array raw element size exceeds u8".into()))?;
    let class_id = u8::from(filtered);

    let idx_blk_elmts = usize::from(EA_IDX_BLK_ELMTS);
    let data_blk_min = usize::from(EA_DATA_BLK_MIN_ELMTS);
    let sup_blk_min_ptrs = usize::from(EA_SUP_BLK_MIN_DATA_PTRS);
    let page_nelmts = 1usize << EA_MAX_DBLK_PAGE_NELMTS_BITS;
    // H5EA__hdr_init.
    let nsblks = 1 + (usize::from(EA_MAX_NELMTS_BITS) - data_blk_min.trailing_zeros() as usize);
    let arr_off_size = usize::from(EA_MAX_NELMTS_BITS).div_ceil(8);
    // (ndblks, dblk_nelmts, start_idx, start_dblk) per super block.
    let mut sblk_info = Vec::with_capacity(nsblks);
    let (mut start_idx, mut start_dblk) = (0usize, 0usize);
    for u in 0..nsblks {
        let ndblks = 1usize << (u / 2);
        let dblk_nelmts = (1usize << u.div_ceil(2).min(63)) * data_blk_min;
        sblk_info.push((ndblks, dblk_nelmts, start_idx, start_dblk));
        start_idx = start_idx.saturating_add(ndblks.saturating_mul(dblk_nelmts));
        start_dblk = start_dblk.saturating_add(ndblks);
    }
    // H5EA__iblock_alloc.
    let iblock_nsblks = 2 * sup_blk_min_ptrs.trailing_zeros() as usize;
    let ndblk_addrs = 2 * (sup_blk_min_ptrs - 1);
    let nsblk_addrs = nsblks - iblock_nsblks;
    // H5EA_METADATA_PREFIX_SIZE(true) + owner address (+ block offset).
    let metadata_prefix = 4 + 1 + 1 + 4;
    let dblock_prefix = metadata_prefix + sa + arr_off_size;
    let page_size = page_nelmts * raw + 4;

    let header_addr = sink.allocate(
        u64_from_usize_writer(
            metadata_prefix + 6 + 6 * usize::from(sizeof_size) + sa,
            "extensible-array header size",
        )?,
        8,
    )?;
    let mut stats_nsuper = 0u64;
    let mut stats_super_size = 0u64;
    let mut stats_ndata = 0u64;
    let mut stats_data_size = 0u64;
    let mut stats_nelmts = u64::from(EA_IDX_BLK_ELMTS);

    let encode_element = |out: &mut Vec<u8>, i: usize| -> Result<()> {
        if i < entry_count {
            append_extensible_array_chunk_element(
                out,
                entries,
                i,
                filtered,
                chunk_size_len,
                sizeof_addr,
            )
        } else {
            // H5D__earray_fill / H5D__earray_filt_fill.
            append_encoded_addr(out, UNDEF_ADDR, sizeof_addr)?;
            out.resize(out.len() + raw - sa, 0);
            Ok(())
        }
    };

    // Which data blocks (and pages) setting the elements creates,
    // grouped by super block: (sblk, local dblk) -> set pages.
    let mut needed: std::collections::BTreeMap<(usize, usize), std::collections::BTreeSet<usize>> =
        std::collections::BTreeMap::new();
    for &i in &set {
        if i < idx_blk_elmts {
            continue;
        }
        let e = i - idx_blk_elmts;
        // H5EA__dblock_sblk_idx: log2((e / data_blk_min) + 1).
        let u = (usize::BITS - 1 - ((e / data_blk_min) + 1).leading_zeros()) as usize;
        let (_, dblk_nelmts, sstart, _) = sblk_info[u];
        let local = (e - sstart) / dblk_nelmts;
        let page = ((e - sstart) % dblk_nelmts) / page_nelmts;
        needed.entry((u, local)).or_default().insert(page);
    }

    let mut iblock_dblk_addrs = vec![UNDEF_ADDR; ndblk_addrs];
    let mut iblock_sblk_addrs = vec![UNDEF_ADDR; nsblk_addrs];
    let mut sblocks: std::collections::BTreeMap<usize, (Vec<u64>, Vec<u8>)> =
        std::collections::BTreeMap::new();
    for (&(u, local), pages) in &needed {
        let (ndblks, dblk_nelmts, sstart, sdblk) = sblk_info[u];
        let in_iblock = u < iblock_nsblks;
        // Block offset as H5EA__lookup_elmt computes it: in the index
        // block branch with the global data block index.
        let dblk_off = if in_iblock {
            sstart + (sdblk + local) * dblk_nelmts
        } else {
            sstart + local * dblk_nelmts
        };
        let first = idx_blk_elmts + sstart + local * dblk_nelmts;
        let npages = if dblk_nelmts > page_nelmts {
            dblk_nelmts / page_nelmts
        } else {
            0
        };
        let dblock_size = dblock_prefix + dblk_nelmts * raw + npages * 4;
        let dblock_addr = sink.allocate(
            u64_from_usize_writer(dblock_size, "extensible-array data block size")?,
            8,
        )?;
        let mut prefix = Vec::with_capacity(dblock_prefix + dblk_nelmts * raw);
        prefix.extend_from_slice(b"EADB");
        prefix.push(0);
        prefix.push(class_id);
        append_encoded_addr(&mut prefix, header_addr, sizeof_addr)?;
        append_encoded_uint(
            &mut prefix,
            dblk_off as u64,
            arr_off_size,
            "extensible-array data block offset",
        )?;
        if npages == 0 {
            for i in first..first + dblk_nelmts {
                encode_element(&mut prefix, i)?;
            }
        }
        let checksum = checksum_metadata(&prefix);
        prefix.extend_from_slice(&checksum.to_le_bytes());
        sink.write_at(dblock_addr, &prefix)?;
        let mut page_bits = Vec::new();
        if npages > 0 {
            // H5EA__dblk_page_create for each page holding a set element.
            for &p in pages {
                let mut page = Vec::with_capacity(page_size);
                let page_first = first + p * page_nelmts;
                for i in page_first..page_first + page_nelmts {
                    encode_element(&mut page, i)?;
                }
                let checksum = checksum_metadata(&page);
                page.extend_from_slice(&checksum.to_le_bytes());
                let page_addr = dblock_addr + (dblock_prefix + p * page_size) as u64;
                sink.write_at(page_addr, &page)?;
                page_bits.push(p);
            }
        }
        stats_ndata += 1;
        stats_data_size += dblock_size as u64;
        stats_nelmts += dblk_nelmts as u64;
        if in_iblock {
            iblock_dblk_addrs[sdblk + local] = dblock_addr;
        } else {
            let init_size = if npages > 0 { npages.div_ceil(8) } else { 0 };
            let entry = sblocks
                .entry(u)
                .or_insert_with(|| (vec![UNDEF_ADDR; ndblks], vec![0u8; ndblks * init_size]));
            entry.0[local] = dblock_addr;
            // One bit array over all the super block's data blocks:
            // bit dblk_idx * npages + page_idx (H5EA.c, page_init_idx;
            // H5VM_bit_set, most significant bit first).
            for p in page_bits {
                let bit = local * npages + p;
                entry.1[bit / 8] |= 0x80 >> (bit % 8);
            }
        }
    }
    for (u, (dblk_addrs, page_init)) in sblocks {
        let (ndblks, _, sstart, _) = sblk_info[u];
        let sblock_size = metadata_prefix + sa + arr_off_size + page_init.len() + ndblks * sa;
        let sblock_addr = sink.allocate(
            u64_from_usize_writer(sblock_size, "extensible-array super block size")?,
            8,
        )?;
        let mut sblock = Vec::with_capacity(sblock_size);
        sblock.extend_from_slice(b"EASB");
        sblock.push(0);
        sblock.push(class_id);
        append_encoded_addr(&mut sblock, header_addr, sizeof_addr)?;
        append_encoded_uint(
            &mut sblock,
            sstart as u64,
            arr_off_size,
            "extensible-array super block offset",
        )?;
        sblock.extend_from_slice(&page_init);
        for addr in dblk_addrs {
            append_encoded_addr(&mut sblock, addr, sizeof_addr)?;
        }
        let checksum = checksum_metadata(&sblock);
        sblock.extend_from_slice(&checksum.to_le_bytes());
        sink.write_at(sblock_addr, &sblock)?;
        iblock_sblk_addrs[u - iblock_nsblks] = sblock_addr;
        stats_nsuper += 1;
        stats_super_size += sblock_size as u64;
    }

    // Index block (H5EA__cache_iblock_serialize).
    let iblock_size = metadata_prefix + sa + idx_blk_elmts * raw + (ndblk_addrs + nsblk_addrs) * sa;
    let iblock_addr = sink.allocate(
        u64_from_usize_writer(iblock_size, "extensible-array index block size")?,
        8,
    )?;
    let mut iblock = Vec::with_capacity(iblock_size);
    iblock.extend_from_slice(b"EAIB");
    iblock.push(0);
    iblock.push(class_id);
    append_encoded_addr(&mut iblock, header_addr, sizeof_addr)?;
    for i in 0..idx_blk_elmts {
        encode_element(&mut iblock, i)?;
    }
    for addr in iblock_dblk_addrs.into_iter().chain(iblock_sblk_addrs) {
        append_encoded_addr(&mut iblock, addr, sizeof_addr)?;
    }
    let checksum = checksum_metadata(&iblock);
    iblock.extend_from_slice(&checksum.to_le_bytes());
    sink.write_at(iblock_addr, &iblock)?;

    // Header (H5EA__cache_hdr_serialize).
    let mut header = Vec::new();
    header.extend_from_slice(b"EAHD");
    header.push(0);
    header.push(class_id);
    header.push(raw_u8);
    header.push(EA_MAX_NELMTS_BITS);
    header.push(EA_IDX_BLK_ELMTS);
    header.push(EA_DATA_BLK_MIN_ELMTS);
    header.push(EA_SUP_BLK_MIN_DATA_PTRS);
    header.push(EA_MAX_DBLK_PAGE_NELMTS_BITS);
    for value in [
        stats_nsuper,
        stats_super_size,
        stats_ndata,
        stats_data_size,
        (last_set + 1) as u64,
        stats_nelmts,
    ] {
        append_encoded_size(&mut header, value, sizeof_size)?;
    }
    append_encoded_addr(&mut header, iblock_addr, sizeof_addr)?;
    let checksum = checksum_metadata(&header);
    header.extend_from_slice(&checksum.to_le_bytes());
    sink.write_at(header_addr, &header)?;
    Ok(header_addr)
}
