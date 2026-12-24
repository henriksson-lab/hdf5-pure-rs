use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{binary_heap::PeekMut, BinaryHeap, HashMap};
use std::path::{Component, Path, PathBuf};

use crate::engine::dataset_api::{
    H5D__virtual_build_source_name_into, H5D_virtual_parse_source_name, VirtualParsedName,
};
use crate::error::{Error, Result};
use crate::format::messages::data_layout::LayoutClass;
use crate::format::messages::datatype::{CompoundFieldView, DatatypeClass, DatatypeMessage};
use crate::hl::file::{File, ObjectType};
use crate::hl::plist::dataset_create::{
    IrregularHyperslabBlockInfo, VirtualMappingInfo, VirtualSelectionInfo,
};
use crate::hl::selection::Selection;
use crate::hl::value::H5Value;

use super::storage::visit_contiguous_selection_runs;
use super::value_read::visit_fixed_string_chunks_until;
use super::virtual_request::{VirtualRequest, VirtualRequestedPoints, VirtualSelectionAxis};
use super::{
    u64_from_usize, usize_from_u64, Dataset, DatasetAccess, DatasetInfo, VdsMissingSourcePolicy,
    VdsView,
};

#[derive(Debug, Clone)]
pub(super) struct VirtualMapping {
    pub(super) file_name: String,
    pub(super) dataset_name: String,
    pub(super) source_select: VirtualSelection,
    pub(super) virtual_select: VirtualSelection,
}

struct ExpandedVirtualMapping {
    mapping: VirtualMapping,
    printf_extent: Option<PrintfMappingExtent>,
    regular_clip: Option<RegularMappingClip>,
}

impl From<VirtualMapping> for ExpandedVirtualMapping {
    fn from(mapping: VirtualMapping) -> Self {
        Self {
            mapping,
            printf_extent: None,
            regular_clip: None,
        }
    }
}

#[derive(Clone, Copy)]
struct AxisExtent {
    axis: usize,
    extent: u64,
}

#[derive(Clone, Copy)]
struct RegularMappingClip {
    target: AxisExtent,
    source: AxisExtent,
}

fn with_clipped_axis(dims: &[u64], clip: Option<AxisExtent>) -> Cow<'_, [u64]> {
    let mut result = Cow::Borrowed(dims);
    if let Some(clip) = clip {
        result.to_mut()[clip.axis] = clip.extent;
    }
    result
}

fn regular_unlimited_axis(selection: &VirtualSelection) -> Option<(&RegularHyperslab, usize)> {
    let VirtualSelection::Regular(selection) = selection else {
        return None;
    };
    let mut axes = selection
        .count
        .iter()
        .zip(&selection.block)
        .enumerate()
        .filter_map(|(axis, (&count, &block))| {
            (count == u64::MAX || block == u64::MAX).then_some(axis)
        });
    let axis = axes.next()?;
    axes.next().is_none().then_some((selection, axis))
}

fn regular_unlimited_mapping_axes(
    mapping: &VirtualMapping,
) -> Option<((&RegularHyperslab, usize), (&RegularHyperslab, usize))> {
    Some((
        regular_unlimited_axis(&mapping.virtual_select)?,
        regular_unlimited_axis(&mapping.source_select)?,
    ))
}

fn regular_unlimited_slices(selection: &RegularHyperslab, axis: usize, extent: u64) -> u64 {
    let remaining = extent.saturating_sub(selection.start[axis]);
    let stride = selection.stride[axis].max(1);
    let block = selection.block[axis];
    if block >= stride {
        return remaining;
    }
    remaining / stride * block + (remaining % stride).min(block)
}

fn regular_extent_for_slices(
    selection: &RegularHyperslab,
    axis: usize,
    slices: u64,
    include_trailing_gap: bool,
) -> Result<u64> {
    let start = selection.start[axis];
    let stride = selection.stride[axis].max(1);
    let block = selection.block[axis];
    let extent = if slices == 0 {
        Some(if include_trailing_gap { start } else { 0 })
    } else if block >= stride {
        start.checked_add(slices)
    } else if block == 0 {
        None
    } else {
        let (blocks, tail) = if include_trailing_gap {
            (slices / block, slices % block)
        } else {
            ((slices - 1) / block, (slices - 1) % block + 1)
        };
        blocks
            .checked_mul(stride)
            .and_then(|offset| start.checked_add(offset))
            .and_then(|offset| offset.checked_add(tail))
    };
    extent.ok_or_else(|| Error::InvalidFormat("virtual unlimited selection extent overflow".into()))
}

struct PrintfMappingExtent {
    axis: usize,
    shape_extent: u64,
    block_end: Option<u64>,
}

enum SelectedVirtualExtent<'a> {
    Resolved(&'a [u64]),
    Stored,
}

type VirtualPointVisitor<'a> = dyn FnMut(&[u64]) -> Result<()> + 'a;

struct VirtualProjection {
    active: ActiveVirtualRead,
    mappings: Vec<ExpandedVirtualMapping>,
    path: Option<PathBuf>,
    resolved: Vec<u64>,
    sources: VirtualSourceCache,
}

struct VirtualSourceCacheEntry {
    dataset: Dataset,
    info: DatasetInfo,
    raw: Option<Vec<u8>>,
}

enum VirtualSourceData<'a> {
    Dataset {
        info: &'a DatasetInfo,
        raw: &'a [u8],
    },
    Selection {
        raw: Vec<u8>,
        len: usize,
    },
}

// Identity of a virtual dataset: its file and object header address.
#[derive(PartialEq)]
enum VirtualDatasetFile {
    Path(PathBuf),
    Memory(usize),
}

thread_local! {
    static ACTIVE_VIRTUAL_READS: RefCell<Vec<(VirtualDatasetFile, u64)>> =
        const { RefCell::new(Vec::new()) };
}

// Marks a virtual dataset as being read on this thread until dropped, so a
// mapping that leads back to it fails instead of recursing without bound.
struct ActiveVirtualRead {
    addr: u64,
}

impl ActiveVirtualRead {
    fn enter(file: VirtualDatasetFile, addr: u64) -> Result<Self> {
        ACTIVE_VIRTUAL_READS.with(|active| {
            let mut active = active.borrow_mut();
            if active
                .iter()
                .any(|(active_file, active_addr)| *active_addr == addr && *active_file == file)
            {
                return Err(Error::InvalidFormat(
                    "virtual dataset source mappings refer back to the virtual dataset".into(),
                ));
            }
            active.push((file, addr));
            Ok(Self { addr })
        })
    }
}

impl Drop for ActiveVirtualRead {
    fn drop(&mut self) {
        ACTIVE_VIRTUAL_READS.with(|active| {
            let mut active = active.borrow_mut();
            if let Some(index) = active.iter().rposition(|(_, addr)| *addr == self.addr) {
                active.remove(index);
            }
        });
    }
}

// Source files and datasets opened during one virtual dataset operation.
struct VirtualSourceCache {
    // The file holding the virtual dataset, used for same-file (".") sources.
    current: Option<File>,
    files: HashMap<PathBuf, File>,
    // Entry index by resolved source path and dataset name.
    indexes: HashMap<PathBuf, HashMap<String, usize>>,
    entries: Vec<VirtualSourceCacheEntry>,
}

impl VirtualSourceCache {
    fn new(current: Option<File>) -> Self {
        Self {
            current,
            files: HashMap::new(),
            indexes: HashMap::new(),
            entries: Vec::new(),
        }
    }

    fn source_info(
        &mut self,
        file_path: Option<&Path>,
        mapping: &VirtualMapping,
        access: &DatasetAccess,
    ) -> Result<&DatasetInfo> {
        let index = self.source_index(file_path, mapping, access)?;
        Ok(&self.entries[index].info)
    }

    fn source_raw(
        &mut self,
        file_path: Option<&Path>,
        mapping: &VirtualMapping,
        dest_info: &DatasetInfo,
        access: &DatasetAccess,
        source_clip: Option<AxisExtent>,
    ) -> Result<VirtualSourceData<'_>> {
        let index = self.source_index(file_path, mapping, access)?;
        let entry = &mut self.entries[index];
        Dataset::check_virtual_source_selection(
            &mapping.source_select,
            &entry.info.dataspace.dims,
            &mapping.dataset_name,
        )?;
        if entry.raw.is_none() && !matches!(mapping.source_select, VirtualSelection::All) {
            // Read only the selected source elements; a mapping may select a
            // few elements of a very large source.
            let element_size = usize_from_u64(
                u64::from(entry.info.datatype.size),
                "virtual source datatype size",
            )?;
            if element_size == 0 {
                return Err(Error::InvalidFormat(
                    "zero-sized virtual source datatype".into(),
                ));
            }
            let selection = &mapping.source_select;
            let dims = with_clipped_axis(&entry.info.dataspace.dims, source_clip);
            let extent = if entry.info.layout.layout_class == LayoutClass::Virtual {
                Dataset::nested_source_selection_extent(selection, &dims)?
            } else {
                None
            };
            let raw = entry.dataset.read_virtual_source_points(
                &entry.info,
                access,
                element_size,
                None,
                |point| {
                    Dataset::visit_virtual_selection_points(
                        selection,
                        extent.as_deref().unwrap_or(&dims),
                        point,
                    )
                },
            )?;
            let len = raw.len() / element_size;
            let raw = crate::hl::conversion::convert_between_datatypes(
                &raw,
                &entry.info.datatype,
                &dest_info.datatype,
            )?;
            return Ok(VirtualSourceData::Selection { raw, len });
        }
        if entry.raw.is_none() {
            let (_, _, source_bytes) = Dataset::raw_read_size(&entry.info)?;
            let mut source_raw = Dataset::allocate_raw_read_buffer(source_bytes)?;
            if entry.info.layout.layout_class == LayoutClass::Virtual {
                // A VDS used as a source uses the extent recorded in its
                // dataspace. Resolving a standalone VDS can enlarge that extent.
                entry.dataset.read_virtual_raw_into_with_info(
                    &entry.info,
                    access,
                    Some(&entry.info.dataspace.dims),
                    &mut source_raw,
                )?;
            } else {
                entry
                    .dataset
                    .read_raw_into_with_info(&entry.info, access, &mut source_raw)?;
            }
            entry.raw = Some(crate::hl::conversion::convert_between_datatypes(
                &source_raw,
                &entry.info.datatype,
                &dest_info.datatype,
            )?);
        }
        let raw = entry.raw.as_deref().ok_or_else(|| {
            Error::InvalidFormat("virtual source raw data was not cached after read".into())
        })?;
        Ok(VirtualSourceData::Dataset {
            info: &entry.info,
            raw,
        })
    }

    fn source_index(
        &mut self,
        file_path: Option<&Path>,
        mapping: &VirtualMapping,
        access: &DatasetAccess,
    ) -> Result<usize> {
        let source_path =
            Dataset::resolve_virtual_source_path(file_path, &mapping.file_name, access)?;
        if let Some(&index) = self
            .indexes
            .get(&source_path)
            .and_then(|indexes| indexes.get(mapping.dataset_name.as_str()))
        {
            return Ok(index);
        }

        let dataset = self
            .source_file(&source_path, &mapping.file_name)?
            .dataset(&mapping.dataset_name)?;
        let info = dataset.info()?;
        // libhdf5 can't open such a source (H5D__contig_check at open) and
        // treats it as missing (H5D__virtual_open_source_dset).
        if !dataset.contiguous_storage_fits_file(&info)? {
            return Err(Error::InvalidFormat(format!(
                "missing source dataset '{}': invalid dataset size, likely file corruption",
                mapping.dataset_name
            )));
        }
        let index = self.entries.len();
        self.entries.push(VirtualSourceCacheEntry {
            dataset,
            info,
            raw: None,
        });
        self.indexes
            .entry(source_path)
            .or_default()
            .insert(mapping.dataset_name.clone(), index);
        Ok(index)
    }

    fn source_file(&mut self, source_path: &Path, file_name: &str) -> Result<&File> {
        if file_name == "." {
            if let Some(current) = &self.current {
                return Ok(current);
            }
        }
        if !self.files.contains_key(source_path) {
            let file = File::open(source_path)?;
            self.files.insert(source_path.to_path_buf(), file);
        }
        self.files
            .get(source_path)
            .ok_or_else(|| Error::InvalidFormat("virtual source file was not cached".into()))
    }

    fn source_projection(
        &mut self,
        file_path: Option<&Path>,
        mapping: &VirtualMapping,
        access: &DatasetAccess,
        ordinals: &[u64],
        source_clip: Option<AxisExtent>,
    ) -> Result<(&VirtualSourceCacheEntry, Vec<Vec<u64>>)> {
        let index = self.source_index(file_path, mapping, access)?;
        let entry = &self.entries[index];
        let dims = with_clipped_axis(&entry.info.dataspace.dims, source_clip);
        let extent = if entry.info.layout.layout_class == LayoutClass::Virtual {
            Dataset::nested_source_selection_extent(&mapping.source_select, &dims)?
        } else {
            None
        };
        Dataset::check_virtual_source_rank(
            &mapping.source_select,
            &entry.info.dataspace.dims,
            &mapping.dataset_name,
        )?;
        let points = Dataset::virtual_selection_points_at(
            &mapping.source_select,
            extent.as_deref().unwrap_or(&dims),
            ordinals,
        )?;
        // H5D__virtual_check_source_bounds on the projected selection.
        if points.iter().any(|point| {
            point
                .iter()
                .zip(&entry.info.dataspace.dims)
                .any(|(&coord, &dim)| coord >= dim)
        }) {
            return Err(virtual_source_outside_extent(&mapping.dataset_name));
        }
        Ok((entry, points))
    }
}

/// Nesting limit for virtual datasets whose sources are themselves
/// virtual. A VDS that maps (directly or through others) to itself would
/// otherwise recurse until the stack overflows; libhdf5 crashes there.
const MAX_VIRTUAL_NESTING: usize = 32;

thread_local! {
    static VIRTUAL_READ_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// RAII guard counting nested virtual-dataset reads on this thread.
struct VirtualReadDepth;

impl VirtualReadDepth {
    fn enter() -> Result<Self> {
        VIRTUAL_READ_DEPTH.with(|depth| {
            if depth.get() >= MAX_VIRTUAL_NESTING {
                return Err(Error::InvalidFormat(
                    "virtual dataset sources nest too deeply (self-referencing mapping?)".into(),
                ));
            }
            depth.set(depth.get() + 1);
            Ok(VirtualReadDepth)
        })
    }
}

impl Drop for VirtualReadDepth {
    fn drop(&mut self) {
        VIRTUAL_READ_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

fn virtual_source_outside_extent(dataset_name: &str) -> Error {
    Error::InvalidFormat(format!(
        "virtual dataset mapping selects elements outside the extent of source dataset '{dataset_name}'"
    ))
}

fn virtual_selection_size_mismatch() -> Error {
    Error::InvalidFormat("virtual dataset source and destination selections differ in size".into())
}

fn inside_virtual_extent(point: &[u64], dims: &[u64]) -> bool {
    point.len() == dims.len() && point.iter().zip(dims).all(|(coord, dim)| coord < dim)
}

fn find_compound_field<'a>(
    datatype: &'a DatatypeMessage,
    name: &[u8],
) -> Result<Option<CompoundFieldView<'a>>> {
    for field in datatype.compound_fields_iter()? {
        let field = field?;
        if field.raw_name == name {
            return Ok(Some(field));
        }
    }
    Ok(None)
}

enum VirtualHeapFieldOrder {
    Identity,
    Compound(Vec<(usize, Self)>),
    Items(Box<Self>),
}

impl VirtualHeapFieldOrder {
    fn items(order: Self) -> Self {
        match order {
            Self::Identity => Self::Identity,
            order => Self::Items(Box::new(order)),
        }
    }

    fn apply(&self, value: &mut H5Value) -> Result<()> {
        match (self, value) {
            (Self::Identity, _) => {}
            (Self::Compound(order), H5Value::Compound(members)) => {
                let mut source: Vec<_> = members.drain(..).map(Some).collect();
                for (ordinal, order) in order {
                    let mut member = source
                        .get_mut(*ordinal)
                        .and_then(Option::take)
                        .ok_or_else(virtual_selection_size_mismatch)?;
                    order.apply(&mut member.1)?;
                    members.push(member);
                }
            }
            (Self::Items(order), H5Value::Array(items) | H5Value::VarLen(items)) => {
                for item in items {
                    order.apply(item)?;
                }
            }
            _ => return Err(virtual_selection_size_mismatch()),
        }
        Ok(())
    }
}

fn virtual_heap_field_order(
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
) -> Result<Option<VirtualHeapFieldOrder>> {
    use VirtualHeapFieldOrder::Identity;
    if source.class != destination.class {
        return Ok(
            (source.is_fixed_string() && destination.is_variable_string()).then_some(Identity),
        );
    }
    match source.class {
        DatatypeClass::VarLen
            if source.is_variable_string() || destination.is_variable_string() =>
        {
            Ok(
                (source.is_variable_string() && destination.is_variable_string())
                    .then_some(Identity),
            )
        }
        DatatypeClass::VarLen => match (source.vlen_base()?, destination.vlen_base()?) {
            (Some(source), Some(destination)) => {
                Ok(virtual_heap_field_order(&source, &destination)?
                    .map(VirtualHeapFieldOrder::items))
            }
            (None, None) => Ok(Some(Identity)),
            _ => Ok(None),
        },
        DatatypeClass::Compound => {
            let source = source.compound_fields_iter()?;
            let destination = destination.compound_fields_iter()?;
            if source.len() != destination.len() {
                return Ok(None);
            }
            let mut source = source
                .enumerate()
                .map(|(index, field)| {
                    let field = field?;
                    Ok((field.raw_name, (index, field)))
                })
                .collect::<Result<HashMap<_, _>>>()?;
            let mut identity = true;
            let mut orders = Vec::with_capacity(destination.len());
            for (index, destination) in destination.enumerate() {
                let destination = destination?;
                let Some((ordinal, source)) = source.remove(destination.raw_name) else {
                    return Ok(None);
                };
                let Some(order) =
                    virtual_heap_field_order(&source.datatype, &destination.datatype)?
                else {
                    return Ok(None);
                };
                identity &= ordinal == index && matches!(order, Identity);
                orders.push((ordinal, order));
            }
            Ok(Some(if identity {
                Identity
            } else {
                VirtualHeapFieldOrder::Compound(orders)
            }))
        }
        DatatypeClass::Array => {
            let source_dims = source.array_dims_iter()?.collect::<Result<Vec<_>>>()?;
            let destination_dims = destination.array_dims_iter()?.collect::<Result<Vec<_>>>()?;
            if source_dims != destination_dims {
                return Ok(None);
            }
            Ok(
                virtual_heap_field_order(&source.array_base()?, &destination.array_base()?)?
                    .map(VirtualHeapFieldOrder::items),
            )
        }
        _ => Ok((source.size == destination.size
            && source.class_bits == destination.class_bits
            && source.properties == destination.properties)
            .then_some(Identity)),
    }
}

enum VirtualSourceElementIndexes<'a> {
    All {
        len: usize,
    },
    Borrowed(&'a [Vec<u64>]),
    Owned(Vec<usize>),
    WithFill {
        indexes: Vec<Option<usize>>,
        fill: Vec<u8>,
    },
}

enum VirtualSourceElement<'a> {
    Data(usize),
    Fill(&'a [u8]),
}

impl VirtualSourceElementIndexes<'_> {
    fn len(&self) -> usize {
        match self {
            Self::All { len } => *len,
            Self::Borrowed(points) => points.len(),
            Self::Owned(indexes) => indexes.len(),
            Self::WithFill { indexes, .. } => indexes.len(),
        }
    }

    fn element(&self, index: usize, strides: &[usize]) -> Result<Option<VirtualSourceElement<'_>>> {
        match self {
            Self::All { len } => Ok((index < *len).then_some(VirtualSourceElement::Data(index))),
            Self::Borrowed(points) => points
                .get(index)
                .map(|point| Dataset::linear_index(point, strides).map(VirtualSourceElement::Data))
                .transpose(),
            Self::Owned(indexes) => Ok(indexes.get(index).copied().map(VirtualSourceElement::Data)),
            Self::WithFill { indexes, fill } => Ok(indexes.get(index).map(|index| {
                index.map_or(VirtualSourceElement::Fill(fill), VirtualSourceElement::Data)
            })),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum VirtualSelection {
    All,
    Points(Vec<Vec<u64>>),
    Regular(RegularHyperslab),
    Irregular(Vec<IrregularHyperslabBlock>),
}

#[derive(Debug, Clone)]
pub(super) struct RegularHyperslab {
    pub(super) start: Vec<u64>,
    pub(super) stride: Vec<u64>,
    pub(super) count: Vec<u64>,
    pub(super) block: Vec<u64>,
}

#[derive(Debug, Clone)]
pub(super) struct IrregularHyperslabBlock {
    pub(super) start: Vec<u64>,
    pub(super) block: Vec<u64>,
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
struct IrregularBlockCursor<'a> {
    // Keep coordinates first so the heap orders cursors by their next point.
    coords: Vec<u64>,
    start: &'a [u64],
    end: Vec<u64>,
}

impl<'a> IrregularBlockCursor<'a> {
    fn clipped(block: &'a IrregularHyperslabBlock, dims: &[u64]) -> Result<Option<Self>> {
        if block.start.len() != dims.len() || block.block.len() != dims.len() {
            return Err(Error::InvalidFormat(
                "virtual hyperslab rank does not match dataspace".into(),
            ));
        }
        let end = block
            .start
            .iter()
            .zip(&block.block)
            .zip(dims)
            .map(|((&start, &len), &extent)| {
                if len == 0 {
                    return Ok(start);
                }
                let last = start.checked_add(len - 1).ok_or_else(|| {
                    Error::InvalidFormat("virtual irregular hyperslab coordinate overflow".into())
                })?;
                Ok(last.saturating_add(1).min(extent))
            })
            .collect::<Result<Vec<_>>>()?;
        if block
            .start
            .iter()
            .zip(&end)
            .any(|(start, end)| start >= end)
        {
            return Ok(None);
        }
        Ok(Some(Self {
            coords: block.start.clone(),
            start: &block.start,
            end,
        }))
    }

    fn advance(&mut self) -> bool {
        for dim in (0..self.coords.len()).rev() {
            self.coords[dim] += 1;
            if self.coords[dim] < self.end[dim] {
                return true;
            }
            self.coords[dim] = self.start[dim];
        }
        false
    }
}

impl Dataset {
    /// H5D__contig_check: contiguous storage at a defined address must hold
    /// the whole extent within the file.
    fn contiguous_storage_fits_file(&self, info: &DatasetInfo) -> Result<bool> {
        if info.layout.layout_class != LayoutClass::Contiguous || info.external_file_list.is_some()
        {
            return Ok(true);
        }
        let Some(addr) = info
            .layout
            .contiguous_addr
            .filter(|&addr| !crate::io::reader::is_undef_addr(addr))
        else {
            return Ok(true);
        };
        let Some(data_size) =
            Self::dataspace_element_count(info.dataspace.space_type, &info.dataspace.dims)
                .ok()
                .and_then(|count| count.checked_mul(u64::from(info.datatype.size)))
        else {
            return Ok(false);
        };
        let Some(end) = addr.checked_add(data_size) else {
            return Ok(false);
        };
        Ok(end <= self.inner.lock().reader.len()?)
    }

    fn enter_virtual_read(&self) -> Result<ActiveVirtualRead> {
        let path = self.inner.lock().path.clone();
        let file = match path {
            Some(path) => VirtualDatasetFile::Path(path.canonicalize().unwrap_or(path)),
            None => VirtualDatasetFile::Memory(std::sync::Arc::as_ptr(&self.inner) as usize),
        };
        ActiveVirtualRead::enter(file, self.addr)
    }

    /// Source cache for one operation on this virtual dataset. Same-file
    /// sources reuse this dataset's open file instead of reopening it.
    fn virtual_source_cache(&self) -> VirtualSourceCache {
        VirtualSourceCache::new(Some(File::from_inner(self.inner.clone())))
    }

    pub(crate) fn virtual_mapping_infos_with_info_into(
        &self,
        info: &DatasetInfo,
        out: &mut Vec<VirtualMappingInfo>,
    ) -> Result<()> {
        if info.layout.layout_class != LayoutClass::Virtual {
            out.clear();
            return Ok(());
        }
        let mut guard = self.inner.lock();
        let heap_addr = info.layout.virtual_heap_addr.ok_or_else(|| {
            Error::InvalidFormat("virtual dataset missing global heap address".into())
        })?;
        let heap_index = info.layout.virtual_heap_index.ok_or_else(|| {
            Error::InvalidFormat("virtual dataset missing global heap index".into())
        })?;
        let mut heap_data = Vec::new();
        crate::format::global_heap::read_global_heap_object_into(
            &mut guard.reader,
            &crate::format::global_heap::GlobalHeapRef {
                collection_addr: heap_addr,
                object_index: heap_index,
            },
            &mut heap_data,
        )?;
        let sizeof_size = usize::from(guard.reader.sizeof_size());
        drop(guard);

        let mappings = Self::decode_virtual_mappings(&heap_data, sizeof_size)?;
        let mut next = Vec::new();
        next.try_reserve_exact(mappings.len()).map_err(|err| {
            Error::InvalidFormat(format!("virtual mapping output allocation failed: {err}"))
        })?;
        next.extend(
            mappings
                .into_iter()
                .map(Self::virtual_mapping_info_from_mapping),
        );
        out.try_reserve_exact(next.len()).map_err(|err| {
            Error::InvalidFormat(format!("virtual mapping output allocation failed: {err}"))
        })?;
        out.clear();
        out.extend(next);
        Ok(())
    }

    fn virtual_mapping_info_from_mapping(mapping: VirtualMapping) -> VirtualMappingInfo {
        VirtualMappingInfo {
            file_name: mapping.file_name,
            dataset_name: mapping.dataset_name,
            source_select: Self::virtual_selection_info_from_selection(mapping.source_select),
            virtual_select: Self::virtual_selection_info_from_selection(mapping.virtual_select),
        }
    }

    fn virtual_selection_info_from_selection(selection: VirtualSelection) -> VirtualSelectionInfo {
        match selection {
            VirtualSelection::All => VirtualSelectionInfo::All,
            VirtualSelection::Points(points) => VirtualSelectionInfo::Points(points),
            VirtualSelection::Regular(regular) => VirtualSelectionInfo::Regular {
                start: regular.start,
                stride: regular.stride,
                count: regular.count,
                block: regular.block,
            },
            VirtualSelection::Irregular(blocks) => VirtualSelectionInfo::Irregular(
                blocks
                    .into_iter()
                    .map(|block| IrregularHyperslabBlockInfo {
                        start: block.start,
                        block: block.block,
                    })
                    .collect(),
            ),
        }
    }

    pub(super) fn virtual_shape_with_info(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<Vec<u64>> {
        let mut guard = self.inner.lock();
        let heap_addr = info.layout.virtual_heap_addr.ok_or_else(|| {
            Error::InvalidFormat("virtual dataset missing global heap address".into())
        })?;
        let heap_index = info.layout.virtual_heap_index.ok_or_else(|| {
            Error::InvalidFormat("virtual dataset missing global heap index".into())
        })?;
        let path = guard.anchored_path();
        let mut heap_data = Vec::new();
        crate::format::global_heap::read_global_heap_object_into(
            &mut guard.reader,
            &crate::format::global_heap::GlobalHeapRef {
                collection_addr: heap_addr,
                object_index: heap_index,
            },
            &mut heap_data,
        )?;
        let sizeof_size = usize::from(guard.reader.sizeof_size());
        drop(guard);

        let mappings = Self::decode_virtual_mappings(&heap_data, sizeof_size)?;
        let mut source_cache = self.virtual_source_cache();
        let mut mappings = Self::expand_virtual_printf_mappings(
            &mappings,
            path.as_deref(),
            access,
            &mut source_cache,
        )?;
        Self::virtual_output_dims_with_cache(
            &mut mappings,
            path.as_deref(),
            info,
            access,
            &mut source_cache,
        )
    }

    pub(super) fn read_virtual_dataset(
        &self,
        heap_data: &[u8],
        sizeof_size: usize,
        file_path: Option<&Path>,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<Vec<u8>> {
        let _depth = VirtualReadDepth::enter()?;
        let _active = self.enter_virtual_read()?;
        let mappings = Self::decode_virtual_mappings(heap_data, sizeof_size)?;
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;

        let mut source_cache = self.virtual_source_cache();
        let mut mappings =
            Self::expand_virtual_printf_mappings(&mappings, file_path, access, &mut source_cache)?;
        let output_dims = Self::virtual_output_dims_with_cache(
            &mut mappings,
            file_path,
            info,
            access,
            &mut source_cache,
        )?;
        let total_elements = usize_from_u64(
            Self::dataspace_element_count(info.dataspace.space_type, &output_dims)?,
            "virtual dataset element count",
        )?;
        let mut output = Self::filled_data(total_elements, element_size, info)?;
        Self::populate_virtual_dataset_output(
            mappings,
            file_path,
            info,
            access,
            &output_dims,
            &output_dims,
            element_size,
            &mut output,
            &mut source_cache,
        )?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_virtual_dataset_into(
        &self,
        heap_data: &[u8],
        sizeof_size: usize,
        file_path: Option<&Path>,
        info: &DatasetInfo,
        access: &DatasetAccess,
        stored_extent: Option<&[u64]>,
        output: &mut [u8],
    ) -> Result<()> {
        let _depth = VirtualReadDepth::enter()?;
        let _active = self.enter_virtual_read()?;
        let mappings = Self::decode_virtual_mappings(heap_data, sizeof_size)?;
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;

        let mut source_cache = self.virtual_source_cache();
        let mut mappings =
            Self::expand_virtual_printf_mappings(&mappings, file_path, access, &mut source_cache)?;
        let resolved_dims = Self::virtual_output_dims_with_cache(
            &mut mappings,
            file_path,
            info,
            access,
            &mut source_cache,
        )?;
        let output_dims = stored_extent.unwrap_or(&resolved_dims);
        let total_elements = usize_from_u64(
            Self::dataspace_element_count(info.dataspace.space_type, output_dims)?,
            "virtual dataset element count",
        )?;
        let expected = total_elements
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("virtual dataset byte size overflow".into()))?;
        if output.len() != expected {
            return Err(Error::InvalidFormat(format!(
                "raw output buffer has {} bytes, expected {expected}",
                output.len()
            )));
        }
        let mut staged = vec![0u8; output.len()];
        Self::filled_data_into(total_elements, element_size, info, &mut staged)?;
        Self::populate_virtual_dataset_output(
            mappings,
            file_path,
            info,
            access,
            &resolved_dims,
            output_dims,
            element_size,
            &mut staged,
            &mut source_cache,
        )?;
        output.copy_from_slice(&staged);
        Ok(())
    }

    pub(super) fn read_virtual_dataset_selection(
        &self,
        info: &DatasetInfo,
        shape: &[u64],
        selection: &Selection,
        count: usize,
        access: &DatasetAccess,
    ) -> Result<Vec<u8>> {
        let _depth = VirtualReadDepth::enter()?;
        let request = VirtualRequest::from_selection(selection, shape, count)?;
        self.read_virtual_dataset_points(
            info,
            SelectedVirtualExtent::Resolved(shape),
            count,
            access,
            &request,
        )
    }

    pub(super) fn read_virtual_first_raw(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<Vec<u8>> {
        let _depth = VirtualReadDepth::enter()?;
        let projection = self.virtual_projection(info, access)?;
        let count = Self::dataspace_element_count(info.dataspace.space_type, &projection.resolved)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let request = VirtualRequest::first(projection.resolved.len());
        Self::read_projected_virtual_raw_points(info, projection, 1, access, &request)
    }

    pub(super) fn read_virtual_strings(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        first_only: bool,
    ) -> Result<Vec<String>> {
        let _depth = VirtualReadDepth::enter()?;
        let projection = self.virtual_projection(info, access)?;
        let shape = projection.resolved.clone();
        let count = Self::dataspace_element_count(info.dataspace.space_type, &shape)?;
        let count = if first_only { count.min(1) } else { count };
        let count = usize_from_u64(count, "virtual dataset string count")?;
        let request = if first_only && count != 0 {
            VirtualRequest::first(shape.len())
        } else {
            VirtualRequest::all(&shape, count)?
        };
        Self::read_virtual_value_points(
            projection,
            count,
            access,
            &request,
            |entry, points| {
                entry
                    .dataset
                    .read_projected_virtual_strings(&entry.info, access, points)
            },
            || self.virtual_string_fill(info),
        )
    }

    fn read_virtual_value_points<T: Clone>(
        projection: VirtualProjection,
        count: usize,
        access: &DatasetAccess,
        request: &VirtualRequest,
        mut read_source: impl FnMut(&VirtualSourceCacheEntry, &[Vec<u64>]) -> Result<Vec<T>>,
        fill: impl FnOnce() -> Result<T>,
    ) -> Result<Vec<T>> {
        let mut output = Vec::new();
        output.try_reserve_exact(count).map_err(|err| {
            Error::InvalidFormat(format!("virtual dataset value allocation failed: {err}"))
        })?;
        output.resize_with(count, || None);
        Self::apply_virtual_projection(projection, request, access, |entry, points, matches| {
            let values = read_source(entry, points)?;
            for (src, dest) in matches {
                output[dest] = Some(
                    values
                        .get(src)
                        .ok_or_else(virtual_selection_size_mismatch)?
                        .clone(),
                );
            }
            Ok(())
        })?;

        let fill = output.iter().any(Option::is_none).then(fill).transpose()?;
        output
            .into_iter()
            .map(|value| {
                value
                    .or_else(|| fill.clone())
                    .ok_or_else(virtual_selection_size_mismatch)
            })
            .collect()
    }

    fn read_stored_virtual_values<T: Clone>(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        points: &[Vec<u64>],
        read_source: impl FnMut(&VirtualSourceCacheEntry, &[Vec<u64>]) -> Result<Vec<T>>,
        fill: impl Fn() -> Result<T>,
    ) -> Result<Vec<T>> {
        let inside = points
            .iter()
            .filter(|point| inside_virtual_extent(point, &info.dataspace.dims));
        let count = inside.clone().count();
        let values = if count == 0 {
            Vec::new()
        } else {
            let projection = self.virtual_projection(info, access)?;
            let request = VirtualRequest::Points(VirtualRequestedPoints::collect(
                info.dataspace.dims.len(),
                count,
                |visit| {
                    for point in inside {
                        visit(point)?;
                    }
                    Ok(())
                },
            )?);
            Self::read_virtual_value_points(
                projection,
                count,
                access,
                &request,
                read_source,
                &fill,
            )?
        };
        if count == points.len() {
            return Ok(values);
        }
        let fill = fill()?;
        let mut values = values.into_iter();
        points
            .iter()
            .map(|point| {
                if inside_virtual_extent(point, &info.dataspace.dims) {
                    values.next().ok_or_else(virtual_selection_size_mismatch)
                } else {
                    Ok(fill.clone())
                }
            })
            .collect()
    }

    fn virtual_string_fill(&self, info: &DatasetInfo) -> Result<String> {
        let size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let raw = Self::filled_data(1, size, info)?;
        let mut fill = String::new();
        self.visit_vlen_string_descriptors(info, &raw, |value| {
            fill.push_str(value);
            Ok(false)
        })?;
        Ok(fill)
    }

    fn read_projected_virtual_strings(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        points: &[Vec<u64>],
    ) -> Result<Vec<String>> {
        let variable = info.datatype.is_variable_string();
        if !variable && !info.datatype.is_fixed_string() {
            return Err(Error::Unsupported(
                "virtual variable-length string source requires a string datatype".into(),
            ));
        }
        if variable && info.layout.layout_class == LayoutClass::Virtual {
            return self.read_stored_virtual_values(
                info,
                access,
                points,
                |entry, points| {
                    entry
                        .dataset
                        .read_projected_virtual_strings(&entry.info, access, points)
                },
                || self.virtual_string_fill(info),
            );
        }

        let raw = self.read_projected_virtual_source(info, access, points)?;
        let mut values = Vec::with_capacity(points.len());
        let mut visit = |value: &str| {
            values.push(value.to_owned());
            Ok(true)
        };
        if variable {
            self.visit_vlen_string_descriptors(info, &raw, &mut visit)?;
        } else {
            let size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            let padding = info.datatype.string_padding().unwrap_or(1);
            visit_fixed_string_chunks_until(&raw, size, padding, &mut visit)?;
        }
        Ok(values)
    }

    pub(super) fn read_virtual_field_values(
        &self,
        info: &DatasetInfo,
        field: &CompoundFieldView<'_>,
        access: &DatasetAccess,
    ) -> Result<Vec<H5Value>> {
        let _depth = VirtualReadDepth::enter()?;
        let projection = self.virtual_projection(info, access)?;
        let shape = projection.resolved.clone();
        let count = Self::dataspace_element_count(info.dataspace.space_type, &shape)?;
        let count = usize_from_u64(count, "virtual dataset field count")?;
        let request = VirtualRequest::all(&shape, count)?;
        Self::read_virtual_value_points(
            projection,
            count,
            access,
            &request,
            |entry, points| {
                self.read_projected_virtual_field_values(info, field, entry, access, points)
            },
            || self.virtual_field_fill(info, field, true),
        )
    }

    fn read_projected_virtual_field_values(
        &self,
        info: &DatasetInfo,
        field: &CompoundFieldView<'_>,
        source: &VirtualSourceCacheEntry,
        access: &DatasetAccess,
        points: &[Vec<u64>],
    ) -> Result<Vec<H5Value>> {
        let Some(source_field) = find_compound_field(&source.info.datatype, field.raw_name)? else {
            let fill = self.virtual_field_fill(info, field, false)?;
            return Ok(vec![fill; points.len()]);
        };
        let Some(order) = virtual_heap_field_order(&source_field.datatype, &field.datatype)? else {
            return Err(Error::Unsupported(format!(
                "virtual compound heap field '{}' requires compatible source and destination types",
                field.name
            )));
        };
        if source.info.layout.layout_class == LayoutClass::Virtual {
            let mut values = source.dataset.read_stored_virtual_values(
                &source.info,
                access,
                points,
                |entry, points| {
                    source.dataset.read_projected_virtual_field_values(
                        &source.info,
                        &source_field,
                        entry,
                        access,
                        points,
                    )
                },
                || {
                    source
                        .dataset
                        .virtual_field_fill(&source.info, &source_field, true)
                },
            )?;
            for value in &mut values {
                order.apply(value)?;
            }
            return Ok(values);
        }

        let raw = source
            .dataset
            .read_projected_virtual_source(&source.info, access, points)?;
        let mut values = Vec::with_capacity(points.len());
        source.dataset.visit_raw_compound_values(
            &source.info,
            &source_field,
            &raw,
            |mut value| {
                order.apply(&mut value)?;
                values.push(value);
                Ok(())
            },
        )?;
        Ok(values)
    }

    fn virtual_field_fill(
        &self,
        info: &DatasetInfo,
        field: &CompoundFieldView<'_>,
        dataset_fill: bool,
    ) -> Result<H5Value> {
        let size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let raw = if dataset_fill {
            Self::filled_data(1, size, info)?
        } else {
            Self::allocate_raw_read_buffer(size)?
        };
        let mut fill = None;
        self.visit_raw_compound_values(info, field, &raw, |value| {
            fill = Some(value);
            Ok(())
        })?;
        fill.ok_or_else(virtual_selection_size_mismatch)
    }

    fn read_virtual_dataset_points(
        &self,
        info: &DatasetInfo,
        extent: SelectedVirtualExtent<'_>,
        count: usize,
        access: &DatasetAccess,
        request: &VirtualRequest,
    ) -> Result<Vec<u8>> {
        let projection = self.virtual_projection(info, access)?;
        if let SelectedVirtualExtent::Resolved(shape) = extent {
            if projection.resolved != shape {
                return Err(Error::InvalidFormat(
                    "selection shape does not match the dataset".into(),
                ));
            }
        }
        Self::read_projected_virtual_raw_points(info, projection, count, access, request)
    }

    fn read_projected_virtual_raw_points(
        info: &DatasetInfo,
        projection: VirtualProjection,
        count: usize,
        access: &DatasetAccess,
        request: &VirtualRequest,
    ) -> Result<Vec<u8>> {
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let mut output = Self::filled_data(count, element_size, info)?;
        Self::apply_virtual_projection(projection, request, access, |entry, points, matches| {
            let raw = entry
                .dataset
                .read_projected_virtual_source(&entry.info, access, points)?;
            let raw = crate::hl::conversion::convert_between_datatypes(
                &raw,
                &entry.info.datatype,
                &info.datatype,
            )?;
            for (src, dest) in matches {
                Self::copy_virtual_element(&raw, src, dest, element_size, &mut output)?;
            }
            Ok(())
        })?;
        Ok(output)
    }

    fn virtual_projection(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<VirtualProjection> {
        let reference = crate::format::global_heap::GlobalHeapRef {
            collection_addr: info.layout.virtual_heap_addr.ok_or_else(|| {
                Error::InvalidFormat("virtual dataset missing global heap address".into())
            })?,
            object_index: info.layout.virtual_heap_index.ok_or_else(|| {
                Error::InvalidFormat("virtual dataset missing global heap index".into())
            })?,
        };
        let (heap, size_width, path) = {
            let mut guard = self.inner.lock();
            let heap =
                crate::format::global_heap::read_global_heap_object(&mut guard.reader, &reference)?;
            (
                heap,
                usize::from(guard.reader.sizeof_size()),
                guard.anchored_path(),
            )
        };
        let active = self.enter_virtual_read()?;
        let mappings = Self::decode_virtual_mappings(&heap, size_width)?;
        let mut sources = self.virtual_source_cache();
        let mut mappings =
            Self::expand_virtual_printf_mappings(&mappings, path.as_deref(), access, &mut sources)?;
        let resolved = Self::virtual_output_dims_with_cache(
            &mut mappings,
            path.as_deref(),
            info,
            access,
            &mut sources,
        )?;
        Ok(VirtualProjection {
            active,
            mappings,
            path,
            resolved,
            sources,
        })
    }

    fn apply_virtual_projection(
        projection: VirtualProjection,
        request: &VirtualRequest,
        access: &DatasetAccess,
        mut copy_mapping: impl FnMut(
            &VirtualSourceCacheEntry,
            &[Vec<u64>],
            Vec<(usize, usize)>,
        ) -> Result<()>,
    ) -> Result<()> {
        let VirtualProjection {
            active: _active,
            mappings,
            path,
            resolved,
            mut sources,
        } = projection;

        for ExpandedVirtualMapping {
            mapping,
            printf_extent,
            regular_clip,
        } in mappings
        {
            let Some(dims) = Self::virtual_mapping_selection_dims(
                &mapping,
                printf_extent,
                regular_clip,
                &resolved,
            )?
            else {
                continue;
            };
            let clip = matches!(dims, Cow::Owned(_)).then_some(resolved.as_slice());
            let mut matched =
                Self::virtual_mapping_ordinals(&mapping.virtual_select, &dims, request, clip)?;
            if matched.is_empty() {
                continue;
            }
            matched.sort_unstable();
            let mut ordinals = matched
                .iter()
                .map(|&(ordinal, _)| ordinal)
                .collect::<Vec<_>>();
            ordinals.dedup();
            let result = sources.source_projection(
                path.as_deref(),
                &mapping,
                access,
                &ordinals,
                regular_clip.map(|clip| clip.source),
            );
            let (entry, points) = match result {
                Ok(result) => result,
                Err(err) if Self::should_fill_missing_virtual_source(&err, access) => continue,
                Err(err) => return Err(err),
            };
            let mut source = 0;
            let positions = matched
                .into_iter()
                .map(|(ordinal, dest)| {
                    if ordinals[source] != ordinal {
                        source += 1;
                    }
                    (source, dest)
                })
                .collect();
            match copy_mapping(entry, &points, positions) {
                Ok(()) => {}
                Err(err) if Self::should_fill_missing_virtual_source(&err, access) => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    fn virtual_mapping_selection_dims<'a>(
        mapping: &VirtualMapping,
        extent: Option<PrintfMappingExtent>,
        regular_clip: Option<RegularMappingClip>,
        resolved_dims: &'a [u64],
    ) -> Result<Option<Cow<'a, [u64]>>> {
        if let Some(clip) = regular_clip {
            if Self::virtual_selection_start(&mapping.virtual_select, clip.target.axis)
                >= clip.target.extent
            {
                return Ok(None);
            }
            return Ok(Some(with_clipped_axis(resolved_dims, Some(clip.target))));
        }
        let mut dims = Cow::Borrowed(resolved_dims);
        if let Some((axis, block_end)) =
            extent.and_then(|extent| extent.block_end.map(|end| (extent.axis, end)))
        {
            let resolved = *resolved_dims.get(axis).ok_or_else(|| {
                Error::InvalidFormat("VDS printf block axis exceeds dataset rank".into())
            })?;
            if Self::virtual_selection_start(&mapping.virtual_select, axis) >= resolved {
                return Ok(None);
            }
            if block_end > resolved {
                // Preserve original source ordinals for the clipped finite block.
                dims.to_mut()[axis] = block_end;
            }
        }
        Ok(Some(dims))
    }

    fn virtual_selection_axes(
        selection: &VirtualSelection,
        dims: &[u64],
    ) -> Result<Option<Vec<VirtualSelectionAxis>>> {
        let regular = match selection {
            VirtualSelection::All => {
                return Ok(Some(
                    dims.iter()
                        .map(|&len| VirtualSelectionAxis {
                            start: 0,
                            stride: 1,
                            block: len,
                            len,
                        })
                        .collect(),
                ));
            }
            VirtualSelection::Regular(regular) => regular,
            _ => return Ok(None),
        };
        if [
            regular.start.len(),
            regular.stride.len(),
            regular.count.len(),
            regular.block.len(),
        ]
        .iter()
        .any(|&rank| rank != dims.len())
        {
            return Err(Error::InvalidFormat(
                "virtual hyperslab rank does not match dataspace".into(),
            ));
        }
        let mut axes = Vec::with_capacity(dims.len());
        for (axis, &extent) in dims.iter().enumerate() {
            let start = regular.start[axis];
            let stride = regular.stride[axis].max(1);
            let remaining = extent.saturating_sub(start);
            if start > extent
                && (regular.count[axis] == u64::MAX || regular.block[axis] == u64::MAX)
            {
                Self::virtual_hyperslab_remaining(extent, start)?;
            }
            let count = regular.count[axis].min(remaining.div_ceil(stride));
            let block = if regular.block[axis] == u64::MAX {
                remaining
            } else {
                regular.block[axis]
            };
            if count > 1 && block > stride {
                return Ok(None);
            }
            let len = if count == 0 {
                0
            } else {
                let before_last = count - 1;
                before_last * block + (remaining - before_last * stride).min(block)
            };
            axes.push(VirtualSelectionAxis {
                start,
                stride,
                block,
                len,
            });
        }
        Ok(Some(axes))
    }

    fn virtual_mapping_ordinals(
        selection: &VirtualSelection,
        dims: &[u64],
        request: &VirtualRequest,
        clip: Option<&[u64]>,
    ) -> Result<Vec<(u64, usize)>> {
        let mut matched = Vec::new();
        if let Some(axes) = Self::virtual_selection_axes(selection, dims)? {
            request.match_regular(&axes, clip, &mut matched)?;
        } else {
            if let Some((low, high)) = Self::irregular_selection_bounds(selection, dims.len()) {
                if !request.may_intersect(&low, &high) {
                    return Ok(matched);
                }
            }
            request.match_visited(
                clip,
                |visit| Self::visit_virtual_selection_points(selection, dims, visit),
                &mut matched,
            )?;
        }
        Ok(matched)
    }

    /// Half-open bounding box of an irregular hyperslab selection.
    fn irregular_selection_bounds(
        selection: &VirtualSelection,
        rank: usize,
    ) -> Option<(Vec<u64>, Vec<u64>)> {
        let VirtualSelection::Irregular(blocks) = selection else {
            return None;
        };
        let mut low = vec![u64::MAX; rank];
        let mut high = vec![0u64; rank];
        for block in blocks {
            if block.start.len() != rank || block.block.len() != rank {
                return None;
            }
            for dim in 0..rank {
                low[dim] = low[dim].min(block.start[dim]);
                high[dim] = high[dim].max(block.start[dim].saturating_add(block.block[dim]));
            }
        }
        Some((low, high))
    }

    fn virtual_selection_points_at(
        selection: &VirtualSelection,
        dims: &[u64],
        ordinals: &[u64],
    ) -> Result<Vec<Vec<u64>>> {
        let mut points = Vec::with_capacity(ordinals.len());
        if let Some(axes) = Self::virtual_selection_axes(selection, dims)? {
            for &ordinal in ordinals {
                let mut remainder = ordinal;
                let mut point = vec![0; axes.len()];
                for (axis, coord) in axes.iter().zip(&mut point).rev() {
                    if axis.len == 0 {
                        return Err(virtual_selection_size_mismatch());
                    }
                    *coord = axis.coordinate(remainder % axis.len);
                    remainder /= axis.len;
                }
                if remainder != 0 {
                    return Err(virtual_selection_size_mismatch());
                }
                points.push(point);
            }
        } else if let VirtualSelection::Points(source) = selection {
            Self::validate_virtual_point_coords(source, dims)?;
            for &ordinal in ordinals {
                let point = source
                    .get(usize_from_u64(ordinal, "virtual selection ordinal")?)
                    .ok_or_else(virtual_selection_size_mismatch)?;
                points.push(point.clone());
            }
        } else {
            let mut ordinal = 0u64;
            Self::visit_virtual_selection_points(selection, dims, |point| {
                if ordinals.get(points.len()) == Some(&ordinal) {
                    points.push(point.to_vec());
                }
                ordinal = ordinal.checked_add(1).ok_or_else(|| {
                    Error::InvalidFormat("virtual selection ordinal overflow".into())
                })?;
                Ok(())
            })?;
            if points.len() != ordinals.len() {
                return Err(virtual_selection_size_mismatch());
            }
        }
        Ok(points)
    }

    fn read_nested_virtual_projection(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        element_size: usize,
        visit_points: impl FnOnce(&mut VirtualPointVisitor<'_>) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let rank = info.dataspace.dims.len();
        let mut inside_coords = Vec::new();
        let mut inside = Vec::new();
        let mut count = 0usize;
        visit_points(&mut |point| {
            if inside_virtual_extent(point, &info.dataspace.dims) {
                inside_coords.extend_from_slice(point);
                inside.push(count);
            }
            count = count.checked_add(1).ok_or_else(|| {
                Error::InvalidFormat("virtual source selection size overflow".into())
            })?;
            Ok(())
        })?;

        // The stored extent controls which cells the outer VDS can see, even
        // when this inner VDS would expose more cells as a standalone dataset.
        let mut output = Self::filled_data(count, element_size, info)?;
        if inside.is_empty() {
            return Ok(output);
        }
        let request = VirtualRequest::Points(VirtualRequestedPoints::collect(
            rank,
            inside.len(),
            |visit| {
                if rank == 0 {
                    for _ in &inside {
                        visit(&[])?;
                    }
                    return Ok(());
                }
                for point in inside_coords.chunks_exact(rank) {
                    visit(point)?;
                }
                Ok(())
            },
        )?);
        let raw = self.read_virtual_dataset_points(
            info,
            SelectedVirtualExtent::Stored,
            inside.len(),
            access,
            &request,
        )?;
        for (src, dest) in inside.into_iter().enumerate() {
            Self::copy_virtual_element(&raw, src, dest, element_size, &mut output)?;
        }
        Ok(output)
    }

    fn read_projected_virtual_source(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        points: &[Vec<u64>],
    ) -> Result<Vec<u8>> {
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        self.read_virtual_source_points(info, access, element_size, Some(points.len()), |point| {
            for coords in points {
                point(coords)?;
            }
            Ok(())
        })
    }

    /// Read the visited source elements, in visit order, without reading the
    /// rest of the source dataset.
    fn read_virtual_source_points(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        element_size: usize,
        expected_count: Option<usize>,
        visit: impl FnOnce(&mut VirtualPointVisitor<'_>) -> Result<()>,
    ) -> Result<Vec<u8>> {
        if element_size == 0 {
            return Err(Error::InvalidFormat(
                "zero-sized virtual source datatype".into(),
            ));
        }
        if info.layout.layout_class == LayoutClass::Virtual {
            return self.read_nested_virtual_projection(info, access, element_size, visit);
        }
        if info.layout.layout_class == LayoutClass::Chunked {
            return self.read_chunked_gather_from_points(info, element_size, expected_count, visit);
        }
        let addr = info.layout.contiguous_addr;
        if info.layout.layout_class == LayoutClass::Contiguous
            && addr.is_some_and(crate::io::reader::is_undef_addr)
        {
            return if info.external_file_list.is_some() {
                self.read_external_raw_selection(info, access, element_size, visit)
            } else {
                let mut count = 0usize;
                visit(&mut |_| {
                    count = count.checked_add(1).ok_or_else(|| {
                        Error::InvalidFormat("virtual source selection size overflow".into())
                    })?;
                    Ok(())
                })?;
                Self::filled_data(count, element_size, info)
            };
        }

        let mut raw = Vec::new();
        if let Some(count) = expected_count {
            let len = count.checked_mul(element_size).ok_or_else(|| {
                Error::InvalidFormat("virtual source selection size overflow".into())
            })?;
            raw.try_reserve_exact(len).map_err(|err| {
                Error::InvalidFormat(format!("virtual source allocation failed: {err}"))
            })?;
        }
        let mut guard = self.inner.lock();
        // Every selected element is read from the source's storage, so an
        // element larger than that storage (or storage past the end of the
        // file) is a corrupt header, not a reason to allocate.
        let element_bytes = u64::try_from(element_size)
            .map_err(|_| Error::InvalidFormat("virtual source element size overflow".into()))?;
        match info.layout.layout_class {
            LayoutClass::Compact => {
                let stored = info.layout.compact_data.as_deref().map_or(0, <[u8]>::len);
                if element_size > stored {
                    return Err(Error::InvalidFormat(
                        "virtual source element is larger than its compact data".into(),
                    ));
                }
            }
            LayoutClass::Contiguous => {
                let (Some(addr), Some(size)) =
                    (info.layout.contiguous_addr, info.layout.contiguous_size)
                else {
                    return Err(Error::InvalidFormat(
                        "contiguous virtual source has no storage".into(),
                    ));
                };
                if element_bytes > size {
                    return Err(Error::InvalidFormat(
                        "virtual source element is larger than its storage".into(),
                    ));
                }
                guard
                    .reader
                    .ensure_range_in_file(addr, size, "contiguous virtual source")?;
            }
            _ => {}
        }
        visit_contiguous_selection_runs(
            &info.dataspace.dims,
            element_size,
            visit,
            |offset, len| {
                let written = raw.len();
                let end = written.checked_add(len).ok_or_else(|| {
                    Error::InvalidFormat("virtual source selection size overflow".into())
                })?;
                raw.resize(end, 0);
                let dst = &mut raw[written..];
                match info.layout.layout_class {
                    LayoutClass::Compact => {
                        let data = info.layout.compact_data.as_deref().ok_or_else(|| {
                            Error::InvalidFormat("compact virtual source has no data".into())
                        })?;
                        let offset = usize_from_u64(offset, "virtual source byte offset")?;
                        let data =
                            checked_byte_window(data, offset, len, "virtual compact source range")?
                                .ok_or_else(|| {
                                    Error::InvalidFormat(
                                        "compact virtual source is truncated".into(),
                                    )
                                })?;
                        dst.copy_from_slice(data);
                    }
                    LayoutClass::Contiguous => {
                        let addr = addr.ok_or_else(|| {
                            Error::InvalidFormat("contiguous virtual source has no address".into())
                        })?;
                        let len = u64_from_usize(len, "virtual source range length")?;
                        let end = offset.checked_add(len).ok_or_else(|| {
                            Error::InvalidFormat("virtual source range overflow".into())
                        })?;
                        if info.layout.contiguous_size.is_some_and(|size| end > size) {
                            return Err(Error::InvalidFormat(
                                "contiguous virtual source is truncated".into(),
                            ));
                        }
                        guard.reader.seek(addr.checked_add(offset).ok_or_else(|| {
                            Error::InvalidFormat("virtual source address overflow".into())
                        })?)?;
                        guard.reader.read_exact(dst)?;
                    }
                    _ => {
                        return Err(Error::InvalidFormat(
                            "unsupported projected virtual source layout".into(),
                        ))
                    }
                }
                Ok(())
            },
        )?;
        Ok(raw)
    }

    fn expand_virtual_printf_mappings(
        mappings: &[VirtualMapping],
        file_path: Option<&Path>,
        access: &DatasetAccess,
        sources: &mut VirtualSourceCache,
    ) -> Result<Vec<ExpandedVirtualMapping>> {
        let mut expanded = Vec::with_capacity(mappings.len());
        for mapping in mappings {
            let parsed_file = H5D_virtual_parse_source_name(&mapping.file_name)?;
            let parsed_dataset = H5D_virtual_parse_source_name(&mapping.dataset_name)?;
            let file_substitution = parsed_file
                .as_ref()
                .is_some_and(|parsed| parsed.substitutions > 0);
            let has_block_substitution = file_substitution
                || parsed_dataset
                    .as_ref()
                    .is_some_and(|parsed| parsed.substitutions > 0);

            if !has_block_substitution {
                expanded.push(
                    Self::virtual_mapping_with_unescaped_names(
                        mapping,
                        parsed_file.as_ref(),
                        parsed_dataset.as_ref(),
                    )?
                    .into(),
                );
                continue;
            }

            let block_numbers = Self::available_virtual_printf_blocks(
                file_path,
                access,
                mapping,
                parsed_file.as_ref(),
                parsed_dataset.as_ref(),
            )?;
            let first_missing_view = access.virtual_view() == VdsView::FirstMissing;
            let mut blocks = Vec::new();
            for block_number in block_numbers {
                if first_missing_view && u64::try_from(blocks.len()) != Ok(block_number) {
                    break;
                }
                let block = Self::virtual_printf_mapping_for_block(
                    mapping,
                    parsed_file.as_ref(),
                    parsed_dataset.as_ref(),
                    block_number,
                )?;
                if file_substitution {
                    // A matching filename counts only if it resolves to the mapped dataset.
                    match sources.source_index(file_path, &block, access) {
                        Ok(_) => {}
                        Err(err) if is_missing_virtual_printf_dataset(&err) => {
                            if first_missing_view {
                                break;
                            }
                            continue;
                        }
                        Err(err) => return Err(err),
                    }
                }
                blocks.push(block);
            }
            let printf_axis = Self::virtual_printf_unlimited_axis(&mapping.virtual_select);
            if blocks.is_empty() {
                expanded.push(ExpandedVirtualMapping {
                    mapping: mapping.clone(),
                    regular_clip: None,
                    printf_extent: printf_axis.map(|axis| PrintfMappingExtent {
                        axis,
                        shape_extent: 0,
                        block_end: None,
                    }),
                });
                continue;
            }
            let first_missing_extent = if let (VdsView::FirstMissing, Some(axis)) =
                (access.virtual_view(), printf_axis)
            {
                let first_missing = u64::try_from(blocks.len()).map_err(|_| {
                    Error::InvalidFormat("VDS printf block count exceeds u64".into())
                })?;
                let selection =
                    Self::virtual_printf_block_selection(&mapping.virtual_select, first_missing)?;
                Some(Self::virtual_selection_start(&selection, axis))
            } else {
                None
            };
            for block in blocks {
                let printf_extent = if let Some(axis) = printf_axis {
                    let block_end =
                        Self::virtual_mapping_declared_output_extent(&block.virtual_select, axis)?;
                    block_end.map(|block_end| PrintfMappingExtent {
                        axis,
                        shape_extent: first_missing_extent.unwrap_or(block_end),
                        block_end: Some(block_end),
                    })
                } else {
                    None
                };
                expanded.push(ExpandedVirtualMapping {
                    mapping: block,
                    printf_extent,
                    regular_clip: None,
                });
            }
        }
        Ok(expanded)
    }

    fn virtual_mapping_with_unescaped_names(
        mapping: &VirtualMapping,
        parsed_file: Option<&VirtualParsedName>,
        parsed_dataset: Option<&VirtualParsedName>,
    ) -> Result<VirtualMapping> {
        if parsed_file.is_none() && parsed_dataset.is_none() {
            return Ok(mapping.clone());
        }
        let mut out = mapping.clone();
        if let Some(parsed) = parsed_file {
            H5D__virtual_build_source_name_into(
                &mapping.file_name,
                Some(parsed),
                0,
                &mut out.file_name,
            )?;
        }
        if let Some(parsed) = parsed_dataset {
            H5D__virtual_build_source_name_into(
                &mapping.dataset_name,
                Some(parsed),
                0,
                &mut out.dataset_name,
            )?;
        }
        Ok(out)
    }

    fn virtual_printf_mapping_for_block(
        mapping: &VirtualMapping,
        parsed_file: Option<&VirtualParsedName>,
        parsed_dataset: Option<&VirtualParsedName>,
        block_number: u64,
    ) -> Result<VirtualMapping> {
        let mut out = mapping.clone();
        H5D__virtual_build_source_name_into(
            &mapping.file_name,
            parsed_file,
            block_number,
            &mut out.file_name,
        )?;
        if let Some(parsed) = parsed_dataset {
            H5D__virtual_build_source_name_into(
                &mapping.dataset_name,
                Some(parsed),
                block_number,
                &mut out.dataset_name,
            )?;
        }
        out.virtual_select =
            Self::virtual_printf_block_selection(&mapping.virtual_select, block_number)?;
        Ok(out)
    }

    fn virtual_printf_block_selection(
        selection: &VirtualSelection,
        block_number: u64,
    ) -> Result<VirtualSelection> {
        let VirtualSelection::Regular(regular) = selection else {
            return Ok(selection.clone());
        };
        let Some(dim) = Self::virtual_printf_unlimited_axis(selection) else {
            return Ok(selection.clone());
        };
        let mut adjusted = regular.clone();
        let stride = adjusted.stride[dim].max(1);
        let offset = block_number
            .checked_mul(stride)
            .ok_or_else(|| Error::InvalidFormat("VDS printf block coordinate overflow".into()))?;
        adjusted.start[dim] = adjusted.start[dim]
            .checked_add(offset)
            .ok_or_else(|| Error::InvalidFormat("VDS printf block coordinate overflow".into()))?;
        adjusted.count[dim] = 1;
        Ok(VirtualSelection::Regular(adjusted))
    }

    fn virtual_printf_unlimited_axis(selection: &VirtualSelection) -> Option<usize> {
        let VirtualSelection::Regular(regular) = selection else {
            return None;
        };
        let mut axes = regular
            .count
            .iter()
            .enumerate()
            .filter_map(|(axis, &count)| (count == u64::MAX).then_some(axis));
        let axis = axes.next()?;
        axes.next().is_none().then_some(axis)
    }

    fn available_virtual_printf_blocks(
        file_path: Option<&Path>,
        access: &DatasetAccess,
        mapping: &VirtualMapping,
        parsed_file: Option<&VirtualParsedName>,
        parsed_dataset: Option<&VirtualParsedName>,
    ) -> Result<Vec<u64>> {
        let mut blocks =
            if let Some(parsed_file) = parsed_file.filter(|name| name.substitutions > 0) {
                Self::available_virtual_printf_file_blocks(
                    file_path,
                    access,
                    &mapping.file_name,
                    parsed_file,
                )?
            } else if let Some(parsed_dataset) = parsed_dataset {
                Self::available_virtual_printf_dataset_blocks(
                    file_path,
                    access,
                    mapping,
                    parsed_file,
                    parsed_dataset,
                )?
            } else {
                Vec::new()
            };
        blocks.sort_unstable();
        blocks.dedup();
        Ok(blocks)
    }

    fn available_virtual_printf_dataset_blocks(
        file_path: Option<&Path>,
        access: &DatasetAccess,
        mapping: &VirtualMapping,
        parsed_file: Option<&VirtualParsedName>,
        parsed_dataset: &VirtualParsedName,
    ) -> Result<Vec<u64>> {
        let mut file_name = String::new();
        H5D__virtual_build_source_name_into(&mapping.file_name, parsed_file, 0, &mut file_name)?;
        let source_path = Self::resolve_virtual_source_path(file_path, &file_name, access)?;
        let source = match File::open(source_path) {
            Ok(source) => source,
            Err(err) if is_missing_virtual_printf_dataset(&err) => return Ok(Vec::new()),
            Err(err) => return Err(err),
        };

        // The first substituted component fixes the block number for the
        // entire path. Enumerate that group rather than probing absent blocks.
        let mut prefix = String::new();
        let mut unescaped = String::new();
        for component in mapping
            .dataset_name
            .split('/')
            .filter(|name| !name.is_empty())
        {
            let parsed = H5D_virtual_parse_source_name(component)?;
            if let Some(parsed) = parsed.as_ref().filter(|parsed| parsed.substitutions != 0) {
                let group = match source.group(&prefix) {
                    Ok(group) => group,
                    Err(err) if is_missing_virtual_printf_dataset(&err) => return Ok(Vec::new()),
                    Err(err) => return Err(err),
                };
                let mut candidates = Vec::new();
                group.visit_member_names(|name| {
                    if let Some(block) = parsed_virtual_block_number(component, parsed, name)? {
                        candidates.push(block);
                    }
                    Ok(())
                })?;

                // Link names can match even when their final targets do not.
                // Resolve outside the group visitor, which may hold a reader lock.
                let mut blocks = Vec::new();
                let mut dataset_name = String::new();
                for block in candidates {
                    H5D__virtual_build_source_name_into(
                        &mapping.dataset_name,
                        Some(parsed_dataset),
                        block,
                        &mut dataset_name,
                    )?;
                    match source.object_type_for_path(&dataset_name) {
                        Ok(ObjectType::Dataset) => blocks.push(block),
                        Ok(_) => {}
                        Err(err) if is_missing_virtual_printf_dataset(&err) => {}
                        Err(err) => return Err(err),
                    }
                }
                return Ok(blocks);
            }
            H5D__virtual_build_source_name_into(component, parsed.as_ref(), 0, &mut unescaped)?;
            prefix.push('/');
            prefix.push_str(&unescaped);
        }
        Ok(Vec::new())
    }

    fn available_virtual_printf_file_blocks(
        file_path: Option<&Path>,
        access: &DatasetAccess,
        source_name: &str,
        parsed_source: &VirtualParsedName,
    ) -> Result<Vec<u64>> {
        let mut blocks = Vec::new();
        let source_path = Path::new(source_name);
        let roots = Self::virtual_printf_search_roots(file_path, access)?;
        if source_path.is_absolute() {
            Self::collect_virtual_printf_file_blocks(
                source_name,
                parsed_source,
                &[PathBuf::new()],
                &mut blocks,
            )?;
            let basename = source_path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| {
                    Error::InvalidFormat("virtual dataset source has no file name".into())
                })?;
            if let Some(parsed) = H5D_virtual_parse_source_name(basename)? {
                Self::collect_virtual_printf_file_blocks(basename, &parsed, &roots, &mut blocks)?;
            }
        } else {
            Self::collect_virtual_printf_file_blocks(
                source_name,
                parsed_source,
                &roots,
                &mut blocks,
            )?;
        }
        Ok(Self::printf_blocks_within_gap(
            blocks,
            access.virtual_printf_gap(),
        ))
    }

    /// The blocks libhdf5 finds probing block numbers in order: it stops
    /// once `gap + 1` numbers in a row are missing (H5D__virtual_set_extent_unlim,
    /// `printf_gap`), so files past such a hole are not part of the extent.
    fn printf_blocks_within_gap(mut blocks: Vec<u64>, gap: u64) -> Vec<u64> {
        blocks.sort_unstable();
        blocks.dedup();
        let mut next = 0u64;
        let mut kept = 0;
        for &block in &blocks {
            if block - next.min(block) > gap {
                break;
            }
            next = block.saturating_add(1);
            kept += 1;
        }
        blocks.truncate(kept);
        blocks
    }

    fn collect_virtual_printf_file_blocks(
        source_name: &str,
        parsed_source: &VirtualParsedName,
        roots: &[PathBuf],
        blocks: &mut Vec<u64>,
    ) -> Result<()> {
        // Every substitution uses the same block number. Enumerate only the
        // first substituted component, then check the full expanded pathname.
        let mut parent = PathBuf::new();
        let mut unescaped = String::new();
        let mut components = Path::new(source_name).components();
        let (component, parsed_component) = loop {
            let Some(component) = components.next() else {
                return Ok(());
            };
            let Component::Normal(name) = component else {
                parent.push(component.as_os_str());
                continue;
            };
            let name = name.to_str().ok_or_else(|| {
                Error::InvalidFormat("virtual dataset source path is not UTF-8".into())
            })?;
            match H5D_virtual_parse_source_name(name)? {
                Some(parsed) if parsed.substitutions != 0 => break (name, parsed),
                parsed => {
                    H5D__virtual_build_source_name_into(name, parsed.as_ref(), 0, &mut unescaped)?;
                }
            };
            parent.push(&unescaped);
        };
        let mut expanded = String::new();
        for root in roots {
            let entries = match std::fs::read_dir(root.join(&parent)) {
                Ok(entries) => entries,
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    continue;
                }
                Err(err) => return Err(Error::Io(err)),
            };
            for entry in entries {
                let name = entry?.file_name();
                let Some(name) = name.to_str() else {
                    continue;
                };
                let Some(block) = parsed_virtual_block_number(component, &parsed_component, name)?
                else {
                    continue;
                };
                H5D__virtual_build_source_name_into(
                    source_name,
                    Some(parsed_source),
                    block,
                    &mut expanded,
                )?;
                if root.join(&expanded).is_file() {
                    blocks.push(block);
                }
            }
        }
        Ok(())
    }

    fn virtual_printf_search_roots(
        file_path: Option<&Path>,
        access: &DatasetAccess,
    ) -> Result<Vec<PathBuf>> {
        let mut search_roots = Vec::new();
        if let Some(prefixes) = std::env::var_os("HDF5_VDS_PREFIX").filter(|p| !p.is_empty()) {
            for prefix in std::env::split_paths(&prefixes) {
                if !prefix.as_os_str().is_empty() {
                    search_roots.push(expand_virtual_origin_prefix(file_path, &prefix)?);
                }
            }
        } else if let Some(prefix) = access.virtual_prefix() {
            if !prefix.as_os_str().is_empty() && prefix != Path::new(".") {
                search_roots.push(expand_virtual_origin_prefix(file_path, prefix)?);
            }
        }
        if let Some(base) = file_path.and_then(Path::parent) {
            search_roots.push(base.to_path_buf());
            search_roots.push(PathBuf::from("."));
            if let Some(resolved) = file_path.and_then(|path| path.canonicalize().ok()) {
                search_roots.extend(resolved.parent().map(Path::to_path_buf));
            }
        }

        search_roots.sort_unstable();
        search_roots.dedup();
        Ok(search_roots)
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_virtual_dataset_output(
        mappings: Vec<ExpandedVirtualMapping>,
        file_path: Option<&Path>,
        info: &DatasetInfo,
        access: &DatasetAccess,
        resolved_dims: &[u64],
        output_dims: &[u64],
        element_size: usize,
        output: &mut [u8],
        source_cache: &mut VirtualSourceCache,
    ) -> Result<()> {
        let virtual_strides = Self::row_major_strides(output_dims)?;

        for ExpandedVirtualMapping {
            mapping,
            printf_extent,
            regular_clip,
        } in mappings
        {
            let Some(selection_dims) = Self::virtual_mapping_selection_dims(
                &mapping,
                printf_extent,
                regular_clip,
                resolved_dims,
            )?
            else {
                continue;
            };
            let clip_dims = if matches!(selection_dims, Cow::Owned(_)) {
                Cow::Owned(
                    output_dims
                        .iter()
                        .zip(resolved_dims)
                        .map(|(&output, &resolved)| output.min(resolved))
                        .collect::<Vec<_>>(),
                )
            } else {
                Cow::Borrowed(output_dims)
            };
            let source_clip = regular_clip.map(|clip| clip.source);
            let source_data =
                match source_cache.source_raw(file_path, &mapping, info, access, source_clip) {
                    Ok(source) => source,
                    Err(err) if Self::should_fill_missing_virtual_source(&err, access) => {
                        continue;
                    }
                    Err(err) => return Err(err),
                };
            Self::copy_virtual_mapping(
                &mapping,
                source_data,
                info,
                &virtual_strides,
                &selection_dims,
                &clip_dims,
                element_size,
                output,
                source_clip,
            )?;
        }
        Ok(())
    }

    fn should_fill_missing_virtual_source(err: &Error, access: &DatasetAccess) -> bool {
        access.virtual_missing_source_policy() == VdsMissingSourcePolicy::Fill
            && (matches!(err, Error::Io(io_err) if io_err.kind() == std::io::ErrorKind::NotFound)
                || matches!(err, Error::InvalidFormat(message) if is_missing_virtual_source_message(message)))
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_virtual_mapping(
        mapping: &VirtualMapping,
        source_data: VirtualSourceData<'_>,
        dest_info: &DatasetInfo,
        virtual_strides: &[usize],
        resolved_dims: &[u64],
        output_dims: &[u64],
        element_size: usize,
        output: &mut [u8],
        source_clip: Option<AxisExtent>,
    ) -> Result<()> {
        let mut source_strides = Vec::new();
        let (source_indexes, source_raw) = match &source_data {
            VirtualSourceData::Dataset { info, raw } => {
                source_strides = Self::row_major_strides(&info.dataspace.dims)?;
                let indexes = Self::virtual_source_element_indexes(
                    &mapping.source_select,
                    info,
                    dest_info,
                    &source_strides,
                    source_clip,
                )?;
                (indexes, *raw)
            }
            VirtualSourceData::Selection { raw, len } => (
                VirtualSourceElementIndexes::All { len: *len },
                raw.as_slice(),
            ),
        };
        let clipped = resolved_dims != output_dims;
        let mut selected_points = 0usize;
        Self::visit_virtual_selection_points(&mapping.virtual_select, resolved_dims, |dst| {
            let point = selected_points;
            selected_points += 1;
            // Advance in resolved selection order even for omitted positions.
            // Trimming one column must not shift the source indexes of later rows.
            if clipped && dst.iter().zip(output_dims).any(|(coord, dim)| coord >= dim) {
                return Ok(());
            }
            let source = source_indexes
                .element(point, &source_strides)?
                .ok_or_else(|| {
                    Error::InvalidFormat(
                        "virtual dataset source and destination selections differ in size".into(),
                    )
                })?;
            let dst_index = Self::linear_index(dst, virtual_strides)?;
            let (source, src_index) = match source {
                VirtualSourceElement::Data(index) => (source_raw, index),
                VirtualSourceElement::Fill(fill) => (fill, 0),
            };
            Self::copy_virtual_element(source, src_index, dst_index, element_size, output)
        })?;
        if selected_points != source_indexes.len() {
            return Err(Error::InvalidFormat(
                "virtual dataset source and destination selections differ in size".into(),
            ));
        }
        Ok(())
    }

    fn virtual_source_element_indexes<'a>(
        selection: &'a VirtualSelection,
        source_info: &DatasetInfo,
        dest_info: &DatasetInfo,
        strides: &[usize],
        source_clip: Option<AxisExtent>,
    ) -> Result<VirtualSourceElementIndexes<'a>> {
        let dims = with_clipped_axis(&source_info.dataspace.dims, source_clip);
        if source_info.layout.layout_class == LayoutClass::Virtual {
            if let Some(extent) = Self::nested_source_selection_extent(selection, &dims)? {
                let mut indexes = Vec::new();
                Self::visit_virtual_selection_points(selection, &extent, |point| {
                    // Out-of-extent coordinates of a nested VDS retain their
                    // selection ordinal and supply the inner VDS's fill value.
                    let inside = inside_virtual_extent(point, &source_info.dataspace.dims);
                    indexes.push(
                        inside
                            .then(|| Self::linear_index(point, strides))
                            .transpose()?,
                    );
                    Ok(())
                })?;
                let (element_size, _, _) = Self::raw_read_size(source_info)?;
                let fill = Self::filled_data(1, element_size, source_info)?;
                let fill = crate::hl::conversion::convert_between_datatypes(
                    &fill,
                    &source_info.datatype,
                    &dest_info.datatype,
                )?;
                return Ok(VirtualSourceElementIndexes::WithFill { indexes, fill });
            }
        }
        match selection {
            VirtualSelection::All => Ok(VirtualSourceElementIndexes::All {
                len: usize_from_u64(
                    dims.iter().try_fold(1u64, |total, dim| {
                        total.checked_mul(*dim).ok_or_else(|| {
                            Error::InvalidFormat("virtual source element count overflow".into())
                        })
                    })?,
                    "virtual source element count",
                )?,
            }),
            VirtualSelection::Points(points) => {
                Self::validate_virtual_point_coords(points, &dims)?;
                Ok(VirtualSourceElementIndexes::Borrowed(points))
            }
            _ => Ok(VirtualSourceElementIndexes::Owned(
                Self::materialize_virtual_selection_linear_indexes(selection, &dims, strides)?,
            )),
        }
    }

    fn nested_source_selection_extent(
        selection: &VirtualSelection,
        dims: &[u64],
    ) -> Result<Option<Vec<u64>>> {
        let ranks_match = match selection {
            VirtualSelection::Regular(hyperslab) => {
                hyperslab.start.len() == dims.len()
                    && hyperslab.stride.len() == dims.len()
                    && hyperslab.count.len() == dims.len()
                    && hyperslab.block.len() == dims.len()
            }
            VirtualSelection::Irregular(blocks) => blocks
                .iter()
                .all(|block| block.start.len() == dims.len() && block.block.len() == dims.len()),
            VirtualSelection::All | VirtualSelection::Points(_) => return Ok(None),
        };
        if !ranks_match {
            return Err(Error::InvalidFormat(
                "virtual source hyperslab rank does not match dataspace".into(),
            ));
        }

        let mut extent = dims.to_vec();
        for (axis, limit) in extent.iter_mut().enumerate() {
            let Some(bound) = Self::virtual_mapping_declared_output_extent(selection, axis)? else {
                return Ok(None);
            };
            *limit = (*limit).max(bound);
        }
        Ok((extent != dims).then_some(extent))
    }

    fn materialize_virtual_selection_linear_indexes(
        selection: &VirtualSelection,
        dims: &[u64],
        strides: &[usize],
    ) -> Result<Vec<usize>> {
        let mut indexes = Vec::new();
        Self::visit_virtual_selection_points(selection, dims, |point| {
            indexes.push(Self::linear_index(point, strides)?);
            Ok(())
        })?;
        Ok(indexes)
    }

    fn copy_virtual_element(
        source_raw: &[u8],
        src_index: usize,
        dst_index: usize,
        element_size: usize,
        output: &mut [u8],
    ) -> Result<()> {
        let src_start = src_index
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("virtual source byte offset overflow".into()))?;
        let dst_start = dst_index.checked_mul(element_size).ok_or_else(|| {
            Error::InvalidFormat("virtual destination byte offset overflow".into())
        })?;
        let Some(src) = checked_byte_window(
            source_raw,
            src_start,
            element_size,
            "virtual source byte range",
        )?
        else {
            return Ok(());
        };
        let Some(dst) = checked_byte_window_mut(
            output,
            dst_start,
            element_size,
            "virtual destination byte range",
        )?
        else {
            return Ok(());
        };
        dst.copy_from_slice(src);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn virtual_output_dims(
        mappings: &[VirtualMapping],
        file_path: Option<&Path>,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<Vec<u64>> {
        let mut mappings = mappings
            .iter()
            .cloned()
            .map(ExpandedVirtualMapping::from)
            .collect::<Vec<_>>();
        let mut source_cache = VirtualSourceCache::new(None);
        Self::virtual_output_dims_with_cache(
            &mut mappings,
            file_path,
            info,
            access,
            &mut source_cache,
        )
    }

    fn virtual_output_dims_with_cache(
        mappings: &mut [ExpandedVirtualMapping],
        file_path: Option<&Path>,
        info: &DatasetInfo,
        access: &DatasetAccess,
        source_cache: &mut VirtualSourceCache,
    ) -> Result<Vec<u64>> {
        let mut output_dims = info.dataspace.dims.clone();
        let has_unlimited_dims = output_dims
            .iter()
            .enumerate()
            .any(|(dim, _)| Self::is_unlimited_vds_dim(info, dim));
        if output_dims.iter().all(|&dim| dim != 0) && !has_unlimited_dims {
            return Ok(output_dims);
        }
        for (dim, output_dim) in output_dims.iter_mut().enumerate() {
            if Self::is_unlimited_vds_dim(info, dim) {
                *output_dim = 0;
            }
        }
        let mut unlimited_extents: Vec<Option<(u64, u64)>> = vec![None; output_dims.len()];
        let mut printf_axes = vec![false; output_dims.len()];
        let mut min_extents = vec![0; output_dims.len()];
        for expanded in mappings.iter() {
            if let Some(extent) = &expanded.printf_extent {
                if let Some(axis) = printf_axes.get_mut(extent.axis) {
                    *axis = true;
                }
            }
        }
        for expanded in mappings.iter_mut() {
            let mapping = &expanded.mapping;
            let printf_extent = expanded.printf_extent.as_ref();
            let source_info = match source_cache.source_info(file_path, mapping, access) {
                Ok(source_info) => Some(source_info),
                Err(err) if Self::should_fill_missing_virtual_source(&err, access) => None,
                Err(err) => return Err(err),
            };
            if let Some(((target, target_axis), (source, source_axis))) =
                regular_unlimited_mapping_axes(mapping)
            {
                let source_extent = source_info
                    .map(|info| {
                        info.dataspace
                            .dims
                            .get(source_axis)
                            .copied()
                            .ok_or_else(|| {
                                Error::InvalidFormat(
                                    "virtual source selection rank does not match dataspace".into(),
                                )
                            })
                    })
                    .transpose()?;
                let target_extent = if let Some(source_extent) = source_extent {
                    regular_extent_for_slices(
                        target,
                        target_axis,
                        regular_unlimited_slices(source, source_axis, source_extent),
                        access.virtual_view() == VdsView::FirstMissing,
                    )?
                } else {
                    0
                };
                expanded.regular_clip = Some(RegularMappingClip {
                    target: AxisExtent {
                        axis: target_axis,
                        extent: target_extent,
                    },
                    source: AxisExtent {
                        axis: source_axis,
                        extent: source_extent.unwrap_or(0),
                    },
                });
            }
            for dim in 0..output_dims.len() {
                if output_dims[dim] != 0 {
                    continue;
                }
                let extent = if let Some(clip) =
                    expanded.regular_clip.filter(|clip| clip.target.axis == dim)
                {
                    clip.target.extent
                } else if let Some(printf) = printf_extent.filter(|p| p.axis == dim) {
                    if source_info.is_none()
                        && access.virtual_view() == VdsView::FirstMissing
                        && printf.block_end.is_some()
                    {
                        Self::virtual_selection_start(&mapping.virtual_select, dim)
                    } else {
                        printf.shape_extent
                    }
                } else {
                    // A bounded virtual selection fixes the extent by itself
                    // (H5D__virtual_store_layout / H5S_SELECT_BOUNDS); only
                    // an unlimited one takes it from the source.
                    let declared =
                        Self::virtual_mapping_declared_output_extent(&mapping.virtual_select, dim)?;
                    if printf_axes[dim] {
                        if let Some(declared) = declared {
                            min_extents[dim] = min_extents[dim].max(declared);
                            continue;
                        }
                    }
                    if let Some(declared) = declared {
                        declared
                    } else if let Some(source_info) = source_info {
                        Self::virtual_mapping_output_extent(
                            &mapping.source_select,
                            &mapping.virtual_select,
                            &source_info.dataspace.dims,
                            dim,
                        )?
                    } else {
                        continue;
                    }
                };
                Self::update_virtual_output_extent(
                    info,
                    &mut output_dims,
                    &mut unlimited_extents,
                    dim,
                    extent,
                );
            }
        }
        for (dim, extents) in unlimited_extents.into_iter().enumerate() {
            if output_dims[dim] != 0 {
                continue;
            }
            if let Some((min_extent, max_extent)) = extents {
                output_dims[dim] = match access.virtual_view() {
                    VdsView::LastAvailable => max_extent,
                    VdsView::FirstMissing => min_extent,
                };
            }
            output_dims[dim] = output_dims[dim].max(min_extents[dim]);
        }
        for expanded in mappings {
            let Some(clip) = &mut expanded.regular_clip else {
                continue;
            };
            let Some(((target, target_axis), (source, source_axis))) =
                regular_unlimited_mapping_axes(&expanded.mapping)
            else {
                continue;
            };
            let resolved = *output_dims.get(target_axis).ok_or_else(|| {
                Error::InvalidFormat(
                    "virtual target selection rank does not match dataspace".into(),
                )
            })?;
            clip.target.extent = clip.target.extent.min(resolved);
            // Both selections must have the same number of slices after
            // applying the combined view's extent to this mapping.
            let slices = regular_unlimited_slices(target, target_axis, clip.target.extent);
            clip.source.extent = regular_extent_for_slices(source, source_axis, slices, false)?;
        }
        Ok(output_dims)
    }

    fn update_virtual_output_extent(
        info: &DatasetInfo,
        output_dims: &mut [u64],
        unlimited_extents: &mut [Option<(u64, u64)>],
        dim: usize,
        extent: u64,
    ) {
        if Self::is_unlimited_vds_dim(info, dim) {
            let entry = &mut unlimited_extents[dim];
            match entry {
                Some((min_extent, max_extent)) => {
                    *min_extent = (*min_extent).min(extent);
                    *max_extent = (*max_extent).max(extent);
                }
                None => *entry = Some((extent, extent)),
            }
        } else {
            output_dims[dim] = output_dims[dim].max(extent);
        }
    }

    fn is_unlimited_vds_dim(info: &DatasetInfo, dim: usize) -> bool {
        info.dataspace
            .max_dims
            .as_ref()
            .and_then(|max_dims| max_dims.get(dim))
            .copied()
            == Some(u64::MAX)
    }

    pub(super) fn virtual_mapping_output_extent(
        source_select: &VirtualSelection,
        virtual_select: &VirtualSelection,
        source_dims: &[u64],
        dim: usize,
    ) -> Result<u64> {
        if dim >= source_dims.len() {
            return Err(Error::InvalidFormat(
                "virtual mapping source has fewer dimensions than the virtual dataset".into(),
            ));
        }
        match virtual_select {
            VirtualSelection::All => Ok(source_dims[dim]),
            VirtualSelection::Points(points) => {
                let mut max_extent = 0u64;
                for point in points {
                    let extent = point[dim].checked_add(1).ok_or_else(|| {
                        Error::InvalidFormat("virtual point-selection extent overflow".into())
                    })?;
                    max_extent = max_extent.max(extent);
                }
                Ok(max_extent)
            }
            VirtualSelection::Regular(_) => Self::virtual_selection_start(virtual_select, dim)
                .checked_add(Self::virtual_selection_span(
                    source_select,
                    source_dims,
                    dim,
                )?)
                .ok_or_else(|| Error::InvalidFormat("virtual selection extent overflow".into())),
            VirtualSelection::Irregular(blocks) => {
                Ok(blocks.iter().try_fold(0u64, |max_extent, block| {
                    block.start[dim]
                        .checked_add(block.block[dim])
                        .map(|extent| max_extent.max(extent))
                        .ok_or_else(|| {
                            Error::InvalidFormat(
                                "virtual irregular-selection extent overflow".into(),
                            )
                        })
                })?)
            }
        }
    }

    pub(super) fn virtual_mapping_declared_output_extent(
        virtual_select: &VirtualSelection,
        dim: usize,
    ) -> Result<Option<u64>> {
        match virtual_select {
            VirtualSelection::All => Ok(None),
            VirtualSelection::Points(points) => {
                let mut max_extent = 0u64;
                for point in points {
                    let extent = point[dim].checked_add(1).ok_or_else(|| {
                        Error::InvalidFormat(
                            "virtual declared point-selection extent overflow".into(),
                        )
                    })?;
                    max_extent = max_extent.max(extent);
                }
                Ok(Some(max_extent))
            }
            VirtualSelection::Regular(selection) => {
                if selection.count[dim] == u64::MAX || selection.block[dim] == u64::MAX {
                    return Ok(None);
                }
                if selection.count[dim] == 0 {
                    return Ok(Some(selection.start[dim]));
                }
                let stride = selection.stride[dim].max(1);
                let selected_span = selection.count[dim]
                    .checked_sub(1)
                    .and_then(|count| count.checked_mul(stride))
                    .and_then(|offset| offset.checked_add(selection.block[dim]))
                    .ok_or_else(|| {
                        Error::InvalidFormat("virtual declared selection extent overflow".into())
                    })?;
                Ok(Some(
                    selection.start[dim]
                        .checked_add(selected_span)
                        .ok_or_else(|| {
                            Error::InvalidFormat(
                                "virtual declared selection extent overflow".into(),
                            )
                        })?,
                ))
            }
            VirtualSelection::Irregular(blocks) => {
                let mut max_extent = 0u64;
                for block in blocks {
                    let extent =
                        block.start[dim]
                            .checked_add(block.block[dim])
                            .ok_or_else(|| {
                                Error::InvalidFormat(
                                    "virtual declared irregular-selection extent overflow".into(),
                                )
                            })?;
                    max_extent = max_extent.max(extent);
                }
                Ok(Some(max_extent))
            }
        }
    }

    #[cfg(test)]
    pub(super) fn materialize_virtual_selection_points(
        selection: &VirtualSelection,
        dims: &[u64],
    ) -> Result<Vec<Vec<u64>>> {
        match selection {
            VirtualSelection::All => {
                let all = RegularHyperslab {
                    start: vec![0; dims.len()],
                    stride: vec![1; dims.len()],
                    count: vec![1; dims.len()],
                    block: dims.to_vec(),
                };
                Self::materialize_regular_hyperslab_points(&all, dims)
            }
            VirtualSelection::Points(points) => {
                Self::validate_virtual_point_coords(points, dims)?;
                Ok(points.clone())
            }
            VirtualSelection::Regular(selection) => {
                Self::materialize_regular_hyperslab_points(selection, dims)
            }
            VirtualSelection::Irregular(blocks) => {
                let mut points = Vec::new();
                Self::visit_irregular_hyperslab_points(blocks, dims, &mut |point| {
                    points.push(point.to_vec());
                    Ok(())
                })?;
                Ok(points)
            }
        }
    }

    fn visit_virtual_selection_points<F>(
        selection: &VirtualSelection,
        dims: &[u64],
        mut visit: F,
    ) -> Result<()>
    where
        F: FnMut(&[u64]) -> Result<()>,
    {
        match selection {
            VirtualSelection::All => {
                let mut current = vec![0u64; dims.len()];
                Self::visit_all_selection_points(dims, 0, &mut current, &mut visit)
            }
            VirtualSelection::Points(points) => {
                Self::validate_virtual_point_coords(points, dims)?;
                for point in points {
                    visit(point)?;
                }
                Ok(())
            }
            VirtualSelection::Regular(selection) => {
                let mut current = vec![0u64; dims.len()];
                Self::visit_regular_hyperslab_points(selection, dims, 0, &mut current, &mut visit)
            }
            VirtualSelection::Irregular(blocks) => {
                Self::visit_irregular_hyperslab_points(blocks, dims, &mut visit)
            }
        }
    }

    #[cfg(test)]
    fn materialize_regular_hyperslab_points(
        selection: &RegularHyperslab,
        dims: &[u64],
    ) -> Result<Vec<Vec<u64>>> {
        if selection.start.len() != dims.len() {
            return Err(Error::InvalidFormat(
                "virtual hyperslab rank does not match dataspace".into(),
            ));
        }
        let mut points = Vec::new();
        let mut current = vec![0u64; dims.len()];
        Self::push_hyperslab_points(selection, dims, 0, &mut current, &mut points)?;
        Ok(points)
    }

    fn visit_all_selection_points<F>(
        dims: &[u64],
        dim: usize,
        current: &mut [u64],
        visit: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[u64]) -> Result<()>,
    {
        if dim == dims.len() {
            return visit(current);
        }
        for coord in 0..dims[dim] {
            current[dim] = coord;
            Self::visit_all_selection_points(dims, dim + 1, current, visit)?;
        }
        Ok(())
    }

    pub(super) fn virtual_selection_start(selection: &VirtualSelection, dim: usize) -> u64 {
        match selection {
            VirtualSelection::All => 0,
            VirtualSelection::Points(points) => {
                points.iter().map(|point| point[dim]).min().unwrap_or(0)
            }
            VirtualSelection::Regular(selection) => selection.start[dim],
            VirtualSelection::Irregular(blocks) => blocks
                .iter()
                .map(|block| block.start[dim])
                .min()
                .unwrap_or(0),
        }
    }

    pub(super) fn virtual_selection_span(
        selection: &VirtualSelection,
        dims: &[u64],
        dim: usize,
    ) -> Result<u64> {
        match selection {
            VirtualSelection::All => Ok(dims[dim]),
            VirtualSelection::Points(points) => {
                if points.is_empty() {
                    return Ok(0);
                }
                let start = Self::virtual_selection_start(selection, dim);
                let end = points.iter().map(|point| point[dim]).max().ok_or_else(|| {
                    Error::InvalidFormat("virtual point-selection is empty".into())
                })?;
                end.checked_add(1)
                    .and_then(|extent| extent.checked_sub(start))
                    .ok_or_else(|| {
                        Error::InvalidFormat("virtual point-selection span overflow".into())
                    })
            }
            VirtualSelection::Regular(selection) => {
                Self::regular_hyperslab_selected_span(selection, dims, dim)
            }
            VirtualSelection::Irregular(blocks) => {
                if blocks.is_empty() {
                    return Ok(0);
                }
                let start = Self::virtual_selection_start(selection, dim);
                let end = blocks.iter().try_fold(0u64, |max_extent, block| {
                    block.start[dim]
                        .checked_add(block.block[dim])
                        .map(|extent| max_extent.max(extent))
                        .ok_or_else(|| {
                            Error::InvalidFormat("virtual irregular-selection span overflow".into())
                        })
                })?;
                end.checked_sub(start).ok_or_else(|| {
                    Error::InvalidFormat("virtual irregular-selection span overflow".into())
                })
            }
        }
    }

    fn regular_hyperslab_selected_span(
        selection: &RegularHyperslab,
        dims: &[u64],
        dim: usize,
    ) -> Result<u64> {
        let start = selection.start[dim];
        let stride = selection.stride[dim].max(1);
        let count = if selection.count[dim] == u64::MAX {
            let remaining = Self::virtual_hyperslab_remaining(dims[dim], start)?;
            Self::ceil_div_u64(remaining, stride, "virtual regular hyperslab span")?
        } else {
            selection.count[dim]
        };
        let block = if selection.block[dim] == u64::MAX {
            Self::virtual_hyperslab_remaining(dims[dim], start)?
        } else {
            selection.block[dim]
        };
        if count == 0 {
            Ok(0)
        } else {
            count
                .checked_sub(1)
                .and_then(|value| value.checked_mul(stride))
                .and_then(|value| value.checked_add(block))
                .ok_or_else(|| {
                    Error::InvalidFormat("virtual regular hyperslab span overflow".into())
                })
        }
    }

    #[cfg(test)]
    fn push_hyperslab_points(
        selection: &RegularHyperslab,
        dims: &[u64],
        dim: usize,
        current: &mut [u64],
        points: &mut Vec<Vec<u64>>,
    ) -> Result<()> {
        if dim == dims.len() {
            points.push(current.to_vec());
            return Ok(());
        }
        let start = selection.start[dim];
        let stride = selection.stride[dim].max(1);
        let count = if selection.count[dim] == u64::MAX {
            let remaining = Self::virtual_hyperslab_remaining(dims[dim], start)?;
            Self::ceil_div_u64(remaining, stride, "virtual hyperslab point count")?
        } else {
            selection.count[dim]
        };
        let block = if selection.block[dim] == u64::MAX {
            Self::virtual_hyperslab_remaining(dims[dim], start)?
        } else {
            selection.block[dim]
        };

        for count_idx in 0..count {
            let base = count_idx
                .checked_mul(stride)
                .and_then(|offset| start.checked_add(offset))
                .ok_or_else(|| {
                    Error::InvalidFormat("virtual hyperslab coordinate overflow".into())
                })?;
            for block_idx in 0..block {
                let coord = base.checked_add(block_idx).ok_or_else(|| {
                    Error::InvalidFormat("virtual hyperslab coordinate overflow".into())
                })?;
                if coord < dims[dim] {
                    current[dim] = coord;
                    Self::push_hyperslab_points(selection, dims, dim + 1, current, points)?;
                }
            }
        }
        Ok(())
    }

    fn visit_regular_hyperslab_points<F>(
        selection: &RegularHyperslab,
        dims: &[u64],
        dim: usize,
        current: &mut [u64],
        visit: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[u64]) -> Result<()>,
    {
        if selection.start.len() != dims.len() {
            return Err(Error::InvalidFormat(
                "virtual hyperslab rank does not match dataspace".into(),
            ));
        }
        if dim == dims.len() {
            return visit(current);
        }
        let start = selection.start[dim];
        let stride = selection.stride[dim].max(1);
        let count = if selection.count[dim] == u64::MAX {
            let remaining = Self::virtual_hyperslab_remaining(dims[dim], start)?;
            Self::ceil_div_u64(remaining, stride, "virtual hyperslab point count")?
        } else {
            selection.count[dim]
        };
        let block = if selection.block[dim] == u64::MAX {
            Self::virtual_hyperslab_remaining(dims[dim], start)?
        } else {
            selection.block[dim]
        };

        // Coordinates only grow with count_idx and block_idx (stride >= 1),
        // so stop at the first one outside the extent instead of stepping
        // through a possibly huge count/block one coordinate at a time.
        for count_idx in 0..count {
            let base = count_idx
                .checked_mul(stride)
                .and_then(|offset| start.checked_add(offset))
                .ok_or_else(|| {
                    Error::InvalidFormat("virtual hyperslab coordinate overflow".into())
                })?;
            if base >= dims[dim] {
                break;
            }
            for block_idx in 0..block {
                let coord = base.checked_add(block_idx).ok_or_else(|| {
                    Error::InvalidFormat("virtual hyperslab coordinate overflow".into())
                })?;
                if coord >= dims[dim] {
                    break;
                }
                current[dim] = coord;
                Self::visit_regular_hyperslab_points(selection, dims, dim + 1, current, visit)?;
            }
        }
        Ok(())
    }

    fn virtual_hyperslab_remaining(dim_extent: u64, start: u64) -> Result<u64> {
        dim_extent.checked_sub(start).ok_or_else(|| {
            Error::InvalidFormat("virtual regular hyperslab start exceeds dataspace extent".into())
        })
    }

    fn ceil_div_u64(value: u64, divisor: u64, context: &str) -> Result<u64> {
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

    fn visit_irregular_hyperslab_points<F>(
        blocks: &[IrregularHyperslabBlock],
        dims: &[u64],
        visit: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[u64]) -> Result<()>,
    {
        let mut cursors = Vec::with_capacity(blocks.len());
        for block in blocks {
            if let Some(cursor) = IrregularBlockCursor::clipped(block, dims)? {
                cursors.push(Reverse(cursor));
            }
        }
        // Rectangular blocks can cover the same rows. Merge their cursors to
        // visit the union in global row-major order, without collecting points.
        let mut cursors = BinaryHeap::from(cursors);
        while let Some(Reverse(mut cursor)) = cursors.pop() {
            visit(&cursor.coords)?;
            while let Some(mut other) = cursors.peek_mut() {
                if other.0.coords != cursor.coords {
                    break;
                }
                if !other.0.advance() {
                    PeekMut::pop(other);
                }
            }
            if cursor.advance() {
                cursors.push(Reverse(cursor));
            }
        }
        Ok(())
    }

    /// `H5D__virtual_open_source_dset` (upstream 7d3f2397e2): a hyperslab or
    /// point source selection carries its own rank, which must match the
    /// source dataset's. An "all" selection fits any rank.
    fn check_virtual_source_rank(
        selection: &VirtualSelection,
        source_dims: &[u64],
        dataset_name: &str,
    ) -> Result<()> {
        let rank = match selection {
            VirtualSelection::All => return Ok(()),
            VirtualSelection::Regular(hyperslab) => hyperslab.start.len(),
            VirtualSelection::Irregular(blocks) => match blocks.first() {
                Some(block) => block.start.len(),
                None => return Ok(()),
            },
            VirtualSelection::Points(points) => match points.first() {
                Some(point) => point.len(),
                None => return Ok(()),
            },
        };
        if rank != source_dims.len() {
            return Err(Error::InvalidFormat(format!(
                "rank of source selection doesn't match rank of source dataset '{dataset_name}'"
            )));
        }
        Ok(())
    }

    /// `H5D__virtual_check_source_bounds` (upstream 7d3f2397e2): before a
    /// source is read, its selection must lie within the source dataset's
    /// current extent. Unlimited selection axes are clipped to the source
    /// extent and so cannot exceed it; an empty selection is not checked.
    fn check_virtual_source_selection(
        selection: &VirtualSelection,
        source_dims: &[u64],
        dataset_name: &str,
    ) -> Result<()> {
        Self::check_virtual_source_rank(selection, source_dims, dataset_name)?;
        let empty = match selection {
            VirtualSelection::All => return Ok(()),
            VirtualSelection::Regular(hyperslab) => hyperslab
                .count
                .iter()
                .chain(&hyperslab.block)
                .any(|&n| n == 0),
            VirtualSelection::Irregular(blocks) => blocks.is_empty(),
            VirtualSelection::Points(points) => points.is_empty(),
        };
        if empty {
            return Ok(());
        }
        for (axis, &dim) in source_dims.iter().enumerate() {
            if let Some(end) = Self::virtual_mapping_declared_output_extent(selection, axis)? {
                if end > dim {
                    return Err(virtual_source_outside_extent(dataset_name));
                }
            }
        }
        Ok(())
    }

    fn validate_virtual_point_coords(points: &[Vec<u64>], dims: &[u64]) -> Result<()> {
        for point in points {
            if point.len() != dims.len() {
                return Err(Error::InvalidFormat(
                    "virtual point-selection rank does not match dataspace".into(),
                ));
            }
            for (&coord, &dim_extent) in point.iter().zip(dims) {
                if coord >= dim_extent {
                    return Err(Error::InvalidFormat(
                        "virtual point-selection coordinate exceeds dataspace extent".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

fn checked_byte_window<'a>(
    data: &'a [u8],
    offset: usize,
    len: usize,
    context: &str,
) -> Result<Option<&'a [u8]>> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))?;
    Ok(data.get(offset..end))
}

fn checked_byte_window_mut<'a>(
    data: &'a mut [u8],
    offset: usize,
    len: usize,
    context: &str,
) -> Result<Option<&'a mut [u8]>> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))?;
    Ok(data.get_mut(offset..end))
}

fn is_missing_virtual_source_message(message: &str) -> bool {
    (message.starts_with("link '") && message.ends_with("' not found"))
        || message.starts_with("hard link target '")
        || message.contains("missing source dataset")
}

fn is_missing_virtual_printf_dataset(err: &Error) -> bool {
    match err {
        Error::Io(err) => err.kind() == std::io::ErrorKind::NotFound,
        Error::InvalidFormat(message) => {
            is_missing_virtual_source_message(message)
                || message.contains(" is not a group (type:")
                || message.contains(" is not a dataset (type:")
        }
        _ => false,
    }
}

fn parsed_virtual_block_number(
    source_name: &str,
    parsed: &VirtualParsedName,
    candidate: &str,
) -> Result<Option<u64>> {
    if parsed.substitutions == 0 {
        let mut unescaped = String::new();
        H5D__virtual_build_source_name_into(source_name, Some(parsed), 0, &mut unescaped)?;
        return Ok((candidate == unescaped).then_some(0));
    }
    if parsed.segments.len() != parsed.substitutions + 1 {
        return Err(Error::InvalidFormat(
            "VDS parsed source-name segment count does not match substitutions".into(),
        ));
    }

    let Some(variable_len) = candidate.len().checked_sub(parsed.static_strlen) else {
        return Ok(None);
    };
    if variable_len == 0 || variable_len % parsed.substitutions != 0 {
        return Ok(None);
    }
    let width = variable_len / parsed.substitutions;
    let mut tail = candidate;
    let mut block_number = None;
    for idx in 0..parsed.substitutions {
        let segment = parsed.segments[idx].as_str();
        let Some(rest) = tail.strip_prefix(segment) else {
            return Ok(None);
        };
        let Some((digits, suffix)) = rest.split_at_checked(width) else {
            return Ok(None);
        };
        if (width > 1 && digits.starts_with('0'))
            || !digits.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Ok(None);
        }
        let Ok(parsed_block) = digits.parse::<u64>() else {
            return Ok(None);
        };
        if block_number
            .replace(parsed_block)
            .is_some_and(|block| block != parsed_block)
        {
            return Ok(None);
        }
        tail = suffix;
    }

    let Some(last_segment) = parsed.segments.last() else {
        return Ok(None);
    };
    if tail == last_segment {
        Ok(block_number)
    } else {
        Ok(None)
    }
}

fn expand_virtual_origin_prefix(file_path: Option<&Path>, prefix: &Path) -> Result<PathBuf> {
    if let Some(prefix_str) = prefix.to_str() {
        if prefix_str.starts_with("${ORIGIN}") {
            return expand_virtual_origin_prefix_str(file_path, prefix_str);
        }
    }
    Ok(prefix.to_path_buf())
}

fn expand_virtual_origin_prefix_str(file_path: Option<&Path>, prefix: &str) -> Result<PathBuf> {
    const ORIGIN: &str = "${ORIGIN}";

    if let Some(rest) = prefix.strip_prefix(ORIGIN) {
        let origin_dir = file_path
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .ok_or_else(|| {
                Error::Unsupported("VDS ${ORIGIN} prefix has no base file path".into())
            })?;
        let trimmed = rest.strip_prefix(['/', '\\']).unwrap_or(rest);
        if trimmed.is_empty() {
            return Ok(origin_dir);
        }
        return Ok(origin_dir.join(trimmed));
    }

    Ok(PathBuf::from(prefix))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_byte_window_rejects_offset_overflow() {
        let err = checked_byte_window(&[], usize::MAX, 1, "virtual test range").unwrap_err();
        assert!(
            err.to_string().contains("virtual test range overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn checked_byte_window_mut_rejects_offset_overflow() {
        let mut data = [];
        let err =
            checked_byte_window_mut(&mut data, usize::MAX, 1, "virtual test range").unwrap_err();
        assert!(
            err.to_string().contains("virtual test range overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn missing_virtual_source_message_matches_path_resolution_only() {
        assert!(is_missing_virtual_source_message("link 'source' not found"));
        assert!(is_missing_virtual_source_message(
            "hard link target '/source' not found"
        ));
        assert!(!is_missing_virtual_source_message(
            "global heap object 9 not found in collection at 0x0"
        ));
        assert!(!is_missing_virtual_source_message(
            "fractal heap offset 42 not found in indirect block"
        ));
    }

    #[test]
    fn parsed_virtual_block_number_matches_trailing_substitution() {
        let parsed = H5D_virtual_parse_source_name("tile-%b")
            .unwrap()
            .expect("source name should parse");
        assert_eq!(
            parsed_virtual_block_number("tile-%b", &parsed, "tile-37").unwrap(),
            Some(37)
        );
        assert_eq!(
            parsed_virtual_block_number("tile-%b", &parsed, "tile-").unwrap(),
            None
        );
    }
}
