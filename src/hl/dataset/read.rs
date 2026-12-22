use crate::error::{Error, Result};
use crate::format::messages::data_layout::LayoutClass;
use crate::format::messages::dataspace::DataspaceType;
use crate::format::messages::fill_value::FILL_TIME_NEVER;

use super::{u64_from_usize, usize_from_u64, Dataset, DatasetAccess, DatasetInfo, VdsView};

impl Dataset {
    /// Read all raw data bytes from the dataset.
    pub fn read_raw(&self) -> Result<Vec<u8>> {
        self.read_raw_vec_with_access(
            &DatasetAccess::new().with_virtual_view(VdsView::LastAvailable),
        )
    }

    /// Read all raw bytes, overriding the VDS view policy.
    pub fn read_raw_with_vds_view(&self, view: VdsView) -> Result<Vec<u8>> {
        self.read_raw_vec_with_access(&DatasetAccess::new().with_virtual_view(view))
    }

    /// Read all raw bytes, overriding dataset access properties.
    pub fn read_raw_with_access(&self, access: &DatasetAccess) -> Result<Vec<u8>> {
        self.read_raw_vec_with_access(access)
    }

    fn read_raw_vec_with_access(&self, access: &DatasetAccess) -> Result<Vec<u8>> {
        self.read_raw_with_info(self.info()?, access)
    }

    /// Read all raw bytes into caller-provided storage.
    ///
    /// This mirrors HDF5's caller-buffer `H5Dread` shape for raw bytes. The
    /// existing `read_raw` convenience method remains available when ownership
    /// of a new `Vec` is desired.
    pub fn read_raw_into(&self, out: &mut [u8]) -> Result<()> {
        self.read_raw_into_with_vds_view(VdsView::LastAvailable, out)
    }

    /// Read all raw bytes into caller-provided storage, overriding the VDS view.
    pub fn read_raw_into_with_vds_view(&self, view: VdsView, out: &mut [u8]) -> Result<()> {
        self.read_raw_into_with_access(&DatasetAccess::new().with_virtual_view(view), out)
    }

    /// Read all raw bytes into caller-provided storage, overriding access properties.
    pub fn read_raw_into_with_access(&self, access: &DatasetAccess, out: &mut [u8]) -> Result<()> {
        self.read_raw_into_with_info(&self.info()?, access, out)
    }

    fn read_raw_with_info(&self, info: DatasetInfo, access: &DatasetAccess) -> Result<Vec<u8>> {
        if info.layout.layout_class == LayoutClass::Virtual {
            return self.read_virtual_raw_with_info(&info, access);
        }

        let (_, _, total_bytes) = Self::raw_read_size(&info)?;
        self.ensure_contiguous_storage_in_file(&info, access, total_bytes)?;
        let mut out = Self::allocate_raw_read_buffer(total_bytes)?;
        self.read_raw_into_with_info(&info, access, &mut out)?;
        Ok(out)
    }

    /// Before allocating a whole-dataset buffer, check that contiguous
    /// storage actually holds that many bytes inside the file (or, for
    /// external storage, that the external files exist and the list covers
    /// them), so a tiny file declaring a huge dataset fails without the
    /// allocation.
    pub(super) fn ensure_contiguous_storage_in_file(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        total_bytes: usize,
    ) -> Result<()> {
        if info.layout.layout_class != LayoutClass::Contiguous {
            return Ok(());
        }
        let Some(addr) = info.layout.contiguous_addr else {
            return Ok(());
        };
        if crate::io::reader::is_undef_addr(addr) {
            if info.external_file_list.is_some() && total_bytes != 0 {
                let mut guard = self.inner.lock();
                let origin = guard.origins.open_dir.clone();
                return Self::check_external_raw_storage(
                    &mut guard.reader,
                    origin.as_deref(),
                    access,
                    info,
                    u64_from_usize(total_bytes, "external dataset size")?,
                );
            }
            return Ok(());
        }
        let total = u64_from_usize(total_bytes, "contiguous dataset size")?;
        if info.layout.contiguous_size.is_some_and(|size| size < total) {
            return Err(Error::InvalidFormat(format!(
                "contiguous dataset data size is smaller than expected {total_bytes}"
            )));
        }
        self.inner
            .lock()
            .reader
            .ensure_range_in_file(addr, total, "contiguous dataset data")
    }

    /// Allocate a whole-dataset read buffer. A single read is limited by
    /// the byte vector and a 4 GiB cap (every whole-dataset path comes
    /// through here, including fill-value and string reads).
    pub(super) fn allocate_raw_read_buffer(total_bytes: usize) -> Result<Vec<u8>> {
        const MAX_READ_BYTES: usize = if usize::BITS <= 32 {
            isize::MAX as usize
        } else {
            (4_u64 * 1024 * 1024 * 1024) as usize
        };
        if total_bytes > MAX_READ_BYTES {
            return Err(Error::InvalidFormat(format!(
                "dataset too large for single read: {total_bytes} bytes (max {MAX_READ_BYTES})"
            )));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total_bytes).map_err(|err| {
            Error::InvalidFormat(format!("raw dataset buffer allocation failed: {err}"))
        })?;
        out.resize(total_bytes, 0);
        Ok(out)
    }

    pub(crate) fn read_raw_into_with_info(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        out: &mut [u8],
    ) -> Result<()> {
        if info.layout.layout_class == LayoutClass::Virtual {
            return self.read_virtual_raw_into_with_info(info, access, None, out);
        }

        let (element_size, total_elements_usize, total_bytes) = Self::raw_read_size(info)?;
        if out.len() != total_bytes {
            return Err(Error::InvalidFormat(format!(
                "raw output buffer has {} bytes, expected {total_bytes}",
                out.len()
            )));
        }

        // With internal threads enabled, a whole-dataset chunked read takes the
        // selected-chunk path, which can read and unfilter the chunks
        // concurrently (H5D__chunk_read, upstream 1d946c7028).
        if info.layout.layout_class == LayoutClass::Chunked
            && total_bytes != 0
            && access.io_threads()
            && crate::engine::threading::H5TS_pool_threads() != 0
        {
            let dims = info
                .dataspace
                .dims
                .iter()
                .map(|&extent| crate::hl::selection::HyperslabDim {
                    start: 0,
                    stride: 1,
                    count: 1,
                    block: extent,
                })
                .collect::<Vec<_>>();
            if self.read_chunked_hyperslab_direct_into(
                info,
                &info.dataspace.dims,
                &dims,
                element_size,
                out,
                true,
            )? {
                return Ok(());
            }
        }

        let mut guard = self.inner.lock();
        match info.layout.layout_class {
            LayoutClass::Compact => {
                let data =
                    info.layout.compact_data.as_ref().ok_or_else(|| {
                        Error::InvalidFormat("compact dataset missing data".into())
                    })?;
                if data.len() < total_bytes {
                    return Err(Error::InvalidFormat(format!(
                        "compact dataset data size {} is smaller than expected {total_bytes}",
                        data.len()
                    )));
                }
                out.copy_from_slice(&data[..total_bytes]);
                Ok(())
            }
            LayoutClass::Contiguous => {
                let addr = info.layout.contiguous_addr.ok_or_else(|| {
                    Error::InvalidFormat("contiguous dataset missing address".into())
                })?;
                let size = usize_from_u64(
                    info.layout
                        .contiguous_size
                        .unwrap_or(u64_from_usize(total_bytes, "contiguous dataset size")?),
                    "contiguous dataset size",
                )?;

                if crate::io::reader::is_undef_addr(addr) {
                    if info.external_file_list.is_some() {
                        let origin = guard.origins.open_dir.clone();
                        Self::read_external_raw_data_into(
                            &mut guard.reader,
                            origin.as_deref(),
                            access,
                            info,
                            out,
                        )?;
                        return Ok(());
                    }
                    return Self::filled_data_into(total_elements_usize, element_size, info, out);
                }

                if size < total_bytes {
                    return Err(Error::InvalidFormat(format!(
                        "contiguous dataset data size {size} is smaller than expected {total_bytes}"
                    )));
                }
                guard.reader.seek(addr)?;
                guard.reader.read_exact(out)
            }
            LayoutClass::Chunked => {
                Self::read_chunked_into(&mut guard.reader, info, total_bytes, out)
            }
            LayoutClass::Virtual => Err(Error::InvalidFormat(
                "virtual datasets must be read through the virtual layout path".into(),
            )),
        }
    }

    pub(super) fn read_virtual_raw_with_info(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<Vec<u8>> {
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
        Self::read_virtual_dataset(&heap_data, sizeof_size, path.as_deref(), info, access)
    }

    pub(super) fn read_virtual_raw_into_with_info(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        stored_extent: Option<&[u64]>,
        out: &mut [u8],
    ) -> Result<()> {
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
        Self::read_virtual_dataset_into(
            &heap_data,
            sizeof_size,
            path.as_deref(),
            info,
            access,
            stored_extent,
            out,
        )
    }

    pub(super) fn raw_read_size(info: &DatasetInfo) -> Result<(usize, usize, usize)> {
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        if element_size == 0 {
            return Err(Error::InvalidFormat("zero-sized datatype".into()));
        }
        let total_elements =
            Self::dataspace_element_count(info.dataspace.space_type, &info.dataspace.dims)?;
        let total_elements_usize = usize_from_u64(total_elements, "dimension product")?;
        let total_bytes = total_elements_usize
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("total data size overflow".into()))?;
        Ok((element_size, total_elements_usize, total_bytes))
    }

    pub(super) fn filled_data(
        total_elements: usize,
        element_size: usize,
        info: &DatasetInfo,
    ) -> Result<Vec<u8>> {
        let total_bytes = total_elements
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("fill buffer size overflow".into()))?;
        Self::ensure_unallocated_data_readable(info, total_elements)?;
        let Some(fill) = &info.fill_value else {
            return Self::allocate_raw_read_buffer(total_bytes);
        };
        if fill.fill_time == FILL_TIME_NEVER {
            return Self::allocate_raw_read_buffer(total_bytes);
        }
        let Some(value) = fill.value.as_deref() else {
            return Self::allocate_raw_read_buffer(total_bytes);
        };
        if value.len() != element_size {
            return Err(Error::Unsupported(format!(
                "fill value size {} does not match element size {}",
                value.len(),
                element_size
            )));
        }

        let mut out = Self::allocate_raw_read_buffer(total_bytes)?;
        Self::filled_data_into(total_elements, element_size, info, &mut out)?;
        Ok(out)
    }

    /// H5D__read: a dataset with no storage allocated at all, no external
    /// files and an undefined fill value that would be written at
    /// allocation or "if set" has no data to return
    /// ("dataset doesn't exist, no data can be read"). Partly written
    /// chunked datasets read their missing chunks as zeros, as in libhdf5.
    fn ensure_unallocated_data_readable(info: &DatasetInfo, total_elements: usize) -> Result<()> {
        let Some(fill) = &info.fill_value else {
            return Ok(());
        };
        // The old fill message (version 0) has no undefined state.
        if total_elements == 0
            || fill.version == 0
            || fill.defined
            || fill.fill_time == FILL_TIME_NEVER
        {
            return Ok(());
        }
        let unallocated = match info.layout.layout_class {
            LayoutClass::Contiguous => {
                info.external_file_list.is_none()
                    && info
                        .layout
                        .contiguous_addr
                        .is_some_and(crate::io::reader::is_undef_addr)
            }
            LayoutClass::Chunked => info
                .layout
                .chunk_index_addr
                .is_some_and(crate::io::reader::is_undef_addr),
            _ => false,
        };
        if unallocated {
            return Err(Error::InvalidFormat(
                "dataset has no storage and an undefined fill value; no data can be read".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn filled_data_into(
        total_elements: usize,
        element_size: usize,
        info: &DatasetInfo,
        out: &mut [u8],
    ) -> Result<()> {
        let total_bytes = total_elements
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("fill buffer size overflow".into()))?;
        if out.len() != total_bytes {
            return Err(Error::InvalidFormat(format!(
                "fill output buffer has {} bytes, expected {total_bytes}",
                out.len()
            )));
        }
        Self::ensure_unallocated_data_readable(info, total_elements)?;
        let Some(fill) = &info.fill_value else {
            out.fill(0);
            return Ok(());
        };
        if fill.fill_time == FILL_TIME_NEVER {
            out.fill(0);
            return Ok(());
        }
        let Some(value) = fill.value.as_deref() else {
            out.fill(0);
            return Ok(());
        };
        if value.len() != element_size {
            return Err(Error::Unsupported(format!(
                "fill value size {} does not match element size {}",
                value.len(),
                element_size
            )));
        }

        for chunk in out.chunks_exact_mut(element_size) {
            chunk.copy_from_slice(value);
        }
        Ok(())
    }

    /// Read all data as a typed Vec.
    ///
    /// This uses the crate's supported conversion table, not the full libhdf5
    /// conversion matrix. Unsupported or lossy HDF5 datatype conversions return
    /// an error rather than attempting C-library parity.
    pub fn read<T: crate::hl::types::H5Type>(&self) -> Result<Vec<T>> {
        self.read_vec_with_access(&DatasetAccess::new().with_virtual_view(VdsView::LastAvailable))
    }

    /// Read all data as a typed Vec, overriding the VDS view policy.
    pub fn read_with_vds_view<T: crate::hl::types::H5Type>(&self, view: VdsView) -> Result<Vec<T>> {
        self.read_vec_with_access(&DatasetAccess::new().with_virtual_view(view))
    }

    /// Read all data as a typed Vec, overriding dataset access properties.
    pub fn read_with_access<T: crate::hl::types::H5Type>(
        &self,
        access: &DatasetAccess,
    ) -> Result<Vec<T>> {
        self.read_vec_with_access(access)
    }

    fn read_vec_with_access<T: crate::hl::types::H5Type>(
        &self,
        access: &DatasetAccess,
    ) -> Result<Vec<T>> {
        let info = self.info()?;
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        if conversion.is_same_size_bytes() {
            let (total_elements, _) = self.typed_read_size_with_info(&info, access)?;
            let mut values = Vec::<T>::new();
            values.try_reserve_exact(total_elements).map_err(|err| {
                Error::InvalidFormat(format!("typed dataset buffer allocation failed: {err}"))
            })?;
            let raw_out = crate::hl::types::initialized_spare_bytes(
                &mut values.spare_capacity_mut()[..total_elements],
            );
            self.read_raw_into_with_info(&info, access, raw_out)?;
            conversion.convert_bytes_in_place(raw_out);
            T::validate_byte_slice(raw_out)?;
            unsafe {
                values.set_len(total_elements);
            }
            return Ok(values);
        }

        let raw = if info.layout.layout_class == LayoutClass::Virtual {
            self.read_virtual_raw_with_info(&info, access)?
        } else {
            let (_, _, total_bytes) = Self::raw_read_size(&info)?;
            let mut raw = Self::allocate_raw_read_buffer(total_bytes)?;
            self.read_raw_into_with_info(&info, access, &mut raw)?;
            raw
        };
        conversion.bytes_to_vec(raw)
    }

    fn typed_read_size_with_info(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<(usize, usize)> {
        if info.layout.layout_class == LayoutClass::Virtual {
            let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            if element_size == 0 {
                return Err(Error::InvalidFormat("zero-sized datatype".into()));
            }
            let shape = self.virtual_shape_with_info(info, access)?;
            let total_elements = usize_from_u64(
                Self::dataspace_element_count(info.dataspace.space_type, &shape)?,
                "dimension product",
            )?;
            let total_bytes = total_elements
                .checked_mul(element_size)
                .ok_or_else(|| Error::InvalidFormat("total data size overflow".into()))?;
            Ok((total_elements, total_bytes))
        } else {
            let (_, total_elements, total_bytes) = Self::raw_read_size(info)?;
            Ok((total_elements, total_bytes))
        }
    }

    /// Read all data into caller-provided typed storage.
    pub fn read_into<T: crate::hl::types::H5Type>(&self, out: &mut [T]) -> Result<()> {
        self.read_into_with_vds_view(VdsView::LastAvailable, out)
    }

    /// Read all data into caller-provided typed storage, overriding the VDS view.
    pub fn read_into_with_vds_view<T: crate::hl::types::H5Type>(
        &self,
        view: VdsView,
        out: &mut [T],
    ) -> Result<()> {
        self.read_into_with_access(&DatasetAccess::new().with_virtual_view(view), out)
    }

    /// Read all data into caller-provided typed storage, overriding access properties.
    pub fn read_into_with_access<T: crate::hl::types::H5Type>(
        &self,
        access: &DatasetAccess,
        out: &mut [T],
    ) -> Result<()> {
        let info = self.info()?;
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        let total_elements = if info.layout.layout_class == LayoutClass::Virtual {
            let shape = self.virtual_shape_with_info(&info, access)?;
            usize_from_u64(
                Self::dataspace_element_count(info.dataspace.space_type, &shape)?,
                "dimension product",
            )?
        } else {
            let (_, total_elements, _) = Self::raw_read_size(&info)?;
            total_elements
        };
        if out.len() != total_elements {
            return Err(Error::InvalidFormat(format!(
                "typed output buffer has {} elements, expected {total_elements}",
                out.len()
            )));
        }

        if conversion.is_same_size_bytes() && crate::hl::types::supports_mut_byte_view::<T>() {
            let raw_out = crate::hl::types::slice_as_bytes_mut(out);
            self.read_raw_into_with_info(&info, access, raw_out)?;
            conversion.convert_bytes_in_place(raw_out);
            return Ok(());
        }

        let (_, _, total_bytes) = if info.layout.layout_class == LayoutClass::Virtual {
            let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            let total_bytes = total_elements
                .checked_mul(element_size)
                .ok_or_else(|| Error::InvalidFormat("total data size overflow".into()))?;
            (element_size, total_elements, total_bytes)
        } else {
            Self::raw_read_size(&info)?
        };
        let mut raw = Self::allocate_raw_read_buffer(total_bytes)?;
        self.read_raw_into_with_info(&info, access, &mut raw)?;
        conversion.bytes_into_slice(&raw, out)
    }

    /// Read a scalar value.
    pub fn read_scalar<T: crate::hl::types::H5Type>(&self) -> Result<T> {
        self.read_scalar_with_vds_view(VdsView::LastAvailable)
    }

    /// Read a scalar value, overriding the VDS view policy.
    pub fn read_scalar_with_vds_view<T: crate::hl::types::H5Type>(
        &self,
        view: VdsView,
    ) -> Result<T> {
        self.read_scalar_with_access(&DatasetAccess::new().with_virtual_view(view))
    }

    /// Read a scalar value, overriding dataset access properties.
    pub fn read_scalar_with_access<T: crate::hl::types::H5Type>(
        &self,
        access: &DatasetAccess,
    ) -> Result<T> {
        let info = self.info()?;
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        let total_elements = if info.layout.layout_class == LayoutClass::Virtual {
            let shape = self.virtual_shape_with_info(&info, access)?;
            usize_from_u64(
                Self::dataspace_element_count(info.dataspace.space_type, &shape)?,
                "dimension product",
            )?
        } else {
            let (_, total_elements, _) = Self::raw_read_size(&info)?;
            total_elements
        };
        if total_elements != 1 {
            return Err(Error::InvalidFormat(format!(
                "scalar read expected 1 element, found {total_elements}"
            )));
        }

        if conversion.is_same_size_bytes() {
            let mut value = std::mem::MaybeUninit::<T>::uninit();
            let raw_out =
                crate::hl::types::initialized_spare_bytes(std::slice::from_mut(&mut value));
            self.read_raw_into_with_info(&info, access, raw_out)?;
            conversion.convert_bytes_in_place(raw_out);
            T::validate_bytes(raw_out)?;
            return Ok(unsafe { value.assume_init() });
        }

        let raw = if info.layout.layout_class == LayoutClass::Virtual {
            self.read_virtual_raw_with_info(&info, access)?
        } else {
            let (_, _, total_bytes) = Self::raw_read_size(&info)?;
            let mut raw = Self::allocate_raw_read_buffer(total_bytes)?;
            self.read_raw_into_with_info(&info, access, &mut raw)?;
            raw
        };
        conversion.bytes_to_scalar_from_slice(&raw)
    }

    /// Read a scalar value into caller-provided storage.
    pub fn read_scalar_into<T: crate::hl::types::H5Type>(&self, out: &mut T) -> Result<()> {
        self.read_scalar_into_with_vds_view(VdsView::LastAvailable, out)
    }

    /// Read a scalar value into caller-provided storage, overriding the VDS view policy.
    pub fn read_scalar_into_with_vds_view<T: crate::hl::types::H5Type>(
        &self,
        view: VdsView,
        out: &mut T,
    ) -> Result<()> {
        self.read_scalar_into_with_access(&DatasetAccess::new().with_virtual_view(view), out)
    }

    /// Read a scalar value into caller-provided storage, overriding dataset access properties.
    pub fn read_scalar_into_with_access<T: crate::hl::types::H5Type>(
        &self,
        access: &DatasetAccess,
        out: &mut T,
    ) -> Result<()> {
        let info = self.info()?;
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        let total_elements = if info.layout.layout_class == LayoutClass::Virtual {
            let shape = self.virtual_shape_with_info(&info, access)?;
            usize_from_u64(
                Self::dataspace_element_count(info.dataspace.space_type, &shape)?,
                "dimension product",
            )?
        } else {
            let (_, total_elements, _) = Self::raw_read_size(&info)?;
            total_elements
        };
        if total_elements != 1 {
            return Err(Error::InvalidFormat(format!(
                "scalar read expected 1 element, found {total_elements}"
            )));
        }

        if conversion.is_same_size_bytes() && crate::hl::types::supports_mut_byte_view::<T>() {
            let output = std::slice::from_mut(out);
            let raw_out = crate::hl::types::slice_as_bytes_mut(output);
            self.read_raw_into_with_info(&info, access, raw_out)?;
            conversion.convert_bytes_in_place(raw_out);
            return Ok(());
        }

        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let mut raw = Self::allocate_raw_read_buffer(element_size)?;
        self.read_raw_into_with_info(&info, access, &mut raw)?;
        conversion.bytes_into_slice(&raw, std::slice::from_mut(out))
    }

    pub(super) fn dataspace_element_count(space_type: DataspaceType, dims: &[u64]) -> Result<u64> {
        if space_type == DataspaceType::Null {
            return Ok(0);
        }
        if dims.is_empty() {
            return Ok(1);
        }
        dims.iter().try_fold(1u64, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| Error::InvalidFormat("dimension product overflow".into()))
        })
    }

    /// Read data as a 1D ndarray.
    pub fn read_1d<T: crate::hl::types::H5Type>(&self) -> Result<ndarray::Array1<T>> {
        let vec = self.read_vec_with_access::<T>(
            &DatasetAccess::new().with_virtual_view(VdsView::LastAvailable),
        )?;
        Ok(ndarray::Array1::from_vec(vec))
    }

    /// Read data as a 2D ndarray (row-major).
    pub fn read_2d<T: crate::hl::types::H5Type>(&self) -> Result<ndarray::Array2<T>> {
        let mut shape = Vec::new();
        self.shape_into(&mut shape)?;
        if shape.len() != 2 {
            return Err(Error::InvalidFormat(format!(
                "expected 2D dataset, got {}D",
                shape.len()
            )));
        }
        let vec = self.read_vec_with_access::<T>(
            &DatasetAccess::new().with_virtual_view(VdsView::LastAvailable),
        )?;
        let rows = usize_from_u64(shape[0], "ndarray row count")?;
        let cols = usize_from_u64(shape[1], "ndarray column count")?;
        ndarray::Array2::from_shape_vec((rows, cols), vec)
            .map_err(|e| Error::Other(format!("ndarray shape error: {e}")))
    }

    /// Read data as an N-dimensional ndarray (row-major).
    pub fn read_dyn<T: crate::hl::types::H5Type>(&self) -> Result<ndarray::ArrayD<T>> {
        let mut shape = Vec::new();
        self.shape_into(&mut shape)?;
        let dims: Vec<usize> = shape
            .iter()
            .map(|&dim| usize_from_u64(dim, "ndarray dimension"))
            .collect::<Result<Vec<_>>>()?;
        let vec = self.read_vec_with_access::<T>(
            &DatasetAccess::new().with_virtual_view(VdsView::LastAvailable),
        )?;
        ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&dims), vec)
            .map_err(|e| Error::Other(format!("ndarray shape error: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::Dataset;

    #[test]
    fn raw_read_buffer_rejects_unaddressable_capacity() {
        assert!(Dataset::allocate_raw_read_buffer(isize::MAX as usize + 1).is_err());
        assert_eq!(Dataset::allocate_raw_read_buffer(3).unwrap(), [0; 3]);
    }
}
