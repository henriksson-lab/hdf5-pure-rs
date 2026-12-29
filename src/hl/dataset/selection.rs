use crate::error::{Error, Result};
use crate::format::messages::data_layout::LayoutClass;
use crate::format::messages::dataspace::DataspaceType;
use crate::hl::selection::{HyperslabDim, Selection};

use super::storage::visit_contiguous_selection_runs;
use super::{u64_from_usize, usize_from_u64, Dataset, DatasetAccess, DatasetInfo};

impl Dataset {
    /// Read a subset of the dataset using a selection.
    ///
    /// Example: `ds.read_slice::<f64>(10..20)` reads elements 10-19 from a 1D dataset.
    pub fn read_slice<T: crate::hl::types::H5Type, S: crate::hl::selection::IntoSelection>(
        &self,
        sel: S,
    ) -> Result<Vec<T>> {
        let mut shape = Vec::new();
        self.shape_into(&mut shape)?;
        let selection = sel.into_selection(&shape);
        self.read_slice_alloc::<T>(&shape, &selection)
    }

    fn read_slice_alloc<T: crate::hl::types::H5Type>(
        &self,
        shape: &[u64],
        selection: &crate::hl::selection::Selection,
    ) -> Result<Vec<T>> {
        if matches!(selection, crate::hl::selection::Selection::None) {
            return Ok(Vec::new());
        }
        let info = self.info()?;
        if info.dataspace.space_type == DataspaceType::Null {
            Self::validate_null_selection(shape, selection)?;
            return Ok(Vec::new());
        }
        if info.layout.layout_class == LayoutClass::Virtual && !matches!(selection, Selection::All)
        {
            let count = Self::selection_output_len(shape, selection)?;
            return self.read_virtual_selected_values(&info, shape, selection, count);
        }
        if info.layout.layout_class == LayoutClass::Contiguous {
            let count = Self::selection_output_len(shape, selection)?;
            return self.read_contiguous_selected_values(&info, shape, selection, count);
        }
        if Self::is_chunk_gather_selection(&info, shape, selection) {
            let count = Self::selection_output_len(shape, selection)?;
            return self.read_chunk_gather_values(&info, selection, count);
        }
        let chunk_slice = Self::staged_chunk_slice_as_hyperslab::<T>(&info, shape, selection);
        let selection = chunk_slice.as_ref().unwrap_or(selection);
        if let crate::hl::selection::Selection::Points(points) = &selection {
            Self::validate_selection_points(shape, points)?;
            let all_data = self.read_dataset_values::<T>(&info)?;
            return Self::extract_point_selection(&all_data, shape, points);
        }
        if let Selection::Spans(_) = selection {
            let count = Self::selection_output_len(shape, selection)?;
            let all_data = self.read_dataset_values::<T>(&info)?;
            return Self::extract_visited_selection(&all_data, shape, selection, count);
        }
        if let crate::hl::selection::Selection::Hyperslab(dims) = &selection {
            if Self::validate_hyperslab_selection(shape, dims)? {
                return Ok(Vec::new());
            }
            let mut out_shape = Vec::new();
            selection.output_shape_into(shape, &mut out_shape);
            let total_out = Self::selection_output_elements(&out_shape)?;
            let total_out_usize = usize_from_u64(total_out, "hyperslab selection element count")?;
            let conversion =
                crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
            let source_elem_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            if source_elem_size == 0 {
                return Err(Error::Other("zero-size type".into()));
            }
            let raw_len = total_out_usize
                .checked_mul(source_elem_size)
                .ok_or_else(|| Error::InvalidFormat("selection byte length overflow".into()))?;
            let mut raw = vec![0u8; raw_len];
            if self.read_chunked_hyperslab_direct_into(
                &info,
                shape,
                dims,
                source_elem_size,
                &mut raw,
                true,
            )? {
                return conversion.bytes_to_vec(raw);
            }
            let all_data = self.read_dataset_values::<T>(&info)?;
            return Self::extract_hyperslab_selection(
                &all_data,
                shape,
                dims,
                &out_shape,
                total_out,
                total_out_usize,
            );
        }

        let slices = selection.to_slices(shape);
        Self::validate_selection_slices(shape, &slices)?;
        let mut out_shape = Vec::new();
        selection.output_shape_into(shape, &mut out_shape);
        let total_out = Self::selection_output_elements(&out_shape)?;
        let total_out_usize = usize_from_u64(total_out, "selection element count")?;
        if total_out == 0 {
            return Ok(Vec::new());
        }

        if let Some(values) = self.try_read_slice_direct_1d::<T>(&info, shape, &slices)? {
            return Ok(values);
        }

        let all_data = self.read_dataset_values::<T>(&info)?;
        if shape.is_empty() {
            return Ok(all_data);
        }
        if Self::selection_slices_cover_shape(shape, &slices) {
            return Ok(all_data);
        }

        if shape.len() == 1 && slices.len() == 1 {
            return Self::extract_1d_selection(&all_data, &slices[0]);
        }

        Self::extract_nd_selection(
            &all_data,
            shape,
            &slices,
            &out_shape,
            total_out,
            total_out_usize,
        )
    }

    /// Read a subset of the dataset into caller-provided storage.
    ///
    /// The output buffer length must exactly match the number of selected
    /// elements.
    pub fn read_slice_into<T: crate::hl::types::H5Type, S: crate::hl::selection::IntoSelection>(
        &self,
        sel: S,
        out: &mut [T],
    ) -> Result<()> {
        let mut shape = Vec::new();
        self.shape_into(&mut shape)?;
        let selection = sel.into_selection(&shape);
        self.read_selection_into(&shape, &selection, out)
    }

    /// Read an already-built selection into caller-provided storage.
    ///
    /// This is the allocation-aware form for callers that already have the
    /// dataset shape and selection object, such as repeated reads over reused
    /// selection metadata. Supply the dataset's current shape.
    pub fn read_selection_into<T: crate::hl::types::H5Type>(
        &self,
        shape: &[u64],
        selection: &crate::hl::selection::Selection,
        out: &mut [T],
    ) -> Result<()> {
        if matches!(selection, Selection::None) {
            return Self::validate_slice_output_len(out.len(), 0);
        }
        let info = self.info()?;
        if info.dataspace.space_type == DataspaceType::Null {
            Self::validate_null_selection(shape, selection)?;
            return Self::validate_slice_output_len(out.len(), 0);
        }
        if info.layout.layout_class != LayoutClass::Virtual && info.dataspace.dims != shape {
            return Err(Error::InvalidFormat(
                "selection shape does not match the dataset".into(),
            ));
        }

        let expected_len = Self::selection_output_len(shape, selection)?;
        Self::validate_slice_output_len(out.len(), expected_len)?;
        if expected_len == 0 {
            return Ok(());
        }
        if info.layout.layout_class == LayoutClass::Virtual && !matches!(selection, Selection::All)
        {
            let values =
                self.read_virtual_selected_values(&info, shape, selection, expected_len)?;
            out.copy_from_slice(&values);
            return Ok(());
        }

        if info.layout.layout_class == LayoutClass::Contiguous {
            let values =
                self.read_contiguous_selected_values(&info, shape, selection, expected_len)?;
            out.copy_from_slice(&values);
            return Ok(());
        }
        if Self::is_chunk_gather_selection(&info, shape, selection) {
            let values = self.read_chunk_gather_values(&info, selection, expected_len)?;
            out.copy_from_slice(&values);
            return Ok(());
        }

        let chunk_slice = Self::staged_chunk_slice_as_hyperslab::<T>(&info, shape, selection);
        let selection = chunk_slice.as_ref().unwrap_or(selection);
        if let crate::hl::selection::Selection::Hyperslab(dims) = selection {
            let conversion =
                crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
            let filtered = info
                .filter_pipeline
                .as_ref()
                .is_some_and(|pipeline| !pipeline.filters.is_empty());
            if !filtered
                && conversion.is_same_size_bytes()
                && crate::hl::types::supports_mut_byte_view::<T>()
            {
                let elem_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
                if elem_size == 0 {
                    return Err(Error::Other("zero-size type".into()));
                }
                let raw_out = crate::hl::types::slice_as_bytes_mut(out);
                if self.read_chunked_hyperslab_direct_into(
                    &info, shape, dims, elem_size, raw_out, true,
                )? {
                    conversion.convert_bytes_in_place(raw_out);
                    return Ok(());
                }
            }
            let source_elem_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            if source_elem_size == 0 {
                return Err(Error::Other("zero-size type".into()));
            }
            let raw_len = expected_len
                .checked_mul(source_elem_size)
                .ok_or_else(|| Error::InvalidFormat("selection byte length overflow".into()))?;
            let mut raw = vec![0u8; raw_len];
            if self.read_chunked_hyperslab_direct_into(
                &info,
                shape,
                dims,
                source_elem_size,
                &mut raw,
                true,
            )? {
                conversion.bytes_into_slice(&raw, out)?;
                return Ok(());
            }
        }

        if !matches!(
            selection,
            crate::hl::selection::Selection::Points(_)
                | crate::hl::selection::Selection::Hyperslab(_)
                | crate::hl::selection::Selection::Spans(_)
        ) {
            let slices = selection.to_slices(shape);
            let elem_size = T::type_size();
            if elem_size == 0 {
                return Err(Error::Other("zero-size type".into()));
            }
            if self.try_read_slice_direct_1d_into(&info, shape, &slices, out)? {
                return Ok(());
            }
        }

        self.read_slice_into_impl(&info, shape, selection, out)
    }

    /// Read a single dataset cell at row-major coordinates.
    pub fn read_cell<T: crate::hl::types::H5Type>(&self, coords: &[u64]) -> Result<T> {
        let selection = crate::hl::selection::Selection::Points(vec![coords.to_vec()]);
        let mut values = self.read_slice::<T, _>(selection)?;
        values
            .pop()
            .ok_or_else(|| Error::InvalidFormat("cell selection produced no value".into()))
    }

    /// Read a single dataset cell into caller-provided scalar storage.
    pub fn read_cell_into<T: crate::hl::types::H5Type>(
        &self,
        coords: &[u64],
        out: &mut T,
    ) -> Result<()> {
        let selection = crate::hl::selection::Selection::Points(vec![coords.to_vec()]);
        let shape = self.shape()?;
        let mut tmp = [*out];
        self.read_selection_into(&shape, &selection, &mut tmp)?;
        *out = tmp[0];
        Ok(())
    }

    fn read_slice_into_impl<T: crate::hl::types::H5Type>(
        &self,
        info: &DatasetInfo,
        shape: &[u64],
        selection: &crate::hl::selection::Selection,
        out: &mut [T],
    ) -> Result<()> {
        if matches!(selection, crate::hl::selection::Selection::None) {
            return Ok(());
        }

        let all_data = self.read_dataset_values::<T>(info)?;
        if let crate::hl::selection::Selection::Points(points) = selection {
            Self::extract_point_selection_into(&all_data, shape, points, out)?;
            return Ok(());
        }
        if let Selection::Spans(_) = selection {
            return Self::extract_visited_selection_into(&all_data, shape, selection, out);
        }
        if let crate::hl::selection::Selection::Hyperslab(dims) = selection {
            let mut out_shape = Vec::new();
            selection.output_shape_into(shape, &mut out_shape);
            let total_out = Self::selection_output_elements(&out_shape)?;
            Self::extract_hyperslab_selection_into(
                &all_data, shape, dims, &out_shape, total_out, out,
            )?;
            return Ok(());
        }

        let slices = selection.to_slices(shape);
        if shape.is_empty() {
            out.copy_from_slice(&all_data);
            return Ok(());
        }
        if shape.len() == 1 && slices.len() == 1 {
            Self::extract_1d_selection_into(&all_data, &slices[0], out)?;
            return Ok(());
        }

        let mut out_shape = Vec::new();
        selection.output_shape_into(shape, &mut out_shape);
        let total_out = Self::selection_output_elements(&out_shape)?;
        Self::extract_nd_selection_into(&all_data, shape, &slices, &out_shape, total_out, out)
    }

    fn read_dataset_values<T: crate::hl::types::H5Type>(
        &self,
        info: &DatasetInfo,
    ) -> Result<Vec<T>> {
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        if element_size == 0 {
            return Err(Error::InvalidFormat("zero-sized datatype".into()));
        }
        let access = DatasetAccess::new();
        let total_elements = if info.layout.layout_class == LayoutClass::Virtual {
            let shape = self.virtual_shape_with_info(info, &access)?;
            Self::dataspace_element_count(info.dataspace.space_type, &shape)?
        } else {
            Self::dataspace_element_count(info.dataspace.space_type, &info.dataspace.dims)?
        };
        let total_elements_usize = usize_from_u64(total_elements, "dimension product")?;
        let total_bytes = total_elements_usize
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("total data size overflow".into()))?;
        if conversion.is_same_size_bytes() {
            let mut values = Vec::<T>::new();
            values
                .try_reserve_exact(total_elements_usize)
                .map_err(|err| Error::InvalidFormat(format!("dataset allocation failed: {err}")))?;
            let raw_out = crate::hl::types::initialized_spare_bytes(
                &mut values.spare_capacity_mut()[..total_elements_usize],
            );
            self.read_raw_into_with_info(info, &access, raw_out)?;
            conversion.convert_bytes_in_place(raw_out);
            T::validate_byte_slice(raw_out)?;
            unsafe {
                values.set_len(total_elements_usize);
            }
            return Ok(values);
        }
        let mut raw = vec![0u8; total_bytes];
        self.read_raw_into_with_info(info, &access, &mut raw)?;
        conversion.bytes_to_vec(raw)
    }

    fn read_virtual_selected_values<T: crate::hl::types::H5Type>(
        &self,
        info: &DatasetInfo,
        shape: &[u64],
        selection: &Selection,
        count: usize,
    ) -> Result<Vec<T>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        let raw = self.read_virtual_dataset_selection(
            info,
            shape,
            selection,
            count,
            &DatasetAccess::new(),
        )?;
        conversion.bytes_to_vec(raw)
    }

    fn read_contiguous_selected_values<T: crate::hl::types::H5Type>(
        &self,
        info: &DatasetInfo,
        shape: &[u64],
        selection: &Selection,
        count: usize,
    ) -> Result<Vec<T>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        let elem_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        if elem_size == 0 {
            return Err(Error::InvalidFormat("zero-sized datatype".into()));
        }
        let raw_len = count
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidFormat("selection byte length overflow".into()))?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(raw_len)
            .map_err(|err| Error::InvalidFormat(format!("selection allocation failed: {err}")))?;
        raw.resize(raw_len, 0);

        let addr = info
            .layout
            .contiguous_addr
            .ok_or_else(|| Error::InvalidFormat("contiguous dataset missing address".into()))?;
        if !crate::io::reader::is_undef_addr(addr) {
            self.read_contiguous_selection_into(info, addr, shape, selection, elem_size, &mut raw)?;
        } else if info.external_file_list.is_some() {
            let access = DatasetAccess::new();
            let mut guard = self.inner.lock();
            let origin = guard.origins.open_dir.clone();
            let mut read_range = |offset, output: &mut [u8]| {
                Self::read_external_raw_range_into(
                    &mut guard.reader,
                    origin.as_deref(),
                    &access,
                    info,
                    offset,
                    output,
                )
            };
            let storage_len = Self::dataspace_element_count(info.dataspace.space_type, shape)?
                .checked_mul(u64::from(info.datatype.size))
                .ok_or_else(|| Error::InvalidFormat("contiguous dataset size overflow".into()))?;
            // Like libhdf5's external-file-list I/O, external storage is not
            // sieved: a window could reach into files the selection skips.
            read_contiguous_selection_runs(
                selection,
                shape,
                elem_size,
                storage_len,
                0,
                &mut raw,
                &mut read_range,
            )?;
        } else {
            Self::filled_data_into(count, elem_size, info, &mut raw)?;
        }
        conversion.bytes_to_vec(raw)
    }

    fn read_contiguous_selection_into(
        &self,
        info: &DatasetInfo,
        addr: u64,
        shape: &[u64],
        selection: &Selection,
        elem_size: usize,
        raw: &mut [u8],
    ) -> Result<()> {
        let total_bytes = Self::dataspace_element_count(info.dataspace.space_type, shape)?
            .checked_mul(u64::from(info.datatype.size))
            .ok_or_else(|| Error::InvalidFormat("contiguous dataset size overflow".into()))?;
        let size = info.layout.contiguous_size.unwrap_or(total_bytes);
        if size < total_bytes {
            return Err(Error::InvalidFormat(format!(
                "contiguous dataset data size {size} is smaller than expected {total_bytes}"
            )));
        }

        let mut guard = self.inner.lock();
        let end = addr
            .checked_add(total_bytes)
            .ok_or_else(|| Error::InvalidFormat("contiguous dataset address overflow".into()))?;
        if end > guard.reader.len()? {
            return Err(Error::InvalidFormat(
                "contiguous dataset extends past the end of the file".into(),
            ));
        }
        read_contiguous_selection_runs(
            selection,
            shape,
            elem_size,
            total_bytes,
            CONTIGUOUS_SIEVE_BUF_SIZE,
            raw,
            &mut |offset, output| {
                let len = u64_from_usize(output.len(), "selection byte length")?;
                if offset.checked_add(len).is_none_or(|end| end > total_bytes) {
                    return Err(Error::InvalidFormat(
                        "selection range exceeds contiguous dataset storage".into(),
                    ));
                }
                let start = addr.checked_add(offset).ok_or_else(|| {
                    Error::InvalidFormat("selection read address overflow".into())
                })?;
                guard.reader.seek(start)?;
                guard.reader.read_exact(output)
            },
        )
    }

    fn validate_slice_output_len(actual: usize, expected: usize) -> Result<()> {
        if actual != expected {
            return Err(Error::InvalidFormat(format!(
                "slice output buffer has {actual} elements, expected {expected}"
            )));
        }
        Ok(())
    }

    fn validate_null_selection(shape: &[u64], selection: &Selection) -> Result<()> {
        if !shape.is_empty() {
            return Err(Error::InvalidFormat(
                "selection shape does not match the null dataspace rank".into(),
            ));
        }
        match selection {
            Selection::All | Selection::None => Ok(()),
            Selection::Slice(slices) if slices.is_empty() => Ok(()),
            Selection::Points(points) if points.is_empty() => Ok(()),
            _ => Err(Error::InvalidFormat(
                "null dataspace cannot select individual elements".into(),
            )),
        }
    }

    fn selection_output_len(
        shape: &[u64],
        selection: &crate::hl::selection::Selection,
    ) -> Result<usize> {
        match selection {
            crate::hl::selection::Selection::None => Ok(0),
            crate::hl::selection::Selection::Points(points) => {
                Self::validate_selection_points(shape, points)?;
                Ok(points.len())
            }
            crate::hl::selection::Selection::Hyperslab(dims) => {
                if Self::validate_hyperslab_selection(shape, dims)? {
                    return Ok(0);
                }
                let mut out_shape = Vec::new();
                selection.output_shape_into(shape, &mut out_shape);
                let total_out = Self::selection_output_elements(&out_shape)?;
                usize_from_u64(total_out, "hyperslab selection element count")
            }
            Selection::Spans(spans) => {
                if !selection.select_valid(shape) {
                    return Err(Error::InvalidFormat(format!(
                        "hyperslab span selection of rank {} exceeds the dataset extent",
                        spans.rank()
                    )));
                }
                usize_from_u64(spans.nelem(), "hyperslab span selection element count")
            }
            _ => {
                let slices = selection.to_slices(shape);
                Self::validate_selection_slices(shape, &slices)?;
                let mut out_shape = Vec::new();
                selection.output_shape_into(shape, &mut out_shape);
                let total_out = Self::selection_output_elements(&out_shape)?;
                usize_from_u64(total_out, "selection element count")
            }
        }
    }

    fn selection_output_elements(out_shape: &[u64]) -> Result<u64> {
        if out_shape.is_empty() {
            return Ok(1);
        }
        out_shape.iter().try_fold(1u64, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| Error::InvalidFormat("selection element count overflow".into()))
        })
    }

    fn selection_slices_cover_shape(
        shape: &[u64],
        slices: &[crate::hl::selection::SliceInfo],
    ) -> bool {
        shape.len() == slices.len()
            && shape
                .iter()
                .zip(slices)
                .all(|(&extent, slice)| slice.start == 0 && slice.end == extent && slice.step == 1)
    }

    fn is_chunk_gather_selection(info: &DatasetInfo, shape: &[u64], selection: &Selection) -> bool {
        info.layout.layout_class == LayoutClass::Chunked
            && shape == info.dataspace.dims
            && match selection {
                Selection::Points(_) | Selection::Spans(_) => true,
                Selection::Slice(slices) => slices.iter().any(|slice| slice.step != 1),
                Selection::Hyperslab(dims) => dims
                    .iter()
                    .any(|dim| dim.stride != 1 || (dim.block != 1 && dim.count != 1)),
                _ => false,
            }
    }

    fn read_chunk_gather_values<T: crate::hl::types::H5Type>(
        &self,
        info: &DatasetInfo,
        selection: &Selection,
        count: usize,
    ) -> Result<Vec<T>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        if element_size == 0 {
            return Err(Error::InvalidFormat("zero-sized datatype".into()));
        }
        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        let raw = self.read_chunked_gather(info, selection, count, element_size)?;
        conversion.bytes_to_vec(raw)
    }

    fn staged_chunk_slice_as_hyperslab<T: crate::hl::types::H5Type>(
        info: &DatasetInfo,
        shape: &[u64],
        selection: &Selection,
    ) -> Option<Selection> {
        let Selection::Slice(slices) = selection else {
            return None;
        };
        // Step-1 slices of chunked data read only the chunks they touch
        // (and validate only the selected payload), instead of reading the
        // whole dataset and extracting.
        if info.layout.layout_class != LayoutClass::Chunked
            || shape != info.dataspace.dims
            || shape.len() != slices.len()
            || slices.iter().zip(shape).any(|(slice, &extent)| {
                slice.step != 1 || slice.start > extent || slice.end > extent
            })
            || Self::selection_slices_cover_shape(shape, slices)
        {
            return None;
        }

        Some(Selection::Hyperslab(
            slices
                .iter()
                .map(|slice| HyperslabDim {
                    start: slice.start,
                    stride: 1,
                    count: slice.count(),
                    block: 1,
                })
                .collect(),
        ))
    }

    fn validate_selection_slices(
        shape: &[u64],
        slices: &[crate::hl::selection::SliceInfo],
    ) -> Result<()> {
        if slices.len() != shape.len() {
            return Err(Error::InvalidFormat(format!(
                "selection rank {} does not match dataset rank {}",
                slices.len(),
                shape.len()
            )));
        }
        for (dim, (slice, &extent)) in slices.iter().zip(shape).enumerate() {
            if slice.step == 0 {
                return Err(Error::InvalidFormat(format!(
                    "selection dimension {dim} has zero step"
                )));
            }
            if slice.start > extent || slice.end > extent {
                return Err(Error::InvalidFormat(format!(
                    "selection dimension {dim} range {}..{} exceeds extent {extent}",
                    slice.start, slice.end
                )));
            }
        }
        Ok(())
    }

    fn validate_hyperslab_selection(
        shape: &[u64],
        dims: &[crate::hl::selection::HyperslabDim],
    ) -> Result<bool> {
        crate::hl::selection::validate_hyperslab_dims(shape, dims)
    }

    fn validate_selection_points(shape: &[u64], points: &[Vec<u64>]) -> Result<()> {
        for point in points {
            if point.len() != shape.len() {
                return Err(Error::InvalidFormat(format!(
                    "point selection rank {} does not match dataset rank {}",
                    point.len(),
                    shape.len()
                )));
            }
            for (dim, (&coord, &extent)) in point.iter().zip(shape).enumerate() {
                if coord >= extent {
                    return Err(Error::InvalidFormat(format!(
                        "point selection coordinate {coord} in dimension {dim} exceeds extent {extent}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Gather a selection from a fully read row-major buffer into a new vector.
    fn extract_visited_selection<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        selection: &Selection,
        count: usize,
    ) -> Result<Vec<T>> {
        let strides = Self::row_major_strides(shape)?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|err| Error::InvalidFormat(format!("selection allocation failed: {err}")))?;
        selection.visit_points(shape, |point| {
            let index = Self::linear_index(point, &strides)?;
            let value = all_data.get(index).ok_or_else(|| {
                Error::InvalidFormat("selection coordinate exceeds dataset storage".into())
            })?;
            result.push(*value);
            Ok(())
        })?;
        Self::validate_slice_output_len(result.len(), count)?;
        Ok(result)
    }

    /// Gather a selection from a fully read row-major buffer by visiting its
    /// coordinates in selection order.
    fn extract_visited_selection_into<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        selection: &Selection,
        out: &mut [T],
    ) -> Result<()> {
        let strides = Self::row_major_strides(shape)?;
        let mut written = 0usize;
        selection.visit_points(shape, |point| {
            let index = Self::linear_index(point, &strides)?;
            let value = all_data.get(index).ok_or_else(|| {
                Error::InvalidFormat("selection coordinate exceeds dataset storage".into())
            })?;
            let slot = out
                .get_mut(written)
                .ok_or_else(|| Error::InvalidFormat("selection output overflow".into()))?;
            *slot = *value;
            written += 1;
            Ok(())
        })?;
        Self::validate_slice_output_len(written, out.len())
    }

    fn extract_point_selection<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        points: &[Vec<u64>],
    ) -> Result<Vec<T>> {
        let strides = Self::row_major_strides(shape)?;
        let mut result = Vec::new();
        result.try_reserve_exact(points.len()).map_err(|err| {
            Error::InvalidFormat(format!("point selection allocation failed: {err}"))
        })?;
        for point in points {
            let index = Self::linear_index(point, &strides)?;
            if index < all_data.len() {
                result.push(all_data[index]);
            }
        }
        Ok(result)
    }

    fn extract_point_selection_into<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        points: &[Vec<u64>],
        out: &mut [T],
    ) -> Result<()> {
        let strides = Self::row_major_strides(shape)?;
        let mut written = 0usize;
        for point in points {
            let index = Self::linear_index(point, &strides)?;
            if index < all_data.len() {
                out[written] = all_data[index];
                written += 1;
            }
        }
        if written == out.len() {
            Ok(())
        } else {
            Err(Error::InvalidFormat(format!(
                "point selection produced {written} elements, expected {}",
                out.len()
            )))
        }
    }

    fn extract_hyperslab_selection<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        dims: &[crate::hl::selection::HyperslabDim],
        out_shape: &[u64],
        total_out: u64,
        total_out_usize: usize,
    ) -> Result<Vec<T>> {
        let strides = Self::row_major_strides(shape)?;
        let ndims = shape.len();
        let mut result = Vec::new();
        result.try_reserve_exact(total_out_usize).map_err(|err| {
            Error::InvalidFormat(format!("hyperslab selection allocation failed: {err}"))
        })?;
        let mut out_idx = vec![0u64; ndims];
        for _ in 0..total_out {
            let mut in_linear = 0usize;
            for dim in 0..ndims {
                let selected_block = out_idx[dim] / dims[dim].block;
                let selected_offset = out_idx[dim] % dims[dim].block;
                let in_d =
                    dims[dim]
                        .start
                        .checked_add(selected_block.checked_mul(dims[dim].stride).ok_or_else(
                            || Error::InvalidFormat("hyperslab coordinate overflow".into()),
                        )?)
                        .and_then(|coord| coord.checked_add(selected_offset))
                        .ok_or_else(|| {
                            Error::InvalidFormat("hyperslab coordinate overflow".into())
                        })?;
                let term = usize_from_u64(in_d, "hyperslab input index")?
                    .checked_mul(strides[dim])
                    .ok_or_else(|| {
                        Error::InvalidFormat("hyperslab linear index overflow".into())
                    })?;
                in_linear = in_linear.checked_add(term).ok_or_else(|| {
                    Error::InvalidFormat("hyperslab linear index overflow".into())
                })?;
            }
            if in_linear < all_data.len() {
                result.push(all_data[in_linear]);
            }
            for dim in (0..ndims).rev() {
                out_idx[dim] = out_idx[dim].checked_add(1).ok_or_else(|| {
                    Error::InvalidFormat("hyperslab output index overflow".into())
                })?;
                if out_idx[dim] < out_shape[dim] {
                    break;
                }
                out_idx[dim] = 0;
            }
        }
        Ok(result)
    }

    fn extract_hyperslab_selection_into<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        dims: &[crate::hl::selection::HyperslabDim],
        out_shape: &[u64],
        total_out: u64,
        out: &mut [T],
    ) -> Result<()> {
        let strides = Self::row_major_strides(shape)?;
        let ndims = shape.len();
        let mut out_idx = vec![0u64; ndims];
        let mut written = 0usize;
        for _ in 0..total_out {
            let mut in_linear = 0usize;
            for dim in 0..ndims {
                let selected_block = out_idx[dim] / dims[dim].block;
                let selected_offset = out_idx[dim] % dims[dim].block;
                let in_d =
                    dims[dim]
                        .start
                        .checked_add(selected_block.checked_mul(dims[dim].stride).ok_or_else(
                            || Error::InvalidFormat("hyperslab coordinate overflow".into()),
                        )?)
                        .and_then(|coord| coord.checked_add(selected_offset))
                        .ok_or_else(|| {
                            Error::InvalidFormat("hyperslab coordinate overflow".into())
                        })?;
                let term = usize_from_u64(in_d, "hyperslab input index")?
                    .checked_mul(strides[dim])
                    .ok_or_else(|| {
                        Error::InvalidFormat("hyperslab linear index overflow".into())
                    })?;
                in_linear = in_linear.checked_add(term).ok_or_else(|| {
                    Error::InvalidFormat("hyperslab linear index overflow".into())
                })?;
            }
            if in_linear < all_data.len() {
                out[written] = all_data[in_linear];
                written += 1;
            }
            for dim in (0..ndims).rev() {
                out_idx[dim] = out_idx[dim].checked_add(1).ok_or_else(|| {
                    Error::InvalidFormat("hyperslab output index overflow".into())
                })?;
                if out_idx[dim] < out_shape[dim] {
                    break;
                }
                out_idx[dim] = 0;
            }
        }
        if written == out.len() {
            Ok(())
        } else {
            Err(Error::InvalidFormat(format!(
                "hyperslab selection produced {written} elements, expected {}",
                out.len()
            )))
        }
    }

    fn try_read_slice_direct_1d<T: crate::hl::types::H5Type>(
        &self,
        info: &DatasetInfo,
        shape: &[u64],
        slices: &[crate::hl::selection::SliceInfo],
    ) -> Result<Option<Vec<T>>> {
        if info.layout.layout_class != LayoutClass::Chunked
            || !(shape.len() == 1 && slices.len() == 1 && slices[0].step == 1)
        {
            return Ok(None);
        }

        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        if !conversion.is_same_size_bytes() || T::requires_validation() {
            return Ok(None);
        }
        let elem_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        if elem_size == 0 {
            return Err(Error::Other("zero-size type".into()));
        }
        let count = usize_from_u64(slices[0].count(), "selection count")?;
        let nbytes = count
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidFormat("selection byte count overflow".into()))?;
        let mut values = Vec::<T>::with_capacity(count);
        if nbytes > 0 {
            let raw_out = crate::hl::types::initialized_spare_bytes(
                &mut values.spare_capacity_mut()[..count],
            );
            if !self.try_read_chunked_slice_1d_into(info, &slices[0], elem_size, raw_out)? {
                return Ok(None);
            }
            conversion.convert_bytes_in_place(raw_out);
        }
        unsafe {
            values.set_len(count);
        }
        Ok(Some(values))
    }

    fn try_read_slice_direct_1d_into<T: crate::hl::types::H5Type>(
        &self,
        info: &DatasetInfo,
        shape: &[u64],
        slices: &[crate::hl::selection::SliceInfo],
        out: &mut [T],
    ) -> Result<bool> {
        if info.layout.layout_class != LayoutClass::Chunked
            || !(shape.len() == 1 && slices.len() == 1 && slices[0].step == 1)
        {
            return Ok(false);
        }

        let conversion = crate::hl::conversion::ReadConversion::for_dataset::<T>(&info.datatype)?;
        if !conversion.is_same_size_bytes() || !crate::hl::types::supports_mut_byte_view::<T>() {
            return Ok(false);
        }
        let elem_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        if elem_size == 0 {
            return Err(Error::Other("zero-size type".into()));
        }
        let raw_out = crate::hl::types::slice_as_bytes_mut(out);
        if self.try_read_chunked_slice_1d_into(info, &slices[0], elem_size, raw_out)? {
            conversion.convert_bytes_in_place(raw_out);
            return Ok(true);
        }
        Ok(false)
    }

    fn try_read_chunked_slice_1d_into(
        &self,
        info: &DatasetInfo,
        slice: &crate::hl::selection::SliceInfo,
        elem_size: usize,
        raw_out: &mut [u8],
    ) -> Result<bool> {
        let filtered = info
            .filter_pipeline
            .as_ref()
            .map(|pipeline| !pipeline.filters.is_empty())
            .unwrap_or(false);
        if filtered {
            return Ok(false);
        }

        let raw_chunk_dims = info
            .layout
            .chunk_dims
            .as_ref()
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing chunk dims".into()))?;
        let chunk_dims = Self::chunk_data_dims(&info.dataspace.dims, raw_chunk_dims)?;
        if info.dataspace.dims.len() != 1 || chunk_dims.len() != 1 {
            return Ok(false);
        }

        Self::filled_data_into(raw_out.len() / elem_size, elem_size, info, raw_out)?;

        let selection_start = usize_from_u64(slice.start, "selection start")?;
        let selection_end = usize_from_u64(slice.end, "selection end")?;
        let chunk_len = usize_from_u64(chunk_dims[0], "chunk dimension")?;
        let data_len = usize_from_u64(info.dataspace.dims[0], "dataset dimension")?;

        let mut reads = Vec::new();
        let mut can_direct = true;
        if selection_start >= selection_end {
            return Ok(true);
        }
        if chunk_len == 0 {
            return Err(Error::InvalidFormat("chunk dimension is zero".into()));
        }
        let first_chunk = [u64_from_usize(selection_start / chunk_len, "chunk index")?];
        let last_chunk = [u64_from_usize(
            (selection_end - 1) / chunk_len,
            "chunk index",
        )?];
        self.visit_chunk_infos_in_box(
            info,
            &first_chunk,
            &last_chunk,
            |offset, filter_mask, addr, size| {
                if offset.len() != 1 || crate::io::reader::is_undef_addr(addr) {
                    return Ok(());
                }

                let chunk_start = usize_from_u64(offset[0], "chunk coordinate")?;
                let chunk_end = chunk_start
                    .checked_add(chunk_len)
                    .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?
                    .min(data_len);
                let copy_start = selection_start.max(chunk_start);
                let copy_end = selection_end.min(chunk_end);
                if copy_start >= copy_end {
                    return Ok(());
                }
                if filter_mask != 0 {
                    can_direct = false;
                    return Ok(());
                }

                let src_offset = copy_start
                    .checked_sub(chunk_start)
                    .and_then(|elements| elements.checked_mul(elem_size))
                    .ok_or_else(|| Error::InvalidFormat("chunk slice offset overflow".into()))?;
                let copy_bytes = copy_end
                    .checked_sub(copy_start)
                    .and_then(|elements| elements.checked_mul(elem_size))
                    .ok_or_else(|| {
                        Error::InvalidFormat("chunk slice byte count overflow".into())
                    })?;
                let read_size = usize_from_u64(size, "chunk size")?;
                let src_end = src_offset
                    .checked_add(copy_bytes)
                    .ok_or_else(|| Error::InvalidFormat("chunk slice range overflow".into()))?;
                if src_end > read_size {
                    can_direct = false;
                    return Ok(());
                }

                let dst_offset = copy_start
                    .checked_sub(selection_start)
                    .and_then(|elements| elements.checked_mul(elem_size))
                    .ok_or_else(|| {
                        Error::InvalidFormat("selection output offset overflow".into())
                    })?;
                let read_addr = addr
                    .checked_add(u64_from_usize(src_offset, "chunk slice offset")?)
                    .ok_or_else(|| {
                        Error::InvalidFormat("chunk slice read address overflow".into())
                    })?;
                reads.push((read_addr, dst_offset, copy_bytes));
                Ok(())
            },
        )?;
        if !can_direct {
            return Ok(false);
        }

        let mut guard = self.inner.lock();
        for (addr, dst_offset, copy_bytes) in reads {
            let dst_end = dst_offset
                .checked_add(copy_bytes)
                .ok_or_else(|| Error::InvalidFormat("selection output range overflow".into()))?;
            guard.reader.seek(addr)?;
            guard.reader.read_exact(&mut raw_out[dst_offset..dst_end])?;
        }
        Ok(true)
    }

    fn extract_1d_selection<T: crate::hl::types::H5Type>(
        all_data: &[T],
        slice: &crate::hl::selection::SliceInfo,
    ) -> Result<Vec<T>> {
        let start = usize_from_u64(slice.start, "selection start")?;
        let end = usize_from_u64(slice.end, "selection end")?;
        if start > all_data.len() {
            return Ok(Vec::new());
        }
        let end = end.min(all_data.len());
        if slice.step == 1 {
            return copy_h5_values(&all_data[start..end], "1D selection");
        }
        let step = usize_from_u64(slice.step, "selection step")?;
        let selected = selection_len_for_step(end - start, step)?;
        let mut result = Vec::new();
        result.try_reserve_exact(selected).map_err(|err| {
            Error::InvalidFormat(format!("1D selection allocation failed: {err}"))
        })?;
        result.extend(all_data[start..end].iter().step_by(step).copied());
        Ok(result)
    }

    fn extract_1d_selection_into<T: crate::hl::types::H5Type>(
        all_data: &[T],
        slice: &crate::hl::selection::SliceInfo,
        out: &mut [T],
    ) -> Result<()> {
        let start = usize_from_u64(slice.start, "selection start")?;
        let end = usize_from_u64(slice.end, "selection end")?.min(all_data.len());
        if start > all_data.len() {
            if out.is_empty() {
                return Ok(());
            }
            return Err(Error::InvalidFormat(format!(
                "1D selection produced 0 elements, expected {}",
                out.len()
            )));
        }
        let step = usize_from_u64(slice.step, "selection step")?;
        let mut written = 0usize;
        for value in all_data[start..end].iter().step_by(step) {
            out[written] = *value;
            written += 1;
        }
        if written == out.len() {
            Ok(())
        } else {
            Err(Error::InvalidFormat(format!(
                "1D selection produced {written} elements, expected {}",
                out.len()
            )))
        }
    }

    fn extract_nd_selection<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        slices: &[crate::hl::selection::SliceInfo],
        out_shape: &[u64],
        total_out: u64,
        total_out_usize: usize,
    ) -> Result<Vec<T>> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(total_out_usize)
            .map_err(|err| Error::InvalidFormat(format!("selection allocation failed: {err}")))?;
        let ndims = shape.len();

        let mut in_strides = vec![1usize; ndims];
        for d in (0..ndims - 1).rev() {
            in_strides[d] = in_strides[d + 1]
                .checked_mul(usize_from_u64(shape[d + 1], "selection shape")?)
                .ok_or_else(|| Error::InvalidFormat("selection stride overflow".into()))?;
        }

        let mut out_idx = vec![0u64; ndims];
        for _ in 0..total_out {
            let mut in_linear = 0usize;
            for d in 0..ndims {
                let in_d = out_idx[d]
                    .checked_mul(slices[d].step)
                    .and_then(|offset| slices[d].start.checked_add(offset))
                    .ok_or_else(|| Error::InvalidFormat("selection coordinate overflow".into()))?;
                let term = usize_from_u64(in_d, "selection input index")?
                    .checked_mul(in_strides[d])
                    .ok_or_else(|| {
                        Error::InvalidFormat("selection linear index overflow".into())
                    })?;
                in_linear = in_linear.checked_add(term).ok_or_else(|| {
                    Error::InvalidFormat("selection linear index overflow".into())
                })?;
            }

            if in_linear < all_data.len() {
                result.push(all_data[in_linear]);
            }

            for d in (0..ndims).rev() {
                out_idx[d] = out_idx[d].checked_add(1).ok_or_else(|| {
                    Error::InvalidFormat("selection output index overflow".into())
                })?;
                if out_idx[d] < out_shape[d] {
                    break;
                }
                out_idx[d] = 0;
            }
        }

        Ok(result)
    }

    fn extract_nd_selection_into<T: crate::hl::types::H5Type>(
        all_data: &[T],
        shape: &[u64],
        slices: &[crate::hl::selection::SliceInfo],
        out_shape: &[u64],
        total_out: u64,
        out: &mut [T],
    ) -> Result<()> {
        let ndims = shape.len();

        let mut in_strides = vec![1usize; ndims];
        for d in (0..ndims - 1).rev() {
            in_strides[d] = in_strides[d + 1]
                .checked_mul(usize_from_u64(shape[d + 1], "selection shape")?)
                .ok_or_else(|| Error::InvalidFormat("selection stride overflow".into()))?;
        }

        let mut out_idx = vec![0u64; ndims];
        let mut written = 0usize;
        for _ in 0..total_out {
            let mut in_linear = 0usize;
            for d in 0..ndims {
                let in_d = out_idx[d]
                    .checked_mul(slices[d].step)
                    .and_then(|offset| slices[d].start.checked_add(offset))
                    .ok_or_else(|| Error::InvalidFormat("selection coordinate overflow".into()))?;
                let term = usize_from_u64(in_d, "selection input index")?
                    .checked_mul(in_strides[d])
                    .ok_or_else(|| {
                        Error::InvalidFormat("selection linear index overflow".into())
                    })?;
                in_linear = in_linear.checked_add(term).ok_or_else(|| {
                    Error::InvalidFormat("selection linear index overflow".into())
                })?;
            }

            if in_linear < all_data.len() {
                out[written] = all_data[in_linear];
                written += 1;
            }

            for d in (0..ndims).rev() {
                out_idx[d] = out_idx[d].checked_add(1).ok_or_else(|| {
                    Error::InvalidFormat("selection output index overflow".into())
                })?;
                if out_idx[d] < out_shape[d] {
                    break;
                }
                out_idx[d] = 0;
            }
        }

        if written == out.len() {
            Ok(())
        } else {
            Err(Error::InvalidFormat(format!(
                "selection produced {written} elements, expected {}",
                out.len()
            )))
        }
    }

    pub(super) fn row_major_strides(dims: &[u64]) -> Result<Vec<usize>> {
        let mut strides = vec![1usize; dims.len()];
        for dim in (0..dims.len().saturating_sub(1)).rev() {
            strides[dim] = strides[dim + 1]
                .checked_mul(usize_from_u64(dims[dim + 1], "dataspace dimension")?)
                .ok_or_else(|| Error::InvalidFormat("dataspace stride overflow".into()))?;
        }
        Ok(strides)
    }

    pub(super) fn linear_index(coords: &[u64], strides: &[usize]) -> Result<usize> {
        coords
            .iter()
            .zip(strides)
            .try_fold(0usize, |acc, (&coord, &stride)| {
                acc.checked_add(
                    usize_from_u64(coord, "dataspace coordinate")
                        .ok()?
                        .checked_mul(stride)?,
                )
            })
            .ok_or_else(|| Error::InvalidFormat("linear index overflow".into()))
    }
}

/// Default contiguous-storage sieve buffer size, matching libhdf5's
/// `H5D_ACS_DATA_SIEVE_BUF_SIZE` default (64 KiB, `H5Pset_sieve_buf_size`).
const CONTIGUOUS_SIEVE_BUF_SIZE: usize = 64 * 1024;

/// Read the selected elements of contiguous storage into `output` in
/// selection order.
///
/// `storage_len` is the logical byte length of the dataset storage and bounds
/// the sieve window. Runs smaller than `sieve_size` are served through a sieve
/// buffer, like `H5D__contig_readvv_sieve_cb`, so nearby elements share one
/// storage read; a `sieve_size` of zero reads every run directly.
fn read_contiguous_selection_runs(
    selection: &Selection,
    shape: &[u64],
    elem_size: usize,
    storage_len: u64,
    sieve_size: usize,
    output: &mut [u8],
    read_range: &mut impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    let elem_bytes = u64_from_usize(elem_size, "selection datatype size")?;
    match selection {
        Selection::All => return read_range(0, output),
        Selection::Slice(slices) if Dataset::selection_slices_cover_shape(shape, slices) => {
            return read_range(0, output);
        }
        Selection::Slice(slices) if slices.len() == 1 && slices[0].step == 1 => {
            let offset = slices[0]
                .start
                .checked_mul(elem_bytes)
                .ok_or_else(|| Error::InvalidFormat("selection byte offset overflow".into()))?;
            return read_range(offset, output);
        }
        Selection::Points(points) => {
            let mut sieve = ContiguousSieve::new(storage_len, sieve_size);
            return read_contiguous_point_runs(
                points, shape, elem_size, output, &mut sieve, read_range,
            );
        }
        _ => {}
    }

    let mut sieve = ContiguousSieve::new(storage_len, sieve_size);
    let mut written = 0usize;
    visit_contiguous_selection_runs(
        shape,
        elem_size,
        |visit| selection.visit_points(shape, visit),
        |addr, len| {
            let end = written
                .checked_add(len)
                .filter(|&end| end <= output.len())
                .ok_or_else(|| Error::InvalidFormat("selection output overflow".into()))?;
            sieve.read(addr, &mut output[written..end], read_range)?;
            written = end;
            Ok(())
        },
    )?;
    if written != output.len() {
        return Err(Error::InvalidFormat(
            "selection element count does not match output".into(),
        ));
    }
    Ok(())
}

/// Read an explicit point list from contiguous storage.
///
/// Values are written in the requested point order (duplicates included), but
/// storage is visited in ascending byte order so the sieve window is reused
/// by every nearby point instead of being refilled for each element.
fn read_contiguous_point_runs(
    points: &[Vec<u64>],
    shape: &[u64],
    elem_size: usize,
    output: &mut [u8],
    sieve: &mut ContiguousSieve,
    read_range: &mut impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    let expected = points
        .len()
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidFormat("selection output overflow".into()))?;
    if expected != output.len() {
        return Err(Error::InvalidFormat(
            "selection element count does not match output".into(),
        ));
    }
    let elem_bytes = u64_from_usize(elem_size, "selection datatype size")?;
    let mut order = Vec::new();
    order
        .try_reserve_exact(points.len())
        .map_err(|err| Error::InvalidFormat(format!("selection allocation failed: {err}")))?;
    for (index, point) in points.iter().enumerate() {
        order.push((
            contiguous_point_byte_offset(point, shape, elem_bytes)?,
            index,
        ));
    }
    if !order.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
        order.sort_unstable();
    }
    for (addr, index) in order {
        let start = index * elem_size;
        sieve.read(addr, &mut output[start..start + elem_size], read_range)?;
    }
    Ok(())
}

/// Return the byte offset of one point in row-major contiguous storage.
fn contiguous_point_byte_offset(point: &[u64], shape: &[u64], elem_bytes: u64) -> Result<u64> {
    if point.len() != shape.len() {
        return Err(Error::InvalidFormat(format!(
            "selection point rank {} does not match dataspace rank {}",
            point.len(),
            shape.len()
        )));
    }
    point
        .iter()
        .zip(shape)
        .try_fold(0u64, |index, (&coord, &extent)| {
            index.checked_mul(extent)?.checked_add(coord)
        })
        .and_then(|index| index.checked_mul(elem_bytes))
        .ok_or_else(|| Error::InvalidFormat("selection byte offset overflow".into()))
}

/// Data sieve over contiguous storage, after libhdf5's
/// `H5D__contig_readvv_sieve_cb`: a request that lies inside the cached
/// window is copied from it; a request at least as large as the sieve buffer
/// is read directly; anything else refills the window starting at the
/// request, clamped to the end of the storage.
struct ContiguousSieve {
    buf: Vec<u8>,
    start: u64,
    len: usize,
    storage_len: u64,
    sieve_size: usize,
}

impl ContiguousSieve {
    fn new(storage_len: u64, sieve_size: usize) -> Self {
        Self {
            buf: Vec::new(),
            start: 0,
            len: 0,
            storage_len,
            sieve_size,
        }
    }

    fn read(
        &mut self,
        addr: u64,
        output: &mut [u8],
        read_range: &mut impl FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let len = u64_from_usize(output.len(), "selection byte length")?;
        let end = addr
            .checked_add(len)
            .ok_or_else(|| Error::InvalidFormat("selection read address overflow".into()))?;
        let window_end = self.start + u64_from_usize(self.len, "sieve length")?;
        if self.len != 0 && addr >= self.start && end <= window_end {
            let offset = usize_from_u64(addr - self.start, "sieve offset")?;
            output.copy_from_slice(&self.buf[offset..offset + output.len()]);
            return Ok(());
        }
        if output.len() >= self.sieve_size || end > self.storage_len {
            // Large requests bypass the sieve; out-of-range requests are left
            // to `read_range`, which reports them.
            return read_range(addr, output);
        }
        let window = (self.storage_len - addr).min(u64_from_usize(self.sieve_size, "sieve size")?);
        let window = usize_from_u64(window, "sieve length")?;
        self.len = 0;
        if self.buf.len() < window {
            self.buf.resize(window, 0);
        }
        read_range(addr, &mut self.buf[..window])?;
        self.start = addr;
        self.len = window;
        output.copy_from_slice(&self.buf[..output.len()]);
        Ok(())
    }
}

fn copy_h5_values<T: crate::hl::types::H5Type>(values: &[T], context: &str) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())
        .map_err(|err| Error::InvalidFormat(format!("{context} allocation failed: {err}")))?;
    out.extend_from_slice(values);
    Ok(out)
}

fn selection_len_for_step(len: usize, step: usize) -> Result<usize> {
    if step == 0 {
        return Err(Error::InvalidFormat(
            "selection step must be non-zero".into(),
        ));
    }
    Ok(if len == 0 { 0 } else { (len - 1) / step + 1 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hl::selection::SliceInfo;

    #[test]
    fn nd_slice_extraction_rejects_coordinate_overflow() {
        // The first input index fits in usize on both 32- and 64-bit targets.
        // Forcing a second output point then overflows the u64 coordinate.
        let slices = [SliceInfo {
            start: 1,
            end: 2,
            step: u64::MAX,
        }];
        let err =
            Dataset::extract_nd_selection::<u8>(&[0, 0], &[2], &slices, &[2], 2, 2).unwrap_err();
        assert!(
            err.to_string().contains("selection coordinate overflow"),
            "unexpected error: {err}"
        );
    }
}
