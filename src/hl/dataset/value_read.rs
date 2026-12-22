use std::io::{Read, Seek};

use crate::error::{Error, Result};
use crate::format::messages::data_layout::LayoutClass;
use crate::format::messages::datatype::{CompoundFieldView, DatatypeClass, DatatypeMessage};
use crate::hl::conversion::{read_integer_bits, IntegerValue, ReadConversion};
use crate::hl::types::PrimitiveType;
use crate::hl::value::{vlen_string_address_width, H5Value};
use crate::io::reader::HdfReader;

use super::{usize_from_u64, Dataset, DatasetAccess, DatasetInfo};

impl Dataset {
    /// Read fixed-length or variable-length strings from the dataset.
    pub fn read_strings(&self) -> Result<Vec<String>> {
        let mut strings = Vec::new();
        self.read_strings_into(&mut strings)?;
        Ok(strings)
    }

    /// Read strings from the dataset into caller-provided storage.
    pub fn read_strings_into(&self, out: &mut Vec<String>) -> Result<()> {
        let mut next = Vec::new();
        self.visit_strings(|value| {
            next.try_reserve_exact(1).map_err(|err| {
                Error::InvalidFormat(format!("string vector allocation failed: {err}"))
            })?;
            let mut owned = String::new();
            owned.try_reserve_exact(value.len()).map_err(|err| {
                Error::InvalidFormat(format!("string output allocation failed: {err}"))
            })?;
            owned.push_str(value);
            next.push(owned);
            Ok(())
        })?;
        out.try_reserve_exact(next.len()).map_err(|err| {
            Error::InvalidFormat(format!("string vector allocation failed: {err}"))
        })?;
        out.clear();
        out.extend(next);
        Ok(())
    }

    /// Visit strings from the dataset without collecting them into a `Vec`.
    pub fn visit_strings<F>(&self, mut f: F) -> Result<()>
    where
        F: FnMut(&str) -> Result<()>,
    {
        self.visit_strings_until(false, |value| {
            f(value)?;
            Ok(true)
        })
    }

    fn visit_strings_until<F>(&self, first_only: bool, mut f: F) -> Result<()>
    where
        F: FnMut(&str) -> Result<bool>,
    {
        let info = self.info()?;

        if info.datatype.is_variable_string() {
            let access = DatasetAccess::new();
            if info.layout.layout_class == LayoutClass::Virtual {
                for value in self.read_virtual_strings(&info, &access, first_only)? {
                    if !f(&value)? {
                        break;
                    }
                }
                return Ok(());
            }
            let raw = self.read_value_raw_with_info(&info, &access)?;
            return self.visit_vlen_string_descriptors(&info, &raw, &mut f);
        }

        if info.datatype.class != DatatypeClass::String {
            return Err(Error::Unsupported(format!(
                "dataset '{}' is not a string dataset",
                self.name()
            )));
        }

        let elem_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let padding = info.datatype.string_padding().unwrap_or(1);
        if info.layout.layout_class == LayoutClass::Compact {
            let raw_len = raw_dataset_byte_len(&info)?;
            let raw = compact_dataset_data(&info, raw_len)?;
            return visit_fixed_string_chunks_until(raw, elem_size, padding, &mut f);
        }

        let access = DatasetAccess::new();
        let raw = if first_only && info.layout.layout_class == LayoutClass::Virtual {
            self.read_virtual_first_raw(&info, &access)?
        } else {
            self.read_value_raw_with_info(&info, &access)?
        };
        visit_fixed_string_chunks_until(&raw, elem_size, padding, &mut f)
    }

    fn read_value_raw_with_info(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
    ) -> Result<Vec<u8>> {
        if info.layout.layout_class == LayoutClass::Virtual {
            return self.read_virtual_raw_with_info(info, access);
        }
        let total_bytes = raw_dataset_byte_len(info)?;
        self.ensure_contiguous_storage_in_file(info, total_bytes)?;
        let mut raw = Self::allocate_raw_read_buffer(total_bytes)?;
        self.read_raw_into_with_info(info, access, &mut raw)?;
        Ok(raw)
    }

    pub(super) fn visit_vlen_string_descriptors(
        &self,
        info: &DatasetInfo,
        raw: &[u8],
        mut visit: impl FnMut(&str) -> Result<bool>,
    ) -> Result<()> {
        let file_addr_width = {
            let guard = self.inner.lock();
            usize::from(guard.superblock.sizeof_addr)
        };
        let sizeof_addr = vlen_string_address_width(
            file_addr_width,
            usize_from_u64(u64::from(info.datatype.size), "datatype size")?,
        )?;
        let ref_size = vlen_descriptor_size(sizeof_addr)?;
        validate_record_aligned(raw.len(), ref_size, "variable-length string descriptors")?;
        let mut heap_cache = crate::format::global_heap::GlobalHeapObjectCache::new();
        for chunk in raw.chunks_exact(ref_size) {
            let (seq_len, addr, index) = decode_vlen_descriptor(chunk, sizeof_addr)?;
            let value = if addr == 0 || crate::io::reader::is_undef_addr(addr) {
                if seq_len != 0 {
                    return Err(Error::InvalidFormat(
                        "variable-length string descriptor has length but no heap address".into(),
                    ));
                }
                ""
            } else {
                let gh_ref = crate::format::global_heap::GlobalHeapRef {
                    collection_addr: addr,
                    object_index: index,
                };
                let data = {
                    let mut guard = self.inner.lock();
                    heap_cache.read_object_bytes(&mut guard.reader, &gh_ref)?
                };
                let data = data.get(..seq_len).ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "variable-length string payload too short: expected {seq_len} bytes, got {}",
                        data.len()
                    ))
                })?;
                trace_vlen_read(seq_len, data);
                decode_utf8_string_slice(data, "variable-length string payload")?
            };
            if !visit(value)? {
                break;
            }
        }
        Ok(())
    }

    /// Read a single string (for scalar string datasets/attributes).
    pub fn read_string(&self) -> Result<String> {
        let mut value = String::new();
        self.read_string_into(&mut value)?;
        Ok(value)
    }

    /// Read a single string into caller-provided storage.
    pub fn read_string_into(&self, out: &mut String) -> Result<()> {
        let mut found = false;
        let mut next = String::new();
        self.visit_strings_until(true, |value| {
            if !found {
                next.try_reserve_exact(value.len()).map_err(|err| {
                    Error::InvalidFormat(format!("string output allocation failed: {err}"))
                })?;
                next.clear();
                next.push_str(value);
                found = true;
            }
            Ok(false)
        })?;
        if found {
            out.try_reserve_exact(next.len()).map_err(|err| {
                Error::InvalidFormat(format!("string output allocation failed: {err}"))
            })?;
            out.clear();
            out.push_str(&next);
            Ok(())
        } else {
            Err(Error::InvalidFormat("no string data".into()))
        }
    }

    /// Read compound type field info. Returns field names, offsets, and sizes.
    pub fn compound_fields(&self) -> Result<Vec<crate::format::messages::datatype::CompoundField>> {
        let mut fields = Vec::new();
        self.compound_fields_into(&mut fields)?;
        Ok(fields)
    }

    /// Visit compound type fields without collecting all fields.
    pub fn visit_compound_fields<F>(&self, mut f: F) -> Result<()>
    where
        F: FnMut(crate::format::messages::datatype::CompoundFieldView<'_>) -> Result<()>,
    {
        let info = self.info()?;
        for field in info.datatype.compound_fields_iter()? {
            f(field?)?;
        }
        Ok(())
    }

    /// Store compound type field info in caller-provided storage.
    pub fn compound_fields_into(
        &self,
        out: &mut Vec<crate::format::messages::datatype::CompoundField>,
    ) -> Result<()> {
        let info = self.info()?;
        let fields = info.datatype.compound_fields_iter()?;
        let mut next = Vec::new();
        next.try_reserve_exact(fields.len()).map_err(|err| {
            Error::InvalidFormat(format!("compound field output allocation failed: {err}"))
        })?;
        for field in fields {
            let field = field?;
            next.push(crate::format::messages::datatype::CompoundField {
                name: field.name.into_owned(),
                byte_offset: field.byte_offset,
                size: field.size,
                class: field.class,
                byte_order: field.byte_order,
                datatype: Box::new(field.datatype),
            });
        }
        *out = next;
        Ok(())
    }

    fn with_compound_field<R, F>(&self, field_name: &str, f: F) -> Result<R>
    where
        F: FnOnce(&crate::hl::dataset::DatasetInfo, CompoundFieldView<'_>) -> Result<R>,
    {
        let info = self.info()?;
        for field in info.datatype.compound_fields_iter()? {
            let field = field?;
            if field.name == field_name {
                return f(&info, field);
            }
        }
        Err(Error::InvalidFormat(format!(
            "field '{field_name}' not found"
        )))
    }

    /// Read a single field from a compound dataset as typed values.
    /// Example: `ds.read_field::<f64>("x")` reads the "x" field from all records.
    pub fn read_field<T: crate::hl::types::H5Type>(&self, field_name: &str) -> Result<Vec<T>> {
        let mut result = Vec::new();
        self.visit_field(field_name, |value| {
            result.push(value);
            Ok(())
        })?;
        Ok(result)
    }

    /// Visit one typed value for each record of a compound field.
    pub fn visit_field<T, F>(&self, field_name: &str, mut f: F) -> Result<()>
    where
        T: crate::hl::types::H5Type,
        F: FnMut(T) -> Result<()>,
    {
        self.with_compound_field(field_name, |info, field| {
            let enum_target =
                field.class == DatatypeClass::Enum && T::enum_base_type().is_some();
            if field.size != T::type_size() && !enum_target {
                return Err(Error::InvalidFormat(format!(
                    "field '{}' has size {} but requested type has size {}",
                    field_name,
                    field.size,
                    T::type_size()
                )));
            }

            let record_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            if record_size == 0 {
                return Err(Error::InvalidFormat("zero-sized compound record".into()));
            }

            let field_end = compound_field_end(field.byte_offset, field.size)?;
            if field_end > record_size {
                return Err(Error::InvalidFormat(format!(
                    "compound field '{field_name}' exceeds record bounds"
                )));
            }

            let mut raw = self.read_value_raw_with_info(info, &DatasetAccess::new())?;
            let elem_size = field.size;
            let packed_integer = elem_size <= size_of::<u128>()
                && matches!(
                    field.class,
                    DatatypeClass::FixedPoint | DatatypeClass::BitField
                )
                && (field
                    .datatype
                    .bit_offset()
                    .is_some_and(|offset| offset != 0)
                    || field
                        .datatype
                        .precision()
                        .is_some_and(|precision| usize::from(precision) != elem_size * 8));
            let field_conversion = if matches!(field.class, DatatypeClass::Array | DatatypeClass::Compound)
                || enum_target
                || (field.class == DatatypeClass::Enum && T::primitive_type().is_some())
            {
                Some(ReadConversion::for_dataset::<T>(&field.datatype)?)
            } else if field.class == DatatypeClass::FloatingPoint
                && matches!(elem_size, 4 | 8)
                && matches!(T::primitive_type(), Some(PrimitiveType::Float { size }) if size == elem_size)
            {
                let conversion = ReadConversion::for_dataset::<T>(&field.datatype)?;
                (!conversion.is_same_size_bytes()).then_some(conversion)
            } else {
                None
            };
            if !packed_integer && field_conversion.is_none() {
                maybe_byte_swap_field_view(&mut raw, record_size, &field)?;
            }

            for record in raw.chunks_exact(record_size) {
                let bytes = &record[field.byte_offset..field_end];
                if let Some(conversion) = &field_conversion {
                    f(conversion.bytes_to_scalar_from_slice(bytes)?)?;
                    continue;
                }
                let native;
                let bytes = if packed_integer {
                    // Keep the existing same-size typed-field contract. Sign
                    // extend a packed signed value before exposing native bytes.
                    native = match read_integer_bits(bytes, &field.datatype)? {
                        IntegerValue::Signed(value) => (value as u128).to_ne_bytes(),
                        IntegerValue::Unsigned(value) => value.to_ne_bytes(),
                    };
                    if cfg!(target_endian = "little") {
                        &native[..elem_size]
                    } else {
                        &native[native.len() - elem_size..]
                    }
                } else {
                    bytes
                };
                T::validate_bytes(bytes)?;
                // Copy to aligned buffer
                let val = unsafe {
                    let mut v = std::mem::MaybeUninit::<T>::uninit();
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        v.as_mut_ptr() as *mut u8,
                        elem_size,
                    );
                    v.assume_init()
                };
                f(val)?;
            }
            Ok(())
        })
    }

    /// Read a single field from a compound dataset into caller-provided storage.
    pub fn read_field_into<T: crate::hl::types::H5Type>(
        &self,
        field_name: &str,
        out: &mut [T],
    ) -> Result<()> {
        let values = self.read_field(field_name)?;
        if out.len() != values.len() {
            return Err(Error::InvalidFormat(format!(
                "field output buffer has {} elements, expected {}",
                out.len(),
                values.len()
            )));
        }
        for (dst, value) in out.iter_mut().zip(values) {
            *dst = value;
        }
        Ok(())
    }

    /// Visit raw bytes for a compound field without collecting per-record buffers.
    pub fn visit_field_raw<F>(&self, field_name: &str, mut f: F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        self.with_compound_field(field_name, |info, field| {
            let record_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            if record_size == 0 {
                return Err(Error::InvalidFormat("zero-sized compound record".into()));
            }

            let field_end = compound_field_end(field.byte_offset, field.size)?;
            if field_end > record_size {
                return Err(Error::InvalidFormat(format!(
                    "compound field '{field_name}' exceeds record bounds"
                )));
            }

            let raw = self.read_value_raw_with_info(info, &DatasetAccess::new())?;

            for record in raw.chunks_exact(record_size) {
                f(&record[field.byte_offset..field_end])?;
            }
            Ok(())
        })
    }

    /// Read a single compound field as raw per-record byte slices.
    ///
    /// This is useful for compound members whose HDF5 datatype is not directly
    /// representable as a primitive Rust `H5Type`, such as nested compound,
    /// array, variable-length, or reference members. No recursive typed
    /// conversion is performed; callers must interpret each returned byte
    /// vector using the field datatype from [`Dataset::compound_fields`].
    pub fn read_field_raw(&self, field_name: &str) -> Result<Vec<Vec<u8>>> {
        let mut result = Vec::new();
        self.visit_field_raw(field_name, |bytes| {
            result.push(bytes.to_vec());
            Ok(())
        })?;
        Ok(result)
    }

    /// Read a single compound field into a flat caller-provided byte buffer.
    ///
    /// `out` must be exactly `record_count * field_size` bytes. Bytes for each
    /// selected field are packed contiguously in record order.
    pub fn read_field_raw_into(&self, field_name: &str, out: &mut [u8]) -> Result<()> {
        let values = self.read_field_raw(field_name)?;
        let expected = values.iter().try_fold(0usize, |len, bytes| {
            len.checked_add(bytes.len())
                .ok_or_else(|| Error::InvalidFormat("compound field output size overflow".into()))
        })?;
        if out.len() != expected {
            return Err(Error::InvalidFormat(format!(
                "raw field output buffer has {} bytes, expected {expected}",
                out.len()
            )));
        }

        let mut offset = 0usize;
        for bytes in values {
            let end = offset + bytes.len();
            out[offset..end].copy_from_slice(&bytes);
            offset = end;
        }
        Ok(())
    }

    /// Read a compound field as recursively decoded high-level values.
    ///
    /// This handles nested compound, array, variable-length, and reference
    /// members. Datatype classes without a richer public representation are
    /// returned as `H5Value::Raw`. This API is intended for inspection and
    /// simple extraction, not full libhdf5 typed conversion parity.
    pub fn read_field_values(&self, field_name: &str) -> Result<Vec<H5Value>> {
        let mut values = Vec::new();
        self.read_field_values_into(field_name, &mut values)?;
        Ok(values)
    }

    /// Read a compound field as recursively decoded high-level values into caller-provided storage.
    pub fn read_field_values_into(&self, field_name: &str, out: &mut Vec<H5Value>) -> Result<()> {
        let mut values = Vec::new();
        self.visit_field_values(field_name, |value| {
            values.push(value);
            Ok(())
        })?;
        *out = values;
        Ok(())
    }

    /// Visit a compound field as recursively decoded high-level values.
    pub fn visit_field_values<F>(&self, field_name: &str, mut f: F) -> Result<()>
    where
        F: FnMut(H5Value) -> Result<()>,
    {
        self.with_compound_field(field_name, |info, field| {
            if info.layout.layout_class == LayoutClass::Virtual
                && uses_global_heap(&field.datatype)?
            {
                for value in self.read_virtual_field_values(info, &field, &DatasetAccess::new())? {
                    f(value)?;
                }
                return Ok(());
            }

            let record_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
            let field_end = compound_field_end(field.byte_offset, field.size)?;
            if record_size == 0 || field_end > record_size {
                return Err(Error::InvalidFormat(format!(
                    "compound field '{field_name}' exceeds record bounds"
                )));
            }

            let raw = self.read_value_raw_with_info(info, &DatasetAccess::new())?;
            self.visit_raw_compound_values(info, &field, &raw, &mut f)
        })
    }

    pub(super) fn visit_raw_compound_values(
        &self,
        info: &DatasetInfo,
        field: &CompoundFieldView<'_>,
        raw: &[u8],
        mut visit: impl FnMut(H5Value) -> Result<()>,
    ) -> Result<()> {
        let record_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let field_end = compound_field_end(field.byte_offset, field.size)?;
        if record_size == 0 || field_end > record_size {
            return Err(Error::InvalidFormat(format!(
                "compound field '{}' exceeds record bounds",
                field.name
            )));
        }
        validate_record_aligned(raw.len(), record_size, "compound field data")?;
        let mut cache = crate::format::global_heap::GlobalHeapObjectCache::new();
        let sizeof_addr = usize::from(self.inner.lock().superblock.sizeof_addr);

        for record in raw.chunks_exact(record_size) {
            let bytes = &record[field.byte_offset..field_end];
            let value = {
                let mut guard = self.inner.lock();
                Self::decode_value_with_heap_cache(
                    &field.datatype,
                    bytes,
                    sizeof_addr,
                    &mut guard.reader,
                    &mut cache,
                )?
            };
            visit(value)?;
        }
        Ok(())
    }

    fn decode_value_with_heap_cache<R: Read + Seek>(
        dtype: &DatatypeMessage,
        bytes: &[u8],
        sizeof_addr: usize,
        reader: &mut HdfReader<R>,
        heap_cache: &mut crate::format::global_heap::GlobalHeapObjectCache,
    ) -> Result<H5Value> {
        use crate::format::messages::datatype::{ByteOrder, DatatypeClass};

        match dtype.class {
            DatatypeClass::FixedPoint | DatatypeClass::BitField
                if bytes.len() <= size_of::<u128>() =>
            {
                Ok(match read_integer_bits(bytes, dtype)? {
                    IntegerValue::Signed(value) => H5Value::Int(value),
                    IntegerValue::Unsigned(value) => H5Value::UInt(value),
                })
            }
            DatatypeClass::FixedPoint | DatatypeClass::BitField => {
                let le = matches!(dtype.byte_order(), Some(ByteOrder::LittleEndian) | None);
                if dtype.is_signed().unwrap_or(false) {
                    Ok(H5Value::Int(read_signed_int(bytes, le)))
                } else {
                    Ok(H5Value::UInt(read_unsigned_int(bytes, le)))
                }
            }
            DatatypeClass::FloatingPoint if (1..=16).contains(&dtype.size) => {
                let conversion = ReadConversion::for_dataset::<f64>(dtype)?;
                Ok(H5Value::Float(
                    conversion.bytes_to_scalar_from_slice(bytes)?,
                ))
            }
            DatatypeClass::FloatingPoint => Ok(H5Value::Raw(bytes.to_vec())),
            DatatypeClass::String => Ok(H5Value::String(decode_fixed_string_with_padding(
                bytes,
                dtype.string_padding().unwrap_or(1),
            )?)),
            DatatypeClass::Compound => {
                let fields = dtype.compound_fields_iter()?;
                let mut values = Vec::with_capacity(fields.len());
                for field in fields {
                    let field = field?;
                    let end = field.byte_offset.checked_add(field.size).ok_or_else(|| {
                        Error::InvalidFormat("nested compound field offset overflow".into())
                    })?;
                    if end > bytes.len() {
                        return Err(Error::InvalidFormat(format!(
                            "nested compound field '{}' exceeds record bounds",
                            field.name
                        )));
                    }
                    values.push((
                        field.name.into_owned(),
                        Self::decode_value_with_heap_cache(
                            &field.datatype,
                            &bytes[field.byte_offset..end],
                            sizeof_addr,
                            reader,
                            heap_cache,
                        )?,
                    ));
                }
                Ok(H5Value::Compound(values))
            }
            DatatypeClass::Array => {
                let count = dtype.array_dims_iter()?.try_fold(1usize, |acc, dim| {
                    let dim = dim?;
                    acc.checked_mul(usize_from_u64(dim, "array dimension")?)
                        .ok_or_else(|| Error::InvalidFormat("array element count overflow".into()))
                })?;
                let base = dtype.array_base()?;
                let elem_size = usize_from_u64(u64::from(base.size), "array base datatype size")?;
                let byte_len = count.checked_mul(elem_size).ok_or_else(|| {
                    Error::InvalidFormat("array field payload size overflow".into())
                })?;
                if elem_size == 0 || bytes.len() < byte_len {
                    return Err(Error::InvalidFormat("array field payload too short".into()));
                }
                let mut values = Vec::with_capacity(count);
                for chunk in bytes[..byte_len].chunks_exact(elem_size) {
                    values.push(Self::decode_value_with_heap_cache(
                        &base,
                        chunk,
                        sizeof_addr,
                        reader,
                        heap_cache,
                    )?);
                }
                Ok(H5Value::Array(values))
            }
            DatatypeClass::VarLen => {
                let base = dtype.vlen_base()?;
                let is_string = dtype.is_variable_string();
                let sizeof_addr = if is_string {
                    vlen_string_address_width(sizeof_addr, bytes.len())?
                } else {
                    sizeof_addr
                };
                Self::decode_vlen_value_with_heap_cache(
                    base.as_ref(),
                    is_string,
                    bytes,
                    sizeof_addr,
                    reader,
                    heap_cache,
                )
            }
            DatatypeClass::Reference => {
                let n = bytes.len().min(sizeof_addr).min(8);
                let mut addr = 0u64;
                for (i, byte) in bytes.iter().take(n).enumerate() {
                    addr |= u64::from(*byte) << (i * 8);
                }
                Ok(H5Value::Reference(addr))
            }
            DatatypeClass::Enum | DatatypeClass::Opaque | DatatypeClass::Time => {
                Ok(H5Value::Raw(bytes.to_vec()))
            }
        }
    }

    #[cfg(test)]
    pub(super) fn decode_vlen_value<R: Read + Seek>(
        base: Option<&DatatypeMessage>,
        is_string: bool,
        bytes: &[u8],
        sizeof_addr: usize,
        reader: &mut HdfReader<R>,
    ) -> Result<H5Value> {
        let mut heap_cache = crate::format::global_heap::GlobalHeapObjectCache::new();
        Self::decode_vlen_value_with_heap_cache(
            base,
            is_string,
            bytes,
            sizeof_addr,
            reader,
            &mut heap_cache,
        )
    }

    fn decode_vlen_value_with_heap_cache<R: Read + Seek>(
        base: Option<&DatatypeMessage>,
        is_string: bool,
        bytes: &[u8],
        sizeof_addr: usize,
        reader: &mut HdfReader<R>,
        heap_cache: &mut crate::format::global_heap::GlobalHeapObjectCache,
    ) -> Result<H5Value> {
        let (seq_len, addr, index) = decode_vlen_descriptor(bytes, sizeof_addr)?;

        if seq_len == 0 || addr == 0 || crate::io::reader::is_undef_addr(addr) {
            return Ok(if is_string {
                H5Value::String(String::new())
            } else {
                H5Value::VarLen(Vec::new())
            });
        }

        let gh_ref = crate::format::global_heap::GlobalHeapRef {
            collection_addr: addr,
            object_index: index,
        };
        // The parent descriptor, not the base datatype, determines whether
        // its length is a string byte count or a sequence element count.
        if is_string {
            return heap_cache.visit_object(reader, &gh_ref, |data| {
                if data.len() < seq_len {
                    return Err(Error::InvalidFormat(format!(
                        "variable-length string payload too short: expected {seq_len} bytes, got {}",
                        data.len()
                    )));
                }
                let data = &data[..seq_len];
                trace_vlen_read(seq_len, data);
                Ok(H5Value::String(decode_utf8_string(
                    data,
                    "variable-length string payload",
                )?))
            });
        }

        let Some(base) = base else {
            return heap_cache.visit_object(reader, &gh_ref, |data| {
                let data = &data[..data.len().min(seq_len)];
                trace_vlen_read(seq_len, data);
                Ok(H5Value::Raw(data.to_vec()))
            });
        };

        let elem_size = usize_from_u64(u64::from(base.size), "vlen base datatype size")?;
        if elem_size == 0 {
            return heap_cache.visit_object(reader, &gh_ref, |data| {
                let data = &data[..data.len().min(seq_len)];
                trace_vlen_read(seq_len, data);
                Ok(H5Value::Raw(data.to_vec()))
            });
        }

        let data = heap_cache.read_object(reader, &gh_ref)?;
        let expected_len = seq_len
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidFormat("variable-length payload size overflow".into()))?;
        if data.len() < expected_len {
            return Err(Error::InvalidFormat(format!(
                "variable-length payload too short: expected {expected_len} bytes, got {}",
                data.len()
            )));
        }
        let data = &data[..expected_len];
        trace_vlen_read(expected_len, data);

        let mut values = Vec::with_capacity(seq_len);
        for chunk in data.chunks_exact(elem_size) {
            values.push(Self::decode_value_with_heap_cache(
                base,
                chunk,
                sizeof_addr,
                reader,
                heap_cache,
            )?);
        }

        Ok(H5Value::VarLen(values))
    }
}

fn uses_global_heap(datatype: &DatatypeMessage) -> Result<bool> {
    match datatype.class {
        DatatypeClass::VarLen => Ok(true),
        DatatypeClass::Array => uses_global_heap(&datatype.array_base()?),
        DatatypeClass::Compound => {
            for field in datatype.compound_fields_iter()? {
                if uses_global_heap(&field?.datatype)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

/// Byte-swap a specific compound field in the raw data buffer.
fn maybe_byte_swap_field_view(
    data: &mut [u8],
    record_size: usize,
    field: &CompoundFieldView<'_>,
) -> Result<()> {
    use crate::format::messages::datatype::{ByteOrder, DatatypeClass};

    if field.size <= 1 {
        return Ok(());
    }

    match field.class {
        DatatypeClass::FixedPoint | DatatypeClass::FloatingPoint | DatatypeClass::BitField => {}
        _ => return Ok(()),
    }

    let need_swap = match field.byte_order {
        Some(ByteOrder::BigEndian) => cfg!(target_endian = "little"),
        Some(ByteOrder::LittleEndian) => cfg!(target_endian = "big"),
        None => false,
    };

    if !need_swap {
        return Ok(());
    }

    let field_end = compound_field_end(field.byte_offset, field.size)?;
    if record_size == 0 || field_end > record_size {
        return Err(Error::InvalidFormat(format!(
            "compound field '{}' exceeds record bounds",
            field.name
        )));
    }

    for record in data.chunks_exact_mut(record_size) {
        record[field.byte_offset..field_end].reverse();
    }

    Ok(())
}

fn compound_field_end(offset: usize, size: usize) -> Result<usize> {
    offset
        .checked_add(size)
        .ok_or_else(|| Error::InvalidFormat("compound field offset overflow".into()))
}

fn dataset_element_count(info: &crate::hl::dataset::DatasetInfo) -> Result<usize> {
    usize_from_u64(
        Dataset::dataspace_element_count(info.dataspace.space_type, &info.dataspace.dims)?,
        "dimension product",
    )
}

fn raw_dataset_byte_len(info: &crate::hl::dataset::DatasetInfo) -> Result<usize> {
    let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
    if element_size == 0 {
        return Err(Error::InvalidFormat("zero-sized datatype".into()));
    }
    dataset_element_count(info)?
        .checked_mul(element_size)
        .ok_or_else(|| Error::InvalidFormat("total data size overflow".into()))
}

fn compact_dataset_data(
    info: &crate::hl::dataset::DatasetInfo,
    total_bytes: usize,
) -> Result<&[u8]> {
    let data = info
        .layout
        .compact_data
        .as_deref()
        .ok_or_else(|| Error::InvalidFormat("compact dataset missing data".into()))?;
    if data.len() < total_bytes {
        return Err(Error::InvalidFormat(format!(
            "compact dataset data size {} is smaller than expected {total_bytes}",
            data.len()
        )));
    }
    Ok(&data[..total_bytes])
}

pub(super) fn visit_fixed_string_chunks_until<F>(
    raw: &[u8],
    elem_size: usize,
    padding: u8,
    f: &mut F,
) -> Result<()>
where
    F: FnMut(&str) -> Result<bool>,
{
    validate_record_aligned(raw.len(), elem_size, "fixed-length string data")?;
    for chunk in raw.chunks_exact(elem_size) {
        let value = decode_fixed_string_slice_with_padding(chunk, padding)?;
        if !f(value)? {
            break;
        }
    }
    Ok(())
}

fn vlen_descriptor_size(sizeof_addr: usize) -> Result<usize> {
    if sizeof_addr > 8 {
        return Err(Error::Unsupported(format!(
            "variable-length descriptor address width {sizeof_addr} exceeds 64-bit support"
        )));
    }
    4usize
        .checked_add(sizeof_addr)
        .and_then(|value| value.checked_add(4))
        .ok_or_else(|| Error::InvalidFormat("variable-length descriptor size overflow".into()))
}

fn validate_record_aligned(total_len: usize, record_size: usize, context: &str) -> Result<()> {
    if record_size == 0 {
        return Err(Error::InvalidFormat(format!("{context} size is zero")));
    }
    if !total_len.is_multiple_of(record_size) {
        return Err(Error::InvalidFormat(format!(
            "{context} length {total_len} is not a multiple of record size {record_size}"
        )));
    }
    Ok(())
}

fn decode_vlen_descriptor(bytes: &[u8], sizeof_addr: usize) -> Result<(usize, u64, u32)> {
    let descriptor_size = vlen_descriptor_size(sizeof_addr)?;
    if bytes.len() < descriptor_size {
        return Err(Error::InvalidFormat(
            "variable-length descriptor too short".into(),
        ));
    }

    let seq_len_u32 = read_u32_le_at(bytes, 0, "variable-length sequence length")?;
    let seq_len = usize::try_from(seq_len_u32).map_err(|_| {
        Error::InvalidFormat("variable-length sequence length exceeds usize".into())
    })?;
    let mut addr = 0u64;
    let addr_start = 4usize;
    let addr_end = addr_start
        .checked_add(sizeof_addr)
        .ok_or_else(|| Error::InvalidFormat("variable-length address offset overflow".into()))?;
    for (i, byte) in checked_window(bytes, addr_start, sizeof_addr, "variable-length address")?
        .iter()
        .enumerate()
    {
        addr |= u64::from(*byte) << (i * 8);
    }
    let index_pos = addr_end;
    let index = read_u32_le_at(bytes, index_pos, "variable-length heap index")?;

    Ok((seq_len, addr, index))
}

fn checked_window<'a>(data: &'a [u8], pos: usize, len: usize, context: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))?;
    data.get(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

fn read_u32_le_at(data: &[u8], pos: usize, context: &str) -> Result<u32> {
    let bytes = checked_window(data, pos, 4, context)?;
    let bytes: [u8; 4] = bytes
        .try_into()
        .map_err(|_| Error::InvalidFormat(format!("{context} is truncated")))?;
    Ok(u32::from_le_bytes(bytes))
}

#[cfg(feature = "tracehash")]
fn trace_vlen_read(len: usize, data: &[u8]) {
    let mut th = tracehash::th_call!("hdf5.vlen.read");
    th.input_u64(u64::try_from(len).unwrap_or(u64::MAX));
    th.output_value(&(true));
    th.output_value(data);
    th.finish();
}

#[cfg(not(feature = "tracehash"))]
fn trace_vlen_read(_len: usize, _data: &[u8]) {}

fn read_unsigned_int(bytes: &[u8], little_endian: bool) -> u128 {
    let mut value = 0u128;
    let n = bytes.len().min(16);
    if little_endian {
        for (idx, byte) in bytes.iter().take(n).enumerate() {
            value |= (*byte as u128) << (idx * 8);
        }
    } else {
        for byte in bytes.iter().take(n) {
            value = (value << 8) | (*byte as u128);
        }
    }
    value
}

fn read_signed_int(bytes: &[u8], little_endian: bool) -> i128 {
    let unsigned = read_unsigned_int(bytes, little_endian);
    let bits = bytes.len().min(16) * 8;
    if bits == 0 {
        return 0;
    }
    let sign_bit = 1u128 << (bits - 1);
    if unsigned & sign_bit == 0 || bits == 128 {
        unsigned as i128
    } else {
        (unsigned as i128) - ((1u128 << bits) as i128)
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;

    #[test]
    fn compound_field_end_rejects_offset_overflow() {
        let err = compound_field_end(usize::MAX, 1).unwrap_err();
        assert!(
            err.to_string().contains("compound field offset overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_record_aligned_rejects_zero_and_trailing_bytes() {
        let err = validate_record_aligned(8, 0, "test records").unwrap_err();
        assert!(
            err.to_string().contains("test records size is zero"),
            "unexpected error: {err}"
        );

        let err = validate_record_aligned(9, 4, "test records").unwrap_err();
        assert!(
            err.to_string()
                .contains("test records length 9 is not a multiple of record size 4"),
            "unexpected error: {err}"
        );

        validate_record_aligned(8, 4, "test records").unwrap();
    }

    #[test]
    fn checked_window_rejects_offset_overflow() {
        let err = checked_window(&[], usize::MAX, 1, "vlen descriptor test").unwrap_err();
        assert!(
            err.to_string()
                .contains("vlen descriptor test offset overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn decode_vlen_descriptor_checks_sequence_length_conversion() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0x1234u64.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());
        let (seq_len, addr, index) = decode_vlen_descriptor(&bytes, 8).unwrap();
        assert_eq!(seq_len, 3);
        assert_eq!(addr, 0x1234);
        assert_eq!(index, 7);
    }

    #[test]
    fn string_decoders_reject_invalid_utf8() {
        assert_eq!(
            decode_fixed_string_with_padding(b"alpha\0tail", 1).unwrap(),
            "alpha"
        );
        assert_eq!(
            decode_fixed_string_with_padding(b"alpha   ", 2).unwrap(),
            "alpha"
        );
        assert!(decode_fixed_string_with_padding(&[0xff, 0], 1).is_err());
        assert!(decode_utf8_string(&[0xff, 0], "vlen test").is_err());
    }
}

fn decode_fixed_string_with_padding(bytes: &[u8], padding: u8) -> Result<String> {
    Ok(decode_fixed_string_slice_with_padding(bytes, padding)?.to_string())
}

fn decode_fixed_string_slice_with_padding(bytes: &[u8], padding: u8) -> Result<&str> {
    crate::hl::value::decode_fixed_string(bytes, padding, "fixed-length string payload")
}

fn decode_utf8_string(bytes: &[u8], context: &str) -> Result<String> {
    Ok(decode_utf8_string_slice(bytes, context)?.to_string())
}

fn decode_utf8_string_slice<'a>(bytes: &'a [u8], context: &str) -> Result<&'a str> {
    Ok(std::str::from_utf8(bytes)
        .map_err(|_| Error::InvalidFormat(format!("{context} is not UTF-8")))?
        .trim_end_matches('\0'))
}
