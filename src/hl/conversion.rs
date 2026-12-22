use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::format::messages::datatype::{
    ByteOrder, CompoundFieldView, DatatypeClass, DatatypeMessage, FloatFields,
};
use crate::hl::types::{self, H5Type, PrimitiveType};

#[derive(Debug, Clone)]
pub(crate) struct ReadConversion {
    element_size: usize,
    swap_size: usize,
    byte_order: Option<ByteOrder>,
    kind: ConversionKind,
}

#[derive(Debug, Clone)]
enum ConversionKind {
    SameSizeBytes,
    Datatype(Box<DatatypeReadConversion>),
    Integer {
        source: IntegerLayout,
        dst_size: usize,
        dst_signed: bool,
    },
    FloatToFloat {
        source: FloatSource,
        dst_size: usize,
    },
    IntegerToFloat {
        source: IntegerLayout,
        dst_size: usize,
    },
    FloatToInteger {
        source: FloatSource,
        dst_size: usize,
        dst_signed: bool,
    },
}

#[derive(Debug, Clone)]
struct DatatypeReadConversion {
    source: DatatypeMessage,
    destination: DatatypeMessage,
}

#[derive(Debug, Clone, Copy)]
struct IntegerLayout {
    size: usize,
    signed: bool,
    precision: usize,
    offset: usize,
    padding: u8,
}

impl IntegerLayout {
    fn full(size: usize, signed: bool) -> Self {
        Self {
            size,
            signed,
            precision: size.saturating_mul(8),
            offset: 0,
            padding: 0,
        }
    }

    fn from_datatype(datatype: &DatatypeMessage, size: usize) -> Result<Self> {
        let base;
        let atom = if datatype.class == DatatypeClass::Enum {
            base = datatype.enum_base()?;
            &base
        } else {
            datatype
        };
        let storage_bits = size
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidFormat("integer storage bit size overflow".into()))?;
        let offset = usize::from(atom.bit_offset().unwrap_or(0));
        let precision = if atom.class == DatatypeClass::Time {
            let bytes = atom.properties.get(..2).ok_or_else(|| {
                Error::InvalidFormat("time datatype precision is truncated".into())
            })?;
            usize::from(u16::from_le_bytes([bytes[0], bytes[1]]))
        } else {
            atom.precision().map_or(storage_bits, usize::from)
        };
        if precision == 0
            || offset
                .checked_add(precision)
                .is_none_or(|end| end > storage_bits)
        {
            return Err(Error::InvalidFormat(
                "integer precision window exceeds its storage size".into(),
            ));
        }

        Ok(Self {
            size,
            signed: atom.is_signed().unwrap_or(false),
            precision,
            offset,
            padding: atom.class_bits[0] & 0x06,
        })
    }

    fn is_full_width(self) -> bool {
        self.offset == 0 && self.precision == self.size.saturating_mul(8)
    }

    fn decode(self, bytes: &[u8], order: Option<ByteOrder>) -> IntegerValue {
        let mut raw = read_unsigned(bytes, order);
        if !self.is_full_width() {
            raw = (raw >> self.offset) & unsigned_max(self.precision);
        }
        if self.signed {
            let shift = 128 - self.precision;
            IntegerValue::Signed(((raw << shift) as i128) >> shift)
        } else {
            IntegerValue::Unsigned(raw)
        }
    }

    fn pack(self, bits: u128) -> u128 {
        let mut raw = bits << self.offset;
        if self.padding & 0x02 != 0 {
            raw |= unsigned_max(self.offset);
        }
        if self.padding & 0x04 != 0 {
            raw |= unsigned_max(self.size * 8) & !unsigned_max(self.offset + self.precision);
        }
        raw
    }
}

#[derive(Debug, Clone, Copy)]
struct FloatSource {
    size: usize,
    layout: Option<FloatLayout>,
}

#[derive(Debug, Clone, Copy)]
struct FloatLayout {
    fields: FloatFields,
    exponent_bias: u32,
    normalization: FloatNormalization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatNormalization {
    Explicit,
    Implied,
}

impl ReadConversion {
    pub(crate) fn for_dataset<T: H5Type>(datatype: &DatatypeMessage) -> Result<Self> {
        let requested = T::type_size();
        let stored = usize::try_from(datatype.size)
            .map_err(|_| Error::InvalidFormat("datatype size does not fit in usize".into()))?;
        let byte_order = datatype.byte_order();

        if datatype.class == DatatypeClass::Array
            && requested == stored
            && T::primitive_type().is_none()
            && T::enum_base_type().is_none()
            && T::compound_fields().is_none()
        {
            if let Some(conversion) = Self::for_native_array(datatype, stored)? {
                return Ok(conversion);
            }
        }

        // Dispatch on source class — each per-class helper picks the
        // matching `ConversionKind` (mirroring how libhdf5's
        // `H5T_path_find` registers per-class converters in
        // `H5T__conv_*`). Same-size byte copies are handled in the
        // dispatcher's fallthrough so each helper can stay focused on
        // the type-class-specific decisions.
        let kind = match datatype.class {
            DatatypeClass::Enum if T::enum_base_type().is_some() => {
                Self::kind_for_declared_type::<T>(datatype)?
            }
            // libhdf5 converts bitfields only to bitfields (H5T__conv_b_b);
            // reading one as integer bits is allowed, as a float it is not.
            DatatypeClass::BitField if target_float::<T>().is_some() => {
                return Err(Error::Unsupported(
                    "cannot convert bitfield data to a floating-point type".into(),
                ));
            }
            class if is_integer_like_class(class) => {
                Self::kind_for_integer_source::<T>(datatype, requested, stored)?
            }
            DatatypeClass::FloatingPoint => {
                Self::kind_for_float_source::<T>(datatype, requested, stored)?
            }
            DatatypeClass::Compound if T::compound_fields().is_some() => {
                Self::kind_for_declared_type::<T>(datatype)?
            }
            DatatypeClass::Complex
                if T::primitive_type().is_some() || T::compound_fields().is_some() =>
            {
                Self::kind_for_declared_type::<T>(datatype)?
            }
            // libhdf5 has no conversion path from strings, opaque data,
            // references, vlen, arrays or compounds to a numeric type
            // (H5T_path_find fails), so neither do we: a same-size byte copy
            // would silently reinterpret the bytes.
            class if T::primitive_type().is_some() => {
                return Err(Error::Unsupported(format!(
                    "cannot convert {class:?} data to a numeric type"
                )));
            }
            _ => Self::kind_for_passthrough(requested, stored)?,
        };

        Ok(Self {
            element_size: stored,
            swap_size: stored,
            byte_order,
            kind,
        })
    }

    fn kind_for_declared_type<T: H5Type>(datatype: &DatatypeMessage) -> Result<ConversionKind> {
        let dtype = crate::hl::dataset_builder::dtype_for_type::<T>()?;
        let destination = DatatypeMessage::decode(&dtype.encode()?)?;
        if cfg!(target_endian = "little") && same_datatype_representation(datatype, &destination)? {
            return Ok(ConversionKind::SameSizeBytes);
        }
        Ok(ConversionKind::Datatype(Box::new(DatatypeReadConversion {
            source: datatype.clone(),
            destination,
        })))
    }

    fn for_native_array(datatype: &DatatypeMessage, stored: usize) -> Result<Option<Self>> {
        let mut leaf = datatype.array_base()?;
        while leaf.class == DatatypeClass::Array {
            leaf = leaf.array_base()?;
        }
        let size = usize::try_from(leaf.size)
            .map_err(|_| Error::InvalidFormat("array base size does not fit in usize".into()))?;
        let kind = match leaf.class {
            DatatypeClass::FixedPoint | DatatypeClass::BitField
                if matches!(size, 1 | 2 | 4 | 8 | 16) =>
            {
                let source = IntegerLayout::from_datatype(&leaf, size)?;
                if source.is_full_width() {
                    ConversionKind::SameSizeBytes
                } else {
                    ConversionKind::Integer {
                        source,
                        dst_size: size,
                        dst_signed: source.signed,
                    }
                }
            }
            DatatypeClass::FloatingPoint if matches!(size, 4 | 8) => {
                let source = FloatSource::from_datatype(&leaf, size)?;
                if source.layout.is_none() {
                    ConversionKind::SameSizeBytes
                } else {
                    ConversionKind::FloatToFloat {
                        source,
                        dst_size: size,
                    }
                }
            }
            // Other leaf sizes (half floats, 3- or 5-byte integers): no
            // native type to convert to, but the bytes still come back in
            // native order, as for the sizes above.
            DatatypeClass::FixedPoint | DatatypeClass::BitField
                if size > 0 && IntegerLayout::from_datatype(&leaf, size)?.is_full_width() =>
            {
                ConversionKind::SameSizeBytes
            }
            DatatypeClass::FloatingPoint if size > 0 => ConversionKind::SameSizeBytes,
            _ => return Ok(None),
        };
        Ok(Some(Self {
            element_size: stored,
            swap_size: size,
            byte_order: leaf.byte_order(),
            kind,
        }))
    }

    /// Source class is FixedPoint / Enum / BitField / Time. Mirrors libhdf5's
    /// `H5T__conv_i_i` / `H5T__conv_i_f` selection.
    fn kind_for_integer_source<T: H5Type>(
        datatype: &DatatypeMessage,
        requested: usize,
        stored: usize,
    ) -> Result<ConversionKind> {
        let source = IntegerLayout::from_datatype(datatype, stored)?;
        if let Some((dst_signed, dst_size)) = target_integer::<T>() {
            Ok(
                if requested == stored && source.signed == dst_signed && source.is_full_width() {
                    ConversionKind::SameSizeBytes
                } else {
                    ConversionKind::Integer {
                        source,
                        dst_size,
                        dst_signed,
                    }
                },
            )
        } else if let Some(dst_size) = target_float::<T>() {
            Ok(ConversionKind::IntegerToFloat { source, dst_size })
        } else if T::enum_members().is_some() && requested == stored {
            Ok(if source.is_full_width() {
                ConversionKind::SameSizeBytes
            } else {
                ConversionKind::Integer {
                    source,
                    dst_size: stored,
                    dst_signed: source.signed,
                }
            })
        } else {
            Err(Error::InvalidFormat(format!(
                "requested element size {requested} does not match dataset element size {stored}"
            )))
        }
    }

    /// Source class is FloatingPoint. Mirrors libhdf5's
    /// `H5T__conv_f_f` / `H5T__conv_f_i` selection.
    fn kind_for_float_source<T: H5Type>(
        datatype: &DatatypeMessage,
        requested: usize,
        stored: usize,
    ) -> Result<ConversionKind> {
        let source = FloatSource::from_datatype(datatype, stored)?;
        if let Some(dst_size) = target_float::<T>() {
            Ok(if requested == stored && source.layout.is_none() {
                ConversionKind::SameSizeBytes
            } else {
                ConversionKind::FloatToFloat { source, dst_size }
            })
        } else if let Some((dst_signed, dst_size)) = target_integer::<T>() {
            Ok(ConversionKind::FloatToInteger {
                source,
                dst_size,
                dst_signed,
            })
        } else {
            Err(Error::InvalidFormat(format!(
                "requested element size {requested} does not match dataset element size {stored}"
            )))
        }
    }

    /// Source classes that fall through to a same-size byte copy
    /// (String / Opaque / Reference / Compound / Array / VarLen). The
    /// caller must pre-validate that a typed read is meaningful for the
    /// given source class.
    fn kind_for_passthrough(requested: usize, stored: usize) -> Result<ConversionKind> {
        if requested == stored {
            Ok(ConversionKind::SameSizeBytes)
        } else {
            Err(Error::InvalidFormat(format!(
                "requested element size {requested} does not match dataset element size {stored}"
            )))
        }
    }

    pub(crate) fn bytes_into_vec<T: H5Type>(&self, mut bytes: Vec<u8>) -> Result<Vec<T>> {
        match &self.kind {
            ConversionKind::SameSizeBytes => {
                self.convert_bytes_in_place(&mut bytes);
                types::bytes_to_vec(bytes)
            }
            _ => self.converted_bytes_into_vec(&bytes),
        }
    }

    pub(crate) fn bytes_to_vec<T: H5Type>(&self, bytes: Vec<u8>) -> Result<Vec<T>> {
        self.bytes_into_vec(bytes)
    }

    pub(crate) fn bytes_into_slice<T: H5Type>(&self, bytes: &[u8], out: &mut [T]) -> Result<()> {
        if !types::supports_mut_byte_view::<T>() {
            let mut raw = vec![0; std::mem::size_of_val(out)];
            self.bytes_into_raw_out(bytes, &mut raw)?;
            return types::copy_bytes_into(&raw, out);
        }
        let raw_out = types::slice_as_bytes_mut(out);
        self.bytes_into_raw_out(bytes, raw_out)
    }

    fn bytes_into_raw_out(&self, bytes: &[u8], raw_out: &mut [u8]) -> Result<()> {
        match self.kind {
            ConversionKind::SameSizeBytes => {
                if raw_out.len() != bytes.len() {
                    return Err(Error::InvalidFormat(format!(
                        "typed output buffer has {} bytes, expected {}",
                        raw_out.len(),
                        bytes.len()
                    )));
                }
                raw_out.copy_from_slice(bytes);
                self.convert_bytes_in_place(raw_out);
            }
            ConversionKind::Datatype(ref plan) => {
                let mut converted = Vec::new();
                let dst_size = usize::try_from(plan.destination.size).map_err(|_| {
                    Error::InvalidFormat("destination datatype size does not fit in usize".into())
                })?;
                if plan.source.class == DatatypeClass::Enum {
                    convert_enum_bytes_into(
                        bytes,
                        &plan.source,
                        &plan.destination,
                        self.element_size,
                        dst_size,
                        true,
                        &mut converted,
                    )?;
                } else {
                    convert_between_datatypes_into(
                        bytes,
                        &plan.source,
                        &plan.destination,
                        &mut converted,
                    )?;
                }
                if raw_out.len() != converted.len() {
                    return Err(Error::InvalidFormat(format!(
                        "typed output buffer has {} bytes, expected {}",
                        raw_out.len(),
                        converted.len()
                    )));
                }
                if cfg!(target_endian = "big") {
                    for record in converted.chunks_exact_mut(dst_size) {
                        normalize_datatype_byte_order(&plan.destination, record)?;
                    }
                }
                raw_out.copy_from_slice(&converted);
            }
            ConversionKind::Integer {
                source,
                dst_size,
                dst_signed,
            } => {
                convert_integer_bytes_into(
                    bytes,
                    source,
                    self.byte_order,
                    raw_out,
                    IntegerLayout::full(dst_size, dst_signed),
                    None,
                )?;
            }
            ConversionKind::FloatToFloat { source, dst_size } => {
                convert_float_source_bytes_into(bytes, source, self.byte_order, raw_out, dst_size)?;
            }
            ConversionKind::IntegerToFloat { source, dst_size } => {
                convert_integer_to_float_bytes_into(
                    bytes,
                    source,
                    self.byte_order,
                    raw_out,
                    dst_size,
                    None,
                )?;
            }
            ConversionKind::FloatToInteger {
                source,
                dst_size,
                dst_signed,
            } => {
                convert_float_source_to_integer_bytes_into(
                    bytes,
                    source,
                    self.byte_order,
                    raw_out,
                    IntegerLayout::full(dst_size, dst_signed),
                    None,
                )?;
            }
        }
        Ok(())
    }

    fn converted_bytes_into_vec<T: H5Type>(&self, bytes: &[u8]) -> Result<Vec<T>> {
        let elem_size = T::type_size();
        if elem_size == 0 {
            return Err(Error::Other("zero-size type".into()));
        }
        let count = converted_element_count(bytes.len(), self.element_size)?;
        count
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidFormat("typed conversion output size overflow".into()))?;

        let mut values = Vec::<T>::new();
        values.try_reserve_exact(count).map_err(|err| {
            Error::InvalidFormat(format!("typed conversion buffer allocation failed: {err}"))
        })?;
        let raw_out = types::initialized_spare_bytes(&mut values.spare_capacity_mut()[..count]);
        self.bytes_into_raw_out(bytes, raw_out)?;
        T::validate_byte_slice(raw_out)?;
        // SAFETY: `bytes_into_raw_out` initialized every byte of each element
        // and `T: H5Type` guarantees a byte-addressable `Copy` representation.
        unsafe {
            values.set_len(count);
        }
        Ok(values)
    }

    pub(crate) fn bytes_to_scalar_from_slice<T: H5Type>(&self, bytes: &[u8]) -> Result<T> {
        if bytes.len() != self.element_size {
            return Err(Error::InvalidFormat(format!(
                "scalar read has {} bytes, expected {}",
                bytes.len(),
                self.element_size
            )));
        }

        let mut value = std::mem::MaybeUninit::<T>::uninit();
        let raw_out = types::initialized_spare_bytes(std::slice::from_mut(&mut value));
        self.bytes_into_raw_out(bytes, raw_out)?;
        T::validate_bytes(raw_out)?;
        // SAFETY: `bytes_into_raw_out` initialized the complete object bytes.
        Ok(unsafe { value.assume_init() })
    }

    pub(crate) fn is_same_size_bytes(&self) -> bool {
        matches!(self.kind, ConversionKind::SameSizeBytes)
    }

    pub(crate) fn convert_bytes_in_place(&self, bytes: &mut [u8]) {
        maybe_swap_elements(bytes, self.swap_size, self.byte_order);
    }
}

// DtypeSpec describes little-endian wire bytes. Apply native byte order only
// after the named member conversion has placed fields at their Rust offsets.
fn normalize_datatype_byte_order(datatype: &DatatypeMessage, bytes: &mut [u8]) -> Result<()> {
    if datatype.class == DatatypeClass::Compound {
        for field in datatype.compound_fields_iter()? {
            let field = field?;
            let end = field.byte_offset.checked_add(field.size).ok_or_else(|| {
                Error::InvalidFormat("converted compound member offset overflow".into())
            })?;
            let member = bytes.get_mut(field.byte_offset..end).ok_or_else(|| {
                Error::InvalidFormat("converted compound member exceeds record bounds".into())
            })?;
            normalize_datatype_byte_order(&field.datatype, member)?;
        }
    } else {
        maybe_swap_elements(bytes, bytes.len(), datatype.byte_order());
    }
    Ok(())
}

/// Complex number conversions (libhdf5 2.x): complex to complex
/// (H5T__conv_complex, part by part), complex to a float or integer (the
/// real part, H5T__conv_complex_f/_i), a float or integer to complex
/// (imaginary part zero), and complex to or from a "compatible" array of
/// two floats or packed compound {real, imaginary} (H5T__conv_complex_compat;
/// libhdf5 requires the same float type there, we also convert between
/// float types).
fn convert_complex_bytes_into(
    bytes: &[u8],
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
    src_size: usize,
    dst_size: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let count = converted_element_count(bytes.len(), src_size)?;
    let is_scalar = |class: DatatypeClass| {
        class == DatatypeClass::FloatingPoint || is_integer_like_class(class)
    };
    if source.class == DatatypeClass::Complex {
        let base = source.complex_base()?;
        let half = src_size / 2;
        if destination.class == DatatypeClass::Complex {
            // Real and imaginary parts are consecutive base values.
            return convert_between_datatypes_into(bytes, &base, &destination.complex_base()?, out);
        }
        if is_scalar(destination.class) {
            let mut real = Vec::new();
            real.try_reserve_exact(count * half)
                .map_err(|_| Error::InvalidFormat("complex conversion allocation failed".into()))?;
            for record in bytes.chunks_exact(src_size) {
                real.extend_from_slice(&record[..half]);
            }
            return convert_between_datatypes_into(&real, &base, destination, out);
        }
        let part = complex_compatible_part(destination, dst_size)?;
        return convert_between_datatypes_into(bytes, &base, &part, out);
    }
    let base = destination.complex_base()?;
    let half = dst_size / 2;
    if is_scalar(source.class) {
        let mut real = Vec::new();
        convert_between_datatypes_into(bytes, source, &base, &mut real)?;
        // Zero bytes are +0.0 in any IEEE layout and byte order.
        let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
        for (record, value) in next.chunks_exact_mut(dst_size).zip(real.chunks_exact(half)) {
            record[..half].copy_from_slice(value);
        }
        *out = next;
        return Ok(());
    }
    let part = complex_compatible_part(source, src_size)?;
    convert_between_datatypes_into(bytes, &part, &base, out)
}

/// The float type of an array or compound datatype that can stand in for
/// a complex number: an array of two floats, or a packed two-member
/// compound of one float type whose members (by offset) are named with a
/// prefix of "real" and of "imaginary".
fn complex_compatible_part(other: &DatatypeMessage, other_size: usize) -> Result<DatatypeMessage> {
    let unsupported = |why: &str| {
        Err(Error::Unsupported(format!(
            "cannot convert between complex numbers and {:?} data: {why}",
            other.class
        )))
    };
    let part = match other.class {
        DatatypeClass::Array => {
            let nelem = other.array_dims_iter()?.try_fold(1u64, |acc, dim| {
                dim.map(|dim| acc.saturating_mul(u64::from(dim)))
            })?;
            if nelem != 2 {
                return unsupported("the array doesn't have two elements");
            }
            other.array_base()?
        }
        DatatypeClass::Compound => {
            let mut fields = other.compound_fields_iter()?.collect::<Result<Vec<_>>>()?;
            if fields.len() != 2 {
                return unsupported("the compound doesn't have two members");
            }
            fields.sort_by_key(|field| field.byte_offset);
            let (real, imag) = (&fields[0], &fields[1]);
            let prefix_of = |name: &str, word: &str| !name.is_empty() && word.starts_with(name);
            if !prefix_of(&real.name, "real") || !prefix_of(&imag.name, "imaginary") {
                return unsupported("members must be named like \"real\" and \"imaginary\"");
            }
            if real.byte_offset != 0
                || imag.byte_offset != real.size
                || real.datatype.class != imag.datatype.class
                || real.datatype.size != imag.datatype.size
                || real.datatype.class_bits != imag.datatype.class_bits
                || real.datatype.properties != imag.datatype.properties
            {
                return unsupported("the members must be packed and of one type");
            }
            real.datatype.clone()
        }
        _ => return unsupported("no conversion path"),
    };
    if part.class != DatatypeClass::FloatingPoint {
        return unsupported("the parts are not floating point");
    }
    if usize::try_from(part.size)
        .ok()
        .and_then(|size| size.checked_mul(2))
        != Some(other_size)
    {
        return unsupported("the parts don't fill the type");
    }
    Ok(part)
}

pub(crate) fn convert_between_datatypes_into(
    bytes: &[u8],
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
    out: &mut Vec<u8>,
) -> Result<()> {
    let src_size = usize::try_from(source.size)
        .map_err(|_| Error::InvalidFormat("source datatype size does not fit in usize".into()))?;
    let dst_size = usize::try_from(destination.size).map_err(|_| {
        Error::InvalidFormat("destination datatype size does not fit in usize".into())
    })?;
    if source.class == DatatypeClass::Complex || destination.class == DatatypeClass::Complex {
        return convert_complex_bytes_into(bytes, source, destination, src_size, dst_size, out);
    }
    if source.class == DatatypeClass::Enum && destination.class == DatatypeClass::Enum {
        // Same rule as top-level enum reads: definitions may differ as long
        // as no element holds a member the destination lacks.
        return convert_enum_bytes_into(bytes, source, destination, src_size, dst_size, true, out);
    }
    if is_integer_like_class(source.class) {
        if is_integer_like_class(destination.class) {
            return convert_integer_bytes_to_order_into(
                bytes,
                IntegerLayout::from_datatype(source, src_size)?,
                source.byte_order(),
                IntegerLayout::from_datatype(destination, dst_size)?,
                destination.byte_order(),
                out,
            );
        }
        if destination.class == DatatypeClass::FloatingPoint {
            if source.class == DatatypeClass::BitField {
                return Err(Error::Unsupported(
                    "cannot convert bitfield data to a floating-point type".into(),
                ));
            }
            return convert_integer_to_float_bytes_to_order_into(
                bytes,
                IntegerLayout::from_datatype(source, src_size)?,
                source.byte_order(),
                FloatTarget::from_datatype(destination, dst_size)?,
                out,
            );
        }
    }
    if source.class == DatatypeClass::FloatingPoint && destination.class == DatatypeClass::BitField
    {
        return Err(Error::Unsupported(
            "cannot convert floating-point data to a bitfield".into(),
        ));
    }
    if source.class == DatatypeClass::FloatingPoint && is_integer_like_class(destination.class) {
        return convert_float_to_integer_bytes_to_order_into(
            bytes,
            FloatSource::from_datatype(source, src_size)?,
            source.byte_order(),
            IntegerLayout::from_datatype(destination, dst_size)?,
            destination.byte_order(),
            out,
        );
    }
    if source.class == DatatypeClass::Array && destination.class == DatatypeClass::Array {
        return convert_array_datatype_bytes_into(bytes, source, destination, out);
    }
    match (source.class, destination.class) {
        (DatatypeClass::Compound, DatatypeClass::Compound) => {
            convert_compound_datatype_bytes_into(bytes, source, destination, src_size, dst_size, out)
        }
        (DatatypeClass::String, DatatypeClass::String)
            if src_size != dst_size
                || source.string_padding() != destination.string_padding()
                || source.char_set() != destination.char_set() =>
        {
            convert_fixed_string_bytes_into(bytes, source, destination, src_size, dst_size, out)
        }
        (DatatypeClass::FloatingPoint, DatatypeClass::FloatingPoint) => {
            if src_size == dst_size
                && source.class_bits[0] & !1 == destination.class_bits[0] & !1
                && source.class_bits[1..] == destination.class_bits[1..]
                && source.properties == destination.properties
            {
                converted_element_count(bytes.len(), src_size)?;
                let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
                next.copy_from_slice(bytes);
                if source.byte_order() != destination.byte_order() {
                    for record in next.chunks_exact_mut(src_size) {
                        record.reverse();
                    }
                }
                *out = next;
                return Ok(());
            }
            convert_float_bytes_to_order_into(
                bytes,
                FloatSource::from_datatype(source, src_size)?,
                source.byte_order(),
                FloatTarget::from_datatype(destination, dst_size)?,
                out,
            )
        }
        _ if source.class == destination.class && src_size == dst_size => {
            let mut next = Vec::new();
            next.try_reserve_exact(bytes.len()).map_err(|err| {
                Error::InvalidFormat(format!("datatype conversion allocation failed: {err}"))
            })?;
            next.extend_from_slice(bytes);
            if source.byte_order() != destination.byte_order() {
                maybe_swap_elements(&mut next, src_size, source.byte_order());
                maybe_swap_elements(&mut next, dst_size, destination.byte_order());
            }
            out.try_reserve_exact(next.len()).map_err(|err| {
                Error::InvalidFormat(format!("datatype conversion output allocation failed: {err}"))
            })?;
            out.clear();
            out.extend_from_slice(&next);
            Ok(())
        }
        _ => Err(Error::Unsupported(format!(
            "virtual dataset datatype conversion from {:?} size {} to {:?} size {} is not supported",
            source.class, source.size, destination.class, destination.size
        ))),
    }
}

fn convert_enum_bytes_into(
    bytes: &[u8],
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
    src_size: usize,
    dst_size: usize,
    allow_unmatched_names: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    converted_element_count(bytes.len(), src_size)?;
    if dst_size == 0 {
        return Err(Error::InvalidFormat("enum destination size is zero".into()));
    }
    if same_datatype_representation(source, destination)? {
        let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
        next.copy_from_slice(bytes);
        *out = next;
        return Ok(());
    }

    let by_name = destination
        .enum_member_bytes()?
        .collect::<Result<HashMap<_, _>>>()?;
    let mut by_value = HashMap::new();
    let mut unmatched_names: HashMap<&[u8], &str> = HashMap::new();
    for member in source.enum_member_bytes()? {
        let (name, value) = member?;
        let Some(&destination_value) = by_name.get(name) else {
            if allow_unmatched_names {
                // Typed reads accept enums whose definitions differ, as long
                // as no element actually holds a member the destination
                // lacks. Such elements are rejected below rather than
                // copied by numeric code, which would silently map them to
                // whichever destination member shares the code (libhdf5
                // refuses the conversion outright).
                unmatched_names.insert(value, name);
                continue;
            }
            return Err(Error::Unsupported(format!(
                "destination enum has no member '{name}'"
            )));
        };
        if value.len() != src_size || destination_value.len() != dst_size {
            return Err(Error::InvalidFormat(
                "enum member value size does not match its datatype".into(),
            ));
        }
        by_value.insert(value, destination_value);
    }

    let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
    let mut numeric_layouts = None;
    for (record, output) in bytes
        .chunks_exact(src_size)
        .zip(next.chunks_exact_mut(dst_size))
    {
        if let Some(value) = by_value.get(record) {
            output.copy_from_slice(value);
        } else if let Some(name) = unmatched_names.get(record) {
            return Err(Error::Unsupported(format!(
                "destination enum has no member '{name}'"
            )));
        } else {
            if allow_unmatched_names && src_size != dst_size {
                return Err(Error::InvalidFormat(
                    "enum value has no matching destination member".into(),
                ));
            }
            // Typed reads historically reinterpreted same-width codes. Keep
            // their signed representation until the Rust type validates it.
            let (src, dst) = match numeric_layouts {
                Some(layouts) => layouts,
                None => {
                    let src = IntegerLayout::from_datatype(source, src_size)?;
                    let dst = if allow_unmatched_names {
                        IntegerLayout::full(dst_size, src.signed)
                    } else {
                        IntegerLayout::from_datatype(destination, dst_size)?
                    };
                    let layouts = (src, dst);
                    numeric_layouts = Some(layouts);
                    layouts
                }
            };
            convert_integer_bytes_into(
                record,
                src,
                source.byte_order(),
                output,
                dst,
                destination.byte_order(),
            )?;
        }
    }
    *out = next;
    Ok(())
}

fn convert_fixed_string_bytes_into(
    bytes: &[u8],
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
    src_size: usize,
    dst_size: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    if source.char_set() != destination.char_set() {
        return Err(Error::Unsupported(
            "fixed string conversion between different character sets".into(),
        ));
    }
    let src_padding = source.string_padding().unwrap_or(1);
    let dst_padding = destination.string_padding().unwrap_or(1);
    if src_padding > 2 || dst_padding > 2 || dst_size == 0 {
        return Err(Error::InvalidFormat(
            "invalid fixed string size or padding for conversion".into(),
        ));
    }
    converted_element_count(bytes.len(), src_size)?;
    let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
    if dst_padding == 2 {
        next.fill(b' ');
    }
    let dst_capacity = dst_size - usize::from(dst_padding == 0);
    for (record, output) in bytes
        .chunks_exact(src_size)
        .zip(next.chunks_exact_mut(dst_size))
    {
        let nchars = if src_padding == 2 {
            record
                .iter()
                .rposition(|&byte| byte != b' ')
                .map_or(0, |index| index + 1)
        } else {
            record
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(src_size)
        }
        .min(dst_capacity);
        output[..nchars].copy_from_slice(&record[..nchars]);
    }
    *out = next;
    Ok(())
}

fn convert_array_datatype_bytes_into(
    bytes: &[u8],
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
    out: &mut Vec<u8>,
) -> Result<()> {
    let source_dims = array_dims_vec(source)?;
    let destination_dims = array_dims_vec(destination)?;
    if source_dims != destination_dims {
        return Err(Error::Unsupported(format!(
            "virtual dataset array datatype conversion from dimensions {:?} to {:?} is not supported",
            source_dims, destination_dims
        )));
    }

    let src_size = usize::try_from(source.size).map_err(|_| {
        Error::InvalidFormat("source array datatype size does not fit in usize".into())
    })?;
    let dst_size = usize::try_from(destination.size).map_err(|_| {
        Error::InvalidFormat("destination array datatype size does not fit in usize".into())
    })?;
    if src_size == 0 || dst_size == 0 {
        return Err(Error::InvalidFormat(
            "array datatype conversion element size is zero".into(),
        ));
    }
    if !bytes.len().is_multiple_of(src_size) {
        return Err(Error::InvalidFormat(format!(
            "byte count {} is not a multiple of source array size {src_size}",
            bytes.len()
        )));
    }

    let source_base = source.array_base()?;
    let destination_base = destination.array_base()?;
    let mut converted_array = Vec::new();
    let mut next = Vec::new();
    next.try_reserve_exact(conversion_output_len(bytes.len(), src_size, dst_size)?)
        .map_err(|err| {
            Error::InvalidFormat(format!("array conversion allocation failed: {err}"))
        })?;

    for chunk in bytes.chunks_exact(src_size) {
        convert_between_datatypes_into(
            chunk,
            &source_base,
            &destination_base,
            &mut converted_array,
        )?;
        if converted_array.len() != dst_size {
            return Err(Error::InvalidFormat(format!(
                "array datatype base conversion produced {} bytes, expected {dst_size}",
                converted_array.len()
            )));
        }
        next.extend_from_slice(&converted_array);
    }
    *out = next;
    Ok(())
}

fn array_dims_vec(datatype: &DatatypeMessage) -> Result<Vec<u64>> {
    datatype.array_dims_iter()?.collect()
}

fn convert_compound_datatype_bytes_into(
    bytes: &[u8],
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
    src_size: usize,
    dst_size: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    converted_element_count(bytes.len(), src_size)?;
    if dst_size == 0 {
        return Err(Error::InvalidFormat(
            "compound conversion destination size is zero".into(),
        ));
    }

    let src_fields = compound_fields_by_offset(source)?;
    let dst_fields = compound_fields_by_offset(destination)?;
    let matching_prefix = compound_prefix_matches(&src_fields, &dst_fields)?;
    if matching_prefix && src_fields.len() == dst_fields.len() && src_size == dst_size {
        out.try_reserve_exact(bytes.len().saturating_sub(out.len()))
            .map_err(|err| {
                Error::InvalidFormat(format!("compound conversion allocation failed: {err}"))
            })?;
        out.clear();
        out.extend_from_slice(bytes);
        return Ok(());
    }

    let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
    if matching_prefix && src_fields.len() != dst_fields.len() {
        // HDF5 copies the prefix through the last matching field for an
        // unchanged prefix subset. Any remaining destination bytes stay zero.
        let last = &src_fields[src_fields.len().min(dst_fields.len()) - 1];
        let prefix_len = last.byte_offset + last.size;
        for (src, dst) in bytes
            .chunks_exact(src_size)
            .zip(next.chunks_exact_mut(dst_size))
        {
            dst[..prefix_len].copy_from_slice(&src[..prefix_len]);
        }
    } else {
        let members: HashMap<_, _> = src_fields
            .iter()
            .map(|field| (field.raw_name, field))
            .collect();
        let mut matched = Vec::new();
        for dst in &dst_fields {
            if let Some(&src) = members.get(dst.raw_name) {
                let unchanged = same_datatype_representation(&src.datatype, &dst.datatype)?;
                matched.push((src, dst, unchanged));
            }
        }

        let mut converted = Vec::new();
        for (src_record, dst_record) in bytes
            .chunks_exact(src_size)
            .zip(next.chunks_exact_mut(dst_size))
        {
            for &(src, dst, unchanged) in &matched {
                let src_bytes = &src_record[src.byte_offset..src.byte_offset + src.size];
                let dst_bytes = &mut dst_record[dst.byte_offset..dst.byte_offset + dst.size];
                if unchanged {
                    dst_bytes.copy_from_slice(src_bytes);
                    continue;
                }
                convert_between_datatypes_into(
                    src_bytes,
                    &src.datatype,
                    &dst.datatype,
                    &mut converted,
                )?;
                if converted.len() != dst_bytes.len() {
                    return Err(Error::InvalidFormat(format!(
                        "compound field '{}' conversion produced {} bytes, expected {}",
                        dst.name,
                        converted.len(),
                        dst_bytes.len()
                    )));
                }
                dst_bytes.copy_from_slice(&converted);
            }
        }
    }
    *out = next;
    Ok(())
}

fn compound_fields_by_offset(datatype: &DatatypeMessage) -> Result<Vec<CompoundFieldView<'_>>> {
    let mut fields = datatype
        .compound_fields_iter()?
        .collect::<Result<Vec<_>>>()?;
    fields.sort_unstable_by_key(|field| field.byte_offset);
    Ok(fields)
}

fn compound_prefix_matches(
    source: &[CompoundFieldView<'_>],
    destination: &[CompoundFieldView<'_>],
) -> Result<bool> {
    for (src, dst) in source.iter().zip(destination) {
        if src.raw_name != dst.raw_name
            || src.byte_offset != dst.byte_offset
            || !same_datatype_representation(&src.datatype, &dst.datatype)?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn same_datatype_representation(
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
) -> Result<bool> {
    if source.class != destination.class || source.size != destination.size {
        return Ok(false);
    }
    if source.version == destination.version
        && source.class_bits == destination.class_bits
        && source.properties == destination.properties
    {
        return Ok(true);
    }
    match source.class {
        DatatypeClass::Compound => {
            let src_fields = compound_fields_by_offset(source)?;
            let dst_fields = compound_fields_by_offset(destination)?;
            Ok(src_fields.len() == dst_fields.len()
                && compound_prefix_matches(&src_fields, &dst_fields)?)
        }
        DatatypeClass::Array => Ok(array_dims_vec(source)? == array_dims_vec(destination)?
            && same_datatype_representation(&source.array_base()?, &destination.array_base()?)?),
        _ => Ok(source.class_bits == destination.class_bits
            && source.properties == destination.properties),
    }
}

fn is_integer_like_class(class: DatatypeClass) -> bool {
    matches!(
        class,
        DatatypeClass::FixedPoint
            | DatatypeClass::Enum
            | DatatypeClass::BitField
            | DatatypeClass::Time
    )
}

pub(crate) fn convert_between_datatypes(
    bytes: &[u8],
    source: &DatatypeMessage,
    destination: &DatatypeMessage,
) -> Result<Vec<u8>> {
    let dst_size = usize::try_from(destination.size).map_err(|_| {
        Error::InvalidFormat("destination datatype size does not fit in usize".into())
    })?;
    let capacity = if source.size == 0 {
        0
    } else {
        bytes
            .len()
            .checked_div(source.size as usize)
            .and_then(|len| len.checked_mul(dst_size))
            .unwrap_or(0)
    };
    let mut out = Vec::with_capacity(capacity);
    convert_between_datatypes_into(bytes, source, destination, &mut out)?;
    Ok(out)
}

fn target_integer<T: H5Type>() -> Option<(bool, usize)> {
    match T::primitive_type()? {
        PrimitiveType::Integer { signed, size } => Some((signed, size)),
        PrimitiveType::Float { .. } => None,
    }
}

fn target_float<T: H5Type>() -> Option<usize> {
    match T::primitive_type()? {
        PrimitiveType::Float { size } => Some(size),
        PrimitiveType::Integer { .. } => None,
    }
}

impl FloatSource {
    fn from_datatype(datatype: &DatatypeMessage, size: usize) -> Result<Self> {
        let layout = FloatLayout::from_datatype(datatype, size)?;
        Ok(Self {
            size,
            layout: (!is_standard_float_layout(datatype, size)).then_some(layout),
        })
    }
}

impl FloatLayout {
    fn from_datatype(datatype: &DatatypeMessage, size: usize) -> Result<Self> {
        if !(1..=16).contains(&size) {
            return Err(Error::Unsupported(format!(
                "floating-point layouts support 1- through 16-byte payloads, got {size}"
            )));
        }
        if datatype.version >= 3 && datatype.class_bits[0] & 0x40 != 0 {
            return Err(Error::Unsupported("VAX floating-point byte order".into()));
        }
        let fields = datatype.float_fields().ok_or_else(|| {
            Error::InvalidFormat("floating-point datatype fields are missing".into())
        })?;
        let exponent_bias = datatype.exponent_bias().ok_or_else(|| {
            Error::InvalidFormat("floating-point exponent bias is missing".into())
        })?;
        let normalization = match datatype.mantissa_normalization() {
            Some(0) => FloatNormalization::Explicit,
            Some(2) => FloatNormalization::Implied,
            _ => {
                return Err(Error::Unsupported(
                    "floating-point mantissa normalization is unsupported".into(),
                ));
            }
        };
        let storage_bits = size * 8;
        if usize::from(fields.sign_position) >= storage_bits
            || !(1..=127).contains(&fields.exponent_size)
            || !(1..=127).contains(&fields.mantissa_size)
            || usize::from(fields.exponent_position) + usize::from(fields.exponent_size)
                > storage_bits
            || usize::from(fields.mantissa_position) + usize::from(fields.mantissa_size)
                > storage_bits
        {
            return Err(Error::InvalidFormat(
                "floating-point layout fields exceed their storage size".into(),
            ));
        }
        Ok(Self {
            fields,
            exponent_bias,
            normalization,
        })
    }
}

fn is_standard_float_layout(datatype: &DatatypeMessage, size: usize) -> bool {
    if datatype.mantissa_normalization() != Some(2)
        || (datatype.version >= 3 && datatype.class_bits[0] & 0x40 != 0)
    {
        return false;
    }
    let Some(fields) = datatype.float_fields() else {
        return false;
    };
    let Some(precision) = datatype.precision() else {
        return false;
    };
    let Some(bit_offset) = datatype.bit_offset() else {
        return false;
    };
    match size {
        4 => {
            bit_offset == 0
                && precision == 32
                && fields.sign_position == 31
                && fields.exponent_position == 23
                && fields.exponent_size == 8
                && fields.mantissa_position == 0
                && fields.mantissa_size == 23
                && datatype.exponent_bias() == Some(127)
        }
        8 => {
            bit_offset == 0
                && precision == 64
                && fields.sign_position == 63
                && fields.exponent_position == 52
                && fields.exponent_size == 11
                && fields.mantissa_position == 0
                && fields.mantissa_size == 52
                && datatype.exponent_bias() == Some(1023)
        }
        _ => false,
    }
}

fn convert_integer_bytes_into(
    bytes: &[u8],
    source: IntegerLayout,
    src_order: Option<ByteOrder>,
    out: &mut [u8],
    destination: IntegerLayout,
    dst_order: Option<ByteOrder>,
) -> Result<()> {
    validate_integer_conversion_buffers(bytes, source.size, out, destination.size)?;
    for (idx, chunk) in bytes.chunks_exact(source.size).enumerate() {
        let value = source.decode(chunk, src_order);
        let bits = clamp_integer(value, destination.precision, destination.signed);
        let dst = conversion_output_window(out, idx, destination.size)?;
        write_uint_ordered(dst, destination.pack(bits), dst_order);
    }
    Ok(())
}

fn convert_integer_bytes_to_order_into(
    bytes: &[u8],
    source: IntegerLayout,
    src_order: Option<ByteOrder>,
    destination: IntegerLayout,
    dst_order: Option<ByteOrder>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let src_size = source.size;
    let dst_size = destination.size;
    if src_size == 0 || dst_size == 0 || src_size > 16 || dst_size > 16 {
        return Err(Error::Unsupported(
            "integer conversion supports 1..=16 byte integer payloads".into(),
        ));
    }
    if !bytes.len().is_multiple_of(src_size) {
        return Err(Error::InvalidFormat(format!(
            "byte count {} is not a multiple of source integer size {src_size}",
            bytes.len()
        )));
    }

    let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
    convert_integer_bytes_into(bytes, source, src_order, &mut next, destination, dst_order)?;
    *out = next;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum IntegerValue {
    Signed(i128),
    Unsigned(u128),
}

/// Decode one integer element from its declared file byte order into its
/// logical value. Storage padding does not participate in the value.
pub(crate) fn read_integer_bits(bytes: &[u8], datatype: &DatatypeMessage) -> Result<IntegerValue> {
    if !is_integer_like_class(datatype.class) {
        return Err(Error::InvalidFormat("datatype is not integer-like".into()));
    }
    let size = usize::try_from(datatype.size)
        .map_err(|_| Error::InvalidFormat("datatype size does not fit in usize".into()))?;
    if !(1..=16).contains(&size) {
        return Err(Error::Unsupported(
            "integer conversion supports 1..=16 byte integer payloads".into(),
        ));
    }
    if bytes.len() != size {
        return Err(Error::InvalidFormat(format!(
            "integer element has {} bytes, expected {size}",
            bytes.len()
        )));
    }
    let layout = IntegerLayout::from_datatype(datatype, size)?;
    Ok(layout.decode(bytes, datatype.byte_order()))
}

fn clamp_integer(value: IntegerValue, bits: usize, dst_signed: bool) -> u128 {
    if dst_signed {
        let (min, max) = signed_bounds(bits);
        let clamped = match value {
            IntegerValue::Signed(value) => value.clamp(min, max),
            IntegerValue::Unsigned(value) => {
                if value > max as u128 {
                    max
                } else {
                    value as i128
                }
            }
        };
        signed_to_raw(clamped, bits)
    } else {
        let max = unsigned_max(bits);
        match value {
            IntegerValue::Signed(value) => {
                if value <= 0 {
                    0
                } else {
                    (value as u128).min(max)
                }
            }
            IntegerValue::Unsigned(value) => value.min(max),
        }
    }
}

fn signed_bounds(bits: usize) -> (i128, i128) {
    if bits == 128 {
        (i128::MIN, i128::MAX)
    } else {
        let max = (1i128 << (bits - 1)) - 1;
        (-1i128 << (bits - 1), max)
    }
}

fn unsigned_max(bits: usize) -> u128 {
    if bits == 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn signed_to_raw(value: i128, bits: usize) -> u128 {
    if bits == 128 {
        return value as u128;
    }
    if value >= 0 {
        value as u128
    } else {
        (1u128 << bits).wrapping_add(value as u128)
    }
}

fn read_unsigned(bytes: &[u8], byte_order: Option<ByteOrder>) -> u128 {
    let little = matches!(byte_order, Some(ByteOrder::LittleEndian) | None);
    let mut value = 0u128;
    if little {
        for (idx, byte) in bytes.iter().take(16).enumerate() {
            value |= (*byte as u128) << (idx * 8);
        }
    } else {
        for byte in bytes.iter().take(16) {
            value = (value << 8) | (*byte as u128);
        }
    }
    value
}

fn write_uint_ordered(bytes: &mut [u8], value: u128, byte_order: Option<ByteOrder>) {
    if cfg!(target_endian = "little") {
        for (idx, byte) in bytes.iter_mut().enumerate() {
            *byte = (value >> (idx * 8)) as u8;
        }
    } else {
        let n = bytes.len();
        for (idx, byte) in bytes.iter_mut().enumerate() {
            *byte = (value >> ((n - idx - 1) * 8)) as u8;
        }
    }
    maybe_swap_elements(bytes, bytes.len(), byte_order);
}

#[cfg(test)]
fn convert_float_bytes(
    bytes: &[u8],
    src_size: usize,
    src_order: Option<ByteOrder>,
    dst_size: usize,
) -> Result<Vec<u8>> {
    convert_float_bytes_to_order(bytes, src_size, src_order, dst_size, None)
}

fn convert_float_source_bytes_into(
    bytes: &[u8],
    source: FloatSource,
    src_order: Option<ByteOrder>,
    out: &mut [u8],
    dst_size: usize,
) -> Result<()> {
    validate_float_size(dst_size, "target")?;
    validate_conversion_buffers(bytes, source.size, out, dst_size, "source float")?;
    // The bitwise converter is only needed for non-IEEE layouts. Standard
    // IEEE data in the other byte order is swapped and cast natively:
    // libhdf5's soft converter (H5T__conv_f_f) rounds ties upward and drops
    // the rounding carry for subnormal results, so mirroring it made a
    // big-endian file narrow to different f32 values than a little-endian
    // one holding the same numbers.
    let custom_ieee_width = source.layout.is_some() && matches!(source.size, 4 | 8);
    let swapped_with_conversion = byte_order_requires_swap(src_order) && source.layout.is_some();
    let software_layouts = (custom_ieee_width || swapped_with_conversion).then(|| {
        (
            source
                .layout
                .unwrap_or_else(|| ieee_float_layout(source.size)),
            PackedFloatTarget::new(ieee_float_layout(dst_size), 0),
        )
    });
    for (idx, chunk) in bytes.chunks_exact(source.size).enumerate() {
        let dst = conversion_output_window(out, idx, dst_size)?;
        if let Some((source_layout, target_layout)) = software_layouts {
            let components =
                float_layout_components(read_unsigned(chunk, src_order), source_layout);
            if matches!(components.magnitude, FloatMagnitude::Finite { .. }) {
                write_uint_ordered(dst, target_layout.pack_components(components), None);
                continue;
            }
        }
        if let Some(layout) = source.layout.filter(|_| dst_size == 4) {
            let raw = read_unsigned(chunk, src_order);
            let bits = decode_float_layout(raw, layout, 8, 23);
            dst.copy_from_slice(&(bits as u32).to_ne_bytes());
        } else {
            let value = read_float_source(chunk, source, src_order)?;
            write_float_ordered(dst, value, None)?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn convert_float_bytes_to_order(
    bytes: &[u8],
    src_size: usize,
    src_order: Option<ByteOrder>,
    dst_size: usize,
    dst_order: Option<ByteOrder>,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    validate_float_size(src_size, "source")?;
    validate_float_size(dst_size, "target")?;
    convert_float_bytes_to_order_into(
        bytes,
        FloatSource {
            size: src_size,
            layout: None,
        },
        src_order,
        FloatTarget {
            size: dst_size,
            order: dst_order,
            layout: None,
        },
        &mut out,
    )?;
    Ok(out)
}

fn convert_float_bytes_to_order_into(
    bytes: &[u8],
    source: FloatSource,
    src_order: Option<ByteOrder>,
    destination: FloatTarget,
    out: &mut Vec<u8>,
) -> Result<()> {
    converted_element_count(bytes.len(), source.size)?;
    let mut next = zeroed_conversion_output(bytes.len(), source.size, destination.size)?;
    let records = bytes
        .chunks_exact(source.size)
        .zip(next.chunks_exact_mut(destination.size));
    if source.layout.is_none() && destination.layout.is_none() {
        for (chunk, dst) in records {
            let value = read_float_source(chunk, source, src_order)?;
            write_float_ordered(dst, value, destination.order)?;
        }
    } else {
        let source_layout = source
            .layout
            .unwrap_or_else(|| ieee_float_layout(source.size));
        let target_layout = destination
            .layout
            .unwrap_or_else(|| PackedFloatTarget::new(ieee_float_layout(destination.size), 0));
        for (chunk, dst) in records {
            let components =
                float_layout_components(read_unsigned(chunk, src_order), source_layout);
            write_uint_ordered(
                dst,
                target_layout.pack_components(components),
                destination.order,
            );
        }
    }
    *out = next;
    Ok(())
}

#[cfg(test)]
fn convert_integer_to_float_bytes(
    bytes: &[u8],
    src_size: usize,
    src_signed: bool,
    src_order: Option<ByteOrder>,
    dst_size: usize,
) -> Result<Vec<u8>> {
    convert_integer_to_float_bytes_to_order(bytes, src_size, src_signed, src_order, dst_size, None)
}

fn convert_integer_to_float_bytes_into(
    bytes: &[u8],
    source: IntegerLayout,
    src_order: Option<ByteOrder>,
    out: &mut [u8],
    dst_size: usize,
    dst_order: Option<ByteOrder>,
) -> Result<()> {
    let src_size = source.size;
    if src_size == 0 || src_size > 16 {
        return Err(Error::Unsupported(
            "integer-to-float conversion supports 1..=16 byte integer payloads".into(),
        ));
    }
    validate_float_size(dst_size, "target")?;
    validate_conversion_buffers(bytes, src_size, out, dst_size, "source integer")?;
    for (idx, chunk) in bytes.chunks_exact(src_size).enumerate() {
        let value = source.decode(chunk, src_order);
        let dst = conversion_output_window(out, idx, dst_size)?;
        if dst_size == 4 {
            // Cast straight to f32: going through f64 rounds twice and can
            // land one ULP off for integers wider than 53 bits.
            let value = match value {
                IntegerValue::Signed(value) => value as f32,
                IntegerValue::Unsigned(value) => value as f32,
            };
            dst.copy_from_slice(&value.to_ne_bytes());
            maybe_swap_elements(dst, 4, dst_order);
        } else {
            let value = match value {
                IntegerValue::Signed(value) => value as f64,
                IntegerValue::Unsigned(value) => value as f64,
            };
            write_float_ordered(dst, value, dst_order)?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn convert_integer_to_float_bytes_to_order(
    bytes: &[u8],
    src_size: usize,
    src_signed: bool,
    src_order: Option<ByteOrder>,
    dst_size: usize,
    dst_order: Option<ByteOrder>,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    validate_float_size(dst_size, "target")?;
    convert_integer_to_float_bytes_to_order_into(
        bytes,
        IntegerLayout::full(src_size, src_signed),
        src_order,
        FloatTarget {
            size: dst_size,
            order: dst_order,
            layout: None,
        },
        &mut out,
    )?;
    Ok(out)
}

fn convert_integer_to_float_bytes_to_order_into(
    bytes: &[u8],
    source: IntegerLayout,
    src_order: Option<ByteOrder>,
    destination: FloatTarget,
    out: &mut Vec<u8>,
) -> Result<()> {
    let src_size = source.size;
    if src_size == 0 || src_size > 16 {
        return Err(Error::Unsupported(
            "integer-to-float conversion supports 1..=16 byte integer payloads".into(),
        ));
    }
    let dst_size = destination.size;
    converted_element_count(bytes.len(), src_size)?;
    let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
    if let Some(layout) = destination.layout {
        for (src, dst) in bytes
            .chunks_exact(src_size)
            .zip(next.chunks_exact_mut(dst_size))
        {
            let (negative, magnitude) = match source.decode(src, src_order) {
                IntegerValue::Signed(value) => (value < 0, value.unsigned_abs()),
                IntegerValue::Unsigned(value) => (false, value),
            };
            let bits = layout.pack_finite(negative, magnitude, 0, FloatRounding::Integer);
            write_uint_ordered(dst, bits, destination.order);
        }
    } else {
        convert_integer_to_float_bytes_into(
            bytes,
            source,
            src_order,
            &mut next,
            dst_size,
            destination.order,
        )?;
    }
    *out = next;
    Ok(())
}

#[cfg(test)]
fn convert_float_to_integer_bytes(
    bytes: &[u8],
    src_size: usize,
    src_order: Option<ByteOrder>,
    dst_size: usize,
    dst_signed: bool,
) -> Result<Vec<u8>> {
    convert_float_to_integer_bytes_to_order(bytes, src_size, src_order, dst_size, dst_signed, None)
}

fn convert_float_source_to_integer_bytes_into(
    bytes: &[u8],
    source: FloatSource,
    src_order: Option<ByteOrder>,
    out: &mut [u8],
    destination: IntegerLayout,
    dst_order: Option<ByteOrder>,
) -> Result<()> {
    let dst_size = destination.size;
    if dst_size == 0 || dst_size > 16 {
        return Err(Error::Unsupported(
            "float-to-integer conversion supports 1..=16 byte integer targets".into(),
        ));
    }
    validate_conversion_buffers(bytes, source.size, out, dst_size, "source float")?;
    for (idx, chunk) in bytes.chunks_exact(source.size).enumerate() {
        let bits = if let Some(layout) = source.layout {
            let components = float_layout_components(read_unsigned(chunk, src_order), layout);
            clamp_integer(
                truncate_float_components(components),
                destination.precision,
                destination.signed,
            )
        } else {
            let value = read_float_source(chunk, source, src_order)?;
            clamp_float_to_integer(value, destination.precision, destination.signed)
        };
        let dst = conversion_output_window(out, idx, dst_size)?;
        write_uint_ordered(dst, destination.pack(bits), dst_order);
    }
    Ok(())
}

fn truncate_float_components(components: FloatComponents) -> IntegerValue {
    let magnitude = match components.magnitude {
        FloatMagnitude::Nan | FloatMagnitude::Finite { significand: 0, .. } => 0,
        FloatMagnitude::Infinity => u128::MAX,
        FloatMagnitude::Finite {
            significand,
            binary_exponent,
            ..
        } => {
            if binary_exponent <= -128 {
                0
            } else if binary_exponent < 0 {
                significand >> (-binary_exponent as u32)
            } else if binary_exponent >= 128 || significand > u128::MAX >> (binary_exponent as u32)
            {
                u128::MAX
            } else {
                significand << (binary_exponent as u32)
            }
        }
    };
    if components.negative {
        IntegerValue::Signed(i128::try_from(magnitude).map_or(i128::MIN, |magnitude| -magnitude))
    } else {
        IntegerValue::Unsigned(magnitude)
    }
}

#[cfg(test)]
fn convert_float_to_integer_bytes_to_order(
    bytes: &[u8],
    src_size: usize,
    src_order: Option<ByteOrder>,
    dst_size: usize,
    dst_signed: bool,
    dst_order: Option<ByteOrder>,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    validate_float_size(src_size, "source")?;
    convert_float_to_integer_bytes_to_order_into(
        bytes,
        FloatSource {
            size: src_size,
            layout: None,
        },
        src_order,
        IntegerLayout::full(dst_size, dst_signed),
        dst_order,
        &mut out,
    )?;
    Ok(out)
}

fn convert_float_to_integer_bytes_to_order_into(
    bytes: &[u8],
    source: FloatSource,
    src_order: Option<ByteOrder>,
    destination: IntegerLayout,
    dst_order: Option<ByteOrder>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let dst_size = destination.size;
    let src_size = source.size;
    if dst_size == 0 || dst_size > 16 {
        return Err(Error::Unsupported(
            "float-to-integer conversion supports 1..=16 byte integer targets".into(),
        ));
    }
    if !bytes.len().is_multiple_of(src_size) {
        return Err(Error::InvalidFormat(format!(
            "byte count {} is not a multiple of source float size {src_size}",
            bytes.len()
        )));
    }
    let mut next = zeroed_conversion_output(bytes.len(), src_size, dst_size)?;
    convert_float_source_to_integer_bytes_into(
        bytes,
        source,
        src_order,
        &mut next,
        destination,
        dst_order,
    )?;
    *out = next;
    Ok(())
}

fn conversion_output_len(byte_len: usize, src_size: usize, dst_size: usize) -> Result<usize> {
    (byte_len / src_size)
        .checked_mul(dst_size)
        .ok_or_else(|| Error::InvalidFormat("conversion output size overflow".into()))
}

fn zeroed_conversion_output(byte_len: usize, src_size: usize, dst_size: usize) -> Result<Vec<u8>> {
    let len = conversion_output_len(byte_len, src_size, dst_size)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|err| {
        Error::InvalidFormat(format!(
            "datatype conversion output allocation failed: {err}"
        ))
    })?;
    out.resize(len, 0);
    Ok(out)
}

fn converted_element_count(byte_len: usize, src_size: usize) -> Result<usize> {
    if src_size == 0 {
        return Err(Error::InvalidFormat(
            "conversion source element size is zero".into(),
        ));
    }
    if !byte_len.is_multiple_of(src_size) {
        return Err(Error::InvalidFormat(format!(
            "byte count {byte_len} is not a multiple of source element size {src_size}"
        )));
    }
    Ok(byte_len / src_size)
}

fn validate_integer_conversion_buffers(
    bytes: &[u8],
    src_size: usize,
    out: &[u8],
    dst_size: usize,
) -> Result<()> {
    if src_size == 0 || dst_size == 0 || src_size > 16 || dst_size > 16 {
        return Err(Error::Unsupported(
            "integer conversion supports 1..=16 byte integer payloads".into(),
        ));
    }
    validate_conversion_buffers(bytes, src_size, out, dst_size, "source integer")
}

fn validate_conversion_buffers(
    bytes: &[u8],
    src_size: usize,
    out: &[u8],
    dst_size: usize,
    source_name: &str,
) -> Result<()> {
    if !bytes.len().is_multiple_of(src_size) {
        return Err(Error::InvalidFormat(format!(
            "byte count {} is not a multiple of {source_name} size {src_size}",
            bytes.len()
        )));
    }
    let expected = conversion_output_len(bytes.len(), src_size, dst_size)?;
    if out.len() != expected {
        return Err(Error::InvalidFormat(format!(
            "conversion output buffer has {} bytes, expected {expected}",
            out.len()
        )));
    }
    Ok(())
}

fn conversion_output_window(out: &mut [u8], idx: usize, dst_size: usize) -> Result<&mut [u8]> {
    let start = idx
        .checked_mul(dst_size)
        .ok_or_else(|| Error::InvalidFormat("conversion output offset overflow".into()))?;
    let end = start
        .checked_add(dst_size)
        .ok_or_else(|| Error::InvalidFormat("conversion output offset overflow".into()))?;
    out.get_mut(start..end)
        .ok_or_else(|| Error::InvalidFormat("conversion output offset out of bounds".into()))
}

fn validate_float_size(size: usize, role: &str) -> Result<()> {
    if matches!(size, 4 | 8) {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "floating-point conversion supports 4- and 8-byte {role} payloads, got {size}"
        )))
    }
}

fn read_float(bytes: &[u8], size: usize, byte_order: Option<ByteOrder>) -> Result<f64> {
    let input = bytes
        .get(..size)
        .ok_or_else(|| Error::InvalidFormat("floating-point payload is truncated".into()))?;
    let mut raw = [0u8; 8];
    raw[..size].copy_from_slice(input);
    maybe_swap_elements(&mut raw[..size], size, byte_order);
    match size {
        4 => {
            let arr: [u8; 4] = raw[..4]
                .try_into()
                .map_err(|_| Error::InvalidFormat("float32 payload size mismatch".into()))?;
            Ok(f32::from_ne_bytes(arr) as f64)
        }
        8 => {
            let arr: [u8; 8] = raw;
            Ok(f64::from_ne_bytes(arr))
        }
        _ => Err(Error::Unsupported(format!(
            "floating-point conversion supports 4- and 8-byte payloads, got {size}"
        ))),
    }
}

fn read_float_source(
    bytes: &[u8],
    source: FloatSource,
    byte_order: Option<ByteOrder>,
) -> Result<f64> {
    let Some(layout) = source.layout else {
        return read_float(bytes, source.size, byte_order);
    };
    let input = bytes
        .get(..source.size)
        .ok_or_else(|| Error::InvalidFormat("floating-point payload is truncated".into()))?;
    Ok(f64::from_bits(decode_float_layout(
        read_unsigned(input, byte_order),
        layout,
        11,
        52,
    )))
}

struct FloatComponents {
    negative: bool,
    magnitude: FloatMagnitude,
}

enum FloatMagnitude {
    Finite {
        significand: u128,
        binary_exponent: i128,
        subnormal: bool,
    },
    Infinity,
    Nan,
}

fn float_layout_components(raw: u128, layout: FloatLayout) -> FloatComponents {
    let fields = layout.fields;
    let negative = (raw >> fields.sign_position) & 1 != 0;
    let exponent_max = unsigned_max(usize::from(fields.exponent_size));
    let exponent = (raw >> fields.exponent_position) & exponent_max;
    let mantissa =
        (raw >> fields.mantissa_position) & unsigned_max(usize::from(fields.mantissa_size));
    let explicit = layout.normalization == FloatNormalization::Explicit;
    if exponent == exponent_max {
        let explicit_leading_one = 1_u128 << (fields.mantissa_size - 1);
        let nan = mantissa != 0 && !(explicit && mantissa == explicit_leading_one);
        let magnitude = if nan {
            FloatMagnitude::Nan
        } else {
            FloatMagnitude::Infinity
        };
        return FloatComponents {
            negative,
            magnitude,
        };
    }

    let significand = if !explicit && exponent != 0 {
        (1_u128 << fields.mantissa_size) | mantissa
    } else {
        mantissa
    };
    let binary_exponent = exponent as i128 + i128::from(explicit || exponent == 0)
        - i128::from(layout.exponent_bias)
        - i128::from(fields.mantissa_size);
    FloatComponents {
        negative,
        magnitude: FloatMagnitude::Finite {
            significand,
            binary_exponent,
            subnormal: exponent == 0,
        },
    }
}

fn decode_float_layout(
    raw: u128,
    layout: FloatLayout,
    exponent_bits: u32,
    fraction_bits: u32,
) -> u64 {
    let components = float_layout_components(raw, layout);
    let sign = u64::from(components.negative) << (exponent_bits + fraction_bits);
    let output_infinity = ((1_u64 << exponent_bits) - 1) << fraction_bits;
    let (significand, scale) = match components.magnitude {
        FloatMagnitude::Finite {
            significand,
            binary_exponent,
            ..
        } => (significand, binary_exponent),
        FloatMagnitude::Infinity => return sign | output_infinity,
        FloatMagnitude::Nan => return sign | output_infinity | (1 << (fraction_bits - 1)),
    };
    if significand == 0 {
        return sign;
    }
    let leading_bit = 127 - significand.leading_zeros();
    let exponent = scale.saturating_add(i128::from(leading_bit));
    let output_bias = (1_i128 << (exponent_bits - 1)) - 1;
    if exponent > output_bias {
        return sign | output_infinity;
    }
    if exponent >= 1 - output_bias {
        let fraction = if leading_bit > fraction_bits {
            round_float_right(significand, leading_bit - fraction_bits) as u64
        } else {
            (significand << (fraction_bits - leading_bit)) as u64
        };
        let biased = (exponent + output_bias) as u64;
        let magnitude = ((biased - 1) << fraction_bits) + fraction;
        return sign | magnitude;
    }

    // A subnormal encodes its significand in units of the smallest value.
    // Round at that precision directly instead of scaling a rounded float.
    let shift = 1 - output_bias - i128::from(fraction_bits) - scale;
    let magnitude = if shift > 128 {
        0
    } else if shift > 0 {
        round_float_right(significand, shift as u32) as u64
    } else {
        (significand << (-shift) as u32) as u64
    };
    sign | magnitude
}

fn round_float_right(significand: u128, shift: u32) -> u128 {
    let halfway = 1_u128 << (shift - 1);
    if shift == 128 {
        return u128::from(significand > halfway);
    }
    let rounded = significand >> shift;
    let discarded = significand & ((1_u128 << shift) - 1);
    rounded + u128::from(discarded > halfway || (discarded == halfway && rounded & 1 != 0))
}

fn write_float_ordered(bytes: &mut [u8], value: f64, byte_order: Option<ByteOrder>) -> Result<()> {
    match bytes.len() {
        4 => bytes.copy_from_slice(&(value as f32).to_ne_bytes()),
        8 => bytes.copy_from_slice(&value.to_ne_bytes()),
        size => {
            return Err(Error::Unsupported(format!(
                "floating-point conversion supports 4- and 8-byte targets, got {size}"
            )));
        }
    }
    maybe_swap_elements(bytes, bytes.len(), byte_order);
    Ok(())
}

#[derive(Clone, Copy)]
struct FloatTarget {
    size: usize,
    order: Option<ByteOrder>,
    layout: Option<PackedFloatTarget>,
}

#[derive(Clone, Copy)]
struct PackedFloatTarget {
    fields: FloatFields,
    exponent_bias: i64,
    max_exponent: u128,
    mantissa_mask: u128,
    padding: u128,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FloatRounding {
    Normal,
    Subnormal,
    Integer,
}

fn ieee_float_layout(size: usize) -> FloatLayout {
    let (exponent_size, mantissa_size, exponent_bias) = match size {
        4 => (8, 23, 127),
        8 => (11, 52, 1023),
        _ => unreachable!("standard floating-point width was validated"),
    };
    FloatLayout {
        fields: FloatFields {
            sign_position: (size * 8 - 1) as u8,
            exponent_position: mantissa_size,
            exponent_size,
            mantissa_position: 0,
            mantissa_size,
        },
        exponent_bias,
        normalization: FloatNormalization::Implied,
    }
}

impl FloatTarget {
    fn from_datatype(datatype: &DatatypeMessage, size: usize) -> Result<Self> {
        let order = datatype.byte_order();
        if is_standard_float_layout(datatype, size) {
            return Ok(Self {
                size,
                order,
                layout: None,
            });
        }
        let layout = FloatLayout::from_datatype(datatype, size)?;
        if layout.normalization != FloatNormalization::Implied
            || datatype.internal_padding() != Some(0)
        {
            return Err(Error::Unsupported(
                "custom float destinations require implied normalization and zero internal padding"
                    .into(),
            ));
        }
        let offset =
            usize::from(datatype.bit_offset().ok_or_else(|| {
                Error::InvalidFormat("floating-point bit offset is missing".into())
            })?);
        let precision =
            usize::from(datatype.precision().ok_or_else(|| {
                Error::InvalidFormat("floating-point precision is missing".into())
            })?);
        if precision == 0 || offset + precision > size * 8 {
            return Err(Error::InvalidFormat(
                "floating-point precision window exceeds destination storage".into(),
            ));
        }
        let fields = layout.fields;
        let field_bits = (1u128 << fields.sign_position)
            | (unsigned_max(usize::from(fields.exponent_size)) << fields.exponent_position)
            | (unsigned_max(usize::from(fields.mantissa_size)) << fields.mantissa_position);
        let precision_bits = unsigned_max(offset + precision) & !unsigned_max(offset);
        if field_bits.count_ones()
            != 1 + u32::from(fields.exponent_size) + u32::from(fields.mantissa_size)
            || field_bits & !precision_bits != 0
        {
            return Err(Error::InvalidFormat(
                "floating-point destination fields overlap or exceed its precision window".into(),
            ));
        }
        let mut padding = 0;
        if datatype.class_bits[0] & 0x02 != 0 {
            padding |= unsigned_max(offset);
        }
        if datatype.class_bits[0] & 0x04 != 0 {
            padding |= unsigned_max(size * 8) & !unsigned_max(offset + precision);
        }
        Ok(Self {
            size,
            order,
            layout: Some(PackedFloatTarget::new(layout, padding)),
        })
    }
}

impl PackedFloatTarget {
    fn new(layout: FloatLayout, padding: u128) -> Self {
        let fields = layout.fields;
        Self {
            fields,
            exponent_bias: i64::from(layout.exponent_bias),
            max_exponent: unsigned_max(usize::from(fields.exponent_size)),
            mantissa_mask: unsigned_max(usize::from(fields.mantissa_size)),
            padding,
        }
    }

    fn pack_components(self, components: FloatComponents) -> u128 {
        let negative = components.negative;
        match components.magnitude {
            FloatMagnitude::Finite {
                significand,
                binary_exponent,
                subnormal,
            } => {
                let rounding = if subnormal {
                    FloatRounding::Subnormal
                } else {
                    FloatRounding::Normal
                };
                self.pack_finite(negative, significand, binary_exponent, rounding)
            }
            FloatMagnitude::Infinity => self.pack(negative, self.max_exponent, 0),
            FloatMagnitude::Nan => self.pack(negative, self.max_exponent, self.mantissa_mask),
        }
    }

    fn pack(self, negative: bool, exponent: u128, mantissa: u128) -> u128 {
        self.padding
            | (u128::from(negative) << self.fields.sign_position)
            | (exponent << self.fields.exponent_position)
            | (mantissa << self.fields.mantissa_position)
    }

    // The input magnitude is exactly significand * 2^binary_exponent.
    fn pack_finite(
        self,
        negative: bool,
        significand: u128,
        binary_exponent: i128,
        rounding: FloatRounding,
    ) -> u128 {
        if significand == 0 {
            return self.pack(negative, 0, 0);
        }
        let from_integer = rounding == FloatRounding::Integer;
        let mantissa_bits = i128::from(self.fields.mantissa_size);
        let leading = i128::from(127 - significand.leading_zeros());
        let exponent = binary_exponent.saturating_add(leading + i128::from(self.exponent_bias));
        let max_exponent = self.max_exponent as i128;
        if exponent > max_exponent || (!from_integer && exponent == max_exponent) {
            return self.pack(negative, self.max_exponent, 0);
        }

        let fraction = significand ^ (1u128 << leading);
        if exponent <= 0 && !from_integer {
            // HDF5 places the leading bit separately for a subnormal result.
            // A carry while rounding the remaining fraction does not move it.
            let leading_position = mantissa_bits + exponent - 1;
            let mantissa = if leading_position >= 0 {
                let leading_bit = 1u128 << leading_position;
                let fraction = rescale_significand(fraction, leading_position - leading, false);
                leading_bit | (fraction & (leading_bit - 1))
            } else {
                u128::from(leading_position == -1)
            };
            return self.pack(negative, 0, mantissa);
        }

        let mantissa = rescale_significand(fraction, mantissa_bits - leading, from_integer);
        if mantissa <= self.mantissa_mask {
            return self.pack(negative, exponent as u128, mantissa);
        }
        if rounding == FloatRounding::Subnormal {
            return self.pack(negative, exponent as u128, 0);
        }
        if exponent == max_exponent - 1 && !from_integer {
            // HDF5 retains the greatest finite value when float rounding alone
            // would overflow it.
            return self.pack(negative, exponent as u128, self.mantissa_mask);
        }
        self.pack(negative, (exponent + 1).min(max_exponent) as u128, 0)
    }
}

fn rescale_significand(significand: u128, shift: i128, ties_to_even: bool) -> u128 {
    if shift >= 0 {
        return significand << shift;
    }
    let discarded_bits = -shift;
    if discarded_bits > 128 {
        return 0;
    }
    let truncated = significand.checked_shr(discarded_bits as u32).unwrap_or(0);
    let halfway = 1u128 << (discarded_bits - 1);
    let discarded = significand & (halfway | (halfway - 1));
    truncated
        + u128::from(
            discarded > halfway || (discarded == halfway && (!ties_to_even || truncated & 1 != 0)),
        )
}

fn clamp_float_to_integer(value: f64, bits: usize, dst_signed: bool) -> u128 {
    if dst_signed {
        let (min, max) = signed_bounds(bits);
        if value.is_nan() {
            return 0;
        }
        let clamped = if value.is_infinite() && value.is_sign_negative() {
            min
        } else if value.is_infinite() {
            max
        } else if value <= min as f64 {
            min
        } else if value >= max as f64 {
            max
        } else {
            value.trunc() as i128
        };
        signed_to_raw(clamped, bits)
    } else {
        let max = unsigned_max(bits);
        if value.is_nan() || value <= 0.0 {
            0
        } else if value.is_infinite() || value >= max as f64 {
            max
        } else {
            value.trunc() as u128
        }
    }
}

pub(crate) fn maybe_swap_elements(
    bytes: &mut [u8],
    element_size: usize,
    byte_order: Option<ByteOrder>,
) {
    if element_size <= 1 {
        return;
    }

    if byte_order_requires_swap(byte_order) {
        for chunk in bytes.chunks_exact_mut(element_size) {
            chunk.reverse();
        }
    }
}

fn byte_order_requires_swap(byte_order: Option<ByteOrder>) -> bool {
    match byte_order {
        Some(ByteOrder::BigEndian) => cfg!(target_endian = "little"),
        Some(ByteOrder::LittleEndian) => cfg!(target_endian = "big"),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::writer::DtypeSpec;

    fn fixed_type(size: u32, signed: bool, order: ByteOrder) -> DatatypeMessage {
        let mut class_bits = [0u8; 3];
        if matches!(order, ByteOrder::BigEndian) {
            class_bits[0] |= 0x01;
        }
        if signed {
            class_bits[0] |= 0x08;
        }
        DatatypeMessage {
            version: 1,
            class: DatatypeClass::FixedPoint,
            class_bits,
            size,
            properties: [0u16.to_le_bytes(), ((size * 8) as u16).to_le_bytes()].concat(),
        }
    }

    fn float_type(size: u32, order: ByteOrder) -> DatatypeMessage {
        let spec = match size {
            4 => DtypeSpec::F32,
            8 => DtypeSpec::F64,
            _ => {
                return DatatypeMessage {
                    version: 1,
                    class: DatatypeClass::FloatingPoint,
                    class_bits: [0; 3],
                    size,
                    properties: Vec::new(),
                };
            }
        };
        let mut bytes = spec
            .encode()
            .expect("floating-point datatype should encode");
        if matches!(order, ByteOrder::BigEndian) {
            bytes[1] |= 0x01;
        }
        DatatypeMessage::decode(&bytes).expect("floating-point datatype should decode")
    }

    fn time_type(size: u32, order: ByteOrder) -> DatatypeMessage {
        let mut class_bits = [0u8; 3];
        if matches!(order, ByteOrder::BigEndian) {
            class_bits[0] |= 0x01;
        }
        DatatypeMessage {
            version: 1,
            class: DatatypeClass::Time,
            class_bits,
            size,
            properties: ((size * 8) as u16).to_le_bytes().to_vec(),
        }
    }

    fn bitfield_type(size: u32, order: ByteOrder) -> DatatypeMessage {
        let mut class_bits = [0u8; 3];
        if matches!(order, ByteOrder::BigEndian) {
            class_bits[0] |= 0x01;
        }
        DatatypeMessage {
            version: 1,
            class: DatatypeClass::BitField,
            class_bits,
            size,
            properties: vec![0, 0, (size * 8) as u8, 0],
        }
    }

    fn array_type(dims: &[u32], base: DtypeSpec) -> DatatypeMessage {
        let bytes = DtypeSpec::Array {
            dims: dims.to_vec(),
            base: Box::new(base),
        }
        .encode()
        .expect("array datatype should encode");
        DatatypeMessage::decode(&bytes).expect("array datatype should decode")
    }

    fn encoded_big_endian_u16_type() -> Vec<u8> {
        let mut bytes = DtypeSpec::U16
            .encode()
            .expect("fixed-point datatype should encode");
        bytes[1] |= 0x01;
        DatatypeMessage::decode(&bytes).expect("patched big-endian fixed-point type should decode");
        bytes
    }

    #[test]
    fn reads_big_endian_u128_same_size() {
        let datatype = fixed_type(16, false, ByteOrder::BigEndian);
        let conversion = ReadConversion::for_dataset::<u128>(&datatype).unwrap();
        let raw = 0x0102_0304_0506_0708_1112_1314_1516_1718u128.to_be_bytes();
        let values = conversion.bytes_into_vec::<u128>(raw.to_vec()).unwrap();
        assert_eq!(values, vec![0x0102_0304_0506_0708_1112_1314_1516_1718u128]);
    }

    #[test]
    fn sign_extends_i64_to_i128() {
        let datatype = fixed_type(8, true, ByteOrder::LittleEndian);
        let conversion = ReadConversion::for_dataset::<i128>(&datatype).unwrap();
        let raw = (-42i64).to_le_bytes();
        let values = conversion.bytes_into_vec::<i128>(raw.to_vec()).unwrap();
        assert_eq!(values, vec![-42i128]);
    }

    #[test]
    fn converted_numeric_vec_writes_final_typed_storage() {
        let datatype = fixed_type(2, true, ByteOrder::LittleEndian);
        let conversion = ReadConversion::for_dataset::<i32>(&datatype).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(-7i16).to_le_bytes());
        raw.extend_from_slice(&42i16.to_le_bytes());
        let values = conversion.bytes_into_vec::<i32>(raw).unwrap();
        assert_eq!(values, vec![-7, 42]);
    }

    #[test]
    fn numeric_conversion_preserves_output_on_wrong_output_length() {
        let datatype = fixed_type(4, true, ByteOrder::LittleEndian);
        let conversion = ReadConversion::for_dataset::<i16>(&datatype).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&10i32.to_le_bytes());
        raw.extend_from_slice(&20i32.to_le_bytes());
        raw.extend_from_slice(&30i32.to_le_bytes());
        let mut out = [-7i16, -8];

        let err = conversion.bytes_into_slice(&raw, &mut out).unwrap_err();
        assert!(
            err.to_string().contains("conversion output buffer"),
            "unexpected error: {err}"
        );
        assert_eq!(out, [-7, -8]);
    }

    #[test]
    fn converted_scalar_writes_stack_storage() {
        let datatype = fixed_type(2, false, ByteOrder::LittleEndian);
        let conversion = ReadConversion::for_dataset::<u32>(&datatype).unwrap();
        let raw = 513u16.to_le_bytes();
        let value = conversion.bytes_to_scalar_from_slice::<u32>(&raw).unwrap();
        assert_eq!(value, 513);
    }

    #[test]
    fn clamps_float_to_u128_without_128_bit_shift_overflow() {
        let datatype = float_type(8, ByteOrder::LittleEndian);
        let conversion = ReadConversion::for_dataset::<u128>(&datatype).unwrap();
        let raw = f64::INFINITY.to_le_bytes();
        let values = conversion.bytes_into_vec::<u128>(raw.to_vec()).unwrap();
        assert_eq!(values, vec![u128::MAX]);
    }

    #[test]
    fn clamps_unsigned_to_i128_without_128_bit_shift_overflow() {
        let datatype = fixed_type(16, false, ByteOrder::LittleEndian);
        let conversion = ReadConversion::for_dataset::<i128>(&datatype).unwrap();
        let raw = u128::MAX.to_le_bytes();
        let values = conversion.bytes_into_vec::<i128>(raw.to_vec()).unwrap();
        assert_eq!(values, vec![i128::MAX]);
    }

    #[test]
    fn converts_time_datatype_between_integer_payloads() {
        let source = time_type(8, ByteOrder::BigEndian);
        let destination = fixed_type(4, false, ByteOrder::LittleEndian);
        let mut raw = Vec::new();
        raw.extend_from_slice(&1u64.to_be_bytes());
        raw.extend_from_slice(&5_000_000_000u64.to_be_bytes());

        let converted = convert_between_datatypes(&raw, &source, &destination).unwrap();
        let values = converted
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![1, u32::MAX]);
    }

    #[test]
    fn converts_time_datatype_to_float_payloads() {
        let source = time_type(4, ByteOrder::LittleEndian);
        let destination = float_type(8, ByteOrder::BigEndian);
        let mut raw = Vec::new();
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&1_700_000_000u32.to_le_bytes());

        let converted = convert_between_datatypes(&raw, &source, &destination).unwrap();
        let values = converted
            .chunks_exact(8)
            .map(|chunk| f64::from_be_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![0.0, 1_700_000_000.0]);
    }

    #[test]
    fn converts_enum_and_bitfield_integer_like_payloads() {
        let enum_source =
            DatatypeMessage::enum_create(fixed_type(2, false, ByteOrder::LittleEndian)).unwrap();
        let unsigned_enum_dest = fixed_type(4, false, ByteOrder::LittleEndian);
        let mut enum_raw = Vec::new();
        enum_raw.extend_from_slice(&2u16.to_le_bytes());
        enum_raw.extend_from_slice(&300u16.to_le_bytes());

        let enum_converted =
            convert_between_datatypes(&enum_raw, &enum_source, &unsigned_enum_dest)
                .expect("enum base integers should use the integer conversion path");
        let enum_values = enum_converted
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(enum_values, vec![2, 300]);

        let bitfield_source = bitfield_type(2, ByteOrder::BigEndian);
        let unsigned_dest = fixed_type(1, false, ByteOrder::LittleEndian);
        let mut bitfield_raw = Vec::new();
        bitfield_raw.extend_from_slice(&0x00abu16.to_be_bytes());
        bitfield_raw.extend_from_slice(&0x01ffu16.to_be_bytes());

        let bitfield_converted =
            convert_between_datatypes(&bitfield_raw, &bitfield_source, &unsigned_dest)
                .expect("bitfield payloads should convert as unsigned integer-like data");
        assert_eq!(bitfield_converted, vec![0xab, 0xff]);
    }

    #[test]
    fn converts_array_datatype_base_numeric_payloads() {
        let source = array_type(&[2, 3], DtypeSpec::I16);
        let destination = array_type(&[2, 3], DtypeSpec::I32);
        let mut raw = Vec::new();
        for value in [-3i16, -1, 0, 1, 127, 128, 255, 256, i16::MAX, -4, -5, -6] {
            raw.extend_from_slice(&value.to_le_bytes());
        }

        let converted = convert_between_datatypes(&raw, &source, &destination).unwrap();
        let values = converted
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(
            values,
            vec![
                -3,
                -1,
                0,
                1,
                127,
                128,
                255,
                256,
                i16::MAX as i32,
                -4,
                -5,
                -6
            ]
        );
    }

    #[test]
    fn converts_array_datatype_base_byte_order_payloads() {
        let source = DatatypeMessage {
            version: 3,
            class: DatatypeClass::Array,
            class_bits: [0, 0, 0],
            size: 8,
            properties: {
                let mut properties = vec![2];
                properties.extend_from_slice(&2u32.to_le_bytes());
                properties.extend_from_slice(&2u32.to_le_bytes());
                properties.extend_from_slice(&encoded_big_endian_u16_type());
                properties
            },
        };
        let destination = array_type(&[2, 2], DtypeSpec::U16);
        let mut raw = Vec::new();
        for value in [1u16, 0x0203, 0x1020, 0xff00] {
            raw.extend_from_slice(&value.to_be_bytes());
        }

        let converted = convert_between_datatypes(&raw, &source, &destination).unwrap();
        let values = converted
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![1, 0x0203, 0x1020, 0xff00]);
    }

    #[test]
    fn rejects_zero_sized_float_source_without_panicking() {
        let err = convert_float_bytes(&[], 0, Some(ByteOrder::LittleEndian), 4).unwrap_err();
        assert!(err
            .to_string()
            .contains("floating-point conversion supports 4- and 8-byte source payloads"));

        let err = convert_float_to_integer_bytes(&[], 0, Some(ByteOrder::LittleEndian), 4, true)
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("floating-point conversion supports 4- and 8-byte source payloads"));
    }

    #[test]
    fn rejects_zero_sized_integer_source_for_integer_to_float_without_panicking() {
        let err = convert_integer_to_float_bytes(&[], 0, true, Some(ByteOrder::LittleEndian), 4)
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("integer-to-float conversion supports 1..=16 byte integer payloads"));
    }

    #[test]
    fn conversion_output_window_rejects_overflow_and_out_of_bounds() {
        let mut out = vec![0u8; 4];

        let err = conversion_output_window(&mut out, usize::MAX, 2).unwrap_err();
        assert!(
            err.to_string()
                .contains("conversion output offset overflow"),
            "unexpected error: {err}"
        );

        let err = conversion_output_window(&mut out, 2, 4).unwrap_err();
        assert!(
            err.to_string()
                .contains("conversion output offset out of bounds"),
            "unexpected error: {err}"
        );

        assert_eq!(conversion_output_window(&mut out, 1, 2).unwrap().len(), 2);
    }
}
