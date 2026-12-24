use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use crate::error::{Error, Result};
use crate::format::messages::datatype::{
    ArrayDims, ByteOrder, CompoundField, CompoundFieldView, CompoundFields, DatatypeClass,
    DatatypeMessage, EnumMemberOrder, EnumMembers, FloatFields,
};
use crate::hl::plist::datatype_create::DatatypeCreate;

#[derive(Debug, Clone)]
pub struct RuntimeDatatype {
    pub name: Option<String>,
    pub message: DatatypeMessage,
    pub locked: bool,
    pub committed: bool,
    pub immutable: bool,
    pub loc: Option<String>,
    pub force_conv: bool,
    pub owned_vol_obj: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct DatatypeRegistry {
    named: BTreeMap<String, RuntimeDatatype>,
    paths: BTreeMap<(u8, u8), String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H5TBitSearchDirection {
    Lsb,
    Msb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H5TDetectedOrder {
    LittleEndian,
    BigEndian,
    Vax,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H5TConvFloatSpecval {
    Regular,
    PosZero,
    NegZero,
    PosInf,
    NegInf,
    Nan,
}

/// Internal helper `default_message`.
fn default_message(class: DatatypeClass, size: u32) -> DatatypeMessage {
    let props_len = match class {
        DatatypeClass::FixedPoint | DatatypeClass::BitField => 4,
        DatatypeClass::FloatingPoint => 12,
        _ => 0,
    };
    let size = size.max(1);
    let mut properties = vec![0; props_len];
    if matches!(class, DatatypeClass::FixedPoint | DatatypeClass::BitField) {
        // A fresh integer/bitfield uses all of its bits (offset 0,
        // precision 8*size), like libhdf5's types; precision 0 is invalid.
        let precision = u16::try_from(u64::from(size) * 8).unwrap_or(u16::MAX);
        properties[2..4].copy_from_slice(&precision.to_le_bytes());
    }
    DatatypeMessage {
        version: 1,
        class,
        class_bits: [0, 0, 0],
        size,
        properties,
    }
}

fn compound_field_from_view(field: CompoundFieldView<'_>) -> CompoundField {
    CompoundField {
        name: field.name.into_owned(),
        byte_offset: field.byte_offset,
        size: field.size,
        class: field.class,
        byte_order: field.byte_order,
        datatype: Box::new(field.datatype),
    }
}

fn collect_compound_fields(message: &DatatypeMessage) -> Result<Vec<CompoundField>> {
    message
        .compound_fields_iter()?
        .map(|field| field.map(compound_field_from_view))
        .collect()
}

/// Whether a datatype may no longer be modified: locked (predefined),
/// immutable, or committed (libhdf5 refuses changes unless the type's state
/// is `H5T_STATE_TRANSIENT`).
fn is_read_only(dtype: &RuntimeDatatype) -> bool {
    dtype.locked || dtype.immutable || dtype.committed
}

fn enum_has_members(message: &DatatypeMessage) -> Result<bool> {
    Ok(message.enum_members_iter()?.next().transpose()?.is_some())
}

impl RuntimeDatatype {
    /// Construct a runtime datatype of the given class and size.
    pub fn new(class: DatatypeClass, size: u32) -> Self {
        Self {
            name: None,
            message: default_message(class, size),
            locked: false,
            committed: false,
            immutable: false,
            loc: None,
            force_conv: false,
            owned_vol_obj: None,
        }
    }
}

/// Initialize the datatype subsystem.
#[allow(non_snake_case)]
pub fn H5T_init() -> bool {
    true
}

/// Initialize the datatype subsystem.
#[allow(non_snake_case)]
pub fn H5T__init_inf() {}

/// Initialize the datatype package.
#[allow(non_snake_case)]
pub fn H5T__init_package() -> bool {
    H5T_init()
}

/// Terminate the datatype package and release its resources.
#[allow(non_snake_case)]
pub fn H5T_top_term_package() {}

/// Terminate the datatype package and release its resources.
#[allow(non_snake_case)]
pub fn H5T_term_package() {}

/// Unlock a datatype.
#[allow(non_snake_case)]
pub fn H5T__unlock_cb(dtype: &mut RuntimeDatatype) {
    dtype.locked = false;
}

/// Close callback for datatype objects.
#[allow(non_snake_case)]
pub fn H5T__close_cb(_dtype: RuntimeDatatype) {}

/// Create a new datatype.
#[allow(non_snake_case)]
pub fn H5Tcreate(class: DatatypeClass, size: u32) -> RuntimeDatatype {
    RuntimeDatatype::new(class, size)
}

/// Allocate storage for a datatype.
#[allow(non_snake_case)]
pub fn H5T__alloc(class: DatatypeClass, size: u32) -> RuntimeDatatype {
    H5Tcreate(class, size)
}

/// Free a datatype's in-memory resources.
#[allow(non_snake_case)]
pub fn H5T__free(_dtype: RuntimeDatatype) {}

/// Close a datatype.
#[allow(non_snake_case)]
pub fn H5T_close_real(dtype: RuntimeDatatype) {
    H5T__free(dtype);
}

/// Close a datatype.
#[allow(non_snake_case)]
pub fn H5T_close(dtype: RuntimeDatatype) {
    H5T_close_real(dtype);
}

/// Register a datatype.
#[allow(non_snake_case)]
pub fn H5T__register_int(registry: &mut DatatypeRegistry, name: &str, dtype: RuntimeDatatype) {
    registry.named.insert(name.to_string(), dtype);
}

/// Register a datatype.
#[allow(non_snake_case)]
pub fn H5T__register(registry: &mut DatatypeRegistry, name: &str, dtype: RuntimeDatatype) {
    H5T__register_int(registry, name, dtype);
}

/// Register a datatype.
#[allow(non_snake_case)]
pub fn H5Tregister(registry: &mut DatatypeRegistry, name: &str, dtype: RuntimeDatatype) {
    H5T__register(registry, name, dtype);
}

/// Unregister a datatype.
#[allow(non_snake_case)]
pub fn H5T_unregister(registry: &mut DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    registry.named.remove(name)
}

/// Unregister a datatype.
#[allow(non_snake_case)]
pub fn H5Tunregister(registry: &mut DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5T_unregister(registry, name)
}

/// Find an entry in a datatype.
#[allow(non_snake_case)]
pub fn H5Tfind_ref<'a>(registry: &'a DatatypeRegistry, name: &str) -> Option<&'a RuntimeDatatype> {
    registry.named.get(name)
}

/// Find an entry in a datatype.
#[deprecated(note = "use H5Tfind_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5Tfind(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5Tfind_ref(registry, name).cloned()
}

/// Datatype operation: compiler conv.
#[allow(non_snake_case)]
pub fn H5Tcompiler_conv(src: &RuntimeDatatype, dst: &RuntimeDatatype) -> bool {
    // The soft conversion paths libhdf5 registers between atomic classes
    // (H5T__init_package): int/float in any combination (H5T__conv_i_i,
    // _i_f, _f_i, _f_f), bitfield to bitfield (H5T__conv_b_b), enum to enum
    // (H5T__conv_enum) and enum to a number (H5T__conv_enum_numeric). There
    // is no int<->bitfield, number->enum or bitfield<->float path.
    matches!(
        (src.message.class, dst.message.class),
        (
            DatatypeClass::FixedPoint | DatatypeClass::FloatingPoint,
            DatatypeClass::FixedPoint | DatatypeClass::FloatingPoint
        ) | (DatatypeClass::BitField, DatatypeClass::BitField)
            | (
                DatatypeClass::Enum,
                DatatypeClass::Enum | DatatypeClass::FixedPoint | DatatypeClass::FloatingPoint
            )
    )
}

/// Datatype operation: compiler conv.
#[allow(non_snake_case)]
pub fn H5T__compiler_conv(src: &RuntimeDatatype, dst: &RuntimeDatatype) -> bool {
    H5Tcompiler_conv(src, dst)
}

/// Datatype operation: reclaim.
#[allow(non_snake_case)]
pub fn H5Treclaim(_dtype: &RuntimeDatatype, data: &mut Vec<u8>) {
    data.clear();
}

/// Datatype operation: reclaim.
#[allow(non_snake_case)]
pub fn H5T_reclaim(dtype: &RuntimeDatatype, data: &mut Vec<u8>) {
    H5Treclaim(dtype, data);
}

/// Datatype operation: reclaim cb.
#[allow(non_snake_case)]
pub fn H5T_reclaim_cb(dtype: &RuntimeDatatype, data: &mut Vec<u8>) {
    H5Treclaim(dtype, data);
}

/// Message ID and encode version that prefix an `H5Tencode` image (H5T.c
/// `H5T_encode`: `H5O_DTYPE_ID`, `H5T_ENCODE_VERSION`).
const H5O_DTYPE_ID: u8 = 3;
const H5T_ENCODE_VERSION: u8 = 0;

/// Encode a datatype as `H5Tencode` does (H5T.c `H5T_encode`): the
/// datatype message ID and encode version, then the datatype message.
#[allow(non_snake_case)]
pub fn H5Tencode_into(dtype: &RuntimeDatatype, out: &mut Vec<u8>) -> Result<()> {
    let mut message = Vec::new();
    encode_message_image_into(dtype, &mut message)?;
    out.try_reserve_exact(message.len() + 2)
        .map_err(|err| Error::InvalidFormat(format!("datatype output allocation failed: {err}")))?;
    out.clear();
    out.push(H5O_DTYPE_ID);
    out.push(H5T_ENCODE_VERSION);
    out.extend_from_slice(&message);
    Ok(())
}

/// Encode a datatype's on-disk datatype message (no `H5Tencode` header),
/// validating it with the message decoder.
fn encode_message_image_into(dtype: &RuntimeDatatype, out: &mut Vec<u8>) -> Result<()> {
    let len = 8usize
        .checked_add(dtype.message.properties.len())
        .ok_or_else(|| Error::InvalidFormat("datatype image length overflow".into()))?;
    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(len)
        .map_err(|err| Error::InvalidFormat(format!("datatype image allocation failed: {err}")))?;
    encoded.push(((dtype.message.version & 0x0f) << 4) | (dtype.message.class as u8));
    encoded.extend_from_slice(&dtype.message.class_bits);
    encoded.extend_from_slice(&dtype.message.size.to_le_bytes());
    encoded.extend_from_slice(&dtype.message.properties);
    DatatypeMessage::decode(&encoded)?;
    out.try_reserve_exact(encoded.len())
        .map_err(|err| Error::InvalidFormat(format!("datatype output allocation failed: {err}")))?;
    out.clear();
    out.extend_from_slice(&encoded);
    Ok(())
}

/// Encode a datatype to its on-disk representation.
#[deprecated(note = "use H5Tencode_into() to reuse caller-provided output storage")]
#[allow(non_snake_case)]
pub fn H5Tencode(dtype: &RuntimeDatatype) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(8 + dtype.message.properties.len());
    H5Tencode_into(dtype, &mut out)?;
    Ok(out)
}

/// Decode an `H5Tencode` image (H5T.c `H5T_decode`): it must start with
/// the datatype message ID and encode version 0.
#[allow(non_snake_case)]
pub fn H5Tdecode(bytes: &[u8]) -> Result<RuntimeDatatype> {
    match bytes {
        [H5O_DTYPE_ID, H5T_ENCODE_VERSION, message @ ..] => H5T__decode_message(message),
        [H5O_DTYPE_ID, _, ..] => Err(Error::InvalidFormat(
            "unknown version of encoded datatype".into(),
        )),
        _ => Err(Error::InvalidFormat("not an encoded datatype".into())),
    }
}

/// Decode a bare on-disk datatype message into a transient datatype.
#[allow(non_snake_case)]
pub fn H5T__decode_message(bytes: &[u8]) -> Result<RuntimeDatatype> {
    Ok(RuntimeDatatype {
        name: None,
        message: DatatypeMessage::decode(bytes)?,
        locked: false,
        committed: false,
        immutable: false,
        loc: None,
        force_conv: false,
        owned_vol_obj: None,
    })
}

/// Return a deep copy of a datatype.
#[allow(non_snake_case)]
pub fn H5T__initiate_copy(dtype: &RuntimeDatatype) -> RuntimeDatatype {
    dtype.clone()
}

/// Return a deep copy of a datatype.
#[allow(non_snake_case)]
pub fn H5T__copy_transient(dtype: &RuntimeDatatype) -> RuntimeDatatype {
    dtype.clone()
}

/// Return a deep copy of a datatype.
#[allow(non_snake_case)]
pub fn H5T__copy_all(dtype: &RuntimeDatatype) -> RuntimeDatatype {
    dtype.clone()
}

/// Return a deep copy of a datatype.
#[allow(non_snake_case)]
pub fn H5T__complete_copy(dtype: &RuntimeDatatype) -> RuntimeDatatype {
    dtype.clone()
}

/// Return a deep copy of a datatype.
#[allow(non_snake_case)]
pub fn H5T_copy(dtype: &RuntimeDatatype) -> RuntimeDatatype {
    dtype.clone()
}

/// Return a deep copy of a datatype.
#[allow(non_snake_case)]
pub fn H5T_copy_reopen(dtype: &RuntimeDatatype) -> RuntimeDatatype {
    dtype.clone()
}

/// Lock a datatype against further modification.
#[allow(non_snake_case)]
pub fn H5T_lock(dtype: &mut RuntimeDatatype) {
    dtype.locked = true;
    dtype.immutable = true;
}

/// Set the size of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_size(dtype: &mut RuntimeDatatype, size: u32) -> Result<()> {
    H5T__set_size(dtype, size)
}

/// Set the size of a datatype.
#[allow(non_snake_case)]
pub fn H5T__set_size(dtype: &mut RuntimeDatatype, size: u32) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "datatype size cannot be changed on a locked datatype".into(),
        ));
    }
    if size == 0 {
        return Err(Error::InvalidFormat(
            "datatype size must be positive".into(),
        ));
    }

    if dtype.message.is_variable_string() {
        // H5T__set_size: a VL string keeps its in-memory size (the size of
        // a pointer); only its parent type is resized.
        return Ok(());
    }
    if dtype.message.class == DatatypeClass::String && size == H5T_VARIABLE {
        dtype.message = variable_string_message(&dtype.message);
        dtype.force_conv = true;
        return Ok(());
    }
    if size == H5T_VARIABLE {
        return Err(Error::InvalidFormat(
            "only string datatypes may be variable length".into(),
        ));
    }

    match dtype.message.class {
        DatatypeClass::FixedPoint
        | DatatypeClass::Time
        | DatatypeClass::BitField
        | DatatypeClass::Opaque => {}
        DatatypeClass::FloatingPoint => {
            if dtype.message.properties.len() < 8 {
                dtype.message.properties.resize(8, 0);
            }
        }
        DatatypeClass::Compound => {
            if size < dtype.message.size {
                for field in dtype.message.compound_fields_iter()? {
                    let field = field?;
                    let member_end = u32::try_from(field.byte_offset)
                        .map_err(|_| {
                            Error::InvalidFormat("compound member offset exceeds u32".into())
                        })?
                        .checked_add(field.datatype.size)
                        .ok_or_else(|| {
                            Error::InvalidFormat("compound member end offset overflows".into())
                        })?;
                    if size < member_end {
                        return Err(Error::InvalidFormat(
                            "datatype size shrink would cut off a compound member".into(),
                        ));
                    }
                }
            }
        }
        DatatypeClass::String => {
            dtype.message.size = size;
            return Ok(());
        }
        // H5T__set_size: a complex type's size follows its base type.
        DatatypeClass::Complex => {
            return Err(Error::Unsupported(
                "cannot set the size of a complex number datatype".into(),
            ));
        }
        DatatypeClass::Enum => {
            if enum_has_members(&dtype.message)? {
                return Err(Error::InvalidFormat(
                    "enum datatype size cannot change after members are defined".into(),
                ));
            }
            return Err(Error::Unsupported(
                "setting size on encoded enum base datatypes is unsupported".into(),
            ));
        }
        DatatypeClass::VarLen | DatatypeClass::Array | DatatypeClass::Reference => {
            return Err(Error::Unsupported(
                "datatype size is not defined for this datatype class".into(),
            ));
        }
    }

    if matches!(
        dtype.message.class,
        DatatypeClass::FixedPoint
            | DatatypeClass::Time
            | DatatypeClass::BitField
            | DatatypeClass::FloatingPoint
    ) {
        if dtype.message.properties.len() < 4 {
            dtype.message.properties.resize(4, 0);
        }
        let mut offset = u32::from(dtype.message.bit_offset().unwrap_or(0));
        let mut precision = u32::from(dtype.message.precision().unwrap_or(0));
        let size_bits = size
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidFormat("datatype size in bits overflows u32".into()))?;
        if precision > size_bits {
            offset = 0;
        } else if offset.checked_add(precision).ok_or_else(|| {
            Error::InvalidFormat("datatype offset plus precision overflows".into())
        })? > size_bits
        {
            offset = size_bits - precision;
        }
        if precision > size_bits {
            precision = size_bits;
        }

        if dtype.message.class == DatatypeClass::FloatingPoint {
            let end = offset
                .checked_add(precision)
                .ok_or_else(|| Error::InvalidFormat("datatype precision end overflows".into()))?;
            let sign = u32::from(dtype.message.class_bits[1]);
            let exponent = u32::from(dtype.message.properties[4])
                .checked_add(u32::from(dtype.message.properties[5]))
                .ok_or_else(|| {
                    Error::InvalidFormat("floating-point exponent field overflows".into())
                })?;
            let mantissa = u32::from(dtype.message.properties[6])
                .checked_add(u32::from(dtype.message.properties[7]))
                .ok_or_else(|| {
                    Error::InvalidFormat("floating-point mantissa field overflows".into())
                })?;
            if sign >= end || exponent > end || mantissa > end {
                return Err(Error::InvalidFormat(
                    "adjust sign, mantissa, and exponent fields before decreasing size".into(),
                ));
            }
        }

        write_le_u16_at(
            &mut dtype.message.properties,
            0,
            u16::try_from(offset)
                .map_err(|_| Error::InvalidFormat("datatype bit offset exceeds u16".into()))?,
        );
        write_le_u16_at(
            &mut dtype.message.properties,
            2,
            u16::try_from(precision)
                .map_err(|_| Error::InvalidFormat("datatype precision exceeds u16".into()))?,
        );
    }

    if dtype.message.class == DatatypeClass::Compound && dtype.message.version >= 3 {
        // v3 compounds store member offsets in as many bytes as the total
        // size needs, so a resize re-encodes the member table.
        dtype.message = rebuild_compound_message(&dtype.message, size, dtype.message.version)?;
        return Ok(());
    }
    dtype.message.size = size;
    Ok(())
}

/// `H5T_VARIABLE` as a datatype size.
const H5T_VARIABLE: u32 = u32::MAX;

/// Size of a variable-length string in memory (`sizeof(char *)`).
const VL_STRING_MEMORY_SIZE: u32 = std::mem::size_of::<usize>() as u32;

/// Native `unsigned char` message: the parent type of a VL string.
fn native_uchar_message() -> DatatypeMessage {
    native_integer_message(1, false)
}

/// Turn a fixed-length string message into a variable-length string, as
/// `H5T__set_size(dt, H5T_VARIABLE)` does: VLEN class with string type, the
/// string's character set and padding, an `unsigned char` parent and the
/// in-memory size of a string pointer.
fn variable_string_message(fixed: &DatatypeMessage) -> DatatypeMessage {
    let strpad = fixed.class_bits[0] & 0x0f;
    let cset = (fixed.class_bits[0] >> 4) & 0x0f;
    DatatypeMessage {
        version: fixed.version.max(1),
        class: DatatypeClass::VarLen,
        class_bits: [1 | (strpad << 4), cset, 0],
        size: VL_STRING_MEMORY_SIZE,
        properties: datatype_message_image(&native_uchar_message()),
    }
}

/// Native-order integer message of `size` bytes (offset 0, full precision).
fn native_integer_message(size: u32, signed: bool) -> DatatypeMessage {
    let order = u8::from(cfg!(target_endian = "big"));
    let mut properties = Vec::with_capacity(4);
    properties.extend_from_slice(&0u16.to_le_bytes());
    properties.extend_from_slice(&((size * 8) as u16).to_le_bytes());
    DatatypeMessage {
        version: 1,
        class: DatatypeClass::FixedPoint,
        class_bits: [order | if signed { 0x08 } else { 0 }, 0, 0],
        size,
        properties,
    }
}

/// Native-order IEEE floating-point message for `size` bytes (2, 4 or 8):
/// the layouts of `H5T_NATIVE_FLOAT16`, `H5T_NATIVE_FLOAT` and
/// `H5T_NATIVE_DOUBLE`, with an implied mantissa MSB.
fn native_float_message(size: u32) -> Option<DatatypeMessage> {
    let (sign, epos, esize, msize, ebias): (u8, u8, u8, u8, u32) = match size {
        2 => (15, 10, 5, 10, 15),
        4 => (31, 23, 8, 23, 127),
        8 => (63, 52, 11, 52, 1023),
        _ => return None,
    };
    let order = u8::from(cfg!(target_endian = "big"));
    let mut properties = Vec::with_capacity(12);
    properties.extend_from_slice(&0u16.to_le_bytes());
    properties.extend_from_slice(&((size * 8) as u16).to_le_bytes());
    properties.extend_from_slice(&[epos, esize, 0, msize]);
    properties.extend_from_slice(&ebias.to_le_bytes());
    Some(DatatypeMessage {
        version: 1,
        class: DatatypeClass::FloatingPoint,
        // Bits 4-5: mantissa normalization 2 = implied MSB.
        class_bits: [order | 0x20, sign, 0],
        size,
        properties,
    })
}

/// Native complex message whose parts are native floats of `part_size`.
fn native_complex_message(part_size: u32) -> Option<DatatypeMessage> {
    let part = native_float_message(part_size)?;
    Some(DatatypeMessage {
        version: 5,
        class: DatatypeClass::Complex,
        class_bits: [0x01, 0, 0],
        size: part_size * 2,
        properties: datatype_message_image(&part),
    })
}

/// Re-encode a compound message with a new total size and version,
/// keeping each member's name, offset and (upgraded) type.
fn rebuild_compound_message(
    message: &DatatypeMessage,
    size: u32,
    version: u8,
) -> Result<DatatypeMessage> {
    let mut rebuilt = RuntimeDatatype::new(DatatypeClass::Compound, size);
    rebuilt.message.version = version;
    rebuilt.message.properties.clear();
    rebuilt.message.class_bits = [0; 3];
    for field in message.compound_fields_iter()? {
        let field = field?;
        let mut member = RuntimeDatatype::new(field.datatype.class, field.datatype.size);
        member.message = upgrade_datatype_message(&field.datatype, version)?;
        H5Tinsert(&mut rebuilt, &field.name, field.byte_offset, member)?;
    }
    Ok(rebuilt.message)
}

/// Datatype operation: cmp.
#[allow(non_snake_case)]
pub fn H5T_cmp(left: &RuntimeDatatype, right: &RuntimeDatatype) -> bool {
    datatype_messages_equal(&left.message, &right.message)
}

/// Compare two datatype messages the way `H5T_cmp` (H5T.c) does: compound
/// and enum members are compared in name order, not insertion order, and
/// member, base and parent types are compared recursively.
fn datatype_messages_equal(left: &DatatypeMessage, right: &DatatypeMessage) -> bool {
    if left.class != right.class || left.size != right.size {
        return false;
    }
    match left.class {
        DatatypeClass::Compound => compound_messages_equal(left, right).unwrap_or(false),
        DatatypeClass::Enum => enum_messages_equal(left, right).unwrap_or(false),
        DatatypeClass::Array => array_messages_equal(left, right).unwrap_or(false),
        DatatypeClass::VarLen => {
            left.class_bits == right.class_bits
                && match (left.vlen_base(), right.vlen_base()) {
                    (Ok(Some(l)), Ok(Some(r))) => datatype_messages_equal(&l, &r),
                    _ => encoded_messages_equal(left, right),
                }
        }
        _ => encoded_messages_equal(left, right),
    }
}

/// Compound members sorted by name, then compared by name, offset and type.
fn compound_messages_equal(left: &DatatypeMessage, right: &DatatypeMessage) -> Result<bool> {
    let mut l = collect_compound_fields(left)?;
    let mut r = collect_compound_fields(right)?;
    if l.len() != r.len() {
        return Ok(false);
    }
    l.sort_by(|a, b| a.name.cmp(&b.name));
    r.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(l.iter().zip(&r).all(|(a, b)| {
        a.name == b.name
            && a.byte_offset == b.byte_offset
            && datatype_messages_equal(&a.datatype, &b.datatype)
    }))
}

/// Enum base types compared, then members sorted by name and compared by
/// name and raw value.
fn enum_messages_equal(left: &DatatypeMessage, right: &DatatypeMessage) -> Result<bool> {
    if !datatype_messages_equal(&left.enum_base()?, &right.enum_base()?) {
        return Ok(false);
    }
    let mut l = left.enum_member_bytes()?.collect::<Result<Vec<_>>>()?;
    let mut r = right.enum_member_bytes()?.collect::<Result<Vec<_>>>()?;
    if l.len() != r.len() {
        return Ok(false);
    }
    l.sort_by(|a, b| a.0.cmp(&b.0));
    r.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(l == r)
}

/// Array dimensions and base types compared.
fn array_messages_equal(left: &DatatypeMessage, right: &DatatypeMessage) -> Result<bool> {
    let l_dims = left.array_dims_iter()?.collect::<Result<Vec<_>>>()?;
    let r_dims = right.array_dims_iter()?.collect::<Result<Vec<_>>>()?;
    Ok(l_dims == r_dims && datatype_messages_equal(&left.array_base()?, &right.array_base()?))
}

/// Compare the encoded class bits and properties of two messages,
/// upgrading both to the newer message version first.
fn encoded_messages_equal(left: &DatatypeMessage, right: &DatatypeMessage) -> bool {
    let same_encoding = |l: &DatatypeMessage, r: &DatatypeMessage| {
        l.class == r.class
            && l.size == r.size
            && l.class_bits == r.class_bits
            && l.properties == r.properties
    };
    if left.class != right.class || left.size != right.size {
        return false;
    }
    if left.version == right.version {
        return same_encoding(left, right);
    }
    // Compound, enum and array encodings depend on the message version;
    // compare both at the newer version so equal types compare equal.
    let version = left.version.max(right.version);
    match (
        upgrade_datatype_message(left, version),
        upgrade_datatype_message(right, version),
    ) {
        (Ok(l), Ok(r)) => same_encoding(&l, &r),
        _ => same_encoding(left, right),
    }
}

/// Initialize the datatype subsystem.
#[allow(non_snake_case)]
pub fn H5T__init_path_table(registry: &mut DatatypeRegistry) {
    registry.paths.clear();
}

/// Datatype operation: path table search.
#[allow(non_snake_case)]
pub fn H5T__path_table_search_ref(
    registry: &DatatypeRegistry,
    src: DatatypeClass,
    dst: DatatypeClass,
) -> Option<&str> {
    registry
        .paths
        .get(&(src as u8, dst as u8))
        .map(String::as_str)
}

/// Datatype operation: path table search.
#[deprecated(note = "use H5T__path_table_search_ref() to borrow the path name")]
#[allow(non_snake_case)]
pub fn H5T__path_table_search(
    registry: &DatatypeRegistry,
    src: DatatypeClass,
    dst: DatatypeClass,
) -> Option<String> {
    H5T__path_table_search_ref(registry, src, dst).map(str::to_string)
}

/// Find an entry in a datatype.
#[allow(non_snake_case)]
pub fn H5T__path_find_real<'a>(
    registry: &'a DatatypeRegistry,
    src: &RuntimeDatatype,
    dst: &RuntimeDatatype,
) -> Option<Cow<'a, str>> {
    if H5T_path_noop(src, dst) {
        Some(Cow::Borrowed("noop"))
    } else {
        H5T__path_table_search_ref(registry, src.message.class, dst.message.class)
            .map(Cow::Borrowed)
            .or_else(|| H5Tcompiler_conv(src, dst).then_some(Cow::Borrowed("compiler")))
    }
}

/// Find an entry in a datatype.
#[allow(non_snake_case)]
pub fn H5T__path_find_init_new_path(
    registry: &mut DatatypeRegistry,
    src: DatatypeClass,
    dst: DatatypeClass,
    name: &str,
) {
    registry
        .paths
        .insert((src as u8, dst as u8), name.to_string());
}

/// Free a datatype's in-memory resources.
#[allow(non_snake_case)]
pub fn H5T__path_free(registry: &mut DatatypeRegistry) {
    registry.paths.clear();
}

/// Datatype operation: path match.
#[allow(non_snake_case)]
pub fn H5T_path_match(src: &RuntimeDatatype, dst: &RuntimeDatatype) -> bool {
    if src.force_conv || dst.force_conv {
        return false;
    }
    if src.message.class != dst.message.class {
        return false;
    }
    if src.message.size != dst.message.size {
        return false;
    }
    if src.message.class_bits != dst.message.class_bits {
        return false;
    }
    if src.message.properties != dst.message.properties {
        return false;
    }
    match (&src.owned_vol_obj, &dst.owned_vol_obj) {
        (Some(left), Some(right)) => left == right,
        (None, None) => true,
        _ => false,
    }
}

/// Datatype operation: path noop.
#[allow(non_snake_case)]
pub fn H5T_path_noop(src: &RuntimeDatatype, dst: &RuntimeDatatype) -> bool {
    H5T_path_match(src, dst)
}

/// Datatype operation: noop conv.
#[allow(non_snake_case)]
pub fn H5T_noop_conv(
    registry: &DatatypeRegistry,
    src: &RuntimeDatatype,
    dst: &RuntimeDatatype,
) -> bool {
    if !src.force_conv && !dst.force_conv && H5T_cmp(src, dst) {
        return true;
    }

    registry
        .paths
        .get(&(src.message.class as u8, dst.message.class as u8))
        .is_some_and(|name| name == "noop")
}

/// Datatype operation: path bkg.
#[allow(non_snake_case)]
pub fn H5T_path_bkg(_src: &RuntimeDatatype, _dst: &RuntimeDatatype) -> bool {
    false
}

/// Convert a datatype.
#[allow(non_snake_case)]
pub fn H5T_convert_into(
    src: &RuntimeDatatype,
    dst: &RuntimeDatatype,
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    if H5T_path_match(src, dst) {
        // No-op path: identical representations.
        out.try_reserve_exact(data.len()).map_err(|err| {
            Error::InvalidFormat(format!(
                "datatype conversion output allocation failed: {err}"
            ))
        })?;
        out.clear();
        out.extend_from_slice(data);
        Ok(())
    } else if src.message.class == DatatypeClass::Enum && dst.message.class == DatatypeClass::Enum {
        convert_enum_by_name_into(&src.message, &dst.message, data, out)
    } else if H5Tcompiler_conv(src, dst) {
        // A real conversion (e.g. int -> float, size or sign change): run
        // the converter rather than copying the source bytes unchanged.
        out.clear();
        crate::hl::conversion::convert_between_datatypes_into(data, &src.message, &dst.message, out)
    } else {
        Err(Error::Unsupported(format!(
            "datatype conversion {:?} -> {:?} is not supported",
            src.message.class, dst.message.class
        )))
    }
}

/// `H5T__conv_enum`: map each source value to the destination member of
/// the same name. A value with no matching member is written as all 0xff
/// bytes, as libhdf5 does when no conversion exception handler is set.
fn convert_enum_by_name_into(
    src: &DatatypeMessage,
    dst: &DatatypeMessage,
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    let src_size = usize::try_from(src.size)
        .map_err(|_| Error::InvalidFormat("source enum size exceeds usize".into()))?;
    let dst_size = usize::try_from(dst.size)
        .map_err(|_| Error::InvalidFormat("destination enum size exceeds usize".into()))?;
    if src_size == 0 || !data.len().is_multiple_of(src_size) {
        return Err(Error::InvalidFormat(
            "enum conversion buffer is not element aligned".into(),
        ));
    }
    let src_members = src.enum_member_bytes()?.collect::<Result<Vec<_>>>()?;
    let dst_members = dst.enum_member_bytes()?.collect::<Result<Vec<_>>>()?;
    let count = data.len() / src_size;
    let total = count
        .checked_mul(dst_size)
        .ok_or_else(|| Error::InvalidFormat("enum conversion output overflows".into()))?;
    let mut next = Vec::new();
    next.try_reserve_exact(total).map_err(|err| {
        Error::InvalidFormat(format!("enum conversion output allocation failed: {err}"))
    })?;
    for element in data.chunks_exact(src_size) {
        let mapped = src_members
            .iter()
            .find(|(_, value)| *value == element)
            .and_then(|(name, _)| dst_members.iter().find(|(dst_name, _)| dst_name == name))
            .map(|(_, value)| *value);
        match mapped {
            Some(value) if value.len() == dst_size => next.extend_from_slice(value),
            _ => next.extend(std::iter::repeat_n(0xff, dst_size)),
        }
    }
    out.clear();
    out.append(&mut next);
    Ok(())
}

/// Convert a datatype.
#[deprecated(note = "use H5T_convert_into() to reuse caller-provided output storage")]
#[allow(non_snake_case)]
pub fn H5T_convert(src: &RuntimeDatatype, dst: &RuntimeDatatype, data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T_convert_into(src, dst, data, &mut out)?;
    Ok(out)
}

/// Convert a datatype.
#[deprecated(note = "use H5T_convert_into() to reuse caller-provided output storage")]
#[allow(non_snake_case)]
pub fn H5T_convert_committed_datatype(
    src: &RuntimeDatatype,
    dst: &RuntimeDatatype,
    data: &[u8],
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T_convert_into(src, dst, data, &mut out)?;
    Ok(out)
}

/// Datatype operation: nameof.
#[allow(non_snake_case)]
pub fn H5T_nameof(dtype: &RuntimeDatatype) -> Result<&str> {
    if dtype.immutable {
        return Err(Error::InvalidFormat("not a named datatype".into()));
    }
    if !dtype.committed {
        return Err(Error::InvalidFormat("not a named datatype".into()));
    }
    dtype
        .name
        .as_deref()
        .ok_or_else(|| Error::InvalidFormat("not a named datatype".into()))
}

/// Return whether a datatype is immutable.
#[allow(non_snake_case)]
pub fn H5T_is_immutable(dtype: &RuntimeDatatype) -> bool {
    dtype.immutable
}

/// Return whether a datatype is a named (committed) type.
#[allow(non_snake_case)]
pub fn H5T_is_named(dtype: &RuntimeDatatype) -> bool {
    dtype.name.is_some()
}

/// Datatype operation: get ref type.
#[allow(non_snake_case)]
pub fn H5T_get_ref_type(dtype: &RuntimeDatatype) -> Option<u8> {
    dtype.message.reference_type()
}

/// Return whether a datatype is sensible (well-formed).
#[allow(non_snake_case)]
pub fn H5T_is_sensible(dtype: &RuntimeDatatype) -> bool {
    match dtype.message.class {
        DatatypeClass::Compound => dtype.message.compound_nmembers().unwrap_or(0) > 0,
        DatatypeClass::Enum => dtype.message.enum_nmembers().unwrap_or(0) > 0,
        DatatypeClass::FixedPoint
        | DatatypeClass::FloatingPoint
        | DatatypeClass::Time
        | DatatypeClass::String
        | DatatypeClass::BitField
        | DatatypeClass::Opaque
        | DatatypeClass::Reference
        | DatatypeClass::VarLen
        | DatatypeClass::Array
        | DatatypeClass::Complex => true,
    }
}

/// Datatype operation: set loc.
#[allow(non_snake_case)]
pub fn H5T_set_loc(dtype: &mut RuntimeDatatype, loc: impl Into<String>) {
    dtype.loc = Some(loc.into());
}

/// Return whether a datatype requires relocation handling.
#[allow(non_snake_case)]
pub fn H5T_is_relocatable(dtype: &RuntimeDatatype) -> bool {
    dtype.loc.is_none() && !dtype.locked
}

/// Return whether a datatype uses variable-length storage.
#[allow(non_snake_case)]
pub fn H5T_is_vl_storage(dtype: &RuntimeDatatype) -> bool {
    let mut stack = vec![dtype.message.clone()];
    while let Some(message) = stack.pop() {
        match message.class {
            DatatypeClass::VarLen => return true,
            DatatypeClass::Reference => return true,
            DatatypeClass::Compound => {
                if let Ok(fields) = message.compound_fields_iter() {
                    for field in fields.flatten() {
                        stack.push(field.datatype);
                    }
                }
            }
            DatatypeClass::Array => {
                if let Ok(base) = message.array_base() {
                    stack.push(base);
                }
            }
            DatatypeClass::Enum => {
                if let Ok(base) = message.enum_base() {
                    stack.push(base);
                }
            }
            DatatypeClass::FixedPoint
            | DatatypeClass::FloatingPoint
            | DatatypeClass::Time
            | DatatypeClass::String
            | DatatypeClass::BitField
            | DatatypeClass::Opaque
            | DatatypeClass::Complex => {}
        }
    }
    false
}

/// Datatype operation: detect vlen ref.
#[allow(non_snake_case)]
pub fn H5T__detect_vlen_ref(dtype: &RuntimeDatatype) -> bool {
    matches!(
        dtype.message.class,
        DatatypeClass::VarLen | DatatypeClass::Reference
    ) || dtype
        .message
        .compound_fields_iter()
        .map(|fields| {
            for field in fields {
                let Ok(field) = field else {
                    return false;
                };
                if matches!(
                    field.datatype.class,
                    DatatypeClass::VarLen | DatatypeClass::Reference
                ) {
                    return true;
                }
            }
            false
        })
        .unwrap_or(false)
}

/// Datatype operation: upgrade version cb.
#[allow(non_snake_case)]
pub fn H5T__upgrade_version_cb(dtype: &mut RuntimeDatatype, version: u8) {
    dtype.message.version = version;
}

/// Upgrade a datatype (and every type nested in it) to at least `version`.
/// Mirrors `H5T__upgrade_version`, which visits all nested types. Our
/// datatypes keep their on-disk encoding, and compound, enum and array
/// encodings differ between versions (name padding, offset widths, the
/// array permutation table), so those are re-encoded, not just relabelled.
#[allow(non_snake_case)]
pub fn H5T__upgrade_version(dtype: &mut RuntimeDatatype, version: u8) -> Result<()> {
    dtype.message = upgrade_datatype_message(&dtype.message, version)?;
    Ok(())
}

/// Encode a datatype message (header plus properties).
fn datatype_message_image(message: &DatatypeMessage) -> Vec<u8> {
    let mut image = Vec::with_capacity(8 + message.properties.len());
    image.push(((message.version & 0x0f) << 4) | (message.class as u8));
    image.extend_from_slice(&message.class_bits);
    image.extend_from_slice(&message.size.to_le_bytes());
    image.extend_from_slice(&message.properties);
    image
}

/// Re-encode `message` at `max(version, message.version)`, recursively.
fn upgrade_datatype_message(message: &DatatypeMessage, version: u8) -> Result<DatatypeMessage> {
    let target = message.version.max(version);
    match message.class {
        DatatypeClass::Compound => rebuild_compound_message(message, message.size, target),
        DatatypeClass::Enum => {
            let base = upgrade_datatype_message(&message.enum_base()?, target)?;
            let mut properties = datatype_message_image(&base);
            let mut values = Vec::new();
            for member in message.enum_member_bytes()? {
                let (name, value) = member?;
                let start = properties.len();
                properties.extend_from_slice(name.as_bytes());
                properties.push(0);
                if target < 3 {
                    while !(properties.len() - start).is_multiple_of(8) {
                        properties.push(0);
                    }
                }
                values.extend_from_slice(value);
            }
            properties.extend_from_slice(&values);
            Ok(DatatypeMessage {
                version: target,
                properties,
                ..message.clone()
            })
        }
        DatatypeClass::Array => {
            let dims: Vec<u64> = message.array_dims_iter()?.collect::<Result<_>>()?;
            let mut base = RuntimeDatatype::new(DatatypeClass::FixedPoint, 1);
            base.message = upgrade_datatype_message(&message.array_base()?, target)?;
            let mut array = H5Tarray_create2(&base, &dims)?.message;
            if array.version < target {
                array = upgrade_datatype_message(&array, target)?;
            }
            Ok(array)
        }
        DatatypeClass::VarLen => match message.vlen_base()? {
            Some(base) => {
                let base = upgrade_datatype_message(&base, target)?;
                Ok(DatatypeMessage {
                    version: target,
                    properties: datatype_message_image(&base),
                    ..message.clone()
                })
            }
            None => Ok(DatatypeMessage {
                version: target,
                ..message.clone()
            }),
        },
        _ => Ok(DatatypeMessage {
            version: target,
            ..message.clone()
        }),
    }
}

/// Datatype operation: set version.
#[allow(non_snake_case)]
pub fn H5T_set_version(
    dtype: &mut RuntimeDatatype,
    low_bound: usize,
    high_bound: usize,
) -> Result<()> {
    let low_version = *H5O_DTYPE_VER_BOUNDS
        .get(low_bound)
        .ok_or_else(|| Error::InvalidFormat("datatype low version bound is invalid".into()))?;
    let high_version = *H5O_DTYPE_VER_BOUNDS
        .get(high_bound)
        .ok_or_else(|| Error::InvalidFormat("datatype high version bound is invalid".into()))?;

    if low_version > dtype.message.version {
        H5T__upgrade_version(dtype, low_version)?;
    }
    if dtype.message.version > high_version {
        return Err(Error::InvalidFormat(
            "datatype version out of bounds".into(),
        ));
    }
    Ok(())
}

/// Datatype operation: own vol obj.
#[allow(non_snake_case)]
pub fn H5T_own_vol_obj(dtype: &mut RuntimeDatatype, vol_obj: impl Into<String>) -> Result<()> {
    let vol_obj = vol_obj.into();
    if vol_obj.is_empty() {
        return Err(Error::InvalidFormat("VOL object must not be empty".into()));
    }
    dtype.owned_vol_obj = Some(vol_obj);
    Ok(())
}

/// Datatype operation: get path table npaths.
#[allow(non_snake_case)]
pub fn H5T__get_path_table_npaths(registry: &DatatypeRegistry) -> usize {
    registry.paths.len()
}

/// Datatype operation: is numeric with unusual unused bits.
#[allow(non_snake_case)]
pub fn H5T_is_numeric_with_unusual_unused_bits(dtype: &RuntimeDatatype) -> bool {
    matches!(
        dtype.message.class,
        DatatypeClass::FixedPoint | DatatypeClass::FloatingPoint | DatatypeClass::BitField
    ) && dtype.message.bit_offset().unwrap_or(0) != 0
}

/// Datatype operation: enum nameof.
#[allow(non_snake_case)]
pub fn H5T__enum_nameof_ref(dtype: &RuntimeDatatype, value: u64) -> Result<Option<&str>> {
    if dtype.message.class != DatatypeClass::Enum {
        return Err(Error::InvalidFormat("not an enum datatype".into()));
    }

    if !enum_has_members(&dtype.message)? {
        return Err(Error::InvalidFormat("datatype has no members".into()));
    }
    let Some(value) = enum_value_in_base(&dtype.message, value)? else {
        return Ok(None);
    };
    for member in dtype.message.enum_members_iter()? {
        let member = member?;
        if member.value == value {
            return Ok(Some(member.name));
        }
    }
    Ok(None)
}

/// Datatype operation: enum nameof.
#[deprecated(note = "use H5T__enum_nameof_ref() to borrow the enum member name")]
#[allow(non_snake_case)]
pub fn H5T__enum_nameof(dtype: &RuntimeDatatype, value: u64) -> Result<Option<String>> {
    H5T__enum_nameof_ref(dtype, value).map(|name| name.map(str::to_string))
}

/// Datatype operation: enum valueof.
#[allow(non_snake_case)]
pub fn H5T__enum_valueof(dtype: &RuntimeDatatype, name: &str) -> Result<Option<u64>> {
    if dtype.message.class != DatatypeClass::Enum {
        return Err(Error::InvalidFormat("not an enum datatype".into()));
    }
    if name.is_empty() {
        return Err(Error::InvalidFormat("enum member name is empty".into()));
    }

    if !enum_has_members(&dtype.message)? {
        return Err(Error::InvalidFormat("datatype has no members".into()));
    }
    dtype.message.enum_valueof(name)
}

/// Create a new datatype.
#[allow(non_snake_case)]
pub fn H5T__enum_create(base: &RuntimeDatatype) -> Result<RuntimeDatatype> {
    Ok(RuntimeDatatype {
        name: None,
        message: DatatypeMessage::enum_create(base.message.clone())?,
        locked: false,
        committed: false,
        immutable: false,
        loc: None,
        force_conv: false,
        owned_vol_obj: None,
    })
}

/// Create a new datatype.
#[allow(non_snake_case)]
pub fn H5Tenum_create(base: &RuntimeDatatype) -> Result<RuntimeDatatype> {
    H5T__enum_create(base)
}

/// Insert an entry into a datatype.
#[allow(non_snake_case)]
///
/// `value` must be representable in the enum's base type: an unsigned
/// value that fits its width, or (for a signed base) a negative value
/// passed as `i64 as u64`. libhdf5 takes the value as raw base-type bytes,
/// so it can never be out of range; refusing instead of truncating keeps
/// `300` from being stored as `44` in an 8-bit enum.
pub fn H5T__enum_insert(dtype: &mut RuntimeDatatype, name: &str, value: u64) -> Result<()> {
    let stored = enum_value_in_base(&dtype.message, value)?.ok_or_else(|| {
        Error::InvalidFormat(format!(
            "enum value {value} does not fit the enum's base type"
        ))
    })?;
    dtype.message.enum_insert(name, stored)
}

/// Map a caller value onto the base type's width: `Some(value)` truncated
/// to the base width when it is representable (unsigned in range, or a
/// sign-extended negative value for a signed base), `None` otherwise.
fn enum_value_in_base(message: &DatatypeMessage, value: u64) -> Result<Option<u64>> {
    if message.class != DatatypeClass::Enum {
        return Err(Error::InvalidFormat("not an enum datatype".into()));
    }
    let base = message.enum_base()?;
    let bits = u32::try_from(base.size)
        .ok()
        .and_then(|size| size.checked_mul(8))
        .unwrap_or(u32::MAX);
    if bits >= 64 {
        return Ok(Some(value));
    }
    let mask = (1u64 << bits) - 1;
    if value <= mask {
        return Ok(Some(value));
    }
    let signed = base.is_signed().unwrap_or(false);
    let min_negative = (-1i64 << (bits - 1)) as u64;
    if signed && value >= min_negative {
        return Ok(Some(value & mask));
    }
    Ok(None)
}

/// Insert an entry into a datatype.
#[allow(non_snake_case)]
pub fn H5Tenum_insert(dtype: &mut RuntimeDatatype, name: &str, value: u64) -> Result<()> {
    H5T__enum_insert(dtype, name, value)
}

/// Datatype operation: enum nameof.
#[deprecated(note = "use H5T__enum_nameof_ref() to borrow the enum member name")]
#[allow(non_snake_case)]
pub fn H5Tenum_nameof(dtype: &RuntimeDatatype, value: u64) -> Result<Option<String>> {
    H5T__enum_nameof_ref(dtype, value).map(|name| name.map(str::to_string))
}

/// Datatype operation: enum valueof.
#[allow(non_snake_case)]
pub fn H5Tenum_valueof(dtype: &RuntimeDatatype, name: &str) -> Result<Option<u64>> {
    H5T__enum_valueof(dtype, name)
}

/// Iterate enum members without allocating member names.
#[allow(non_snake_case)]
pub fn H5Tenum_members_iter(dtype: &RuntimeDatatype) -> Result<EnumMembers<'_>> {
    dtype.message.enum_members_iter()
}

/// Reject datatypes that cannot be committed (`H5T__commit`): an already
/// committed type, or an immutable (predefined/locked) one.
fn check_committable(dtype: &RuntimeDatatype) -> Result<()> {
    if dtype.committed {
        return Err(Error::InvalidFormat("datatype is already committed".into()));
    }
    if dtype.immutable {
        return Err(Error::InvalidFormat("datatype is immutable".into()));
    }
    Ok(())
}

/// Commit a datatype to the file as a named object. Fails for an already
/// committed or immutable type, or a name that is already in use (link
/// creation fails in libhdf5), instead of replacing the existing type.
#[allow(non_snake_case)]
pub fn H5T__commit_api_common(
    registry: &mut DatatypeRegistry,
    name: &str,
    mut dtype: RuntimeDatatype,
) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidFormat("no datatype name".into()));
    }
    check_committable(&dtype)?;
    if registry.named.contains_key(name) {
        return Err(Error::InvalidFormat(format!(
            "name '{name}' already exists"
        )));
    }
    dtype.name = Some(name.to_string());
    dtype.committed = true;
    registry.named.insert(name.to_string(), dtype);
    Ok(())
}

/// Commit a datatype to the file as a named object.
#[allow(non_snake_case)]
pub fn H5T__commit_named(
    registry: &mut DatatypeRegistry,
    name: &str,
    dtype: RuntimeDatatype,
) -> Result<()> {
    H5T__commit_api_common(registry, name, dtype)
}

/// Commit a datatype to the file without a name.
#[allow(non_snake_case)]
pub fn H5Tcommit_anon(mut dtype: RuntimeDatatype) -> Result<RuntimeDatatype> {
    check_committable(&dtype)?;
    dtype.committed = true;
    Ok(dtype)
}

/// Commit a datatype to the file as a named object.
#[allow(non_snake_case)]
pub fn H5T__commit(
    registry: &mut DatatypeRegistry,
    name: &str,
    dtype: RuntimeDatatype,
) -> Result<()> {
    H5T__commit_api_common(registry, name, dtype)
}

/// Datatype operation: commit1.
#[allow(non_snake_case)]
pub fn H5Tcommit1(
    registry: &mut DatatypeRegistry,
    name: &str,
    dtype: RuntimeDatatype,
) -> Result<()> {
    H5T__commit_api_common(registry, name, dtype)
}

/// Datatype operation: committed.
#[allow(non_snake_case)]
pub fn H5Tcommitted(dtype: &RuntimeDatatype) -> bool {
    dtype.committed
}

/// Link a datatype.
#[allow(non_snake_case)]
pub fn H5T_link(dtype: &mut RuntimeDatatype, name: &str) {
    dtype.name = Some(name.to_string());
    dtype.committed = true;
}

/// Open a datatype.
#[allow(non_snake_case)]
pub fn H5T__open_api_common_ref<'a>(
    registry: &'a DatatypeRegistry,
    name: &str,
) -> Option<&'a RuntimeDatatype> {
    H5Tfind_ref(registry, name)
}

/// Open a datatype.
#[deprecated(note = "use H5T__open_api_common_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5T__open_api_common(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5T__open_api_common_ref(registry, name).cloned()
}

/// Datatype operation: open2.
#[deprecated(note = "use H5Topen2_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5Topen2(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5Tfind_ref(registry, name).cloned()
}

/// Datatype operation: open2.
#[allow(non_snake_case)]
pub fn H5Topen2_ref<'a>(registry: &'a DatatypeRegistry, name: &str) -> Option<&'a RuntimeDatatype> {
    H5Tfind_ref(registry, name)
}

/// Open a datatype.
#[deprecated(note = "use H5Topen_async_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5Topen_async(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5Tfind_ref(registry, name).cloned()
}

/// Open a datatype.
#[allow(non_snake_case)]
pub fn H5Topen_async_ref<'a>(
    registry: &'a DatatypeRegistry,
    name: &str,
) -> Option<&'a RuntimeDatatype> {
    H5Tfind_ref(registry, name)
}

/// Open a datatype by name.
#[deprecated(note = "use H5T__open_name_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5T__open_name(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5Tfind_ref(registry, name).cloned()
}

/// Open a datatype by name.
#[allow(non_snake_case)]
pub fn H5T__open_name_ref<'a>(
    registry: &'a DatatypeRegistry,
    name: &str,
) -> Option<&'a RuntimeDatatype> {
    H5Tfind_ref(registry, name)
}

/// Open a datatype.
#[deprecated(note = "use H5T_open_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5T_open(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5Tfind_ref(registry, name).cloned()
}

/// Open a datatype.
#[allow(non_snake_case)]
pub fn H5T_open_ref<'a>(registry: &'a DatatypeRegistry, name: &str) -> Option<&'a RuntimeDatatype> {
    H5Tfind_ref(registry, name)
}

/// Datatype operation: open1.
#[deprecated(note = "use H5Topen1_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5Topen1(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5Tfind_ref(registry, name).cloned()
}

/// Datatype operation: open1.
#[allow(non_snake_case)]
pub fn H5Topen1_ref<'a>(registry: &'a DatatypeRegistry, name: &str) -> Option<&'a RuntimeDatatype> {
    H5Tfind_ref(registry, name)
}

/// Open a datatype.
#[deprecated(note = "use H5T__open_oid_ref() to borrow the registered datatype")]
#[allow(non_snake_case)]
pub fn H5T__open_oid(registry: &DatatypeRegistry, name: &str) -> Option<RuntimeDatatype> {
    H5Tfind_ref(registry, name).cloned()
}

/// Open a datatype.
#[allow(non_snake_case)]
pub fn H5T__open_oid_ref<'a>(
    registry: &'a DatatypeRegistry,
    name: &str,
) -> Option<&'a RuntimeDatatype> {
    H5Tfind_ref(registry, name)
}

/// Update a datatype.
#[allow(non_snake_case)]
pub fn H5T_update_shared(dtype: &mut RuntimeDatatype, name: &str) {
    dtype.name = Some(name.to_string());
}

/// Datatype operation: destruct datatype.
#[allow(non_snake_case)]
pub fn H5T_destruct_datatype(_dtype: RuntimeDatatype) {}

/// Datatype operation: construct datatype.
#[allow(non_snake_case)]
pub fn H5T_construct_datatype(message: DatatypeMessage) -> RuntimeDatatype {
    RuntimeDatatype {
        name: None,
        message,
        locked: false,
        committed: false,
        immutable: false,
        loc: None,
        force_conv: false,
        owned_vol_obj: None,
    }
}

/// Datatype operation: already vol managed.
#[allow(non_snake_case)]
pub fn H5T_already_vol_managed(_dtype: &RuntimeDatatype) -> bool {
    false
}

/// Datatype operation: get named type.
#[allow(non_snake_case)]
pub fn H5T_get_named_type_ref(dtype: &RuntimeDatatype) -> Option<&str> {
    dtype.name.as_deref()
}

/// Datatype operation: get named type.
#[deprecated(note = "use H5T_get_named_type_ref() to borrow the datatype name")]
#[allow(non_snake_case)]
pub fn H5T_get_named_type(dtype: &RuntimeDatatype) -> Option<String> {
    H5T_get_named_type_ref(dtype).map(str::to_string)
}

/// Datatype operation: get actual type.
#[allow(non_snake_case)]
pub fn H5T_get_actual_type(dtype: &RuntimeDatatype) -> DatatypeClass {
    dtype.message.class
}

/// Refresh the datatype from storage.
#[allow(non_snake_case)]
pub fn H5T_save_refresh_state(dtype: &RuntimeDatatype) -> RuntimeDatatype {
    dtype.clone()
}

/// Refresh the datatype from storage.
#[allow(non_snake_case)]
pub fn H5T_restore_refresh_state(dst: &mut RuntimeDatatype, saved: RuntimeDatatype) {
    *dst = saved;
}

/// Return the precision of a datatype.
#[allow(non_snake_case)]
pub fn H5T_get_precision(dtype: &RuntimeDatatype) -> Option<u16> {
    dtype.message.precision()
}

/// Return the size of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_size(dtype: &RuntimeDatatype) -> usize {
    usize::try_from(dtype.message.size).unwrap_or(usize::MAX)
}

/// Return the class of a datatype.
#[allow(non_snake_case)]
///
/// Variable-length strings report `String`, as `H5Tget_class` does
/// (H5T.c: `H5T_IS_VL_STRING` types are reported as `H5T_STRING`).
pub fn H5Tget_class(dtype: &RuntimeDatatype) -> DatatypeClass {
    if dtype.message.is_variable_string() {
        DatatypeClass::String
    } else {
        dtype.message.class
    }
}

/// Return the byte order of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_order(dtype: &RuntimeDatatype) -> Option<ByteOrder> {
    match dtype.message.class {
        DatatypeClass::FixedPoint | DatatypeClass::FloatingPoint | DatatypeClass::BitField => {
            if dtype.message.class_bits[0] & 0x01 == 0 {
                Some(ByteOrder::LittleEndian)
            } else {
                Some(ByteOrder::BigEndian)
            }
        }
        DatatypeClass::Enum => dtype
            .message
            .enum_base()
            .ok()
            .and_then(|base| H5Tget_order(&H5T_construct_datatype(base))),
        _ => None,
    }
}

/// Return the sign convention of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_sign(dtype: &RuntimeDatatype) -> Option<bool> {
    dtype.message.is_signed()
}

/// Return the offset of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_offset(dtype: &RuntimeDatatype) -> Option<u16> {
    dtype.message.bit_offset()
}

/// Return the precision of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_precision(dtype: &RuntimeDatatype) -> Option<u16> {
    dtype.message.precision()
}

/// Return the floating-point field layout of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_fields(dtype: &RuntimeDatatype) -> Option<FloatFields> {
    if dtype.message.class != DatatypeClass::FloatingPoint {
        return None;
    }
    let properties = &dtype.message.properties;
    if properties.len() < 8 {
        return None;
    }
    Some(FloatFields {
        sign_position: dtype.message.class_bits[1],
        exponent_position: properties[4],
        exponent_size: properties[5],
        mantissa_position: properties[6],
        mantissa_size: properties[7],
    })
}

/// Return the floating-point exponent bias of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_ebias(dtype: &RuntimeDatatype) -> Option<u32> {
    dtype.message.exponent_bias()
}

/// Return the floating-point normalization of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_norm(dtype: &RuntimeDatatype) -> Option<u8> {
    if dtype.message.class != DatatypeClass::FloatingPoint {
        return None;
    }
    match (dtype.message.class_bits[0] >> 4) & 0x03 {
        0 => Some(2),
        1 => Some(1),
        2 => Some(0),
        _ => None,
    }
}

/// Return the internal padding of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_inpad(dtype: &RuntimeDatatype) -> Option<u8> {
    if dtype.message.class == DatatypeClass::FloatingPoint {
        Some((dtype.message.class_bits[0] >> 3) & 0x01)
    } else {
        None
    }
}

/// Return the creation property list for a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_create_plist(dtype: &RuntimeDatatype) -> DatatypeCreate {
    DatatypeCreate::from_datatype(&crate::hl::datatype::Datatype::from_message(
        dtype.message.clone(),
    ))
}

/// Return the native equivalent of a datatype.
#[allow(non_snake_case)]
///
/// Follows `H5T__get_native_type` (H5Tnative.c): integers and bitfields map
/// to the smallest native type holding their precision, floats to the
/// native float of their size group, enum/array/vlen bases and compound
/// members are made native recursively (compound members are re-laid out
/// with native alignment), and strings, opaque and reference types are
/// copied. Time types and types with no native match (wider than 64 bits,
/// or `long double`) are refused.
pub fn H5Tget_native_type(dtype: &RuntimeDatatype) -> Result<RuntimeDatatype> {
    let (message, _align) = native_message(&dtype.message)?;
    let mut native = RuntimeDatatype::new(message.class, message.size);
    native.message = message;
    native.force_conv = dtype.force_conv;
    Ok(native)
}

/// Native form of `message` and its native alignment.
fn native_message(message: &DatatypeMessage) -> Result<(DatatypeMessage, usize)> {
    let no_native = |what: &str| Err(Error::Unsupported(format!("no native type for {what}")));
    match message.class {
        DatatypeClass::FixedPoint | DatatypeClass::BitField => {
            let precision = message.precision().unwrap_or(0);
            let size = match precision {
                0..=8 => 1,
                9..=16 => 2,
                17..=32 => 4,
                33..=64 => 8,
                _ => return no_native("integers wider than 64 bits"),
            };
            let mut native = native_integer_message(size, message.is_signed().unwrap_or(false));
            if message.class == DatatypeClass::BitField {
                native.class = DatatypeClass::BitField;
                native.class_bits[0] &= !0x08;
            }
            Ok((native, size as usize))
        }
        DatatypeClass::FloatingPoint => {
            let size = match message.size {
                1 | 3 | 4 => 4,
                2 => 2,
                5..=8 => 8,
                _ => return no_native("long double"),
            };
            let native = native_float_message(size).expect("native float size is 2, 4 or 8");
            Ok((native, size as usize))
        }
        DatatypeClass::Time => no_native("time types"),
        DatatypeClass::String | DatatypeClass::Opaque => Ok((message.clone(), 1)),
        DatatypeClass::Reference => Ok((message.clone(), std::mem::align_of::<usize>())),
        DatatypeClass::VarLen if message.is_variable_string() => {
            Ok((message.clone(), std::mem::align_of::<usize>()))
        }
        DatatypeClass::VarLen => {
            let base = message
                .vlen_base()?
                .ok_or_else(|| Error::InvalidFormat("vlen datatype has no base type".into()))?;
            let (base, _) = native_message(&base)?;
            let vlen = H5Tvlen_create(&H5T_construct_datatype(base))?;
            Ok((vlen.message, std::mem::align_of::<usize>()))
        }
        DatatypeClass::Array => {
            let dims = message.array_dims_iter()?.collect::<Result<Vec<_>>>()?;
            let (base, align) = native_message(&message.array_base()?)?;
            let array = H5Tarray_create2(&H5T_construct_datatype(base), &dims)?;
            Ok((array.message, align))
        }
        DatatypeClass::Enum => native_enum_message(message),
        DatatypeClass::Compound => native_compound_message(message),
        DatatypeClass::Complex => {
            let (part, align) = native_message(&message.complex_base()?)?;
            let native = native_complex_message(part.size)
                .ok_or_else(|| Error::Unsupported("no native complex type".into()))?;
            Ok((native, align))
        }
    }
}

/// Native enum: native base type with every member's value carried over.
fn native_enum_message(message: &DatatypeMessage) -> Result<(DatatypeMessage, usize)> {
    let base = message.enum_base()?;
    let (native_base, align) = native_message(&base)?;
    let mut native = H5T__enum_create(&H5T_construct_datatype(native_base))?;
    let base_bits = base.size.saturating_mul(8);
    let signed = base.is_signed().unwrap_or(false);
    for member in message.enum_members_iter()? {
        let member = member?;
        let mut value = member.value;
        // Sign-extend negative values of a signed base so they keep their
        // numeric value in a wider native base.
        if signed && base_bits < 64 && (value >> (base_bits - 1)) & 1 == 1 {
            value |= u64::MAX << base_bits;
        }
        H5T__enum_insert(&mut native, member.name, value)?;
    }
    Ok((native.message, align))
}

/// Native compound: native member types placed in insertion order at the
/// next offset aligned for each member, the total padded to the largest
/// member alignment (`H5T__get_native_compound` / `H5T__cmp_offset`).
fn native_compound_message(message: &DatatypeMessage) -> Result<(DatatypeMessage, usize)> {
    let fields = collect_compound_fields(message)?;
    let mut members = Vec::with_capacity(fields.len());
    let mut offset = 0usize;
    let mut struct_align = 1usize;
    for field in &fields {
        let (native, align) = native_message(&field.datatype)?;
        let align = align.max(1);
        offset = offset.div_ceil(align) * align;
        let size = usize::try_from(native.size)
            .map_err(|_| Error::InvalidFormat("member size exceeds usize".into()))?;
        members.push((field.name.as_str(), offset, native));
        offset = offset
            .checked_add(size)
            .ok_or_else(|| Error::InvalidFormat("native compound size overflows".into()))?;
        struct_align = struct_align.max(align);
    }
    let total = u32::try_from(offset.div_ceil(struct_align) * struct_align)
        .map_err(|_| Error::InvalidFormat("native compound size exceeds u32".into()))?;
    let mut compound = RuntimeDatatype::new(DatatypeClass::Compound, total.max(1));
    compound.message.version = message.version;
    for (name, member_offset, native) in members {
        H5Tinsert(
            &mut compound,
            name,
            member_offset,
            H5T_construct_datatype(native),
        )?;
    }
    Ok((compound.message, struct_align))
}

/// Return the padding of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_pad(dtype: &RuntimeDatatype) -> Option<(u8, u8)> {
    match dtype.message.class {
        DatatypeClass::FixedPoint | DatatypeClass::BitField | DatatypeClass::FloatingPoint => {
            let plist = H5Tget_create_plist(dtype);
            Some((plist.low_pad(), plist.high_pad()))
        }
        _ => None,
    }
}

/// Return the index of a compound or enum member by name.
#[allow(non_snake_case)]
pub fn H5Tget_member_index(dtype: &RuntimeDatatype, name: &str) -> Option<usize> {
    if name.is_empty() {
        return None;
    }

    match dtype.message.class {
        DatatypeClass::Compound => {
            for (index, field) in dtype.message.compound_fields_iter().ok()?.enumerate() {
                let field = field.ok()?;
                if field.name == name {
                    return Some(index);
                }
            }
            None
        }
        DatatypeClass::Enum => {
            for (index, member) in dtype.message.enum_members_iter().ok()?.enumerate() {
                let member = member.ok()?;
                if member.name == name {
                    return Some(index);
                }
            }
            None
        }
        _ => None,
    }
}

/// Return the class of a compound member.
#[allow(non_snake_case)]
pub fn H5Tget_member_class(dtype: &RuntimeDatatype, index: usize) -> Option<DatatypeClass> {
    dtype
        .message
        .compound_fields_iter()
        .ok()?
        .nth(index)?
        .ok()
        .map(|field| field.class)
}

/// Return whether a datatype is a variable-length string.
#[allow(non_snake_case)]
pub fn H5Tis_variable_str(dtype: &RuntimeDatatype) -> bool {
    H5T_is_variable_str(dtype).unwrap_or(false)
}

/// Return whether a datatype is a variable-length string.
#[allow(non_snake_case)]
pub fn H5T_is_variable_str(dtype: &RuntimeDatatype) -> Result<bool> {
    match dtype.message.class {
        DatatypeClass::VarLen => Ok(dtype.message.is_variable_string()),
        _ => Ok(false),
    }
}

/// Return the character set of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_cset(dtype: &RuntimeDatatype) -> Option<u8> {
    match dtype.message.class {
        DatatypeClass::String => Some((dtype.message.class_bits[0] >> 4) & 0x0f),
        DatatypeClass::VarLen if dtype.message.is_variable_string() => {
            Some(dtype.message.class_bits[1] & 0x0f)
        }
        _ => None,
    }
}

/// Return the string-padding of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_strpad(dtype: &RuntimeDatatype) -> Option<u8> {
    match dtype.message.class {
        DatatypeClass::String => Some(dtype.message.class_bits[0] & 0x0f),
        DatatypeClass::VarLen if dtype.message.is_variable_string() => {
            Some((dtype.message.class_bits[0] >> 4) & 0x0f)
        }
        _ => None,
    }
}

/// Return the tag string of a datatype.
#[allow(non_snake_case)]
pub fn H5Tget_tag_ref(dtype: &RuntimeDatatype) -> Option<&str> {
    if dtype.message.class == DatatypeClass::Opaque {
        dtype.message.opaque_tag_str()
    } else {
        None
    }
}

/// Return the tag string of a datatype.
#[deprecated(note = "use H5Tget_tag_ref() to borrow the tag")]
#[allow(non_snake_case)]
pub fn H5Tget_tag(dtype: &RuntimeDatatype) -> Option<String> {
    H5Tget_tag_ref(dtype).map(str::to_string)
}

/// Return info about compound members without collecting all fields.
#[allow(non_snake_case)]
pub fn H5Tget_member_info_iter(dtype: &RuntimeDatatype) -> Result<CompoundFields<'_>> {
    dtype.message.compound_fields_iter()
}

/// Return info about a compound or enum member.
#[deprecated(note = "use H5Tget_member_info_iter() to avoid collecting all fields")]
#[allow(non_snake_case)]
pub fn H5Tget_member_info(dtype: &RuntimeDatatype) -> Result<Vec<CompoundField>> {
    collect_compound_fields(&dtype.message)
}

/// Return the value of an enum member.
#[allow(non_snake_case)]
pub fn H5Tget_member_value(dtype: &RuntimeDatatype, index: usize) -> Result<Option<u64>> {
    if dtype.message.class != DatatypeClass::Enum {
        return Err(Error::InvalidFormat("not an enum datatype".into()));
    }
    Ok(dtype
        .message
        .enum_members_iter()?
        .nth(index)
        .transpose()?
        .map(|member| member.value))
}

/// Return the base type of a derived datatype.
#[allow(non_snake_case)]
pub fn H5Tget_super(dtype: &RuntimeDatatype) -> Result<Option<RuntimeDatatype>> {
    let message = match dtype.message.class {
        DatatypeClass::Enum => Some(dtype.message.enum_base()?),
        DatatypeClass::VarLen => dtype.message.vlen_base()?,
        DatatypeClass::Array => Some(dtype.message.array_base()?),
        _ => None,
    };
    Ok(message.map(H5T_construct_datatype))
}

/// Return the dimensions of an array datatype.
#[allow(non_snake_case)]
pub fn H5Tget_array_dims_iter(dtype: &RuntimeDatatype) -> Result<Option<ArrayDims<'_>>> {
    if dtype.message.class == DatatypeClass::Array {
        dtype.message.array_dims_iter().map(Some)
    } else {
        Ok(None)
    }
}

/// Return the dimensions of an array datatype.
#[deprecated(note = "use H5Tget_array_dims_iter() to avoid allocating dimensions")]
#[allow(non_snake_case)]
pub fn H5Tget_array_dims(dtype: &RuntimeDatatype) -> Result<Option<Vec<u64>>> {
    H5Tget_array_dims_iter(dtype)?
        .map(|dims| dims.collect::<Result<Vec<_>>>())
        .transpose()
}

/// Set the precision of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_precision(dtype: &mut RuntimeDatatype, precision: u16) -> Result<()> {
    H5T__set_precision(dtype, precision)
}

/// Set the precision of a datatype.
#[allow(non_snake_case)]
pub fn H5T__set_precision(dtype: &mut RuntimeDatatype, precision: u16) -> Result<()> {
    if precision == 0 {
        return Err(Error::InvalidFormat(
            "datatype precision must be positive".into(),
        ));
    }
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "datatype precision cannot be changed on a locked datatype".into(),
        ));
    }

    match dtype.message.class {
        DatatypeClass::FixedPoint | DatatypeClass::BitField | DatatypeClass::FloatingPoint => {}
        DatatypeClass::Enum => {
            if !enum_has_members(&dtype.message)? {
                return Err(Error::InvalidFormat(
                    "enum datatype with no members has no precision to set".into(),
                ));
            }
            return Err(Error::Unsupported(
                "setting precision on encoded enum base datatypes is unsupported".into(),
            ));
        }
        _ => {
            return Err(Error::Unsupported(
                "datatype precision is not defined for this datatype class".into(),
            ));
        }
    }

    if dtype.message.properties.len() < 4 {
        dtype.message.properties.resize(4, 0);
    }

    let mut offset = u32::from(dtype.message.bit_offset().unwrap_or(0));
    let mut size = dtype.message.size.max(1);
    let precision_u32 = u32::from(precision);
    let size_bits = size
        .checked_mul(8)
        .ok_or_else(|| Error::InvalidFormat("datatype size in bits overflows u32".into()))?;

    if precision_u32 > size_bits {
        offset = 0;
    } else if offset
        .checked_add(precision_u32)
        .ok_or_else(|| Error::InvalidFormat("datatype offset plus precision overflows".into()))?
        > size_bits
    {
        offset = size_bits - precision_u32;
    }
    if precision_u32 > size_bits {
        size = precision_u32.div_ceil(8);
    }

    if dtype.message.class == DatatypeClass::FloatingPoint {
        if dtype.message.properties.len() < 8 {
            dtype.message.properties.resize(8, 0);
        }
        let end = offset
            .checked_add(precision_u32)
            .ok_or_else(|| Error::InvalidFormat("datatype precision end overflows".into()))?;
        let sign = u32::from(dtype.message.class_bits[1]);
        let exponent = u32::from(dtype.message.properties[4])
            .checked_add(u32::from(dtype.message.properties[5]))
            .ok_or_else(|| {
                Error::InvalidFormat("floating-point exponent field overflows".into())
            })?;
        let mantissa = u32::from(dtype.message.properties[6])
            .checked_add(u32::from(dtype.message.properties[7]))
            .ok_or_else(|| {
                Error::InvalidFormat("floating-point mantissa field overflows".into())
            })?;
        if sign >= end || exponent > end || mantissa > end {
            return Err(Error::InvalidFormat(
                "adjust sign, mantissa, and exponent fields before decreasing precision".into(),
            ));
        }
    }

    dtype.message.size = size;
    write_le_u16_at(
        &mut dtype.message.properties,
        0,
        u16::try_from(offset)
            .map_err(|_| Error::InvalidFormat("datatype bit offset exceeds u16".into()))?,
    );
    write_le_u16_at(&mut dtype.message.properties, 2, precision);
    Ok(())
}

/// Set the string-padding of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_strpad(dtype: &mut RuntimeDatatype, pad: u8) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "datatype string padding cannot be changed on a locked datatype".into(),
        ));
    }
    if pad >= 3 {
        return Err(Error::InvalidFormat("illegal string pad type".into()));
    }
    match dtype.message.class {
        DatatypeClass::String => {
            dtype.message.class_bits[0] = (dtype.message.class_bits[0] & !0x0f) | pad;
            Ok(())
        }
        DatatypeClass::VarLen if dtype.message.is_variable_string() => {
            dtype.message.class_bits[0] = (dtype.message.class_bits[0] & !0xf0) | (pad << 4);
            Ok(())
        }
        _ => Err(Error::Unsupported(
            "datatype string padding is not defined for this datatype class".into(),
        )),
    }
}

/// Set the character set of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_cset(dtype: &mut RuntimeDatatype, cset: u8) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "datatype character set cannot be changed on a locked datatype".into(),
        ));
    }
    if cset >= 2 {
        return Err(Error::InvalidFormat("illegal character set type".into()));
    }
    match dtype.message.class {
        DatatypeClass::String => {
            dtype.message.class_bits[0] = (dtype.message.class_bits[0] & !0xf0) | (cset << 4);
            Ok(())
        }
        DatatypeClass::VarLen if dtype.message.is_variable_string() => {
            dtype.message.class_bits[1] = (dtype.message.class_bits[1] & !0x0f) | cset;
            Ok(())
        }
        _ => Err(Error::Unsupported(
            "datatype character set is not defined for this datatype class".into(),
        )),
    }
}

/// `H5T_OPAQUE_TAG_MAX`: tags must be shorter than this.
const OPAQUE_TAG_MAX: usize = 256;

/// Set the tag string of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_tag(dtype: &mut RuntimeDatatype, tag: impl Into<String>) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "opaque datatype tag cannot be changed on a locked datatype".into(),
        ));
    }
    if dtype.message.class != DatatypeClass::Opaque {
        return Err(Error::InvalidFormat("not an opaque data type".into()));
    }
    let tag = tag.into();
    if tag.len() >= OPAQUE_TAG_MAX {
        return Err(Error::InvalidFormat("opaque datatype tag too long".into()));
    }
    if tag.as_bytes().contains(&0) {
        return Err(Error::InvalidFormat(
            "opaque datatype tag contains NUL".into(),
        ));
    }
    // H5O_dtype encode: the tag is NUL-padded to a multiple of 8 bytes and
    // its padded length is stored in the low class-bits byte. libhdf5
    // computes `(len + 7) & 0xf8`, which wraps to 0 and drops tags of
    // 249-255 bytes; refuse those instead of losing the tag.
    let aligned = tag.len().div_ceil(8) * 8;
    let aligned_bits = u8::try_from(aligned)
        .map_err(|_| Error::InvalidFormat("opaque datatype tag is too long to encode".into()))?;
    let mut properties = tag.into_bytes();
    properties.resize(aligned, 0);
    dtype.message.class_bits = [aligned_bits, 0, 0];
    dtype.message.properties = properties;
    Ok(())
}

/// Return a compound-member offset.
#[allow(non_snake_case)]
pub fn H5Tget_member_offset(dtype: &RuntimeDatatype, index: usize) -> Option<usize> {
    dtype
        .message
        .compound_fields_iter()
        .ok()?
        .nth(index)?
        .ok()
        .map(|field| field.byte_offset)
}

/// Return a compound-member offset.
#[allow(non_snake_case)]
pub fn H5T_get_member_offset(dtype: &RuntimeDatatype, index: usize) -> Option<usize> {
    H5Tget_member_offset(dtype, index)
}

/// Datatype operation: get member size.
#[allow(non_snake_case)]
pub fn H5T__get_member_size(dtype: &RuntimeDatatype, index: usize) -> Option<usize> {
    dtype
        .message
        .compound_fields_iter()
        .ok()?
        .nth(index)?
        .ok()
        .map(|field| field.size)
}

/// Datatype operation: reopen member type.
#[allow(non_snake_case)]
pub fn H5T__reopen_member_type(dtype: &RuntimeDatatype, index: usize) -> Option<RuntimeDatatype> {
    let msg = dtype
        .message
        .compound_fields_iter()
        .ok()?
        .nth(index)?
        .ok()?
        .datatype;
    Some(RuntimeDatatype {
        name: None,
        message: msg,
        locked: false,
        committed: false,
        immutable: false,
        loc: None,
        force_conv: false,
        owned_vol_obj: None,
    })
}

/// Return a compound-member type.
#[allow(non_snake_case)]
pub fn H5T_get_member_type(dtype: &RuntimeDatatype, index: usize) -> Option<RuntimeDatatype> {
    H5T__reopen_member_type(dtype, index)
}

/// Insert an entry into a datatype.
#[allow(non_snake_case)]
pub fn H5Tinsert(
    dtype: &mut RuntimeDatatype,
    name: &str,
    offset: usize,
    member: RuntimeDatatype,
) -> Result<()> {
    if dtype.message.class != DatatypeClass::Compound {
        return Err(Error::InvalidFormat("not a compound datatype".into()));
    }
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat("parent type read-only".into()));
    }
    if name.is_empty() || name.as_bytes().contains(&0) {
        return Err(Error::InvalidFormat("no member name".into()));
    }
    let old_nmembers =
        u16::from(dtype.message.class_bits[0]) | (u16::from(dtype.message.class_bits[1]) << 8);
    if old_nmembers == u16::MAX {
        return Err(Error::InvalidFormat(
            "compound datatype member count exceeds u16".into(),
        ));
    }
    if old_nmembers > 0 {
        for field in dtype.message.compound_fields_iter()? {
            let field = field?;
            if field.name == name {
                return Err(Error::InvalidFormat("member name is not unique".into()));
            }
            let field_end = field
                .byte_offset
                .checked_add(field.size)
                .ok_or_else(|| Error::InvalidFormat("compound member end overflows".into()))?;
            let new_end = offset
                .checked_add(usize::try_from(member.message.size).map_err(|_| {
                    Error::InvalidFormat("member datatype size exceeds usize".into())
                })?)
                .ok_or_else(|| Error::InvalidFormat("compound member end overflows".into()))?;
            if (offset <= field.byte_offset && new_end > field.byte_offset)
                || (field.byte_offset <= offset && field_end > offset)
            {
                return Err(Error::InvalidFormat(
                    "member overlaps with another member".into(),
                ));
            }
        }
    }

    let member_size = usize::try_from(member.message.size)
        .map_err(|_| Error::InvalidFormat("member datatype size exceeds usize".into()))?;
    let member_end = offset
        .checked_add(member_size)
        .ok_or_else(|| Error::InvalidFormat("compound member end overflows".into()))?;
    if member_end
        > usize::try_from(dtype.message.size)
            .map_err(|_| Error::InvalidFormat("compound datatype size exceeds usize".into()))?
    {
        return Err(Error::InvalidFormat(
            "member extends past end of compound type".into(),
        ));
    }

    // Build the new message aside and commit it only once everything has
    // been validated, so a failed insert leaves the compound unchanged.
    // A member with a newer encoding upgrades the parent first
    // (H5T__insert -> H5T__upgrade_version, H5Tcompound.c).
    let mut encoded_member = Vec::new();
    encode_message_image_into(&member, &mut encoded_member)?;
    let mut next = if member.message.version > dtype.message.version {
        upgrade_datatype_message(&dtype.message, member.message.version)?
    } else {
        dtype.message.clone()
    };
    let name_start = next.properties.len();
    next.properties.extend_from_slice(name.as_bytes());
    next.properties.push(0);
    if next.version < 3 {
        while !(next.properties.len() - name_start).is_multiple_of(8) {
            next.properties.push(0);
        }
        next.properties.extend_from_slice(
            &u32::try_from(offset)
                .map_err(|_| Error::InvalidFormat("compound member offset exceeds u32".into()))?
                .to_le_bytes(),
        );
        if next.version == 1 {
            // Version 1 members carry a 28-byte legacy dimension block
            // (H5Odtype.c); version 2 dropped it.
            next.properties.extend_from_slice(&[0; 28]);
        }
    } else {
        // H5VM_limit_enc_size(size): log2(size) / 8 + 1.
        let size = usize::try_from(next.size)
            .map_err(|_| Error::InvalidFormat("compound datatype size exceeds usize".into()))?
            .max(1);
        let offset_size = size.ilog2() as usize / 8 + 1;
        for shift in 0..offset_size {
            next.properties.push(((offset >> (8 * shift)) & 0xff) as u8);
        }
    }
    next.properties.extend_from_slice(&encoded_member);

    let new_nmembers = old_nmembers + 1;
    next.class_bits[0] = (new_nmembers & 0xff) as u8;
    next.class_bits[1] = (new_nmembers >> 8) as u8;
    DatatypeMessage::decode(&datatype_message_image(&next))?;
    dtype.message = next;
    dtype.force_conv |= member.force_conv;
    Ok(())
}

/// Datatype operation: pack.
#[allow(non_snake_case)]
pub fn H5T__pack(_dtype: &mut RuntimeDatatype) {}

/// Datatype operation: is packed.
#[allow(non_snake_case)]
pub fn H5T__is_packed(_dtype: &RuntimeDatatype) -> bool {
    true
}

/// Update a datatype.
#[allow(non_snake_case)]
pub fn H5T__update_packed(_dtype: &mut RuntimeDatatype) {}

/// Return the offset of a datatype.
#[allow(non_snake_case)]
pub fn H5T_get_offset(dtype: &RuntimeDatatype) -> Option<u16> {
    dtype.message.bit_offset()
}

/// Set the offset of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_offset(dtype: &mut RuntimeDatatype, offset: u16) -> Result<()> {
    H5T__set_offset(dtype, offset)
}

/// Set the offset of a datatype.
#[allow(non_snake_case)]
pub fn H5T__set_offset(dtype: &mut RuntimeDatatype, offset: u16) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "datatype offset cannot be changed on a locked datatype".into(),
        ));
    }

    match dtype.message.class {
        DatatypeClass::FixedPoint | DatatypeClass::BitField | DatatypeClass::FloatingPoint => {}
        DatatypeClass::String if offset == 0 => return Ok(()),
        DatatypeClass::String => {
            return Err(Error::InvalidFormat(
                "datatype offset must be zero for strings".into(),
            ));
        }
        DatatypeClass::Enum => {
            if enum_has_members(&dtype.message)? {
                return Err(Error::InvalidFormat(
                    "enum datatype offset cannot change after members are defined".into(),
                ));
            }
            return Err(Error::Unsupported(
                "setting offset on encoded enum base datatypes is unsupported".into(),
            ));
        }
        _ => {
            return Err(Error::Unsupported(
                "datatype offset is not defined for this datatype class".into(),
            ));
        }
    }

    if dtype.message.properties.len() < 4 {
        dtype.message.properties.resize(4, 0);
    }
    let precision = u32::from(dtype.message.precision().unwrap_or(0));
    let end_bit = u32::from(offset)
        .checked_add(precision)
        .ok_or_else(|| Error::InvalidFormat("datatype offset plus precision overflows".into()))?;
    let size_bits = dtype
        .message
        .size
        .max(1)
        .checked_mul(8)
        .ok_or_else(|| Error::InvalidFormat("datatype size in bits overflows u32".into()))?;
    if end_bit > size_bits {
        dtype.message.size = end_bit.div_ceil(8);
    }
    write_le_u16_at(&mut dtype.message.properties, 0, offset);
    Ok(())
}

/// A new, transient (uncommitted, unlocked) datatype wrapping `message`.
fn new_derived_datatype(message: DatatypeMessage, force_conv: bool) -> RuntimeDatatype {
    RuntimeDatatype {
        name: None,
        message,
        locked: false,
        committed: false,
        immutable: false,
        loc: None,
        force_conv,
        owned_vol_obj: None,
    }
}

/// Create an array datatype of `base` with the given dimensions. Mirrors
/// `H5T__array_create`: size is base size times the element count, the
/// message version is at least 2, and the properties hold the rank, the
/// dimensions (plus the v2 permutation table) and the encoded base type.
#[allow(non_snake_case)]
pub fn H5Tarray_create2(base: &RuntimeDatatype, dims: &[u64]) -> Result<RuntimeDatatype> {
    if dims.is_empty() || dims.len() > 32 {
        return Err(Error::InvalidFormat(format!(
            "array datatype rank {} is out of range",
            dims.len()
        )));
    }
    let mut nelem = 1u32;
    let mut dims_u32 = Vec::with_capacity(dims.len());
    for &dim in dims {
        let dim = u32::try_from(dim)
            .ok()
            .filter(|&dim| dim > 0)
            .ok_or_else(|| Error::InvalidFormat(format!("invalid array dimension {dim}")))?;
        nelem = nelem
            .checked_mul(dim)
            .ok_or_else(|| Error::InvalidFormat("array element count overflow".into()))?;
        dims_u32.push(dim);
    }
    let size = base
        .message
        .size
        .checked_mul(nelem)
        .ok_or_else(|| Error::InvalidFormat("array datatype size overflow".into()))?;
    let version = base.message.version.max(2);

    let mut base_image = Vec::new();
    encode_message_image_into(base, &mut base_image)?;
    let mut properties = vec![dims_u32.len() as u8];
    if version < 3 {
        properties.extend_from_slice(&[0; 3]);
    }
    for dim in &dims_u32 {
        properties.extend_from_slice(&dim.to_le_bytes());
    }
    if version < 3 {
        for index in 0..dims_u32.len() as u32 {
            properties.extend_from_slice(&index.to_le_bytes());
        }
    }
    properties.extend_from_slice(&base_image);

    Ok(new_derived_datatype(
        DatatypeMessage {
            version,
            class: DatatypeClass::Array,
            class_bits: [0; 3],
            size,
            properties,
        },
        base.force_conv,
    ))
}

/// Create a variable-length sequence datatype of `base`. Mirrors
/// `H5T__vlen_create`: the version is inherited from the base, conversions
/// are forced, and the in-memory size is that of `hvl_t`.
#[allow(non_snake_case)]
pub fn H5Tvlen_create(base: &RuntimeDatatype) -> Result<RuntimeDatatype> {
    let mut base_image = Vec::new();
    encode_message_image_into(base, &mut base_image)?;
    // hvl_t: a size_t length and a pointer.
    let size = (std::mem::size_of::<usize>() + std::mem::size_of::<*const u8>()) as u32;
    Ok(new_derived_datatype(
        DatatypeMessage {
            version: base.message.version,
            class: DatatypeClass::VarLen,
            class_bits: [0; 3],
            size,
            properties: base_image,
        },
        true,
    ))
}

/// Create a complex-number datatype. The datatype message layer has no
/// complex class (class 11) yet, so this fails instead of returning a
/// mislabelled compound type.
#[allow(non_snake_case)]
pub fn H5Tcomplex_create(_base: &RuntimeDatatype) -> Result<RuntimeDatatype> {
    Err(Error::Unsupported(
        "complex datatypes are not supported".into(),
    ))
}

/// Datatype operation: get force conv.
#[allow(non_snake_case)]
pub fn H5T_get_force_conv(dtype: &RuntimeDatatype) -> bool {
    dtype.force_conv
}

/// Visit the entries of a datatype.
#[allow(non_snake_case)]
pub fn H5T__visit_cb(
    dtype: &RuntimeDatatype,
    mut visitor: impl FnMut(DatatypeClass) -> Result<()>,
) -> Result<()> {
    visitor(dtype.message.class)
}

/// Visit the entries of a datatype.
#[deprecated(note = "use H5T__visit_cb() to avoid allocating a class list")]
#[allow(non_snake_case)]
pub fn H5T__visit(dtype: &RuntimeDatatype) -> Vec<DatatypeClass> {
    let mut classes = Vec::with_capacity(1);
    let _ = H5T__visit_cb(dtype, |class| {
        classes.push(class);
        Ok(())
    });
    classes
}

/// Datatype operation: print path stats.
#[allow(non_snake_case)]
pub fn H5T__print_path_stats_fmt(
    registry: &DatatypeRegistry,
    out: &mut impl fmt::Write,
) -> fmt::Result {
    write!(out, "DatatypePaths({})", registry.paths.len())
}

/// Datatype operation: print path stats.
#[allow(non_snake_case)]
pub fn H5T__print_path_stats_into(registry: &DatatypeRegistry, out: &mut String) {
    let _ = H5T__print_path_stats_fmt(registry, out);
}

/// Datatype operation: print path stats.
#[deprecated(note = "use H5T__print_path_stats_into() to reuse caller-provided String storage")]
#[allow(non_snake_case)]
pub fn H5T__print_path_stats(registry: &DatatypeRegistry) -> String {
    let mut out = String::new();
    H5T__print_path_stats_into(registry, &mut out);
    out
}

/// Return a debug-friendly representation of a datatype.
#[allow(non_snake_case)]
pub fn H5T_debug_fmt(dtype: &RuntimeDatatype, out: &mut impl fmt::Write) -> fmt::Result {
    write!(
        out,
        "RuntimeDatatype(class={:?}, size={})",
        dtype.message.class, dtype.message.size
    )
}

/// Return a debug-friendly representation of a datatype.
#[allow(non_snake_case)]
pub fn H5T_debug_into(dtype: &RuntimeDatatype, out: &mut String) {
    let _ = H5T_debug_fmt(dtype, out);
}

/// Return a debug-friendly representation of a datatype.
#[deprecated(note = "use H5T_debug_into() to reuse caller-provided String storage")]
#[allow(non_snake_case)]
pub fn H5T_debug(dtype: &RuntimeDatatype) -> String {
    let mut out = String::new();
    H5T_debug_into(dtype, &mut out);
    out
}

/// Internal helper `conv_copy`.
fn conv_copy(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    conv_copy_into(data, &mut out);
    out
}

/// Native C type of a hard conversion function (`H5T__conv_<src>_<dst>`),
/// for the LP64 platforms this crate targets.
#[derive(Debug, Clone, Copy)]
enum NativeConvType {
    Integer {
        size: u32,
        signed: bool,
    },
    Float {
        size: u32,
    },
    Complex {
        part_size: u32,
    },
    /// `long double` / `long double _Complex`: not modelled.
    LongDouble,
}

impl NativeConvType {
    /// Datatype message for this native type.
    fn message(self) -> Result<DatatypeMessage> {
        match self {
            Self::Integer { size, signed } => Ok(native_integer_message(size, signed)),
            Self::Float { size } => native_float_message(size)
                .ok_or_else(|| Error::Unsupported("no native float of this size".into())),
            Self::Complex { part_size } => native_complex_message(part_size)
                .ok_or_else(|| Error::Unsupported("no native complex of this size".into())),
            Self::LongDouble => Err(Error::Unsupported(
                "long double conversions are not supported".into(),
            )),
        }
    }
}

/// Run a hard conversion between two native types through the crate's
/// datatype converter (`crate::hl::conversion`).
fn native_conv_into(
    src: NativeConvType,
    dst: NativeConvType,
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    let src = src.message()?;
    let dst = dst.message()?;
    out.clear();
    crate::hl::conversion::convert_between_datatypes_into(data, &src, &dst, out)
}

/// Error for the soft conversion entry points that need the source and
/// destination datatypes (conversion path data) to do anything: copying the
/// bytes unchanged would silently produce wrong values.
fn conversion_needs_types(function: &str) -> Error {
    Error::Unsupported(format!(
        "{function} needs the source and destination datatypes; use H5T_convert_into"
    ))
}

/// Internal helper `conv_copy_into`.
fn conv_copy_into(data: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(data);
}

/// Initialize the datatype subsystem.
#[allow(non_snake_case)]
pub fn H5T__conv_enum_init_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_enum_init"))
}

/// Initialize the datatype subsystem.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_enum_init(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_enum_init_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv enum.
#[allow(non_snake_case)]
pub fn H5T__conv_enum_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_enum"))
}

/// Datatype operation: conv enum.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_enum(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_enum_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv enum numeric.
#[allow(non_snake_case)]
pub fn H5T__conv_enum_numeric_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_enum_numeric"))
}

/// Datatype operation: conv enum numeric.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_enum_numeric(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_enum_numeric_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv struct subset.
#[allow(non_snake_case)]
pub fn H5T__conv_struct_subset_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_struct_subset"))
}

/// Datatype operation: conv struct subset.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_struct_subset(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_struct_subset_into(data, &mut out)?;
    Ok(out)
}
/// Initialize the datatype subsystem.
#[allow(non_snake_case)]
pub fn H5T__conv_struct_init_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_struct_init"))
}

/// Initialize the datatype subsystem.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_struct_init(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_struct_init_into(data, &mut out)?;
    Ok(out)
}
/// Free a datatype's in-memory resources.
#[allow(non_snake_case)]
pub fn H5T__conv_struct_free_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_struct_free"))
}

/// Free a datatype's in-memory resources.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_struct_free(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_struct_free_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv struct.
#[allow(non_snake_case)]
pub fn H5T__conv_struct_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_struct"))
}

/// Datatype operation: conv struct.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_struct(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_struct_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv struct opt.
#[allow(non_snake_case)]
pub fn H5T__conv_struct_opt_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_struct_opt"))
}

/// Datatype operation: conv struct opt.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_struct_opt(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_struct_opt_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv complex.
#[allow(non_snake_case)]
pub fn H5T__conv_complex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_complex"))
}

/// Datatype operation: conv complex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_complex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_complex_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv complex loop.
#[allow(non_snake_case)]
pub fn H5T__conv_complex_loop_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_complex_loop"))
}

/// Datatype operation: conv complex loop.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_complex_loop(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_complex_loop_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv complex part.
#[allow(non_snake_case)]
pub fn H5T__conv_complex_part_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_complex_part"))
}

/// Datatype operation: conv complex part.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_complex_part(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_complex_part_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv complex i.
#[allow(non_snake_case)]
pub fn H5T__conv_complex_i_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_complex_i"))
}

/// Datatype operation: conv complex i.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_complex_i(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_complex_i_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv complex f.
#[allow(non_snake_case)]
pub fn H5T__conv_complex_f_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_complex_f"))
}

/// Datatype operation: conv complex f.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_complex_f(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_complex_f_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv complex f matched.
#[allow(non_snake_case)]
pub fn H5T__conv_complex_f_matched_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_complex_f_matched"))
}

/// Datatype operation: conv complex f matched.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_complex_f_matched(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_complex_f_matched_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv complex compat.
#[allow(non_snake_case)]
pub fn H5T__conv_complex_compat_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_complex_compat"))
}

/// Datatype operation: conv complex compat.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_complex_compat(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_complex_compat_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv ref.
#[allow(non_snake_case)]
pub fn H5T__conv_ref_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_ref"))
}

/// Datatype operation: conv ref.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ref(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ref_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: sort value.
#[allow(non_snake_case)]
pub fn H5T__sort_value(dtype: &mut RuntimeDatatype, map: Option<&mut [usize]>) -> Result<()> {
    match dtype.message.class {
        DatatypeClass::Compound => {
            let mut members = collect_compound_fields(&dtype.message)?
                .into_iter()
                .enumerate()
                .collect::<Vec<_>>();
            members.sort_by_key(|(_, field)| field.byte_offset);

            let mut sorted = RuntimeDatatype::new(DatatypeClass::Compound, dtype.message.size);
            sorted.message.version = dtype.message.version;
            let locked = dtype.locked;
            let immutable = dtype.immutable;
            for (_, field) in &members {
                H5Tinsert(
                    &mut sorted,
                    &field.name,
                    field.byte_offset,
                    H5T_construct_datatype((*field.datatype).clone()),
                )?;
            }
            if let Some(map) = map {
                let old = map.to_vec();
                for (idx, (old_idx, _)) in members.iter().enumerate().take(map.len()) {
                    if let Some(value) = old.get(*old_idx) {
                        map[idx] = *value;
                    }
                }
            }
            dtype.message = sorted.message;
            dtype.locked = locked;
            dtype.immutable = immutable;
            Ok(())
        }
        DatatypeClass::Enum => dtype.message.sort_enum_members(EnumMemberOrder::Value, map),
        _ => Err(Error::InvalidFormat(
            "datatype members can only be sorted for compound and enum types".into(),
        )),
    }
}
/// Datatype operation: sort name.
#[allow(non_snake_case)]
pub fn H5T__sort_name(dtype: &mut RuntimeDatatype, map: Option<&mut [usize]>) -> Result<()> {
    match dtype.message.class {
        DatatypeClass::Compound => {
            let mut members = collect_compound_fields(&dtype.message)?
                .into_iter()
                .enumerate()
                .collect::<Vec<_>>();
            members.sort_by(|(_, left), (_, right)| left.name.cmp(&right.name));

            let mut sorted = RuntimeDatatype::new(DatatypeClass::Compound, dtype.message.size);
            sorted.message.version = dtype.message.version;
            let locked = dtype.locked;
            let immutable = dtype.immutable;
            for (_, field) in &members {
                H5Tinsert(
                    &mut sorted,
                    &field.name,
                    field.byte_offset,
                    H5T_construct_datatype((*field.datatype).clone()),
                )?;
            }
            if let Some(map) = map {
                let old = map.to_vec();
                for (idx, (old_idx, _)) in members.iter().enumerate().take(map.len()) {
                    if let Some(value) = old.get(*old_idx) {
                        map[idx] = *value;
                    }
                }
            }
            dtype.message = sorted.message;
            dtype.locked = locked;
            dtype.immutable = immutable;
            Ok(())
        }
        DatatypeClass::Enum => dtype.message.sort_enum_members(EnumMemberOrder::Name, map),
        _ => Err(Error::InvalidFormat(
            "datatype members can only be sorted for compound and enum types".into(),
        )),
    }
}
/// Datatype operation: reverse order.
#[allow(non_snake_case)]
pub fn H5T__reverse_order_into(
    data: &[u8],
    order: H5TDetectedOrder,
    is_complex: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    let size = data.len();
    if order == H5TDetectedOrder::Vax && !size.is_multiple_of(2) {
        return Err(Error::InvalidFormat(
            "VAX byte order requires an even byte count".into(),
        ));
    }
    if order == H5TDetectedOrder::BigEndian && is_complex && !size.is_multiple_of(2) {
        return Err(Error::InvalidFormat(
            "complex byte order requires an even byte count".into(),
        ));
    }

    out.clear();
    out.resize(size, 0);
    match order {
        H5TDetectedOrder::Vax => {
            for i in (0..size).step_by(2) {
                out[i] = data[(size - 2) - i];
                out[i + 1] = data[(size - 1) - i];
            }
        }
        H5TDetectedOrder::BigEndian => {
            if is_complex {
                let part_size = size / 2;
                for i in 0..part_size {
                    out[part_size - (i + 1)] = data[i];
                }
                for i in 0..part_size {
                    out[part_size + part_size - (i + 1)] = data[part_size + i];
                }
            } else {
                for i in 0..size {
                    out[size - (i + 1)] = data[i];
                }
            }
        }
        H5TDetectedOrder::LittleEndian => {
            out.copy_from_slice(data);
        }
    }
    Ok(())
}

/// Datatype operation: reverse order.
#[deprecated(note = "use H5T__reverse_order_into() to reuse caller-provided output storage")]
#[allow(non_snake_case)]
pub fn H5T__reverse_order(
    data: &[u8],
    order: H5TDetectedOrder,
    is_complex: bool,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__reverse_order_into(data, order, is_complex, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv noop.
#[allow(non_snake_case)]
pub fn H5T__conv_noop_into(data: &[u8], out: &mut Vec<u8>) {
    conv_copy_into(data, out);
}

/// Datatype operation: conv noop.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_noop(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_noop_into(data, &mut out);
    out
}
/// Datatype operation: conv order opt.
#[allow(non_snake_case)]
pub fn H5T__conv_order_opt_into(
    data: &[u8],
    element_size: usize,
    order: H5TDetectedOrder,
    is_complex: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    if element_size == 0 || !matches!(element_size, 1 | 2 | 4 | 8 | 16) {
        return Err(Error::Unsupported(
            "byte-order optimized conversion only supports 1, 2, 4, 8, or 16 byte elements".into(),
        ));
    }
    if !data.len().is_multiple_of(element_size) {
        return Err(Error::InvalidFormat(
            "byte-order conversion buffer is not element aligned".into(),
        ));
    }
    if order == H5TDetectedOrder::Vax && !element_size.is_multiple_of(2) {
        return Err(Error::InvalidFormat(
            "VAX byte order requires an even byte count".into(),
        ));
    }
    if order == H5TDetectedOrder::BigEndian && is_complex && !element_size.is_multiple_of(2) {
        return Err(Error::InvalidFormat(
            "complex byte order requires an even byte count".into(),
        ));
    }

    let mut next = Vec::new();
    next.try_reserve_exact(data.len()).map_err(|err| {
        Error::InvalidFormat(format!(
            "datatype byte-order output allocation failed: {err}"
        ))
    })?;
    let mut reversed = Vec::new();
    reversed.try_reserve_exact(element_size).map_err(|err| {
        Error::InvalidFormat(format!(
            "datatype byte-order scratch allocation failed: {err}"
        ))
    })?;
    for element in data.chunks_exact(element_size) {
        H5T__reverse_order_into(element, order, is_complex, &mut reversed)?;
        next.extend_from_slice(&reversed);
    }
    out.try_reserve_exact(next.len()).map_err(|err| {
        Error::InvalidFormat(format!(
            "datatype byte-order output allocation failed: {err}"
        ))
    })?;
    out.clear();
    out.extend_from_slice(&next);
    Ok(())
}

/// Datatype operation: conv order opt.
#[deprecated(note = "use H5T__conv_order_opt_into() to reuse caller-provided output storage")]
#[allow(non_snake_case)]
pub fn H5T__conv_order_opt(
    data: &[u8],
    element_size: usize,
    order: H5TDetectedOrder,
    is_complex: bool,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_order_opt_into(data, element_size, order, is_complex, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv i f loop.
#[allow(non_snake_case)]
pub fn H5T__conv_i_f_loop_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_i_f_loop"))
}

/// Datatype operation: conv i f loop.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_i_f_loop(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_i_f_loop_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv i complex.
#[allow(non_snake_case)]
pub fn H5T__conv_i_complex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_i_complex"))
}

/// Datatype operation: conv i complex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_i_complex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_i_complex_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv f f loop.
#[allow(non_snake_case)]
pub fn H5T__conv_f_f_loop_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_f_f_loop"))
}

/// Datatype operation: conv f f loop.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_f_f_loop(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_f_f_loop_into(data, &mut out)?;
    Ok(out)
}
/// Find an entry in a datatype.
#[allow(non_snake_case)]
pub fn H5T__conv_float_find_special(
    data: &[u8],
    fields: FloatFields,
    norm: u8,
) -> Result<(H5TConvFloatSpecval, u64)> {
    let sign_position = fields.sign_position as usize;
    if sign_position >= data.len().saturating_mul(8) {
        return Err(Error::InvalidFormat(
            "floating-point sign bit is outside buffer".into(),
        ));
    }

    let sign = ((data[sign_position / 8] >> (sign_position % 8)) & 1) as u64;
    let mantissa_has_one = H5T__bit_find(
        data,
        fields.mantissa_position as usize,
        fields.mantissa_size as usize,
        H5TBitSearchDirection::Lsb,
        true,
    )
    .is_some();
    let exponent_has_one = H5T__bit_find(
        data,
        fields.exponent_position as usize,
        fields.exponent_size as usize,
        H5TBitSearchDirection::Lsb,
        true,
    )
    .is_some();
    let exponent_all_ones = H5T__bit_find(
        data,
        fields.exponent_position as usize,
        fields.exponent_size as usize,
        H5TBitSearchDirection::Lsb,
        false,
    )
    .is_none();

    let special = if !mantissa_has_one {
        if !exponent_has_one {
            if sign != 0 {
                H5TConvFloatSpecval::NegZero
            } else {
                H5TConvFloatSpecval::PosZero
            }
        } else if exponent_all_ones {
            if sign != 0 {
                H5TConvFloatSpecval::NegInf
            } else {
                H5TConvFloatSpecval::PosInf
            }
        } else {
            H5TConvFloatSpecval::Regular
        }
    } else if norm == 2
        && exponent_all_ones
        && fields.mantissa_size > 0
        && H5T__bit_find(
            data,
            fields.mantissa_position as usize,
            fields.mantissa_size.saturating_sub(1) as usize,
            H5TBitSearchDirection::Lsb,
            true,
        )
        .is_none()
    {
        if sign != 0 {
            H5TConvFloatSpecval::NegInf
        } else {
            H5TConvFloatSpecval::PosInf
        }
    } else if exponent_all_ones {
        H5TConvFloatSpecval::Nan
    } else {
        H5TConvFloatSpecval::Regular
    };

    Ok((special, sign))
}
/// Datatype operation: conv f i loop.
#[allow(non_snake_case)]
pub fn H5T__conv_f_i_loop_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_f_i_loop"))
}

/// Datatype operation: conv f i loop.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_f_i_loop(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_f_i_loop_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv f complex.
#[allow(non_snake_case)]
pub fn H5T__conv_f_complex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_f_complex"))
}

/// Datatype operation: conv f complex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_f_complex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_f_complex_into(data, &mut out)?;
    Ok(out)
}
/// Free a datatype's in-memory resources.
#[allow(non_snake_case)]
pub fn H5T__conv_vlen_nested_free_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_vlen_nested_free"))
}

/// Free a datatype's in-memory resources.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_vlen_nested_free(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_vlen_nested_free_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv vlen.
#[allow(non_snake_case)]
pub fn H5T__conv_vlen_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_vlen"))
}

/// Datatype operation: conv vlen.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_vlen(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_vlen_into(data, &mut out)?;
    Ok(out)
}
/// Read from a datatype.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_seq_read_ref(data: &[u8]) -> &[u8] {
    data
}

/// Read from a datatype.
#[deprecated(note = "use H5T__vlen_mem_seq_read_ref() to borrow the vlen sequence bytes")]
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_seq_read(data: &[u8]) -> Vec<u8> {
    conv_copy(data)
}
/// Datatype operation: conv b b.
#[allow(non_snake_case)]
pub fn H5T__conv_b_b_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_b_b"))
}

/// Datatype operation: conv b b.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_b_b(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_b_b_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv s s.
#[allow(non_snake_case)]
pub fn H5T__conv_s_s_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_s_s"))
}

/// Datatype operation: conv s s.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_s_s(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_s_s_into(data, &mut out)?;
    Ok(out)
}
/// Datatype operation: conv array.
#[allow(non_snake_case)]
pub fn H5T__conv_array_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let _ = (data, out);
    Err(conversion_needs_types("H5T__conv_array"))
}

/// Datatype operation: conv array.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_array(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_array_into(data, &mut out)?;
    Ok(out)
}

/// Set the floating-point field layout of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_fields(
    dtype: &mut RuntimeDatatype,
    sign_position: usize,
    exponent_position: usize,
    exponent_size: usize,
    mantissa_position: usize,
    mantissa_size: usize,
) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "floating-point fields cannot be changed on a locked datatype".into(),
        ));
    }
    if dtype.message.class != DatatypeClass::FloatingPoint {
        return Err(Error::InvalidFormat(
            "operation not defined for datatype class".into(),
        ));
    }
    if dtype.message.properties.len() < 8 {
        dtype.message.properties.resize(8, 0);
    }
    let offset = usize::from(dtype.message.bit_offset().unwrap_or(0));
    let precision = usize::from(dtype.message.precision().unwrap_or(0));
    let exponent_end = exponent_position
        .checked_add(exponent_size)
        .ok_or_else(|| Error::InvalidFormat("exponent field overflows".into()))?;
    let mantissa_end = mantissa_position
        .checked_add(mantissa_size)
        .ok_or_else(|| Error::InvalidFormat("mantissa field overflows".into()))?;
    let precision_end = offset
        .checked_add(precision)
        .ok_or_else(|| Error::InvalidFormat("floating-point precision overflows".into()))?;
    if exponent_position < offset || exponent_end > precision_end {
        return Err(Error::InvalidFormat(
            "exponent bit field size/location is invalid".into(),
        ));
    }
    if mantissa_position < offset || mantissa_end > precision_end {
        return Err(Error::InvalidFormat(
            "mantissa bit field size/location is invalid".into(),
        ));
    }
    if sign_position < offset || sign_position >= precision_end {
        return Err(Error::InvalidFormat("sign location is not valid".into()));
    }
    if sign_position >= exponent_position && sign_position < exponent_end {
        return Err(Error::InvalidFormat(
            "sign bit appears within exponent field".into(),
        ));
    }
    if sign_position >= mantissa_position && sign_position < mantissa_end {
        return Err(Error::InvalidFormat(
            "sign bit appears within mantissa field".into(),
        ));
    }
    if (mantissa_position < exponent_position && mantissa_end > exponent_position)
        || (exponent_position < mantissa_position && exponent_end > mantissa_position)
    {
        return Err(Error::InvalidFormat(
            "exponent and mantissa fields overlap".into(),
        ));
    }

    dtype.message.class_bits[1] = u8::try_from(sign_position)
        .map_err(|_| Error::InvalidFormat("sign position exceeds u8".into()))?;
    dtype.message.properties[4] = u8::try_from(exponent_position)
        .map_err(|_| Error::InvalidFormat("exponent position exceeds u8".into()))?;
    dtype.message.properties[5] = u8::try_from(exponent_size)
        .map_err(|_| Error::InvalidFormat("exponent size exceeds u8".into()))?;
    dtype.message.properties[6] = u8::try_from(mantissa_position)
        .map_err(|_| Error::InvalidFormat("mantissa position exceeds u8".into()))?;
    dtype.message.properties[7] = u8::try_from(mantissa_size)
        .map_err(|_| Error::InvalidFormat("mantissa size exceeds u8".into()))?;
    Ok(())
}
/// Set the floating-point exponent bias of a datatype.
#[allow(non_snake_case)]
///
/// Like `H5Tset_ebias` (H5Tfloat.c) this only applies to transient
/// floating-point types.
pub fn H5Tset_ebias(dtype: &mut RuntimeDatatype, ebias: u32) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat("datatype is read-only".into()));
    }
    if dtype.message.class != DatatypeClass::FloatingPoint {
        return Err(Error::InvalidFormat(
            "operation not defined for datatype class".into(),
        ));
    }
    if dtype.message.properties.len() < 12 {
        dtype.message.properties.resize(12, 0);
    }
    write_le_u32_at(&mut dtype.message.properties, 8, ebias);
    Ok(())
}

/// Internal helper `write_le_u16_at`.
fn write_le_u16_at(bytes: &mut [u8], pos: usize, value: u16) {
    if let Some(window) = pos.checked_add(2).and_then(|end| bytes.get_mut(pos..end)) {
        window.copy_from_slice(&value.to_le_bytes());
    }
}

/// Internal helper `write_le_u32_at`.
fn write_le_u32_at(bytes: &mut [u8], pos: usize, value: u32) {
    if let Some(window) = pos.checked_add(4).and_then(|end| bytes.get_mut(pos..end)) {
        window.copy_from_slice(&value.to_le_bytes());
    }
}
/// Set the floating-point normalization of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_norm(dtype: &mut RuntimeDatatype, norm: u8) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "floating-point normalization cannot be changed on a locked datatype".into(),
        ));
    }
    if dtype.message.class != DatatypeClass::FloatingPoint {
        return Err(Error::InvalidFormat(
            "operation not defined for datatype class".into(),
        ));
    }
    let encoded = match norm {
        0 => 2,
        1 => 1,
        2 => 0,
        _ => return Err(Error::InvalidFormat("illegal normalization".into())),
    };
    dtype.message.class_bits[0] = (dtype.message.class_bits[0] & !0x30) | (encoded << 4);
    Ok(())
}
/// Set the internal padding of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_inpad(dtype: &mut RuntimeDatatype, inpad: u8) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "floating-point internal padding cannot be changed on a locked datatype".into(),
        ));
    }
    if inpad >= 3 {
        return Err(Error::InvalidFormat("illegal internal pad type".into()));
    }
    if dtype.message.class != DatatypeClass::FloatingPoint {
        return Err(Error::InvalidFormat(
            "operation not defined for datatype class".into(),
        ));
    }
    if inpad == 2 {
        return Err(Error::Unsupported(
            "background internal padding is not supported in the datatype message flags".into(),
        ));
    }
    dtype.message.class_bits[0] = (dtype.message.class_bits[0] & !0x08) | (inpad << 3);
    Ok(())
}
/// Set the sign convention of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_sign(dtype: &mut RuntimeDatatype, sign: u8) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "integer sign cannot be changed on a locked datatype".into(),
        ));
    }
    if sign >= 2 {
        return Err(Error::InvalidFormat("illegal sign type".into()));
    }
    match dtype.message.class {
        DatatypeClass::FixedPoint => {
            dtype.message.class_bits[0] =
                (dtype.message.class_bits[0] & !0x08) | (if sign == 1 { 0x08 } else { 0 });
            Ok(())
        }
        DatatypeClass::Enum => {
            if enum_has_members(&dtype.message)? {
                return Err(Error::InvalidFormat(
                    "operation not allowed after members are defined".into(),
                ));
            }
            Err(Error::Unsupported(
                "setting sign on encoded enum base datatypes is unsupported".into(),
            ))
        }
        _ => Err(Error::InvalidFormat(
            "operation not defined for datatype class".into(),
        )),
    }
}
/// Set the padding of a datatype.
#[allow(non_snake_case)]
pub fn H5Tset_pad(dtype: &mut RuntimeDatatype, low: u8, high: u8) -> Result<()> {
    if is_read_only(dtype) {
        return Err(Error::InvalidFormat(
            "datatype padding cannot be changed on a locked datatype".into(),
        ));
    }
    if low >= 3 || high >= 3 {
        return Err(Error::InvalidFormat("invalid pad type".into()));
    }
    if low == 2 || high == 2 {
        return Err(Error::Unsupported(
            "background bit padding is not supported in the datatype message flags".into(),
        ));
    }
    match dtype.message.class {
        DatatypeClass::FixedPoint | DatatypeClass::BitField | DatatypeClass::FloatingPoint => {
            dtype.message.class_bits[0] =
                (dtype.message.class_bits[0] & !0x06) | (low << 1) | (high << 2);
            Ok(())
        }
        DatatypeClass::Enum => {
            if enum_has_members(&dtype.message)? {
                return Err(Error::InvalidFormat(
                    "operation not allowed after members are defined".into(),
                ));
            }
            Err(Error::Unsupported(
                "setting padding on encoded enum base datatypes is unsupported".into(),
            ))
        }
        _ => Err(Error::Unsupported(
            "operation not defined for specified data type".into(),
        )),
    }
}

/// Return a deep copy of a datatype.
#[allow(non_snake_case)]
pub fn H5T__bit_copy(
    dst: &mut [u8],
    dst_offset: usize,
    src: &[u8],
    src_offset: usize,
    size: usize,
) -> Result<()> {
    let src_end = src_offset
        .checked_add(size)
        .ok_or_else(|| Error::InvalidFormat("source bit range overflows".into()))?;
    let dst_end = dst_offset
        .checked_add(size)
        .ok_or_else(|| Error::InvalidFormat("destination bit range overflows".into()))?;
    if src_end > src.len().saturating_mul(8) || dst_end > dst.len().saturating_mul(8) {
        return Err(Error::InvalidFormat("bit copy range exceeds buffer".into()));
    }

    for bit in 0..size {
        let source_bit = src_offset + bit;
        let destination_bit = dst_offset + bit;
        let source_value = ((src[source_bit / 8] >> (source_bit % 8)) & 1) != 0;
        let byte = &mut dst[destination_bit / 8];
        let mask = 1u8 << (destination_bit % 8);
        if source_value {
            *byte |= mask;
        } else {
            *byte &= !mask;
        }
    }
    Ok(())
}
/// Datatype operation: bit shift.
#[allow(non_snake_case)]
///
/// Like `H5T__bit_shift` (H5Tbit.c) the buffer is one little-endian bit
/// vector: a positive shift moves bits towards the most significant end,
/// a negative one towards the least significant end, and vacated bits are
/// zero.
pub fn H5T__bit_shift(data: &[u8], shift: i8) -> Vec<u8> {
    let nbits = data.len() * 8;
    let amount = usize::from(shift.unsigned_abs());
    let mut out = vec![0u8; data.len()];
    if amount >= nbits {
        return out;
    }
    for dst_bit in 0..nbits {
        let src_bit = if shift >= 0 {
            match dst_bit.checked_sub(amount) {
                Some(bit) => bit,
                None => continue,
            }
        } else {
            let bit = dst_bit + amount;
            if bit >= nbits {
                continue;
            }
            bit
        };
        if (data[src_bit / 8] >> (src_bit % 8)) & 1 != 0 {
            out[dst_bit / 8] |= 1 << (dst_bit % 8);
        }
    }
    out
}
/// Datatype operation: bit set.
#[allow(non_snake_case)]
pub fn H5T__bit_set(data: &mut [u8], offset: usize, mut size: usize, value: bool) {
    let mut idx = offset / 8;
    let mut bit_offset = offset % 8;

    if size > 0 && bit_offset != 0 {
        let nbits = size.min(8 - bit_offset);
        let mask = (((1u16 << nbits) - 1) as u8) << bit_offset;
        if let Some(byte) = data.get_mut(idx) {
            if value {
                *byte |= mask;
            } else {
                *byte &= !mask;
            }
        }
        idx += 1;
        size -= nbits;
        bit_offset = 0;
    }

    while size >= 8 {
        if let Some(byte) = data.get_mut(idx) {
            *byte = if value { 0xff } else { 0x00 };
        }
        idx += 1;
        size -= 8;
    }

    if size > 0 && bit_offset == 0 {
        let mask = ((1u16 << size) - 1) as u8;
        if let Some(byte) = data.get_mut(idx) {
            if value {
                *byte |= mask;
            } else {
                *byte &= !mask;
            }
        }
    }
}
/// Find an entry in a datatype.
#[allow(non_snake_case)]
pub fn H5T__bit_find(
    data: &[u8],
    offset: usize,
    mut size: usize,
    direction: H5TBitSearchDirection,
    value: bool,
) -> Option<usize> {
    // The searched range must lie inside the buffer.
    if offset.checked_add(size)? > data.len().checked_mul(8)? {
        return None;
    }
    match direction {
        H5TBitSearchDirection::Lsb => {
            let mut idx = offset / 8;
            let mut bit_offset = offset % 8;

            if bit_offset != 0 {
                while bit_offset < 8 && size > 0 {
                    let bit = data.get(idx).map(|byte| ((byte >> bit_offset) & 1) != 0)?;
                    if bit == value {
                        return Some(8 * idx + bit_offset - offset);
                    }
                    bit_offset += 1;
                    size -= 1;
                }
                idx += 1;
            }

            while size >= 8 {
                let byte = *data.get(idx)?;
                if byte != if value { 0x00 } else { 0xff } {
                    for bit in 0..8 {
                        if ((byte >> bit) & 1 != 0) == value {
                            return Some(8 * idx + bit - offset);
                        }
                    }
                }
                idx += 1;
                size -= 8;
            }

            if size > 0 {
                let byte = *data.get(idx)?;
                for bit in 0..size {
                    if ((byte >> bit) & 1 != 0) == value {
                        return Some(8 * idx + bit - offset);
                    }
                }
            }
            None
        }
        H5TBitSearchDirection::Msb => {
            if size == 0 {
                return None;
            }
            let mut idx = (offset + size - 1) / 8;
            let bit_offset = offset % 8;

            if size > 8 - bit_offset && !(offset + size).is_multiple_of(8) {
                let byte = *data.get(idx)?;
                let mut bit = (offset + size) % 8;
                while bit > 0 {
                    bit -= 1;
                    if ((byte >> bit) & 1 != 0) == value {
                        return Some(8 * idx + bit - offset);
                    }
                    size -= 1;
                }
                idx = idx.checked_sub(1)?;
            }

            while size >= 8 {
                let byte = *data.get(idx)?;
                if byte != if value { 0x00 } else { 0xff } {
                    for bit in (0..8).rev() {
                        if ((byte >> bit) & 1 != 0) == value {
                            return Some(8 * idx + bit - offset);
                        }
                    }
                }
                size -= 8;
                if size >= 8 || size > 0 {
                    idx = idx.checked_sub(1)?;
                }
            }

            if size > 0 {
                let byte = *data.get(idx)?;
                for bit in (bit_offset..(bit_offset + size)).rev() {
                    if ((byte >> bit) & 1 != 0) == value {
                        return Some(8 * idx + bit - offset);
                    }
                }
            }
            None
        }
    }
}
/// Datatype operation: bit inc.
#[allow(non_snake_case)]
pub fn H5T__bit_inc(data: &mut [u8], start: usize, size: usize) -> Result<bool> {
    let end = start
        .checked_add(size)
        .ok_or_else(|| Error::InvalidFormat("bit increment range overflows".into()))?;
    if size == 0 || end > data.len().saturating_mul(8) {
        return Err(Error::InvalidFormat(
            "bit increment range exceeds buffer".into(),
        ));
    }

    for bit in start..end {
        let byte = &mut data[bit / 8];
        let mask = 1u8 << (bit % 8);
        if (*byte & mask) == 0 {
            *byte |= mask;
            return Ok(false);
        }
        *byte &= !mask;
    }
    Ok(true)
}
/// Datatype operation: bit dec.
#[allow(non_snake_case)]
pub fn H5T__bit_dec(data: &mut [u8], start: usize, size: usize) -> Result<bool> {
    let end = start
        .checked_add(size)
        .ok_or_else(|| Error::InvalidFormat("bit decrement range overflows".into()))?;
    if size == 0 || end > data.len().saturating_mul(8) {
        return Err(Error::InvalidFormat(
            "bit decrement range exceeds buffer".into(),
        ));
    }

    for bit in start..end {
        let byte = &mut data[bit / 8];
        let mask = 1u8 << (bit % 8);
        if (*byte & mask) != 0 {
            *byte &= !mask;
            return Ok(false);
        }
        *byte |= mask;
    }
    Ok(true)
}
/// Datatype operation: bit neg.
#[allow(non_snake_case)]
pub fn H5T__bit_neg(data: &mut [u8], start: usize, size: usize) -> Result<()> {
    let end = start
        .checked_add(size)
        .ok_or_else(|| Error::InvalidFormat("bit negation range overflows".into()))?;
    if size == 0 || end > data.len().saturating_mul(8) {
        return Err(Error::InvalidFormat(
            "bit negation range exceeds buffer".into(),
        ));
    }

    for bit in start..end {
        data[bit / 8] ^= 1u8 << (bit % 8);
    }
    Ok(())
}
/// Datatype operation: bit cmp.
#[allow(non_snake_case)]
pub fn H5T__bit_cmp(
    nbytes: usize,
    perm: &[usize],
    a: &[u8],
    b: &[u8],
    pad_mask: &[u8],
) -> Result<usize> {
    if nbytes > perm.len() || nbytes > a.len() || nbytes > b.len() || nbytes > pad_mask.len() {
        return Err(Error::InvalidFormat(
            "bit comparison range exceeds buffer".into(),
        ));
    }

    for i in 0..nbytes {
        if perm[i] >= nbytes {
            return Err(Error::InvalidFormat("failure in bit comparison".into()));
        }

        let mut aa = a[perm[i]] & pad_mask[perm[i]];
        let mut bb = b[perm[i]] & pad_mask[perm[i]];
        if aa != bb {
            for j in 0..8 {
                if (aa & 1) != (bb & 1) {
                    return Ok(i * 8 + j);
                }
                aa >>= 1;
                bb >>= 1;
            }
        }
    }

    Err(Error::InvalidFormat(
        "didn't find a value for `first`".into(),
    ))
}
/// Datatype operation: byte cmp.
#[allow(non_snake_case)]
pub fn H5T__byte_cmp(left: &[u8], right: &[u8]) -> std::cmp::Ordering {
    left.cmp(right)
}
/// Datatype operation: fix order.
#[allow(non_snake_case)]
pub fn H5T__fix_order(n: usize, last: usize, perm: &mut [usize]) -> Result<H5TDetectedOrder> {
    if last == 0 || n > perm.len() || last >= perm.len() {
        return Err(Error::InvalidFormat("failed to detect byte order".into()));
    }

    if perm[last] < perm[last - 1] && (last < 2 || perm[last - 1] < perm[last - 2]) {
        for (i, value) in perm.iter_mut().enumerate().take(n) {
            *value = i;
        }
        Ok(H5TDetectedOrder::LittleEndian)
    } else if perm[last] > perm[last - 1] && (last < 2 || perm[last - 1] > perm[last - 2]) {
        for (i, value) in perm.iter_mut().enumerate().take(n) {
            *value = (n - 1) - i;
        }
        Ok(H5TDetectedOrder::BigEndian)
    } else {
        if !n.is_multiple_of(2) {
            return Err(Error::InvalidFormat("n is not a power of 2".into()));
        }
        for i in (0..n).step_by(2) {
            perm[i] = (n - 2) - i;
            perm[i + 1] = (n - 1) - i;
        }
        Ok(H5TDetectedOrder::Vax)
    }
}
/// Datatype operation: imp bit.
#[allow(non_snake_case)]
pub fn H5T__imp_bit(data: &[u8]) -> bool {
    data.iter().any(|byte| *byte != 0)
}

/// Hard conversion `H5T__conv_fcomplex_schar`: native `fcomplex` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_schar_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_uchar`: native `fcomplex` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_uchar_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_short`: native `fcomplex` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_short_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_ushort`: native `fcomplex` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_ushort_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_int`: native `fcomplex` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_int_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_uint`: native `fcomplex` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_uint_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_long`: native `fcomplex` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_long_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_ulong`: native `fcomplex` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_ulong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_llong`: native `fcomplex` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_llong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_ullong`: native `fcomplex` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_ullong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex__Float16`: native `fcomplex` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex__Float16_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_float`: native `fcomplex` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_float_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_double`: native `fcomplex` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_double_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_ldouble`: native `fcomplex` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_ldouble_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_dcomplex`: native `fcomplex` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_dcomplex_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_fcomplex_lcomplex`: native `fcomplex` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 4 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv fcomplex lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_fcomplex_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_fcomplex_lcomplex_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_schar`: native `dcomplex` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_schar_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_uchar`: native `dcomplex` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_uchar_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_short`: native `dcomplex` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_short_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_ushort`: native `dcomplex` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_ushort_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_int`: native `dcomplex` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_int_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_uint`: native `dcomplex` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_uint_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_long`: native `dcomplex` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_long_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_ulong`: native `dcomplex` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_ulong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_llong`: native `dcomplex` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_llong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_ullong`: native `dcomplex` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_ullong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex__Float16`: native `dcomplex` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex__Float16_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_float`: native `dcomplex` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_float_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_double`: native `dcomplex` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_double_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_ldouble`: native `dcomplex` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_ldouble_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_fcomplex`: native `dcomplex` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_fcomplex_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_dcomplex_lcomplex`: native `dcomplex` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Complex { part_size: 8 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv dcomplex lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_dcomplex_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_dcomplex_lcomplex_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_schar`: native `lcomplex` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_schar_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_uchar`: native `lcomplex` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_uchar_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_short`: native `lcomplex` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_short_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_ushort`: native `lcomplex` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_ushort_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_int`: native `lcomplex` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_int_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_uint`: native `lcomplex` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_uint_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_long`: native `lcomplex` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_long_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_ulong`: native `lcomplex` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_ulong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_llong`: native `lcomplex` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_llong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_ullong`: native `lcomplex` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_ullong_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex__Float16`: native `lcomplex` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex__Float16_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_float`: native `lcomplex` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_float_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_double`: native `lcomplex` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_double_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_ldouble`: native `lcomplex` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_ldouble_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_fcomplex`: native `lcomplex` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_fcomplex_into(data, &mut out)?;
    Ok(out)
}
/// Hard conversion `H5T__conv_lcomplex_dcomplex`: native `lcomplex` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv lcomplex dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_lcomplex_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_lcomplex_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Initialize the datatype subsystem.
#[allow(non_snake_case)]
pub fn H5T__init_native_internal() -> DatatypeRegistry {
    DatatypeRegistry::default()
}

/// Initialize the datatype subsystem.
#[allow(non_snake_case)]
pub fn H5T__init_native_complex_types(registry: &mut DatatypeRegistry) {
    let base = H5Tcreate(DatatypeClass::Compound, 8);
    registry
        .named
        .insert("native_fcomplex".into(), base.clone());
    if let Ok(dcomplex) = H5Tcomplex_create(&base) {
        registry.named.insert("native_dcomplex".into(), dcomplex);
    }
}

/// Datatype operation: ref set loc.
#[allow(non_snake_case)]
pub fn H5T__ref_set_loc(dtype: &mut RuntimeDatatype, loc: impl Into<String>) {
    H5T_set_loc(dtype, loc);
}

const H5R_ENCODE_HEADER_SIZE: usize = 2;
const H5R_IS_EXTERNAL: u8 = 0x01;
const H5R_OBJECT2: u8 = 2;
const H5R_MAXTYPE: u8 = 5;
const H5O_DTYPE_VER_BOUNDS: [u8; 7] = [1, 3, 3, 4, 4, 5, 5];

/// Datatype operation: ref mem isnull.
#[allow(non_snake_case)]
pub fn H5T__ref_mem_isnull(buf: &[u8]) -> bool {
    buf.iter().all(|byte| *byte == 0)
}

/// Datatype operation: ref mem setnull.
#[allow(non_snake_case)]
pub fn H5T__ref_mem_setnull(buf: &mut [u8]) {
    buf.fill(0);
}

/// Datatype operation: ref mem getsize.
#[allow(non_snake_case)]
pub fn H5T__ref_mem_getsize(buf: &[u8]) -> usize {
    buf.len()
}

/// Read from a datatype.
#[allow(non_snake_case)]
pub fn H5T__ref_mem_read_ref(buf: &[u8]) -> &[u8] {
    buf
}

/// Read from a datatype.
#[deprecated(note = "use H5T__ref_mem_read_ref() to borrow the reference bytes")]
#[allow(non_snake_case)]
pub fn H5T__ref_mem_read(buf: &[u8]) -> Vec<u8> {
    buf.to_vec()
}

/// Write to a datatype.
#[allow(non_snake_case)]
pub fn H5T__ref_mem_write(dst: &mut [u8], src: &[u8]) -> Result<()> {
    if dst.len() < src.len() {
        return Err(Error::InvalidFormat(
            "reference destination buffer too small".into(),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

/// Datatype operation: ref disk isnull.
#[allow(non_snake_case)]
pub fn H5T__ref_disk_isnull(buf: &[u8]) -> Result<bool> {
    if buf.is_empty() {
        return Err(Error::InvalidFormat("reference buffer is empty".into()));
    }

    let ref_type = buf[0];
    if ref_type != 0 {
        return Ok(false);
    }

    let blob_offset = H5R_ENCODE_HEADER_SIZE + std::mem::size_of::<u32>();
    if buf.len() < blob_offset {
        return Err(Error::InvalidFormat(
            "reference disk buffer is truncated".into(),
        ));
    }
    Ok(buf[blob_offset..].iter().all(|byte| *byte == 0))
}

/// Datatype operation: ref disk setnull.
#[allow(non_snake_case)]
pub fn H5T__ref_disk_setnull(buf: &mut [u8], background: Option<&mut [u8]>) -> Result<()> {
    let blob_offset = H5R_ENCODE_HEADER_SIZE + std::mem::size_of::<u32>();
    if buf.len() < blob_offset {
        return Err(Error::InvalidFormat(
            "reference destination buffer is truncated".into(),
        ));
    }
    if let Some(bg) = background {
        if bg.len() < blob_offset {
            return Err(Error::InvalidFormat(
                "reference background buffer is truncated".into(),
            ));
        }
        bg[blob_offset..].fill(0);
    }

    buf[..H5R_ENCODE_HEADER_SIZE].fill(0);
    buf[H5R_ENCODE_HEADER_SIZE..blob_offset].fill(0);
    buf[blob_offset..].fill(0);
    Ok(())
}

/// Datatype operation: ref disk getsize.
#[allow(non_snake_case)]
pub fn H5T__ref_disk_getsize(buf: &[u8]) -> Result<(usize, bool)> {
    if buf.len() < H5R_ENCODE_HEADER_SIZE {
        return Err(Error::InvalidFormat(
            "reference disk buffer is truncated".into(),
        ));
    }

    let ref_type = buf[0];
    if ref_type >= H5R_MAXTYPE {
        return Err(Error::InvalidFormat("invalid reference type".into()));
    }
    let flags = buf[1];
    if (flags & H5R_IS_EXTERNAL) == 0 && ref_type == H5R_OBJECT2 {
        return Ok((buf.len(), true));
    }

    let blob_offset = H5R_ENCODE_HEADER_SIZE + std::mem::size_of::<u32>();
    if buf.len() < blob_offset {
        return Err(Error::InvalidFormat(
            "reference disk buffer is truncated".into(),
        ));
    }
    let payload_size = read_u32_le_window(
        buf,
        H5R_ENCODE_HEADER_SIZE,
        blob_offset,
        "reference payload size",
    )? as usize;
    Ok((payload_size + H5R_ENCODE_HEADER_SIZE, false))
}

/// Read from a datatype.
#[allow(non_snake_case)]
pub fn H5T__ref_disk_read_into(buf: &[u8], dst: &mut Vec<u8>) -> Result<()> {
    let blob_offset = H5R_ENCODE_HEADER_SIZE + std::mem::size_of::<u32>();
    if buf.len() < blob_offset {
        return Err(Error::InvalidFormat(
            "reference disk buffer is truncated".into(),
        ));
    }

    let payload_size = read_u32_le_window(
        buf,
        H5R_ENCODE_HEADER_SIZE,
        blob_offset,
        "reference payload size",
    )? as usize;
    let end = blob_offset
        .checked_add(payload_size)
        .ok_or_else(|| Error::InvalidFormat("reference payload size overflows".into()))?;
    if end > buf.len() {
        return Err(Error::InvalidFormat(
            "reference payload is truncated".into(),
        ));
    }

    dst.clear();
    dst.extend_from_slice(&buf[..H5R_ENCODE_HEADER_SIZE]);
    dst.extend_from_slice(&buf[blob_offset..end]);
    Ok(())
}

fn read_u32_le_window(buf: &[u8], start: usize, end: usize, context: &str) -> Result<u32> {
    let bytes = buf
        .get(start..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))?;
    let array: [u8; 4] = bytes
        .try_into()
        .map_err(|_| Error::InvalidFormat(format!("{context} has invalid width")))?;
    Ok(u32::from_le_bytes(array))
}

/// Read from a datatype.
#[deprecated(note = "use H5T__ref_disk_read_into() to reuse caller-provided output storage")]
#[allow(non_snake_case)]
pub fn H5T__ref_disk_read(buf: &[u8]) -> Result<Vec<u8>> {
    let mut dst = Vec::new();
    H5T__ref_disk_read_into(buf, &mut dst)?;
    Ok(dst)
}

/// Write to a datatype.
#[allow(non_snake_case)]
pub fn H5T__ref_disk_write(
    dst: &mut Vec<u8>,
    src: &[u8],
    background: Option<&mut Vec<u8>>,
) -> Result<()> {
    if src.len() < H5R_ENCODE_HEADER_SIZE {
        return Err(Error::InvalidFormat(
            "reference source buffer is truncated".into(),
        ));
    }
    if let Some(bg) = background {
        bg.clear();
    }

    let payload_size = src.len() - H5R_ENCODE_HEADER_SIZE;
    if payload_size > u32::MAX as usize {
        return Err(Error::InvalidFormat(
            "reference payload is too large".into(),
        ));
    }

    dst.clear();
    dst.extend_from_slice(&src[..H5R_ENCODE_HEADER_SIZE]);
    dst.extend_from_slice(&(payload_size as u32).to_le_bytes());
    dst.extend_from_slice(&src[H5R_ENCODE_HEADER_SIZE..]);
    Ok(())
}

/// Datatype operation: ref obj disk isnull.
#[allow(non_snake_case)]
pub fn H5T__ref_obj_disk_isnull(buf: &[u8], address_size: usize) -> Result<bool> {
    if address_size == 0 || buf.len() < address_size {
        return Err(Error::InvalidFormat(
            "object reference disk buffer is truncated".into(),
        ));
    }
    Ok(buf[..address_size].iter().all(|byte| *byte == 0))
}

/// Datatype operation: ref obj disk getsize.
#[allow(non_snake_case)]
pub fn H5T__ref_obj_disk_getsize(buf: &[u8], address_size: usize) -> Result<usize> {
    if address_size == 0 || buf.len() != address_size {
        return Err(Error::InvalidFormat(
            "object reference disk size does not match file address size".into(),
        ));
    }
    Ok(address_size)
}

/// Read from a datatype.
#[allow(non_snake_case)]
pub fn H5T__ref_obj_disk_read_into(
    buf: &[u8],
    address_size: usize,
    dst: &mut Vec<u8>,
) -> Result<()> {
    if address_size == 0 || buf.len() < address_size {
        return Err(Error::InvalidFormat(
            "object reference disk buffer is truncated".into(),
        ));
    }
    dst.clear();
    dst.extend_from_slice(&buf[..address_size]);
    Ok(())
}

/// Read from a datatype.
#[deprecated(note = "use H5T__ref_obj_disk_read_into() to reuse caller-provided output storage")]
#[allow(non_snake_case)]
pub fn H5T__ref_obj_disk_read(buf: &[u8], address_size: usize) -> Result<Vec<u8>> {
    let mut dst = Vec::with_capacity(address_size);
    H5T__ref_obj_disk_read_into(buf, address_size, &mut dst)?;
    Ok(dst)
}

/// Datatype operation: ref dsetreg disk isnull.
#[allow(non_snake_case)]
pub fn H5T__ref_dsetreg_disk_isnull(buf: &[u8], address_size: usize) -> Result<bool> {
    if address_size == 0 || buf.len() < address_size {
        return Err(Error::InvalidFormat(
            "dataset-region reference disk buffer is truncated".into(),
        ));
    }
    Ok(buf[..address_size].iter().all(|byte| *byte == 0))
}

/// Datatype operation: ref dsetreg disk getsize.
#[allow(non_snake_case)]
pub fn H5T__ref_dsetreg_disk_getsize(buf: &[u8], address_size: usize) -> Result<usize> {
    if address_size == 0 || buf.len() < address_size {
        return Err(Error::InvalidFormat(
            "dataset-region reference disk buffer is truncated".into(),
        ));
    }
    Ok(address_size + std::mem::size_of::<usize>())
}

/// Read from a datatype.
#[allow(non_snake_case)]
pub fn H5T__ref_dsetreg_disk_read_into(
    buf: &[u8],
    address_size: usize,
    token: &mut Vec<u8>,
    encoded_space: &mut Vec<u8>,
) -> Result<()> {
    if address_size == 0 || buf.len() < address_size {
        return Err(Error::InvalidFormat(
            "dataset-region reference disk buffer is truncated".into(),
        ));
    }
    token.clear();
    token.extend_from_slice(&buf[..address_size]);
    encoded_space.clear();
    encoded_space.extend_from_slice(&buf[address_size..]);
    Ok(())
}

/// Read from a datatype.
#[deprecated(
    note = "use H5T__ref_dsetreg_disk_read_into() to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__ref_dsetreg_disk_read(buf: &[u8], address_size: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut token = Vec::with_capacity(address_size);
    let mut encoded_space = Vec::new();
    H5T__ref_dsetreg_disk_read_into(buf, address_size, &mut token, &mut encoded_space)?;
    Ok((token, encoded_space))
}

/// Datatype operation: ref reclaim.
#[allow(non_snake_case)]
pub fn H5T__ref_reclaim(buf: &mut Vec<u8>) {
    buf.clear();
}

/// Datatype operation: vlen set loc.
#[allow(non_snake_case)]
pub fn H5T__vlen_set_loc(dtype: &mut RuntimeDatatype, loc: impl Into<String>) {
    H5T_set_loc(dtype, loc);
}

/// Datatype operation: vlen mem seq getlen.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_seq_getlen(seq: &[u8]) -> usize {
    seq.len()
}

/// Datatype operation: vlen mem seq isnull.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_seq_isnull(seq: &[u8]) -> bool {
    seq.is_empty()
}

/// Datatype operation: vlen mem seq setnull.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_seq_setnull(seq: &mut Vec<u8>) {
    seq.clear();
}

/// Write to a datatype.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_seq_write(dst: &mut Vec<u8>, src: &[u8]) {
    dst.clear();
    dst.extend_from_slice(src);
}

/// Datatype operation: vlen mem str getlen.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_str_getlen(value: &str) -> usize {
    value.len()
}

/// Datatype operation: vlen mem str getptr.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_str_getptr(value: &str) -> *const u8 {
    value.as_ptr()
}

/// Datatype operation: vlen mem str isnull.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_str_isnull(value: &str) -> bool {
    value.is_empty()
}

/// Datatype operation: vlen mem str setnull.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_str_setnull(value: &mut String) {
    value.clear();
}

/// Read from a datatype.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_str_read_ref(value: &str) -> &[u8] {
    value.as_bytes()
}

/// Read from a datatype.
#[deprecated(note = "use H5T__vlen_mem_str_read_ref() to borrow the string bytes")]
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_str_read(value: &str) -> Vec<u8> {
    value.as_bytes().to_vec()
}

/// Write to a datatype.
#[allow(non_snake_case)]
pub fn H5T__vlen_mem_str_write(value: &mut String, bytes: &[u8]) -> Result<()> {
    *value = std::str::from_utf8(bytes)
        .map_err(|_| Error::InvalidFormat("vlen memory string is not UTF-8".into()))?
        .trim_end_matches('\0')
        .to_string();
    Ok(())
}

/// Datatype operation: vlen disk getlen.
#[allow(non_snake_case)]
pub fn H5T__vlen_disk_getlen(buf: &[u8]) -> Result<usize> {
    if buf.len() < std::mem::size_of::<u32>() {
        return Err(Error::InvalidFormat("vlen disk buffer is truncated".into()));
    }
    Ok(read_u32_le_window(buf, 0, std::mem::size_of::<u32>(), "vlen disk length")? as usize)
}

/// Datatype operation: vlen disk isnull.
#[allow(non_snake_case)]
pub fn H5T__vlen_disk_isnull(buf: &[u8]) -> Result<bool> {
    if buf.len() < std::mem::size_of::<u32>() {
        return Err(Error::InvalidFormat("vlen disk buffer is truncated".into()));
    }
    Ok(buf[std::mem::size_of::<u32>()..]
        .iter()
        .all(|byte| *byte == 0))
}

/// Datatype operation: vlen disk setnull.
#[allow(non_snake_case)]
pub fn H5T__vlen_disk_setnull(buf: &mut Vec<u8>, background: Option<&mut Vec<u8>>) -> Result<()> {
    if let Some(bg) = background {
        H5T__vlen_disk_delete(bg)?;
    }
    buf.clear();
    buf.extend_from_slice(&0u32.to_le_bytes());
    Ok(())
}

/// Read from a datatype.
#[allow(non_snake_case)]
pub fn H5T__vlen_disk_read_ref(buf: &[u8], len: usize) -> Result<&[u8]> {
    let blob_offset = std::mem::size_of::<u32>();
    let end = blob_offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat("vlen disk read size overflows".into()))?;
    if end > buf.len() {
        return Err(Error::InvalidFormat("vlen disk blob is truncated".into()));
    }
    Ok(&buf[blob_offset..end])
}

/// Read from a datatype.
#[deprecated(note = "use H5T__vlen_disk_read_ref() to borrow the vlen blob bytes")]
#[allow(non_snake_case)]
pub fn H5T__vlen_disk_read(buf: &[u8], len: usize) -> Result<Vec<u8>> {
    H5T__vlen_disk_read_ref(buf, len).map(<[u8]>::to_vec)
}

/// Write to a datatype.
#[allow(non_snake_case)]
pub fn H5T__vlen_disk_write(
    dst: &mut Vec<u8>,
    src: &[u8],
    background: Option<&mut Vec<u8>>,
    seq_len: usize,
    base_size: usize,
) -> Result<()> {
    if let Some(bg) = background {
        H5T__vlen_disk_delete(bg)?;
    }
    let blob_size = seq_len
        .checked_mul(base_size)
        .ok_or_else(|| Error::InvalidFormat("vlen disk blob size overflows".into()))?;
    if seq_len > u32::MAX as usize {
        return Err(Error::InvalidFormat(
            "vlen sequence length too large".into(),
        ));
    }
    if blob_size > src.len() {
        return Err(Error::InvalidFormat("vlen source blob is truncated".into()));
    }

    dst.clear();
    dst.extend_from_slice(&(seq_len as u32).to_le_bytes());
    dst.extend_from_slice(&src[..blob_size]);
    Ok(())
}

/// Delete a datatype.
#[allow(non_snake_case)]
pub fn H5T__vlen_disk_delete(buf: &mut Vec<u8>) -> Result<()> {
    buf.clear();
    Ok(())
}

/// Datatype operation: vlen reclaim.
#[allow(non_snake_case)]
pub fn H5T__vlen_reclaim(buf: &mut Vec<u8>) {
    buf.clear();
}

/// Datatype operation: vlen reclaim elmt.
#[allow(non_snake_case)]
pub fn H5T_vlen_reclaim_elmt(buf: &mut Vec<u8>) {
    H5T__vlen_reclaim(buf);
}

/// Hard conversion `H5T__conv_schar_uchar`: native `schar` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_short`: native `schar` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_ushort`: native `schar` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_int`: native `schar` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_uint`: native `schar` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_long`: native `schar` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_ulong`: native `schar` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_llong`: native `schar` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_ullong`: native `schar` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv schar ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar__Float16`: native `schar` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv schar  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_float`: native `schar` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv schar float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_double`: native `schar` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv schar double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_ldouble`: native `schar` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv schar ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_fcomplex`: native `schar` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv schar fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_dcomplex`: native `schar` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv schar dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_schar_lcomplex`: native `schar` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_schar_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv schar lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_schar_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_schar_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_schar`: native `uchar` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_short`: native `uchar` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_ushort`: native `uchar` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_int`: native `uchar` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_uint`: native `uchar` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_long`: native `uchar` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_ulong`: native `uchar` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_llong`: native `uchar` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_ullong`: native `uchar` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uchar ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar__Float16`: native `uchar` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv uchar  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_float`: native `uchar` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv uchar float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_double`: native `uchar` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv uchar double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_ldouble`: native `uchar` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv uchar ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_fcomplex`: native `uchar` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv uchar fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_dcomplex`: native `uchar` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv uchar dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uchar_lcomplex`: native `uchar` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv uchar lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uchar_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uchar_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_schar`: native `short` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_uchar`: native `short` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_ushort`: native `short` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_int`: native `short` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_uint`: native `short` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_long`: native `short` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_ulong`: native `short` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_llong`: native `short` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_ullong`: native `short` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv short ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short__Float16`: native `short` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv short  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_float`: native `short` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv short float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_double`: native `short` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv short double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_ldouble`: native `short` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv short ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_fcomplex`: native `short` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv short fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_dcomplex`: native `short` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv short dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_short_lcomplex`: native `short` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_short_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv short lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_short_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_short_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_schar`: native `ushort` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_uchar`: native `ushort` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_short`: native `ushort` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_int`: native `ushort` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_uint`: native `ushort` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_long`: native `ushort` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_ulong`: native `ushort` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_llong`: native `ushort` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_ullong`: native `ushort` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ushort ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort__Float16`: native `ushort` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv ushort  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_float`: native `ushort` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ushort float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_double`: native `ushort` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ushort double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_ldouble`: native `ushort` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv ushort ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_fcomplex`: native `ushort` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ushort fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_dcomplex`: native `ushort` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ushort dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ushort_lcomplex`: native `ushort` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv ushort lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ushort_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ushort_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_schar`: native `int` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_uchar`: native `int` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_short`: native `int` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_ushort`: native `int` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_uint`: native `int` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_long`: native `int` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_ulong`: native `int` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_llong`: native `int` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_ullong`: native `int` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv int ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int__Float16`: native `int` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv int  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_float`: native `int` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv int float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_double`: native `int` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv int double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_ldouble`: native `int` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv int ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_fcomplex`: native `int` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv int fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_dcomplex`: native `int` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv int dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_int_lcomplex`: native `int` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_int_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv int lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_int_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_int_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_schar`: native `uint` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_uchar`: native `uint` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_short`: native `uint` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_ushort`: native `uint` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_int`: native `uint` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_long`: native `uint` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_ulong`: native `uint` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_llong`: native `uint` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_ullong`: native `uint` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv uint ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint__Float16`: native `uint` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv uint  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_float`: native `uint` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv uint float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_double`: native `uint` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv uint double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_ldouble`: native `uint` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv uint ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_fcomplex`: native `uint` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv uint fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_dcomplex`: native `uint` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv uint dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_uint_lcomplex`: native `uint` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_uint_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv uint lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_uint_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_uint_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_schar`: native `long` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_uchar`: native `long` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_short`: native `long` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_ushort`: native `long` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_int`: native `long` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_uint`: native `long` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_ulong`: native `long` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_llong`: native `long` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_ullong`: native `long` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv long ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long__Float16`: native `long` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv long  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_float`: native `long` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv long float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_double`: native `long` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv long double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_ldouble`: native `long` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv long ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_fcomplex`: native `long` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv long fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_dcomplex`: native `long` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv long dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_long_lcomplex`: native `long` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_long_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv long lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_long_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_long_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_schar`: native `ulong` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_uchar`: native `ulong` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_short`: native `ulong` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_ushort`: native `ulong` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_int`: native `ulong` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_uint`: native `ulong` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_long`: native `ulong` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_llong`: native `ulong` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_ullong`: native `ulong` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ulong ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong__Float16`: native `ulong` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv ulong  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_float`: native `ulong` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ulong float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_double`: native `ulong` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ulong double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_ldouble`: native `ulong` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv ulong ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_fcomplex`: native `ulong` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ulong fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_dcomplex`: native `ulong` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ulong dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ulong_lcomplex`: native `ulong` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv ulong lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ulong_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ulong_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_schar`: native `llong` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_uchar`: native `llong` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_short`: native `llong` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_ushort`: native `llong` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_int`: native `llong` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_uint`: native `llong` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_long`: native `llong` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_ulong`: native `llong` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_ullong`: native `llong` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv llong ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong__Float16`: native `llong` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv llong  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_float`: native `llong` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv llong float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_double`: native `llong` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv llong double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_ldouble`: native `llong` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv llong ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_fcomplex`: native `llong` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv llong fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_dcomplex`: native `llong` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv llong dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_llong_lcomplex`: native `llong` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_llong_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv llong lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_llong_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_llong_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_schar`: native `ullong` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_uchar`: native `ullong` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_short`: native `ullong` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_ushort`: native `ullong` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_int`: native `ullong` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_uint`: native `ullong` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_long`: native `ullong` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_ulong`: native `ullong` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_llong`: native `ullong` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ullong llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong__Float16`: native `ullong` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv ullong  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_float`: native `ullong` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ullong float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_double`: native `ullong` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ullong double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_ldouble`: native `ullong` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv ullong ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_fcomplex`: native `ullong` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ullong fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_dcomplex`: native `ullong` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ullong dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ullong_lcomplex`: native `ullong` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv ullong lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ullong_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ullong_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_schar`: native `_Float16` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_uchar`: native `_Float16` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_short`: native `_Float16` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_ushort`: native `_Float16` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_int`: native `_Float16` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_uint`: native `_Float16` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_long`: native `_Float16` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_ulong`: native `_Float16` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_llong`: native `_Float16` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_ullong`: native `_Float16` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_float`: native `_Float16` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_double`: native `_Float16` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_ldouble`: native `_Float16` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_fcomplex`: native `_Float16` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_dcomplex`: native `_Float16` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv__Float16_lcomplex`: native `_Float16` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 2 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv  Float16 lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv__Float16_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv__Float16_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_schar`: native `float` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_uchar`: native `float` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_short`: native `float` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_ushort`: native `float` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_int`: native `float` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_uint`: native `float` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_long`: native `float` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_ulong`: native `float` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_llong`: native `float` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_ullong`: native `float` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv float ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float__Float16`: native `float` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv float  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_double`: native `float` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv float double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_ldouble`: native `float` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv float ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_fcomplex`: native `float` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv float fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_dcomplex`: native `float` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv float dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_float_lcomplex`: native `float` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_float_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 4 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv float lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_float_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_float_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_schar`: native `double` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_uchar`: native `double` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_short`: native `double` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_ushort`: native `double` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_int`: native `double` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_uint`: native `double` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_long`: native `double` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_ulong`: native `double` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_llong`: native `double` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_ullong`: native `double` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv double ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double__Float16`: native `double` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv double  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_float`: native `double` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv double float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_ldouble`: native `double` to native `ldouble`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_ldouble_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv double ldouble.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_ldouble(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_ldouble_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_fcomplex`: native `double` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv double fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_dcomplex`: native `double` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv double dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_double_lcomplex`: native `double` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_double_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::Float { size: 8 },
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv double lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_double_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_double_lcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_schar`: native `ldouble` to native `schar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_schar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 1,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble schar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_schar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_schar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_uchar`: native `ldouble` to native `uchar`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_uchar_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 1,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble uchar.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_uchar(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_uchar_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_short`: native `ldouble` to native `short`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_short_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 2,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble short.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_short(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_short_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_ushort`: native `ldouble` to native `ushort`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_ushort_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 2,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble ushort.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_ushort(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_ushort_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_int`: native `ldouble` to native `int`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_int_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 4,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble int.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_int(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_int_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_uint`: native `ldouble` to native `uint`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_uint_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 4,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble uint.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_uint(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_uint_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_long`: native `ldouble` to native `long`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_long_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble long.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_long(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_long_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_ulong`: native `ldouble` to native `ulong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_ulong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble ulong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_ulong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_ulong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_llong`: native `ldouble` to native `llong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_llong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: true,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble llong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_llong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_llong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_ullong`: native `ldouble` to native `ullong`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_ullong_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Integer {
            size: 8,
            signed: false,
        },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble ullong.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_ullong(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_ullong_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble__Float16`: native `ldouble` to native `_Float16`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble__Float16_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Float { size: 2 },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble  Float16.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble__Float16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble__Float16_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_float`: native `ldouble` to native `float`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_float_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Float { size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble float.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_float(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_float_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_double`: native `ldouble` to native `double`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_double_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Float { size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble double.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_double(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_double_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_fcomplex`: native `ldouble` to native `fcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_fcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Complex { part_size: 4 },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble fcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_fcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_fcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_dcomplex`: native `ldouble` to native `dcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_dcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::Complex { part_size: 8 },
        data,
        out,
    )
}

/// Datatype operation: conv ldouble dcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_dcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_dcomplex_into(data, &mut out)?;
    Ok(out)
}

/// Hard conversion `H5T__conv_ldouble_lcomplex`: native `ldouble` to native `lcomplex`,
/// run through the crate's datatype converter.
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_lcomplex_into(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    native_conv_into(
        NativeConvType::LongDouble,
        NativeConvType::LongDouble,
        data,
        out,
    )
}

/// Datatype operation: conv ldouble lcomplex.
#[deprecated(
    note = "use the corresponding _into() function to reuse caller-provided output storage"
)]
#[allow(non_snake_case)]
pub fn H5T__conv_ldouble_lcomplex(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    H5T__conv_ldouble_lcomplex_into(data, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int32() -> RuntimeDatatype {
        let mut dtype = H5Tcreate(DatatypeClass::FixedPoint, 4);
        H5Tset_precision(&mut dtype, 32).unwrap();
        dtype
    }

    #[test]
    #[allow(deprecated)]
    fn array_create_builds_a_real_array_type() {
        let array = H5Tarray_create2(&int32(), &[3, 5]).unwrap();
        assert_eq!(array.message.class, DatatypeClass::Array);
        assert_eq!(array.message.size, 60);
        assert_eq!(H5Tget_array_dims(&array).unwrap(), Some(vec![3, 5]));
        let base = H5Tget_super(&array).unwrap().unwrap();
        assert_eq!(base.message.class, DatatypeClass::FixedPoint);
        assert_eq!(base.message.size, 4);
        let mut image = Vec::new();
        H5Tencode_into(&array, &mut image).unwrap();

        assert!(H5Tarray_create2(&int32(), &[]).is_err());
        assert!(H5Tarray_create2(&int32(), &[0]).is_err());
        assert!(H5Tarray_create2(&int32(), &[u64::from(u32::MAX), 2]).is_err());
    }

    fn from_spec(spec: crate::engine::writer::DtypeSpec) -> RuntimeDatatype {
        let mut image = Vec::new();
        spec.encode_into(&mut image).unwrap();
        let mut dtype = H5Tcreate(DatatypeClass::FixedPoint, 1);
        dtype.message = DatatypeMessage::decode(&image).unwrap();
        dtype
    }

    #[test]
    fn convert_runs_the_converter_for_real_conversions() {
        use crate::engine::writer::DtypeSpec;
        let mut out = Vec::new();
        H5T_convert_into(
            &from_spec(DtypeSpec::I32),
            &from_spec(DtypeSpec::F64),
            &7i32.to_le_bytes(),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, 7.0f64.to_ne_bytes());
    }

    fn compound_fields(dtype: &RuntimeDatatype) -> Vec<(String, usize, u32)> {
        let mut image = Vec::new();
        encode_message_image_into(dtype, &mut image).unwrap();
        DatatypeMessage::decode(&image)
            .unwrap()
            .compound_fields_iter()
            .unwrap()
            .map(|field| {
                let field = field.unwrap();
                (
                    field.name.into_owned(),
                    field.byte_offset,
                    field.datatype.size,
                )
            })
            .collect()
    }

    #[test]
    fn version_upgrade_reencodes_compound_members() {
        let mut compound = H5Tcreate(DatatypeClass::Compound, 300);
        compound.message.version = 1;
        H5Tinsert(&mut compound, "a", 0, int32()).unwrap();
        H5Tinsert(&mut compound, "bb", 290, int32()).unwrap();
        let expected = vec![("a".to_string(), 0, 4), ("bb".to_string(), 290, 4)];
        assert_eq!(compound_fields(&compound), expected);

        // Bound index 1 is version 3: unpadded names, sized offsets.
        let original = compound.clone();
        H5T_set_version(&mut compound, 1, 6).unwrap();
        assert_eq!(compound.message.version, 3);
        assert_eq!(compound_fields(&compound), expected);
        assert!(H5T_cmp(&original, &compound));
    }

    #[test]
    fn resizing_a_v3_compound_reencodes_offsets() {
        let mut compound = H5Tcreate(DatatypeClass::Compound, 200);
        compound.message.version = 3;
        H5Tinsert(&mut compound, "a", 0, int32()).unwrap();
        H5Tinsert(&mut compound, "b", 150, int32()).unwrap();
        // 200 bytes needs 1-byte offsets; 70000 needs 3.
        H5T__set_size(&mut compound, 70_000).unwrap();
        assert_eq!(compound.message.size, 70_000);
        assert_eq!(
            compound_fields(&compound),
            vec![("a".to_string(), 0, 4), ("b".to_string(), 150, 4)]
        );
        H5T__set_size(&mut compound, 154).unwrap();
        assert_eq!(compound_fields(&compound).len(), 2);
    }

    #[test]
    fn vlen_create_wraps_the_base_type() {
        let vlen = H5Tvlen_create(&int32()).unwrap();
        assert_eq!(vlen.message.class, DatatypeClass::VarLen);
        assert!(vlen.force_conv);
        let base = vlen.message.vlen_base().unwrap().unwrap();
        assert_eq!(base.class, DatatypeClass::FixedPoint);
        assert!(H5Tcomplex_create(&int32()).is_err());
    }

    #[test]
    fn datatype_registry_commits_and_opens_named_types() {
        let mut reg = DatatypeRegistry::default();
        let dtype = H5Tcreate(DatatypeClass::FixedPoint, 4);
        H5T__commit_api_common(&mut reg, "i32", dtype.clone()).unwrap();
        // Re-using the name, or committing a committed type, fails.
        assert!(H5T__commit_api_common(&mut reg, "i32", dtype).is_err());
        let committed = H5Topen2_ref(&reg, "i32").unwrap().clone();
        assert!(H5T__commit_api_common(&mut reg, "other", committed).is_err());
        let opened = H5Topen2_ref(&reg, "i32").unwrap();
        assert!(H5Tcommitted(&opened));
        assert_eq!(H5T_nameof(&opened).unwrap(), "i32");
        assert!(H5T_nameof(&H5Tcreate(DatatypeClass::FixedPoint, 4)).is_err());
        let mut anonymous = H5Tcommit_anon(H5Tcreate(DatatypeClass::FixedPoint, 4)).unwrap();
        assert!(H5Tcommit_anon(anonymous.clone()).is_err());
        assert!(H5T_nameof(&anonymous).is_err());
        anonymous.name = Some("anon".to_string());
        anonymous.immutable = true;
        assert!(H5T_nameof(&anonymous).is_err());
        assert!(H5T_is_sensible(&opened));
    }

    #[test]
    fn datatype_encode_decode_uses_message_validator() {
        let mut dtype = H5Tcreate(DatatypeClass::FixedPoint, 4);
        dtype.message.properties[2..4].copy_from_slice(&32u16.to_le_bytes());
        let mut image = Vec::new();
        H5Tencode_into(&dtype, &mut image).unwrap();
        assert_eq!(&image[..2], &[3, 0]);
        let decoded = H5Tdecode(&image).unwrap();
        assert!(H5Tdecode(&image[2..]).is_err());
        assert!(H5Tdecode(&[&[3u8, 1][..], &image[2..]].concat()).is_err());
        assert_eq!(decoded.message.version, dtype.message.version);
        assert_eq!(decoded.message.class, dtype.message.class);
        assert_eq!(decoded.message.class_bits, dtype.message.class_bits);
        assert_eq!(decoded.message.size, dtype.message.size);
        assert_eq!(decoded.message.properties, dtype.message.properties);

        let mut malformed = dtype.clone();
        malformed.message.properties.truncate(3);
        let stale_image = image.clone();
        assert!(H5Tencode_into(&malformed, &mut image).is_err());
        assert_eq!(image, stale_image);
        assert!(H5Tdecode(&image[..7]).is_err());
    }

    #[test]
    fn set_precision_adjusts_atomic_offset_and_size() {
        let mut dtype = H5Tcreate(DatatypeClass::FixedPoint, 4);
        assert_eq!(H5Tget_precision(&dtype), Some(32));
        H5Tset_precision(&mut dtype, 8).unwrap();
        H5Tset_offset(&mut dtype, 24).unwrap();

        H5Tset_precision(&mut dtype, 16).unwrap();
        assert_eq!(dtype.message.size, 4);
        assert_eq!(H5Tget_offset(&dtype), Some(16));
        assert_eq!(H5Tget_precision(&dtype), Some(16));

        H5Tset_precision(&mut dtype, 40).unwrap();
        assert_eq!(dtype.message.size, 5);
        assert_eq!(H5Tget_offset(&dtype), Some(0));
        assert_eq!(H5Tget_precision(&dtype), Some(40));
    }

    #[test]
    fn set_precision_rejects_invalid_float_and_read_only_classes() {
        let mut float = H5Tcreate(DatatypeClass::FloatingPoint, 4);
        float.message.class_bits[1] = 31;
        float.message.properties[2..4].copy_from_slice(&32u16.to_le_bytes());
        float.message.properties[4] = 23;
        float.message.properties[5] = 8;
        float.message.properties[6] = 0;
        float.message.properties[7] = 23;
        assert!(H5Tset_precision(&mut float, 16).is_err());

        let mut string = H5Tcreate(DatatypeClass::String, 8);
        assert!(H5Tset_precision(&mut string, 8).is_err());

        let mut locked = H5Tcreate(DatatypeClass::BitField, 1);
        H5T_lock(&mut locked);
        assert!(H5Tset_precision(&mut locked, 8).is_err());
        assert!(H5Tset_precision(&mut H5Tcreate(DatatypeClass::FixedPoint, 1), 0).is_err());
    }

    #[test]
    fn set_offset_grows_atomic_size_and_rejects_read_only_classes() {
        let mut dtype = H5Tcreate(DatatypeClass::BitField, 1);
        H5Tset_precision(&mut dtype, 8).unwrap();
        H5Tset_offset(&mut dtype, 12).unwrap();
        assert_eq!(dtype.message.size, 3);
        assert_eq!(H5Tget_offset(&dtype), Some(12));

        let mut string = H5Tcreate(DatatypeClass::String, 8);
        assert!(H5Tset_offset(&mut string, 1).is_err());
        assert!(H5Tset_offset(&mut string, 0).is_ok());

        let mut locked = H5Tcreate(DatatypeClass::FixedPoint, 1);
        H5T_lock(&mut locked);
        assert!(H5Tset_offset(&mut locked, 1).is_err());
    }

    #[test]
    fn set_size_adjusts_atomic_precision_and_string_kind() {
        let mut dtype = H5Tcreate(DatatypeClass::FixedPoint, 4);
        H5Tset_precision(&mut dtype, 32).unwrap();
        H5Tset_offset(&mut dtype, 8).unwrap();
        H5Tset_size(&mut dtype, 2).unwrap();
        assert_eq!(dtype.message.size, 2);
        assert_eq!(H5Tget_offset(&dtype), Some(0));
        assert_eq!(H5Tget_precision(&dtype), Some(16));

        let mut string = H5Tcreate(DatatypeClass::String, 4);
        H5Tset_size(&mut string, 2).unwrap();
        assert_eq!(string.message.size, 2);
        assert_eq!(H5Tget_precision(&string), None);

        let large_fixed_string_size = u32::from(u16::MAX) + 1;
        H5Tset_size(&mut string, large_fixed_string_size).unwrap();
        assert_eq!(string.message.class, DatatypeClass::String);
        assert_eq!(string.message.size, large_fixed_string_size);
        assert_eq!(H5Tget_size(&string), large_fixed_string_size as usize);
        assert_eq!(H5Tget_precision(&string), None);
        assert!(!H5Tis_variable_str(&string));
        let mut encoded = Vec::new();
        H5Tencode_into(&string, &mut encoded).unwrap();
        let decoded = H5Tdecode(&encoded).unwrap();
        assert_eq!(decoded.message.class, DatatypeClass::String);
        assert_eq!(decoded.message.size, large_fixed_string_size);
        assert_eq!(H5Tget_precision(&decoded), None);

        H5Tset_size(&mut string, u32::MAX).unwrap();
        assert_eq!(string.message.class, DatatypeClass::VarLen);
        assert!(H5Tis_variable_str(&string));
        assert!(string.force_conv);
        let pointer_size = std::mem::size_of::<usize>() as u32;
        assert_eq!(string.message.size, pointer_size);
        // H5T__set_size leaves a VL string's size alone.
        H5Tset_size(&mut string, large_fixed_string_size).unwrap();
        assert_eq!(string.message.class, DatatypeClass::VarLen);
        assert!(H5Tis_variable_str(&string));
        assert_eq!(string.message.size, pointer_size);
    }

    #[test]
    fn set_size_rejects_invalid_and_unsupported_datatypes() {
        let mut fixed = H5Tcreate(DatatypeClass::FixedPoint, 4);
        assert!(H5Tset_size(&mut fixed, 0).is_err());

        let mut reference = H5Tcreate(DatatypeClass::Reference, 8);
        assert!(H5Tset_size(&mut reference, 4).is_err());
        assert!(H5Tset_size(&mut reference, u32::MAX).is_err());

        let mut locked = H5Tcreate(DatatypeClass::BitField, 1);
        H5T_lock(&mut locked);
        assert!(H5Tset_size(&mut locked, 2).is_err());
    }

    #[test]
    fn member_index_searches_compound_and_enum_members() {
        let mut base = H5Tcreate(DatatypeClass::FixedPoint, 1);
        H5Tset_precision(&mut base, 8).unwrap();
        let mut enum_type = H5Tenum_create(&base).unwrap();
        H5Tenum_insert(&mut enum_type, "red", 1).unwrap();
        H5Tenum_insert(&mut enum_type, "blue", 2).unwrap();

        assert_eq!(H5Tget_member_index(&enum_type, "red"), Some(0));
        assert_eq!(H5Tget_member_index(&enum_type, "blue"), Some(1));
        assert_eq!(H5Tget_member_index(&enum_type, "green"), None);
        assert_eq!(
            H5Tget_member_index(&H5Tcreate(DatatypeClass::String, 4), "red"),
            None
        );
    }

    #[test]
    fn enum_lookup_and_insert_follow_sorted_search_and_duplicate_rules() {
        let mut base = H5Tcreate(DatatypeClass::FixedPoint, 1);
        H5Tset_precision(&mut base, 8).unwrap();
        let mut enum_type = H5Tenum_create(&base).unwrap();
        assert!(H5T__enum_nameof_ref(&enum_type, 1).is_err());
        assert!(H5T__enum_valueof(&enum_type, "one").is_err());

        H5T__enum_insert(&mut enum_type, "two", 2).unwrap();
        H5T__enum_insert(&mut enum_type, "one", 1).unwrap();
        assert_eq!(H5T__enum_nameof_ref(&enum_type, 1).unwrap(), Some("one"));
        assert_eq!(H5T__enum_nameof_ref(&enum_type, 3).unwrap(), None);
        assert_eq!(H5T__enum_valueof(&enum_type, "two").unwrap(), Some(2));
        assert_eq!(H5T__enum_valueof(&enum_type, "missing").unwrap(), None);
        assert!(H5T__enum_insert(&mut enum_type, "two", 3).is_err());
        assert!(H5T__enum_insert(&mut enum_type, "three", 2).is_err());
        assert!(H5T__enum_valueof(&enum_type, "").is_err());
        assert!(H5T__enum_nameof_ref(&H5Tcreate(DatatypeClass::FixedPoint, 1), 1).is_err());
    }

    #[test]
    fn noop_conversion_checks_force_flags_and_registered_noop_paths() {
        let mut registry = DatatypeRegistry::default();
        let src = H5Tcreate(DatatypeClass::FixedPoint, 4);
        let mut dst = src.clone();
        assert!(H5T_noop_conv(&registry, &src, &dst));
        assert!(H5T_path_match(&src, &dst));

        dst.force_conv = true;
        assert!(!H5T_noop_conv(&registry, &src, &dst));
        assert!(!H5T_path_match(&src, &dst));

        let float = H5Tcreate(DatatypeClass::FloatingPoint, 4);
        assert!(!H5T_noop_conv(&registry, &src, &float));
        H5T__path_find_init_new_path(
            &mut registry,
            DatatypeClass::FixedPoint,
            DatatypeClass::FloatingPoint,
            "noop",
        );
        assert!(H5T_noop_conv(&registry, &src, &float));
    }

    #[test]
    fn owned_vol_object_is_replaced_on_datatype() {
        let mut dtype = H5Tcreate(DatatypeClass::VarLen, 16);
        H5T_own_vol_obj(&mut dtype, "file-a").unwrap();
        assert_eq!(dtype.owned_vol_obj.as_deref(), Some("file-a"));

        H5T_own_vol_obj(&mut dtype, "file-b").unwrap();
        assert_eq!(dtype.owned_vol_obj.as_deref(), Some("file-b"));
        assert!(H5T_own_vol_obj(&mut dtype, "").is_err());
    }

    #[test]
    fn datatype_member_sorting_reorders_enum_and_compound_members() {
        let mut base = H5Tcreate(DatatypeClass::FixedPoint, 1);
        H5Tset_precision(&mut base, 8).unwrap();
        let mut enum_type = H5Tenum_create(&base).unwrap();
        H5T__enum_insert(&mut enum_type, "zeta", 3).unwrap();
        H5T__enum_insert(&mut enum_type, "alpha", 1).unwrap();
        H5T__enum_insert(&mut enum_type, "middle", 2).unwrap();

        let mut map = [10usize, 11, 12];
        H5T__sort_name(&mut enum_type, Some(&mut map)).unwrap();
        assert_eq!(
            enum_type
                .message
                .enum_members_iter()
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .name,
            "alpha"
        );
        assert_eq!(map, [11, 12, 10]);

        H5T__sort_value(&mut enum_type, None).unwrap();
        let values = enum_type
            .message
            .enum_members_iter()
            .unwrap()
            .map(|member| member.unwrap().value)
            .collect::<Vec<_>>();
        assert_eq!(values, vec![1, 2, 3]);

        let mut compound = H5Tcreate(DatatypeClass::Compound, 8);
        H5Tinsert(&mut compound, "b", 4, base.clone()).unwrap();
        H5Tinsert(&mut compound, "a", 0, base).unwrap();
        H5T__sort_name(&mut compound, None).unwrap();
        assert_eq!(
            compound
                .message
                .compound_fields_iter()
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .name,
            "a"
        );
        H5T__sort_value(&mut compound, None).unwrap();
        assert_eq!(
            compound
                .message
                .compound_fields_iter()
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .byte_offset,
            0
        );
    }

    #[test]
    fn variable_string_query_uses_vlen_string_class_bits() {
        let mut vlen_string = H5Tcreate(DatatypeClass::VarLen, 16);
        vlen_string.message.class_bits[0] = 1;
        assert!(H5Tis_variable_str(&vlen_string));
        assert_eq!(H5T_is_variable_str(&vlen_string).unwrap(), true);

        let vlen_sequence = H5Tcreate(DatatypeClass::VarLen, 16);
        assert!(!H5Tis_variable_str(&vlen_sequence));
        assert!(!H5Tis_variable_str(&H5Tcreate(DatatypeClass::String, 4)));
    }

    #[test]
    fn set_version_applies_file_low_and_high_bounds() {
        let mut dtype = H5Tcreate(DatatypeClass::FixedPoint, 4);
        dtype.message.version = 1;

        H5T_set_version(&mut dtype, 3, 6).unwrap();
        assert_eq!(dtype.message.version, 4);

        assert!(H5T_set_version(&mut dtype, 0, 1).is_err());
        assert!(H5T_set_version(&mut dtype, 7, 6).is_err());
        assert!(H5T_set_version(&mut dtype, 0, 7).is_err());
    }

    #[test]
    fn variable_length_storage_detection_recurses_into_members() {
        assert!(H5T_is_vl_storage(&H5Tcreate(DatatypeClass::VarLen, 16)));
        assert!(H5T_is_vl_storage(&H5Tcreate(DatatypeClass::Reference, 8)));
        assert!(!H5T_is_vl_storage(&H5Tcreate(DatatypeClass::FixedPoint, 4)));

        let mut compound = H5Tcreate(DatatypeClass::Compound, 16);
        let mut fixed = H5Tcreate(DatatypeClass::FixedPoint, 4);
        H5Tset_precision(&mut fixed, 32).unwrap();
        let reference = H5Tcreate(DatatypeClass::Reference, 8);
        H5Tinsert(&mut compound, "fixed", 0, fixed).unwrap();
        assert!(!H5T_is_vl_storage(&compound));
        H5Tinsert(&mut compound, "ref", 8, reference).unwrap();
        assert!(H5T_is_vl_storage(&compound));
    }

    #[test]
    fn sensible_datatype_check_rejects_only_empty_compound_and_enum() {
        assert!(!H5T_is_sensible(&H5Tcreate(DatatypeClass::Compound, 8)));
        assert!(H5T_is_sensible(&H5Tcreate(DatatypeClass::FixedPoint, 0)));

        let mut base = H5Tcreate(DatatypeClass::FixedPoint, 1);
        H5Tset_precision(&mut base, 8).unwrap();
        let mut enum_type = H5Tenum_create(&base).unwrap();
        assert!(!H5T_is_sensible(&enum_type));
        H5Tenum_insert(&mut enum_type, "one", 1).unwrap();
        assert!(H5T_is_sensible(&enum_type));

        let mut compound = H5Tcreate(DatatypeClass::Compound, 4);
        H5Tinsert(&mut compound, "x", 0, base).unwrap();
        assert!(H5T_is_sensible(&compound));
    }

    #[test]
    fn cset_and_opaque_tag_setters_validate_class_and_state() {
        let mut string = H5Tcreate(DatatypeClass::String, 4);
        H5Tset_strpad(&mut string, 2).unwrap();
        H5Tset_cset(&mut string, 1).unwrap();
        assert_eq!(H5Tget_cset(&string), Some(1));
        assert_eq!(H5Tget_strpad(&string), Some(2));
        assert!(H5Tset_cset(&mut string, 2).is_err());
        assert!(H5Tset_strpad(&mut string, 3).is_err());

        let mut vlen_string = H5Tcreate(DatatypeClass::VarLen, 16);
        vlen_string.message.class_bits[0] = 1;
        H5Tset_cset(&mut vlen_string, 1).unwrap();
        H5Tset_strpad(&mut vlen_string, 2).unwrap();
        assert_eq!(H5Tget_cset(&vlen_string), Some(1));
        assert_eq!(H5Tget_strpad(&vlen_string), Some(2));
        assert_eq!(vlen_string.message.class_bits[0] & 0x0f, 1);

        let mut fixed = H5Tcreate(DatatypeClass::FixedPoint, 4);
        assert!(H5Tset_cset(&mut fixed, 1).is_err());
        assert!(H5Tset_strpad(&mut fixed, 1).is_err());

        let mut opaque = H5Tcreate(DatatypeClass::Opaque, 3);
        H5Tset_tag(&mut opaque, "rgb").unwrap();
        assert_eq!(H5Tget_tag_ref(&opaque), Some("rgb"));
        assert!(H5Tset_tag(&mut opaque, "x".repeat(256)).is_err());
        assert!(H5Tset_tag(&mut string, "bad").is_err());

        H5T_lock(&mut opaque);
        assert!(H5Tset_tag(&mut opaque, "new").is_err());
    }

    #[test]
    fn numeric_setters_validate_class_state_and_field_layout() {
        let mut int_type = H5Tcreate(DatatypeClass::FixedPoint, 4);
        H5Tset_sign(&mut int_type, 1).unwrap();
        H5Tset_pad(&mut int_type, 1, 0).unwrap();
        assert_eq!(H5Tget_sign(&int_type), Some(true));
        assert_eq!(int_type.message.class_bits[0] & 0x06, 0x02);
        assert!(H5Tset_sign(&mut int_type, 2).is_err());
        assert!(H5Tset_pad(&mut int_type, 2, 0).is_err());

        let mut float = H5Tcreate(DatatypeClass::FloatingPoint, 4);
        H5Tset_precision(&mut float, 32).unwrap();
        H5Tset_fields(&mut float, 31, 23, 8, 0, 23).unwrap();
        H5Tset_norm(&mut float, 0).unwrap();
        H5Tset_inpad(&mut float, 1).unwrap();
        H5Tset_pad(&mut float, 0, 1).unwrap();
        assert_eq!(H5Tget_fields(&float).unwrap().sign_position, 31);
        assert_eq!(H5Tget_fields(&float).unwrap().exponent_position, 23);
        assert_eq!(H5Tget_fields(&float).unwrap().mantissa_size, 23);
        assert_eq!(H5Tget_norm(&float), Some(0));
        assert_eq!(H5Tget_inpad(&float), Some(1));
        assert_eq!(float.message.class_bits[0] & 0x06, 0x04);
        assert!(H5Tset_fields(&mut float, 23, 23, 8, 0, 23).is_err());
        assert!(H5Tset_norm(&mut float, 3).is_err());
        assert!(H5Tset_inpad(&mut float, 2).is_err());

        let mut string = H5Tcreate(DatatypeClass::String, 4);
        assert!(H5Tset_sign(&mut string, 1).is_err());
        assert!(H5Tset_fields(&mut string, 0, 1, 1, 2, 1).is_err());

        H5T_lock(&mut int_type);
        assert!(H5Tset_sign(&mut int_type, 0).is_err());
    }

    #[test]
    fn compound_insert_appends_validated_member_encoding() {
        let mut compound = H5Tcreate(DatatypeClass::Compound, 8);
        let mut member = H5Tcreate(DatatypeClass::FixedPoint, 4);
        H5Tset_precision(&mut member, 32).unwrap();

        H5Tinsert(&mut compound, "a", 0, member.clone()).unwrap();
        H5Tinsert(&mut compound, "b", 4, member.clone()).unwrap();
        let fields = H5Tget_member_info_iter(&compound)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, "a");
        assert_eq!(fields[1].byte_offset, 4);
        assert_eq!(H5Tget_member_index(&compound, "b"), Some(1));
        let mut image = Vec::new();
        assert!(H5Tencode_into(&compound, &mut image).is_ok());

        assert!(H5Tinsert(&mut compound, "a", 0, member.clone()).is_err());
        assert!(H5Tinsert(&mut compound, "c", 2, member.clone()).is_err());
        assert!(H5Tinsert(&mut compound, "c", 6, member.clone()).is_err());
        assert!(H5Tinsert(&mut compound, "", 0, member.clone()).is_err());

        let mut locked = H5Tcreate(DatatypeClass::Compound, 4);
        H5T_lock(&mut locked);
        assert!(H5Tinsert(&mut locked, "x", 0, member).is_err());
    }

    #[test]
    fn bit_set_and_find_use_c_bit_region_semantics() {
        let mut bytes = [0u8; 3];
        H5T__bit_set(&mut bytes, 3, 12, true);
        assert_eq!(bytes, [0b1111_1000, 0b0111_1111, 0]);

        H5T__bit_set(&mut bytes, 5, 6, false);
        assert_eq!(bytes, [0b0001_1000, 0b0111_1000, 0]);

        assert_eq!(
            H5T__bit_find(&bytes, 3, 12, H5TBitSearchDirection::Lsb, true),
            Some(0)
        );
        assert_eq!(
            H5T__bit_find(&bytes, 3, 12, H5TBitSearchDirection::Lsb, false),
            Some(2)
        );
        assert_eq!(
            H5T__bit_find(&bytes, 3, 12, H5TBitSearchDirection::Msb, true),
            Some(11)
        );
        assert_eq!(
            H5T__bit_find(&bytes, 3, 12, H5TBitSearchDirection::Msb, false),
            Some(7)
        );
        assert_eq!(
            H5T__bit_find(&bytes, 16, 0, H5TBitSearchDirection::Lsb, true),
            None
        );

        let mut bits = [0b0000_0111u8];
        assert_eq!(H5T__bit_inc(&mut bits, 0, 3).unwrap(), true);
        assert_eq!(bits[0], 0);
        assert_eq!(H5T__bit_dec(&mut bits, 0, 3).unwrap(), true);
        assert_eq!(bits[0] & 0b0000_0111, 0b0000_0111);
        H5T__bit_neg(&mut bits, 1, 3).unwrap();
        assert_eq!(bits[0], 0b0000_1001);
        assert!(H5T__bit_inc(&mut bits, 7, 2).is_err());
    }

    #[test]
    fn bit_copy_uses_little_endian_bit_vector_offsets() {
        let src = [0b1011_0101, 0b0000_0011];
        let mut dst = [0u8; 2];

        H5T__bit_copy(&mut dst, 3, &src, 2, 10).unwrap();
        assert_eq!(dst, [0b0110_1000, 0b0000_0111]);

        H5T__bit_copy(&mut dst, 15, &src, 0, 2).unwrap_err();
        H5T__bit_copy(&mut dst, 0, &src, usize::MAX, 1).unwrap_err();
    }

    #[test]
    fn native_float_bit_cmp_and_fix_order_follow_c_permutation_rules() {
        let perm = [1usize, 0];
        let a = [0b0000_0000, 0b0000_0100];
        let b = [0b0000_0000, 0b0000_0000];
        let pad = [0xffu8, 0xff];
        assert_eq!(H5T__bit_cmp(2, &perm, &a, &b, &pad).unwrap(), 2);

        let pad = [0xffu8, 0x00];
        assert!(H5T__bit_cmp(2, &perm, &a, &b, &pad).is_err());
        assert!(H5T__bit_cmp(2, &[2, 0], &a, &b, &[0xff, 0xff]).is_err());

        let mut little = [3usize, 2, 1, 0];
        assert_eq!(
            H5T__fix_order(4, 3, &mut little).unwrap(),
            H5TDetectedOrder::LittleEndian
        );
        assert_eq!(little, [0, 1, 2, 3]);

        let mut big = [0usize, 1, 2, 3];
        assert_eq!(
            H5T__fix_order(4, 3, &mut big).unwrap(),
            H5TDetectedOrder::BigEndian
        );
        assert_eq!(big, [3, 2, 1, 0]);

        let mut mixed = [1usize, 3, 0, 2];
        assert_eq!(
            H5T__fix_order(4, 3, &mut mixed).unwrap(),
            H5TDetectedOrder::Vax
        );
        assert_eq!(mixed, [2, 3, 0, 1]);

        assert!(H5T__fix_order(3, 2, &mut [1usize, 0, 2]).is_err());
        assert!(H5T__fix_order(2, 0, &mut [1usize, 0]).is_err());
    }

    #[test]
    fn reverse_order_handles_atomic_complex_and_vax_layouts() {
        let mut converted = Vec::new();
        H5T__reverse_order_into(
            &[1, 2, 3, 4],
            H5TDetectedOrder::LittleEndian,
            false,
            &mut converted,
        )
        .unwrap();
        assert_eq!(converted, vec![1, 2, 3, 4]);
        H5T__reverse_order_into(
            &[1, 2, 3, 4],
            H5TDetectedOrder::BigEndian,
            false,
            &mut converted,
        )
        .unwrap();
        assert_eq!(converted, vec![4, 3, 2, 1]);
        H5T__reverse_order_into(
            &[1, 2, 3, 4],
            H5TDetectedOrder::BigEndian,
            true,
            &mut converted,
        )
        .unwrap();
        assert_eq!(converted, vec![2, 1, 4, 3]);
        H5T__reverse_order_into(&[1, 2, 3, 4], H5TDetectedOrder::Vax, false, &mut converted)
            .unwrap();
        assert_eq!(converted, vec![3, 4, 1, 2]);
        assert!(
            H5T__reverse_order_into(&[1, 2, 3], H5TDetectedOrder::Vax, false, &mut converted)
                .is_err()
        );

        H5T__conv_order_opt_into(
            &[1, 2, 3, 4, 5, 6, 7, 8],
            4,
            H5TDetectedOrder::BigEndian,
            false,
            &mut converted,
        )
        .unwrap();
        assert_eq!(converted, vec![4, 3, 2, 1, 8, 7, 6, 5]);
        assert!(H5T__conv_order_opt_into(
            &[1, 2, 3],
            3,
            H5TDetectedOrder::BigEndian,
            false,
            &mut converted,
        )
        .is_err());
    }

    #[test]
    fn float_special_value_detection_uses_c_bit_fields() {
        let f32_fields = FloatFields {
            sign_position: 31,
            exponent_position: 23,
            exponent_size: 8,
            mantissa_position: 0,
            mantissa_size: 23,
        };

        assert_eq!(
            H5T__conv_float_find_special(&0.0f32.to_bits().to_le_bytes(), f32_fields, 1).unwrap(),
            (H5TConvFloatSpecval::PosZero, 0)
        );
        assert_eq!(
            H5T__conv_float_find_special(&(-0.0f32).to_bits().to_le_bytes(), f32_fields, 1)
                .unwrap(),
            (H5TConvFloatSpecval::NegZero, 1)
        );
        assert_eq!(
            H5T__conv_float_find_special(&f32::INFINITY.to_bits().to_le_bytes(), f32_fields, 1)
                .unwrap(),
            (H5TConvFloatSpecval::PosInf, 0)
        );
        assert_eq!(
            H5T__conv_float_find_special(&f32::NEG_INFINITY.to_bits().to_le_bytes(), f32_fields, 1)
                .unwrap(),
            (H5TConvFloatSpecval::NegInf, 1)
        );
        assert_eq!(
            H5T__conv_float_find_special(&f32::NAN.to_bits().to_le_bytes(), f32_fields, 1)
                .unwrap()
                .0,
            H5TConvFloatSpecval::Nan
        );
        assert_eq!(
            H5T__conv_float_find_special(&1.5f32.to_bits().to_le_bytes(), f32_fields, 1)
                .unwrap()
                .0,
            H5TConvFloatSpecval::Regular
        );

        let mut intel_long_double_like = [0u8; 3];
        H5T__bit_set(&mut intel_long_double_like, 10, 1, true);
        H5T__bit_set(&mut intel_long_double_like, 11, 5, true);
        let no_implied_mantissa_fields = FloatFields {
            sign_position: 16,
            exponent_position: 11,
            exponent_size: 5,
            mantissa_position: 0,
            mantissa_size: 11,
        };
        assert_eq!(
            H5T__conv_float_find_special(&intel_long_double_like, no_implied_mantissa_fields, 2)
                .unwrap(),
            (H5TConvFloatSpecval::PosInf, 0)
        );
    }

    #[test]
    fn disk_reference_callbacks_encode_header_size_and_blob_payload() {
        let src = [H5R_OBJECT2, 0, 0xaa, 0xbb, 0xcc];
        let mut disk = Vec::new();
        H5T__ref_disk_write(&mut disk, &src, None).unwrap();
        assert_eq!(&disk[..2], &[H5R_OBJECT2, 0]);
        assert_eq!(
            u32::from_le_bytes(disk[2..6].try_into().unwrap()),
            (src.len() - H5R_ENCODE_HEADER_SIZE) as u32
        );
        let mut decoded_ref = Vec::new();
        H5T__ref_disk_read_into(&disk, &mut decoded_ref).unwrap();
        assert_eq!(decoded_ref, src);
        assert_eq!(H5T__ref_disk_getsize(&disk).unwrap(), (disk.len(), true));
        assert!(!H5T__ref_disk_isnull(&disk).unwrap());

        let mut external = disk.clone();
        external[1] = H5R_IS_EXTERNAL;
        assert_eq!(
            H5T__ref_disk_getsize(&external).unwrap(),
            (src.len(), false)
        );

        let mut null_ref = [0xffu8; 8];
        H5T__ref_disk_setnull(&mut null_ref, None).unwrap();
        assert!(H5T__ref_disk_isnull(&null_ref).unwrap());
        assert!(H5T__ref_disk_read_into(&disk[..5], &mut decoded_ref).is_err());
        assert!(H5T__ref_disk_getsize(&[]).is_err());

        let legacy_object = [0x34u8, 0x12, 0, 0, 0, 0, 0, 0];
        assert!(!H5T__ref_obj_disk_isnull(&legacy_object, 8).unwrap());
        assert_eq!(H5T__ref_obj_disk_getsize(&legacy_object, 8).unwrap(), 8);
        H5T__ref_obj_disk_read_into(&legacy_object, 8, &mut decoded_ref).unwrap();
        assert_eq!(decoded_ref, legacy_object);
        assert!(H5T__ref_obj_disk_isnull(&[0u8; 8], 8).unwrap());

        let legacy_region = [0x34u8, 0x12, 0, 0, 1, 2, 3, 4, 5, 6];
        assert!(!H5T__ref_dsetreg_disk_isnull(&legacy_region, 4).unwrap());
        let mut token = Vec::new();
        let mut space = Vec::new();
        H5T__ref_dsetreg_disk_read_into(&legacy_region, 4, &mut token, &mut space).unwrap();
        assert_eq!(token, vec![0x34, 0x12, 0, 0]);
        assert_eq!(space, vec![1, 2, 3, 4, 5, 6]);
        assert!(H5T__ref_dsetreg_disk_getsize(&legacy_region, 4).unwrap() >= 4);
        assert!(
            H5T__ref_dsetreg_disk_read_into(&legacy_region[..2], 4, &mut token, &mut space)
                .is_err()
        );
    }

    #[test]
    fn disk_vlen_callbacks_use_length_prefix_and_blob_payload() {
        let src = [1u8, 2, 3, 4, 5, 6];
        let mut disk = Vec::new();
        H5T__vlen_disk_write(&mut disk, &src, None, 3, 2).unwrap();
        assert_eq!(H5T__vlen_disk_getlen(&disk).unwrap(), 3);
        assert_eq!(H5T__vlen_disk_read_ref(&disk, 6).unwrap(), src);
        assert!(!H5T__vlen_disk_isnull(&disk).unwrap());

        let mut old = vec![9u8; 4];
        H5T__vlen_disk_write(&mut disk, &src, Some(&mut old), 2, 2).unwrap();
        assert!(old.is_empty());
        assert_eq!(H5T__vlen_disk_getlen(&disk).unwrap(), 2);
        assert_eq!(H5T__vlen_disk_read_ref(&disk, 4).unwrap(), &src[..4]);

        H5T__vlen_disk_setnull(&mut disk, None).unwrap();
        assert_eq!(H5T__vlen_disk_getlen(&disk).unwrap(), 0);
        assert!(H5T__vlen_disk_isnull(&disk).unwrap());
        assert!(H5T__vlen_disk_read_ref(&disk, 1).is_err());
        assert!(H5T__vlen_disk_write(&mut disk, &src, None, usize::MAX, 2).is_err());
    }

    #[test]
    fn vlen_memory_string_write_rejects_invalid_utf8() {
        let mut value = String::new();
        H5T__vlen_mem_str_write(&mut value, b"alpha\0\0").unwrap();
        assert_eq!(value, "alpha");
        assert!(H5T__vlen_mem_str_write(&mut value, &[0xff]).is_err());
    }
}
