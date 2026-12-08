use crate::error::{Error, Result};
use crate::format::messages::dataspace::{DataspaceMessage, DataspaceType};
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::object_header::{MSG_DATASPACE, MSG_DATATYPE};

const TYPE_SHARED: u8 = 0x01;
const DATASPACE_SHARED: u8 = 0x02;
const ATTRIBUTE_FLAGS_ALL: u8 = TYPE_SHARED | DATASPACE_SHARED;

/// Parsed Attribute message (type 0x000C).
#[derive(Debug, Clone)]
pub struct AttributeMessage {
    pub version: u8,
    pub name: String,
    /// Character encoding for the attribute name: 0=ASCII, 1=UTF-8.
    pub char_encoding: u8,
    pub datatype: DatatypeMessage,
    pub dataspace: DataspaceMessage,
    /// Raw attribute data bytes.
    pub data: Vec<u8>,
}

impl AttributeMessage {
    pub fn decode(raw: &[u8]) -> Result<Self> {
        Self::decode_with_shared(raw, 8, |_, _| {
            Err(Error::Unsupported(
                "shared attribute metadata requires a file context".into(),
            ))
        })
    }

    pub(crate) fn decode_with_shared(
        raw: &[u8],
        sizeof_size: u8,
        mut resolve_shared: impl FnMut(u16, &[u8]) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let attr = EncodedAttribute::parse(raw)?;
        let datatype = if attr.flags & TYPE_SHARED != 0 {
            DatatypeMessage::decode(&resolve_shared(MSG_DATATYPE, attr.datatype)?)?
        } else {
            DatatypeMessage::decode(attr.datatype)?
        };
        let dataspace = if attr.flags & DATASPACE_SHARED != 0 {
            let bytes = resolve_shared(MSG_DATASPACE, attr.dataspace)?;
            DataspaceMessage::decode_with_size(&bytes, sizeof_size)?
        } else {
            DataspaceMessage::decode_with_size(attr.dataspace, sizeof_size)?
        };
        validate_attribute_data_length(&datatype, &dataspace, attr.data.len())?;
        Ok(Self {
            version: attr.version,
            name: attr.name.to_string(),
            char_encoding: attr.char_encoding,
            datatype,
            dataspace,
            data: attr.data.to_vec(),
        })
    }

    pub(crate) fn validate_encoding(
        raw: &[u8],
        sizeof_size: u8,
        mut validate_shared: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let attr = EncodedAttribute::parse(raw)?;
        let datatype = if attr.flags & TYPE_SHARED != 0 {
            validate_shared(attr.datatype)?;
            None
        } else {
            Some(DatatypeMessage::decode(attr.datatype)?)
        };
        let dataspace = if attr.flags & DATASPACE_SHARED != 0 {
            validate_shared(attr.dataspace)?;
            None
        } else {
            Some(DataspaceMessage::decode_with_size(
                attr.dataspace,
                sizeof_size,
            )?)
        };
        if let (Some(datatype), Some(dataspace)) = (datatype, dataspace) {
            validate_attribute_data_length(&datatype, &dataspace, attr.data.len())?;
        }
        Ok(())
    }

    pub(crate) fn datatype_reference_for_deletion(raw: &[u8]) -> Result<Option<&[u8]>> {
        let attr = EncodedAttribute::parse(raw)?;
        if attr.flags & DATASPACE_SHARED != 0 {
            return Err(Error::Unsupported(
                "deleting an attribute with a shared dataspace is unsupported".into(),
            ));
        }
        Ok((attr.flags & TYPE_SHARED != 0).then_some(attr.datatype))
    }

    pub(crate) fn has_sohm_metadata(raw: &[u8]) -> Result<bool> {
        let attr = EncodedAttribute::parse(raw)?;
        // Version 3, type 1 is the shared message table's heap reference.
        const SOHM: [u8; 2] = [3, 1];
        Ok(
            (attr.flags & TYPE_SHARED != 0 && attr.datatype.starts_with(&SOHM))
                || (attr.flags & DATASPACE_SHARED != 0 && attr.dataspace.starts_with(&SOHM)),
        )
    }

    /// Get total number of elements.
    pub fn num_elements(&self) -> Result<u64> {
        match self.dataspace.space_type {
            DataspaceType::Null => Ok(0),
            DataspaceType::Scalar => Ok(1),
            DataspaceType::Simple => self.dataspace.dims.iter().try_fold(1u64, |acc, &dim| {
                acc.checked_mul(dim)
                    .ok_or_else(|| Error::InvalidFormat("attribute element count overflow".into()))
            }),
        }
    }

    /// Get total data size in bytes.
    pub fn data_size(&self) -> Result<usize> {
        let elements = usize::try_from(self.num_elements()?)
            .map_err(|_| Error::InvalidFormat("attribute element count overflow".into()))?;
        let datatype_size = usize::try_from(self.datatype.size)
            .map_err(|_| Error::InvalidFormat("attribute datatype size overflow".into()))?;
        elements
            .checked_mul(datatype_size)
            .ok_or_else(|| Error::InvalidFormat("attribute data size overflow".into()))
    }
}

struct EncodedAttribute<'a> {
    version: u8,
    flags: u8,
    char_encoding: u8,
    name: &'a str,
    datatype: &'a [u8],
    dataspace: &'a [u8],
    data: &'a [u8],
}

impl<'a> EncodedAttribute<'a> {
    fn parse(raw: &'a [u8]) -> Result<Self> {
        if raw.len() < 6 {
            return Err(Error::InvalidFormat("attribute message too short".into()));
        }
        let version = raw[0];
        let (header_size, flags, char_encoding) = match version {
            1 => {
                ensure_available(raw, 0, 8, "attribute v1 header")?;
                (8, 0, 0)
            }
            2 => {
                ensure_available(raw, 0, 8, "attribute v2 header")?;
                validate_attribute_flags(raw[1])?;
                (8, raw[1], 0)
            }
            3 => {
                ensure_available(raw, 0, 9, "attribute v3 header")?;
                validate_attribute_flags(raw[1])?;
                let encoding = raw[8];
                if encoding > 1 {
                    return Err(Error::InvalidFormat(format!(
                        "invalid attribute character encoding {encoding}"
                    )));
                }
                (9, raw[1], encoding)
            }
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "attribute message version {version}"
                )))
            }
        };
        let name_size = usize::from(read_u16_le_at(raw, 2, "attribute name size")?);
        let dtype_size = usize::from(read_u16_le_at(raw, 4, "attribute datatype size")?);
        let dspace_size = usize::from(read_u16_le_at(raw, 6, "attribute dataspace size")?);

        let name = decode_attribute_name(checked_window(
            raw,
            header_size,
            name_size,
            "attribute name",
        )?)?;
        let name_span = if version == 1 {
            align8(name_size, "attribute v1 name")?
        } else {
            name_size
        };
        ensure_available(raw, header_size, name_span, "attribute name")?;
        let mut pos = header_size;
        advance_pos(&mut pos, name_span, "attribute name")?;

        let mut next = |size: usize, context: &str| -> Result<&'a [u8]> {
            let bytes = checked_window(raw, pos, size, context)?;
            let span = if version == 1 {
                align8(size, context)?
            } else {
                size
            };
            ensure_available(raw, pos, span, context)?;
            advance_pos(&mut pos, span, context)?;
            Ok(bytes)
        };
        let datatype = next(dtype_size, "attribute datatype")?;
        let dataspace = next(dspace_size, "attribute dataspace")?;
        Ok(Self {
            version,
            flags,
            char_encoding,
            name,
            datatype,
            dataspace,
            data: &raw[pos..],
        })
    }
}

fn validate_attribute_data_length(
    datatype: &DatatypeMessage,
    dataspace: &DataspaceMessage,
    actual_len: usize,
) -> Result<()> {
    let elements = match dataspace.space_type {
        DataspaceType::Null => 0usize,
        DataspaceType::Scalar => 1usize,
        DataspaceType::Simple => dataspace.dims.iter().try_fold(1usize, |acc, &dim| {
            let dim = usize::try_from(dim)
                .map_err(|_| Error::InvalidFormat("attribute element count overflow".into()))?;
            acc.checked_mul(dim)
                .ok_or_else(|| Error::InvalidFormat("attribute element count overflow".into()))
        })?,
    };
    let datatype_size = usize::try_from(datatype.size)
        .map_err(|_| Error::InvalidFormat("attribute datatype size overflow".into()))?;
    let expected_len = elements
        .checked_mul(datatype_size)
        .ok_or_else(|| Error::InvalidFormat("attribute data size overflow".into()))?;
    if actual_len < expected_len {
        return Err(Error::InvalidFormat(format!(
            "attribute data is truncated: expected at least {expected_len} bytes, got {actual_len}"
        )));
    }
    Ok(())
}

fn validate_attribute_flags(flags: u8) -> Result<()> {
    if flags & !ATTRIBUTE_FLAGS_ALL != 0 {
        return Err(Error::InvalidFormat(format!(
            "attribute message flags {flags:#x} are invalid"
        )));
    }
    Ok(())
}

fn decode_attribute_name(name_bytes: &[u8]) -> Result<&str> {
    let name_size = name_bytes.len();
    if name_size <= 1 {
        return Err(Error::InvalidFormat(
            "attribute message name length is invalid".into(),
        ));
    }
    let name_text = &name_bytes[..name_size - 1];
    if name_text.contains(&0) {
        return Err(Error::InvalidFormat(
            "attribute name has different length than stored length".into(),
        ));
    }
    if name_bytes[name_size - 1] != 0 {
        return Err(Error::InvalidFormat(
            "attribute name has different length than stored length".into(),
        ));
    }
    std::str::from_utf8(name_text)
        .map_err(|_| Error::InvalidFormat("attribute name is not UTF-8".into()))
}

fn ensure_available(raw: &[u8], pos: usize, len: usize, context: &str) -> Result<()> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} length overflow")))?;
    if end > raw.len() {
        return Err(Error::InvalidFormat(format!("{context} is truncated")));
    }
    Ok(())
}

fn checked_window<'a>(raw: &'a [u8], pos: usize, len: usize, context: &str) -> Result<&'a [u8]> {
    let end = checked_end(pos, len, context)?;
    raw.get(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

fn read_u16_le_at(raw: &[u8], pos: usize, context: &str) -> Result<u16> {
    let bytes = checked_window(raw, pos, 2, context)?;
    let bytes: [u8; 2] = bytes
        .try_into()
        .map_err(|_| Error::InvalidFormat(format!("{context} is truncated")))?;
    Ok(u16::from_le_bytes(bytes))
}

fn advance_pos(pos: &mut usize, len: usize, context: &str) -> Result<()> {
    *pos = checked_end(*pos, len, context)?;
    Ok(())
}

fn checked_end(pos: usize, len: usize, context: &str) -> Result<usize> {
    pos.checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))
}

fn align8(len: usize, context: &str) -> Result<usize> {
    len.checked_add(7)
        .map(|value| value & !7)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} padded size overflow")))
}

#[cfg(test)]
mod tests {
    use super::{advance_pos, align8, read_u16_le_at};

    #[test]
    fn attribute_padding_rejects_overflow() {
        let err = align8(usize::MAX, "attribute").unwrap_err();
        assert!(err.to_string().contains("overflow"));
    }

    #[test]
    fn attribute_cursor_advance_rejects_overflow() {
        let mut pos = usize::MAX;
        let err = advance_pos(&mut pos, 1, "attribute").unwrap_err();
        assert!(err.to_string().contains("overflow"));
    }

    #[test]
    fn attribute_u16_reader_rejects_offset_overflow() {
        let err = read_u16_le_at(&[], usize::MAX, "attribute test field").unwrap_err();
        assert!(err.to_string().contains("overflow"));
    }
}
