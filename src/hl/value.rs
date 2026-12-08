use crate::error::{Error, Result};

/// Recursive high-level value decoded from an HDF5 datatype.
#[derive(Debug, Clone, PartialEq)]
pub enum H5Value {
    Int(i128),
    UInt(u128),
    Float(f64),
    String(String),
    Compound(Vec<(String, H5Value)>),
    Array(Vec<H5Value>),
    VarLen(Vec<H5Value>),
    Reference(u64),
    Raw(Vec<u8>),
    Empty,
}

pub(super) fn vlen_string_address_width(
    file_addr_width: usize,
    descriptor_size: usize,
) -> Result<usize> {
    if matches!(file_addr_width, 1..=8) && descriptor_size == file_addr_width + 8 {
        return Ok(file_addr_width);
    }
    // Older writers always emitted an eight-byte heap address for their
    // declared 16-byte variable string datatype, even in narrow files.
    if matches!(file_addr_width, 1..=7) && descriptor_size == 16 {
        return Ok(8);
    }
    Err(Error::InvalidFormat(format!(
        "variable-length string descriptor size {descriptor_size} does not match file address width {file_addr_width}"
    )))
}

pub(super) fn decode_fixed_string<'a>(
    bytes: &'a [u8],
    padding: u8,
    context: &str,
) -> Result<&'a str> {
    let end = if padding == 2 {
        // Preserve NUL content before genuine ASCII space padding. Some
        // writers instead use a terminal NUL-filled tail for this datatype.
        let nul_padded = bytes.last() == Some(&0);
        bytes
            .iter()
            .rposition(|&b| b != b' ' && (!nul_padded || b != 0))
            .map_or(0, |i| i + 1)
    } else {
        bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())
    };
    std::str::from_utf8(&bytes[..end])
        .map_err(|_| Error::InvalidFormat(format!("{context} is not UTF-8")))
}
