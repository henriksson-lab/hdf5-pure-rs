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
    /// A complex number (real, imaginary), from libhdf5 2.x complex types.
    Complex(f64, f64),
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

/// Decode a fixed-length string element. Bytes that aren't UTF-8 (such
/// as Latin-1 text in an ASCII-tagged string, which libhdf5 passes through
/// as bytes) become U+FFFD instead of failing the whole read.
pub(super) fn decode_fixed_string<'a>(
    bytes: &'a [u8],
    padding: u8,
    _context: &str,
) -> Result<std::borrow::Cow<'a, str>> {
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
    Ok(String::from_utf8_lossy(&bytes[..end]))
}

/// Decode a variable-length string payload, trimming trailing NULs; bytes
/// that aren't UTF-8 become U+FFFD.
pub(super) fn decode_vlen_string(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    let end = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    String::from_utf8_lossy(&bytes[..end])
}
