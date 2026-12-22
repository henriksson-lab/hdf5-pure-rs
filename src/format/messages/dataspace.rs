use crate::error::{Error, Result};

const MAX_DATASPACE_RANK: usize = 32;

/// Dataspace type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataspaceType {
    Scalar,
    Simple,
    Null,
}

/// Parsed Dataspace message (type 0x0001).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataspaceMessage {
    pub version: u8,
    pub space_type: DataspaceType,
    pub ndims: u8,
    /// Current dimension sizes.
    pub dims: Vec<u64>,
    /// Maximum dimension sizes (None means same as current).
    pub max_dims: Option<Vec<u64>>,
}

impl DataspaceMessage {
    pub fn decode(data: &[u8]) -> Result<Self> {
        Self::decode_with_size(data, 8)
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.encode_into_with_size(out, 8)
    }

    pub(crate) fn encode_into_with_existing_size(
        &self,
        out: &mut Vec<u8>,
        sizeof_size: u8,
        payload_len: usize,
    ) -> Result<()> {
        let width = stored_size_width(
            self.version,
            usize::from(self.ndims),
            self.max_dims.is_some(),
            sizeof_size,
            payload_len,
        );
        self.encode_into_with_size(out, width)
    }

    pub(crate) fn encode_into_with_size(&self, out: &mut Vec<u8>, sizeof_size: u8) -> Result<()> {
        self.validate_for_encode()?;
        let dim_width = dimension_width(sizeof_size)?;
        let max_encoded = u64::MAX >> (64 - dim_width * 8);
        // u64::MAX (unlimited) max dims encode as all-ones of the width.
        let max_dims = self
            .max_dims
            .iter()
            .flatten()
            .filter(|&&dim| dim != u64::MAX);
        for &dim in self.dims.iter().chain(max_dims) {
            if dim > max_encoded {
                return Err(Error::InvalidFormat(format!(
                    "dataspace dimension {dim} cannot be encoded in {dim_width} bytes"
                )));
            }
        }

        let rank = usize::from(self.ndims);
        let has_max = self.max_dims.is_some();
        let header_len = match self.version {
            1 => 8usize,
            2 => 4usize,
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "dataspace message version {}",
                    self.version
                )))
            }
        };
        let dim_vectors = 1usize + usize::from(has_max);
        let dim_bytes = rank
            .checked_mul(dim_vectors)
            .and_then(|count| count.checked_mul(dim_width))
            .ok_or_else(|| Error::InvalidFormat("dataspace message size overflow".into()))?;
        let capacity = header_len
            .checked_add(dim_bytes)
            .ok_or_else(|| Error::InvalidFormat("dataspace message size overflow".into()))?;

        if out.capacity() < capacity {
            out.try_reserve_exact(capacity - out.len()).map_err(|err| {
                Error::InvalidFormat(format!("dataspace message allocation failed: {err}"))
            })?;
        }
        out.clear();

        match self.version {
            1 => {
                out.push(1);
                out.push(self.ndims);
                out.push(if has_max { 0x01 } else { 0x00 });
                out.extend_from_slice(&[0; 5]);
            }
            2 => {
                out.push(2);
                out.push(self.ndims);
                out.push(if has_max { 0x01 } else { 0x00 });
                out.push(self.space_type.encoded_v2_type());
            }
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "dataspace message version {}",
                    self.version
                )));
            }
        }

        write_dims(out, &self.dims, dim_width);
        if let Some(max_dims) = &self.max_dims {
            write_dims(out, max_dims, dim_width);
        }

        Ok(())
    }

    /// Decode with the file's length width (superblock "size of lengths").
    pub fn decode_with_size(data: &[u8], sizeof_size: u8) -> Result<Self> {
        if data.len() < 4 {
            return Err(Error::InvalidFormat("dataspace message too short".into()));
        }

        let version = data[0];
        let ndims = data[1];
        let rank = usize::from(ndims);
        if rank > MAX_DATASPACE_RANK {
            return Err(Error::InvalidFormat(format!(
                "dataspace rank {} exceeds supported maximum {MAX_DATASPACE_RANK}",
                ndims
            )));
        }
        let width = stored_size_width(version, rank, data[2] & 0x01 != 0, sizeof_size, data.len());
        let dim_width = dimension_width(width)?;

        match version {
            1 => Self::decode_v1(data, ndims, dim_width),
            2 => Self::decode_v2(data, ndims, dim_width),
            _ => Err(Error::InvalidFormat(format!(
                "dataspace message version {version}"
            ))),
        }
    }

    fn decode_v1(data: &[u8], ndims: u8, dim_width: usize) -> Result<Self> {
        ensure_available(data, 0, 8, "dataspace v1 header")?;
        // Only H5S_VALID_MAX is used; libhdf5 ignores the never-implemented
        // permutation bit (0x02) and other bits in v1 messages.
        let flags = data[2];
        // v1: reserved bytes [3..8], then dimensions. Upstream
        // `H5O__sdspace_decode` checks availability and skips them.
        ensure_available(data, 3, 5, "dataspace v1 reserved bytes")?;
        let has_max = flags & 0x01 != 0;

        let mut pos = 8; // skip 5 reserved bytes after version(1)+ndims(1)+flags(1)

        let rank = usize::from(ndims);
        let dims = read_dims(data, &mut pos, rank, dim_width, "dataspace v1 dimensions")?;
        let max_dims = if has_max {
            let max_dims = read_max_dims(
                data,
                &mut pos,
                rank,
                dim_width,
                "dataspace v1 max dimensions",
            )?;
            validate_dims_not_greater_than_max(&dims, &max_dims)?;
            Some(max_dims)
        } else {
            None
        };

        // Permutation indices (deprecated, skip if present)
        // flags & 0x02 != 0 means permutation present

        let space_type = if ndims == 0 {
            DataspaceType::Scalar
        } else {
            DataspaceType::Simple
        };

        let message = Self {
            version: 1,
            space_type,
            ndims,
            dims,
            max_dims,
        };
        trace_dataspace_extent(data, flags, &message);
        Ok(message)
    }

    fn decode_v2(data: &[u8], ndims: u8, dim_width: usize) -> Result<Self> {
        let flags = data[2];
        if flags & !0x01 != 0 {
            return Err(Error::InvalidFormat(format!(
                "dataspace v2 flags {flags:#x} are invalid"
            )));
        }
        let space_type_val = data[3];

        let space_type = match space_type_val {
            0 => DataspaceType::Scalar,
            1 => DataspaceType::Simple,
            2 => DataspaceType::Null,
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "unknown dataspace type {space_type_val}"
                )))
            }
        };

        // Scalar and Null dataspaces have no dimensions; a non-zero rank is
        // a corrupted message (matches `H5O__sdspace_decode`'s "invalid rank
        // for scalar or NULL dataspace" check).
        if matches!(space_type, DataspaceType::Scalar | DataspaceType::Null) && ndims != 0 {
            return Err(Error::InvalidFormat(format!(
                "dataspace type {space_type:?} has rank {ndims}, expected 0"
            )));
        }
        if space_type == DataspaceType::Simple && ndims == 0 {
            return Err(Error::InvalidFormat(
                "simple dataspace must have nonzero rank".into(),
            ));
        }

        let has_max = flags & 0x01 != 0;
        let mut pos = 4;

        let rank = usize::from(ndims);
        let dims = read_dims(data, &mut pos, rank, dim_width, "dataspace v2 dimensions")?;
        let max_dims = if has_max {
            let max_dims = read_max_dims(
                data,
                &mut pos,
                rank,
                dim_width,
                "dataspace v2 max dimensions",
            )?;
            validate_dims_not_greater_than_max(&dims, &max_dims)?;
            Some(max_dims)
        } else {
            None
        };

        let message = Self {
            version: 2,
            space_type,
            ndims,
            dims,
            max_dims,
        };
        trace_dataspace_extent(data, flags, &message);
        Ok(message)
    }

    fn validate_for_encode(&self) -> Result<()> {
        if !matches!(self.version, 1 | 2) {
            return Err(Error::InvalidFormat(format!(
                "dataspace message version {}",
                self.version
            )));
        }

        let rank = usize::from(self.ndims);
        if rank > MAX_DATASPACE_RANK {
            return Err(Error::InvalidFormat(format!(
                "dataspace rank {} exceeds supported maximum {MAX_DATASPACE_RANK}",
                self.ndims
            )));
        }
        if rank != self.dims.len() {
            return Err(Error::InvalidFormat(format!(
                "dataspace rank {} does not match {} current dimensions",
                self.ndims,
                self.dims.len()
            )));
        }

        if let Some(max_dims) = &self.max_dims {
            if max_dims.len() != self.dims.len() {
                return Err(Error::InvalidFormat(format!(
                    "dataspace max rank {} does not match rank {}",
                    max_dims.len(),
                    self.dims.len()
                )));
            }
            validate_dims_not_greater_than_max(&self.dims, max_dims)?;
        }

        match self.version {
            1 => match self.space_type {
                DataspaceType::Scalar if self.ndims == 0 => Ok(()),
                DataspaceType::Simple if self.ndims != 0 => Ok(()),
                DataspaceType::Null => Err(Error::Unsupported(
                    "dataspace v1 cannot encode null dataspaces".into(),
                )),
                DataspaceType::Scalar | DataspaceType::Simple => Err(Error::InvalidFormat(
                    "dataspace v1 extent type does not match rank".into(),
                )),
            },
            2 => {
                if matches!(self.space_type, DataspaceType::Scalar | DataspaceType::Null)
                    && self.ndims != 0
                {
                    return Err(Error::InvalidFormat(format!(
                        "dataspace type {:?} has rank {}, expected 0",
                        self.space_type, self.ndims
                    )));
                }
                if self.space_type == DataspaceType::Simple && self.ndims == 0 {
                    return Err(Error::InvalidFormat(
                        "simple dataspace must have nonzero rank".into(),
                    ));
                }
                Ok(())
            }
            _ => Err(Error::InvalidFormat(format!(
                "dataspace message version {}",
                self.version
            ))),
        }
    }
}

impl DataspaceType {
    fn encoded_v2_type(self) -> u8 {
        match self {
            DataspaceType::Scalar => 0,
            DataspaceType::Simple => 1,
            DataspaceType::Null => 2,
        }
    }
}

#[cfg(feature = "tracehash")]
fn trace_dataspace_extent(data: &[u8], flags: u8, message: &DataspaceMessage) {
    let mut th = tracehash::th_call!("hdf5.dataspace.extent");
    th.input_bytes(data);
    th.output_value(&(true));
    th.output_u64(u64::from(message.version));
    th.output_u64(u64::from(message.ndims));
    th.output_u64(u64::from(flags));
    th.output_u64(match message.space_type {
        DataspaceType::Scalar => 0,
        DataspaceType::Simple => 1,
        DataspaceType::Null => 2,
    });
    th.output_u64(u64::try_from(message.dims.len()).unwrap_or(u64::MAX));
    for &dim in &message.dims {
        th.output_u64(dim);
    }
    th.output_value(&(message.max_dims.is_some()));
    if let Some(max_dims) = &message.max_dims {
        th.output_u64(u64::try_from(max_dims.len()).unwrap_or(u64::MAX));
        for &dim in max_dims {
            th.output_u64(dim);
        }
    }
    th.finish();
}

#[cfg(not(feature = "tracehash"))]
fn trace_dataspace_extent(_data: &[u8], _flags: u8, _message: &DataspaceMessage) {}

fn stored_size_width(
    version: u8,
    rank: usize,
    has_max: bool,
    sizeof_size: u8,
    payload_len: usize,
) -> u8 {
    // Earlier Rust writers emitted eight-byte dimensions in v2 payloads
    // even when the file's length size was smaller.
    let vectors = 1 + usize::from(has_max);
    if matches!(sizeof_size, 2 | 4) && version == 2 && payload_len == 4 + rank * vectors * 8 {
        8
    } else {
        sizeof_size
    }
}

fn dimension_width(sizeof_size: u8) -> Result<usize> {
    match sizeof_size {
        2 | 4 | 8 => Ok(usize::from(sizeof_size)),
        _ => Err(Error::Unsupported(format!(
            "dataspace dimension width {sizeof_size} is unsupported"
        ))),
    }
}

fn read_dims(
    data: &[u8],
    pos: &mut usize,
    count: usize,
    dim_width: usize,
    context: &str,
) -> Result<Vec<u64>> {
    let bytes_len = count
        .checked_mul(dim_width)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} length overflow")))?;
    let bytes = checked_window(data, *pos, bytes_len, context)?;
    let mut dims = Vec::new();
    dims.try_reserve_exact(count).map_err(|err| {
        Error::InvalidFormat(format!("dataspace dimension allocation failed: {err}"))
    })?;
    for chunk in bytes.chunks_exact(dim_width) {
        let mut val = 0u64;
        for (i, byte) in chunk.iter().enumerate() {
            val |= u64::from(*byte) << (i * 8);
        }
        dims.push(val);
    }
    advance_pos(pos, bytes_len, context)?;
    Ok(dims)
}

/// Read maximum dimensions. An all-ones value of the stored width is
/// H5S_UNLIMITED truncated to that width; widen it back to `u64::MAX` so
/// unlimited dimensions survive files with 2- or 4-byte lengths (libhdf5
/// itself loses them there).
fn read_max_dims(
    data: &[u8],
    pos: &mut usize,
    count: usize,
    dim_width: usize,
    context: &str,
) -> Result<Vec<u64>> {
    let mut dims = read_dims(data, pos, count, dim_width, context)?;
    let all_ones = u64::MAX >> (64 - dim_width * 8);
    for dim in &mut dims {
        if *dim == all_ones {
            *dim = u64::MAX;
        }
    }
    Ok(dims)
}

fn write_dims(out: &mut Vec<u8>, dims: &[u64], dim_width: usize) {
    for &dim in dims {
        out.extend_from_slice(&dim.to_le_bytes()[..dim_width]);
    }
}

fn validate_dims_not_greater_than_max(dims: &[u64], max_dims: &[u64]) -> Result<()> {
    for (idx, (&dim, &max_dim)) in dims.iter().zip(max_dims).enumerate() {
        if dim > max_dim {
            return Err(Error::InvalidFormat(format!(
                "dataspace dimension {idx} size {dim} exceeds maximum {max_dim}"
            )));
        }
    }
    Ok(())
}

fn ensure_available(data: &[u8], pos: usize, len: usize, context: &str) -> Result<()> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} length overflow")))?;
    if end > data.len() {
        return Err(Error::InvalidFormat(format!("{context} is truncated")));
    }
    Ok(())
}

fn checked_window<'a>(data: &'a [u8], pos: usize, len: usize, context: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} length overflow")))?;
    data.get(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

fn advance_pos(pos: &mut usize, len: usize, context: &str) -> Result<()> {
    *pos = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_v2_simple_with_max_dims_matches_decode_layout() {
        let message = DataspaceMessage {
            version: 2,
            space_type: DataspaceType::Simple,
            ndims: 2,
            dims: vec![3, 5],
            max_dims: Some(vec![10, u64::MAX]),
        };

        let encoded = message.encode().unwrap();
        let mut expected = vec![2, 2, 1, 1];
        expected.extend_from_slice(&3u64.to_le_bytes());
        expected.extend_from_slice(&5u64.to_le_bytes());
        expected.extend_from_slice(&10u64.to_le_bytes());
        expected.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(encoded, expected);
        assert_eq!(DataspaceMessage::decode(&encoded).unwrap(), message);
        assert_eq!(
            DataspaceMessage::decode_with_size(&encoded, 2).unwrap(),
            message
        );
        assert_eq!(
            DataspaceMessage::decode_with_size(&encoded, 4).unwrap(),
            message
        );
        let mut resized = message;
        resized.dims[1] = 9;
        let mut encoded_resize = Vec::new();
        resized
            .encode_into_with_existing_size(&mut encoded_resize, 4, encoded.len())
            .unwrap();
        assert_eq!(encoded_resize, resized.encode().unwrap());
    }

    #[test]
    fn encode_v2_scalar_and_null_have_no_dimensions() {
        let scalar = DataspaceMessage {
            version: 2,
            space_type: DataspaceType::Scalar,
            ndims: 0,
            dims: Vec::new(),
            max_dims: None,
        };
        assert_eq!(scalar.encode().unwrap(), vec![2, 0, 0, 0]);

        let null = DataspaceMessage {
            version: 2,
            space_type: DataspaceType::Null,
            ndims: 0,
            dims: Vec::new(),
            max_dims: None,
        };
        assert_eq!(null.encode().unwrap(), vec![2, 0, 0, 2]);
    }

    #[test]
    fn encode_v1_simple_uses_reserved_header_bytes() {
        let message = DataspaceMessage {
            version: 1,
            space_type: DataspaceType::Simple,
            ndims: 1,
            dims: vec![7],
            max_dims: Some(vec![9]),
        };

        let encoded = message.encode().unwrap();
        let mut expected = vec![1, 1, 1, 0, 0, 0, 0, 0];
        expected.extend_from_slice(&7u64.to_le_bytes());
        expected.extend_from_slice(&9u64.to_le_bytes());
        assert_eq!(encoded, expected);
        assert_eq!(DataspaceMessage::decode(&encoded).unwrap(), message);
    }

    #[test]
    fn narrow_dimensions_round_trip_finite_and_unlimited_maxima() {
        // All-ones of the stored width is H5S_UNLIMITED truncated by
        // H5F_ENCODE_LENGTH, so it decodes as unlimited; the largest finite
        // maximum is one less.
        for (width, all_ones) in [(2, u64::from(u16::MAX)), (4, u64::from(u32::MAX))] {
            for version in [1, 2] {
                for max_dim in [all_ones - 1, u64::MAX] {
                    let message = DataspaceMessage {
                        version,
                        space_type: DataspaceType::Simple,
                        ndims: 1,
                        dims: vec![300],
                        max_dims: Some(vec![max_dim]),
                    };
                    let mut encoded = Vec::new();
                    message.encode_into_with_size(&mut encoded, width).unwrap();
                    let header_len = if version == 1 { 8 } else { 4 };
                    assert_eq!(encoded.len(), header_len + 2 * usize::from(width));
                    assert_eq!(&encoded[header_len..header_len + 2], &[0x2c, 1]);
                    if version == 1 {
                        encoded.resize(encoded.len().next_multiple_of(8), 0);
                    }
                    assert_eq!(
                        DataspaceMessage::decode_with_size(&encoded, width).unwrap(),
                        message
                    );
                }

                let mut message = DataspaceMessage {
                    version,
                    space_type: DataspaceType::Simple,
                    ndims: 1,
                    dims: vec![300],
                    max_dims: Some(vec![all_ones + 1]),
                };
                let mut encoded = vec![7];
                assert!(message.encode_into_with_size(&mut encoded, width).is_err());
                assert_eq!(encoded, vec![7]);
                message.max_dims = None;
                message.dims = vec![all_ones + 1];
                assert!(message.encode_into_with_size(&mut encoded, width).is_err());
            }
        }
    }

    #[test]
    fn encode_rejects_invalid_dataspaces() {
        let simple_rank_zero = DataspaceMessage {
            version: 2,
            space_type: DataspaceType::Simple,
            ndims: 0,
            dims: Vec::new(),
            max_dims: None,
        };
        assert!(simple_rank_zero.encode().is_err());

        let null_v1 = DataspaceMessage {
            version: 1,
            space_type: DataspaceType::Null,
            ndims: 0,
            dims: Vec::new(),
            max_dims: None,
        };
        assert!(null_v1.encode().is_err());

        let dim_exceeds_max = DataspaceMessage {
            version: 2,
            space_type: DataspaceType::Simple,
            ndims: 1,
            dims: vec![11],
            max_dims: Some(vec![10]),
        };
        assert!(dim_exceeds_max.encode().is_err());
    }
}
