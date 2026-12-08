use crate::error::{Error, Result};

pub(crate) const DONT_FILTER_PARTIAL_BOUND_CHUNKS: u8 = 0x01;

/// Whether the layout stores this chunk without filters because it crosses
/// the current dataset boundary. The stored per-chunk mask is independent.
pub(crate) fn chunk_skips_filters(
    flags: Option<u8>,
    dataset_dims: &[u64],
    chunk_dims: &[u64],
    coords: &[u64],
) -> bool {
    flags.unwrap_or(0) & DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0
        && dataset_dims
            .iter()
            .zip(chunk_dims)
            .zip(coords)
            .any(|((&extent, &chunk), &offset)| chunk > extent.saturating_sub(offset))
}

/// Maps logical chunk coordinates to fixed-array, extensible-array, or
/// implicit storage slots. The grid comes from the dataspace maximum extent.
pub(crate) struct ChunkGrid {
    axes: Vec<ChunkAxis>,
}

struct ChunkAxis {
    logical_axis: usize,
    chunk_size: u64,
    count: Option<u64>,
}

impl ChunkGrid {
    pub(crate) fn new(max_dims: &[u64], chunk_dims: &[u64]) -> Result<Self> {
        if max_dims.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(
                "dataset rank does not match chunk rank".into(),
            ));
        }

        let mut axes = Vec::with_capacity(chunk_dims.len());
        let mut unlimited_axis = None;
        for (logical_axis, (&max_dim, &chunk_size)) in max_dims.iter().zip(chunk_dims).enumerate() {
            if chunk_size == 0 {
                return Err(Error::InvalidFormat("zero chunk dimension".into()));
            }
            let count = if max_dim == u64::MAX {
                if unlimited_axis.replace(logical_axis).is_some() {
                    return Err(Error::InvalidFormat(
                        "linear chunk grid has more than one unlimited dimension".into(),
                    ));
                }
                None
            } else {
                Some(max_dim.div_ceil(chunk_size))
            };
            axes.push(ChunkAxis {
                logical_axis,
                chunk_size,
                count,
            });
        }

        // Extensible arrays move the unlimited axis to the slowest-changing
        // position and preserve the relative order of the finite axes.
        if let Some(axis) = unlimited_axis {
            axes[..=axis].rotate_right(1);
        }
        Ok(Self { axes })
    }

    pub(crate) fn index(&self, coords: &[u64]) -> Result<usize> {
        if coords.len() != self.axes.len() {
            return Err(Error::InvalidFormat(
                "chunk coordinate rank does not match chunk grid rank".into(),
            ));
        }

        let mut index = 0u64;
        for axis in &self.axes {
            let scaled = coords[axis.logical_axis] / axis.chunk_size;
            if let Some(count) = axis.count {
                if scaled >= count {
                    return Err(Error::InvalidFormat(
                        "chunk coordinate exceeds maximum chunk grid".into(),
                    ));
                }
                index = index
                    .checked_mul(count)
                    .and_then(|offset| offset.checked_add(scaled))
                    .ok_or_else(|| Error::InvalidFormat("chunk index overflow".into()))?;
            } else {
                index = scaled;
            }
        }
        usize::try_from(index).map_err(|_| Error::InvalidFormat("chunk index exceeds usize".into()))
    }

    pub(crate) fn coords_into(&self, index: usize, coords: &mut Vec<u64>) -> Result<()> {
        let mut remaining = u64::try_from(index)
            .map_err(|_| Error::InvalidFormat("chunk index exceeds u64".into()))?;
        coords.resize(self.axes.len(), 0);

        for axis in self.axes.iter().rev() {
            let scaled = match axis.count {
                Some(0) => {
                    return Err(Error::InvalidFormat("chunk grid dimension is zero".into()));
                }
                Some(count) => {
                    let scaled = remaining % count;
                    remaining /= count;
                    scaled
                }
                None => std::mem::take(&mut remaining),
            };
            coords[axis.logical_axis] = scaled
                .checked_mul(axis.chunk_size)
                .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
        }
        if remaining != 0 {
            return Err(Error::InvalidFormat(
                "chunk index exceeds maximum chunk grid".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::ChunkGrid;

    #[test]
    fn finite_grid_uses_maximum_extent_for_slot_strides() {
        let grid = ChunkGrid::new(&[4, 7], &[2, 2]).unwrap();
        assert_eq!(grid.index(&[2, 0]).unwrap(), 4);
        let mut coords = Vec::new();
        grid.coords_into(4, &mut coords).unwrap();
        assert_eq!(coords, [2, 0]);
        assert!(grid.coords_into(8, &mut coords).is_err());
    }

    #[test]
    fn extensible_grid_moves_unlimited_axis_ahead_of_both_finite_axes() {
        let grid = ChunkGrid::new(&[6, 8, u64::MAX], &[2, 2, 3]).unwrap();
        assert_eq!(grid.index(&[2, 4, 6]).unwrap(), 30);
        let mut coords = Vec::new();
        grid.coords_into(30, &mut coords).unwrap();
        assert_eq!(coords, [2, 4, 6]);
    }
}
