//! Requested coordinates of a virtual dataset read and their intersection
//! with the virtual selections of the dataset's mappings.
//!
//! A request is decoded once per read. Regular requests stay a Cartesian
//! product of per-axis coordinates so each mapping is intersected axis by
//! axis; explicit point requests are kept in one flat coordinate buffer with
//! a sorted index for lookups.

use std::ops::Range;

use crate::error::{Error, Result};
use crate::hl::selection::{HyperslabDim, Selection, SliceInfo};

use super::usize_from_u64;

type RequestPointVisitor<'a> = dyn FnMut(&[u64]) -> Result<()> + 'a;

fn ordinal_overflow() -> Error {
    Error::InvalidFormat("virtual selection ordinal overflow".into())
}

fn request_size_mismatch() -> Error {
    Error::InvalidFormat("virtual dataset source and destination selections differ in size".into())
}

/// One axis of a regular selection: a Cartesian factor made of clipped,
/// non-overlapping blocks.
pub(super) struct VirtualSelectionAxis {
    pub(super) start: u64,
    pub(super) stride: u64,
    pub(super) block: u64,
    pub(super) len: u64,
}

impl VirtualSelectionAxis {
    pub(super) fn index(&self, coord: u64) -> Option<u64> {
        let relative = coord.checked_sub(self.start)?;
        let index = if self.len <= self.block {
            relative
        } else {
            let within = relative % self.stride;
            if within >= self.block {
                return None;
            }
            relative / self.stride * self.block + within
        };
        (index < self.len).then_some(index)
    }

    pub(super) fn coordinate(&self, index: u64) -> u64 {
        self.start + (index / self.block) * self.stride + index % self.block
    }

    /// Smallest selection index whose coordinate is at least `coord`.
    fn first_index_at_or_after(&self, coord: u64) -> u64 {
        let Some(relative) = coord.checked_sub(self.start) else {
            return 0;
        };
        let index = if self.len <= self.block {
            relative
        } else {
            let within = relative % self.stride;
            (relative / self.stride)
                .saturating_mul(self.block)
                .saturating_add(within.min(self.block))
        };
        index.min(self.len)
    }

    /// Selection indexes whose coordinates lie in `[first, last]`.
    fn index_range(&self, first: u64, last: u64) -> Range<u64> {
        let start = self.first_index_at_or_after(first);
        let end = last
            .checked_add(1)
            .map_or(self.len, |next| self.first_index_at_or_after(next));
        start..end.max(start)
    }

    /// One past the largest selected coordinate; `None` for an empty axis.
    fn end(&self) -> Option<u64> {
        (self.len != 0).then(|| self.coordinate(self.len - 1) + 1)
    }
}

/// Coordinates requested from a virtual dataset, in output order.
pub(super) enum VirtualRequest {
    /// Cartesian product of strictly increasing per-axis coordinates,
    /// enumerated in row-major order.
    Product(Vec<Vec<u64>>),
    /// Explicit coordinates.
    Points(VirtualRequestedPoints),
}

pub(super) struct VirtualRequestedPoints {
    rank: usize,
    /// `rank` coordinates per requested point.
    coords: Vec<u64>,
    /// Output positions of the points of rank `rank`, sorted by coordinates.
    /// The sort is stable, so duplicate points keep their output order.
    sorted: Vec<usize>,
    /// Inclusive bounding box of the sorted points.
    bounds: Option<(Vec<u64>, Vec<u64>)>,
}

impl VirtualRequestedPoints {
    /// Collect `count` visited points of rank `rank`. Points of another rank
    /// keep their output position but never match a mapping.
    pub(super) fn collect(
        rank: usize,
        count: usize,
        visit_points: impl FnOnce(&mut RequestPointVisitor<'_>) -> Result<()>,
    ) -> Result<Self> {
        let mut coords = Vec::new();
        coords
            .try_reserve_exact(count.checked_mul(rank).ok_or_else(request_size_mismatch)?)
            .map_err(|err| {
                Error::InvalidFormat(format!("virtual request allocation failed: {err}"))
            })?;
        let mut sorted = Vec::with_capacity(count);
        let mut dest = 0usize;
        visit_points(&mut |point| {
            if dest == count {
                return Err(request_size_mismatch());
            }
            if point.len() == rank {
                coords.extend_from_slice(point);
                sorted.push(dest);
            } else {
                coords.resize(coords.len() + rank, 0);
            }
            dest += 1;
            Ok(())
        })?;
        if dest != count {
            return Err(request_size_mismatch());
        }
        let mut points = Self {
            rank,
            coords,
            sorted,
            bounds: None,
        };
        let mut sorted = std::mem::take(&mut points.sorted);
        sorted.sort_by(|&a, &b| points.point(a).cmp(points.point(b)));
        points.sorted = sorted;
        points.bounds = points.compute_bounds();
        Ok(points)
    }

    fn point(&self, dest: usize) -> &[u64] {
        &self.coords[dest * self.rank..(dest + 1) * self.rank]
    }

    fn compute_bounds(&self) -> Option<(Vec<u64>, Vec<u64>)> {
        let (&first, rest) = self.sorted.split_first()?;
        let mut low = self.point(first).to_vec();
        let mut high = low.clone();
        for &dest in rest {
            for ((low, high), &coord) in low.iter_mut().zip(&mut high).zip(self.point(dest)) {
                *low = (*low).min(coord);
                *high = (*high).max(coord);
            }
        }
        Some((low, high))
    }

    /// Output positions of every requested copy of `point`.
    fn positions_of(&self, point: &[u64]) -> &[usize] {
        let low = self
            .sorted
            .partition_point(|&dest| self.point(dest) < point);
        let len = self.sorted[low..].partition_point(|&dest| self.point(dest) == point);
        &self.sorted[low..low + len]
    }

    /// Output positions of points whose first coordinate is in `range`.
    fn first_axis_positions(&self, range: Range<u64>) -> &[usize] {
        if self.rank == 0 {
            return &self.sorted;
        }
        let low = self
            .sorted
            .partition_point(|&dest| self.point(dest)[0] < range.start);
        let high = self
            .sorted
            .partition_point(|&dest| self.point(dest)[0] < range.end);
        &self.sorted[low..high.max(low)]
    }
}

impl VirtualRequest {
    /// Decode a public selection over `shape` that selects `count` elements.
    pub(super) fn from_selection(
        selection: &Selection,
        shape: &[u64],
        count: usize,
    ) -> Result<Self> {
        if let Some(axes) = Self::selection_axes(selection, shape) {
            if Self::product_len(&axes) == Some(count) {
                return Ok(Self::Product(axes));
            }
        }
        Ok(Self::Points(VirtualRequestedPoints::collect(
            shape.len(),
            count,
            |visit| selection.visit_points(shape, visit),
        )?))
    }

    /// Request every element of `shape`, which holds `count` elements.
    pub(super) fn all(shape: &[u64], count: usize) -> Result<Self> {
        let axes = shape.iter().map(|&extent| (0..extent).collect()).collect();
        Self::product(axes, count)
    }

    /// Request the first element of a dataset of rank `rank`.
    pub(super) fn first(rank: usize) -> Self {
        Self::Product(vec![vec![0]; rank])
    }

    fn product(axes: Vec<Vec<u64>>, count: usize) -> Result<Self> {
        if Self::product_len(&axes) == Some(count) {
            return Ok(Self::Product(axes));
        }
        if count == 0 {
            // A null dataspace selects nothing whatever its stored dims are.
            return Ok(Self::Points(VirtualRequestedPoints::collect(
                axes.len(),
                0,
                |_| Ok(()),
            )?));
        }
        Err(request_size_mismatch())
    }

    fn product_len(axes: &[Vec<u64>]) -> Option<usize> {
        axes.iter()
            .try_fold(1usize, |total, axis| total.checked_mul(axis.len()))
    }

    /// Per-axis coordinates of a selection that is a Cartesian product of
    /// strictly increasing coordinates. Other selections return `None` and are
    /// visited point by point, which also reports their errors.
    fn selection_axes(selection: &Selection, shape: &[u64]) -> Option<Vec<Vec<u64>>> {
        match selection {
            Selection::All => Some(shape.iter().map(|&extent| (0..extent).collect()).collect()),
            Selection::Slice(slices) if slices.len() == shape.len() => {
                slices.iter().map(Self::slice_coords).collect()
            }
            Selection::Hyperslab(dims) if dims.len() == shape.len() => {
                dims.iter().map(Self::hyperslab_coords).collect()
            }
            _ => None,
        }
    }

    fn slice_coords(slice: &SliceInfo) -> Option<Vec<u64>> {
        if slice.step == 0 {
            return None;
        }
        let mut coords = Vec::with_capacity(usize_from_u64(slice.count(), "slice count").ok()?);
        let mut coord = slice.start;
        while coord < slice.end {
            coords.push(coord);
            coord = coord.checked_add(slice.step)?;
        }
        Some(coords)
    }

    fn hyperslab_coords(dim: &HyperslabDim) -> Option<Vec<u64>> {
        if dim.stride == 0 || (dim.count > 1 && dim.block > dim.stride) {
            return None;
        }
        let total = dim.count.checked_mul(dim.block)?;
        let mut coords = Vec::with_capacity(usize_from_u64(total, "hyperslab count").ok()?);
        for block in 0..dim.count {
            let start = dim.start.checked_add(block.checked_mul(dim.stride)?)?;
            for offset in 0..dim.block {
                coords.push(start.checked_add(offset)?);
            }
        }
        Some(coords)
    }

    /// Inclusive bounding box of the requested coordinates.
    fn bounds(&self) -> Option<(Vec<u64>, Vec<u64>)> {
        match self {
            Self::Product(axes) => axes
                .iter()
                .map(|axis| Some((*axis.first()?, *axis.last()?)))
                .collect::<Option<Vec<_>>>()
                .map(|bounds| bounds.into_iter().unzip()),
            Self::Points(points) => points.bounds.clone(),
        }
    }

    /// Whether the request may touch the half-open box `[low, high)`.
    pub(super) fn may_intersect(&self, low: &[u64], high: &[u64]) -> bool {
        let Some((first, last)) = self.bounds() else {
            return false;
        };
        first.len() != low.len()
            || first
                .iter()
                .zip(&last)
                .zip(low.iter().zip(high))
                .all(|((&first, &last), (&low, &high))| low <= last && first < high)
    }

    /// Append `(selection ordinal, output position)` for every requested
    /// coordinate inside a regular selection given by its per-axis factors.
    pub(super) fn match_regular(
        &self,
        axes: &[VirtualSelectionAxis],
        clip: Option<&[u64]>,
        matched: &mut Vec<(u64, usize)>,
    ) -> Result<()> {
        match self {
            Self::Product(request) => Self::match_regular_product(request, axes, clip, matched),
            Self::Points(points) => Self::match_regular_points(points, axes, clip, matched),
        }
    }

    fn match_regular_product(
        request: &[Vec<u64>],
        axes: &[VirtualSelectionAxis],
        clip: Option<&[u64]>,
        matched: &mut Vec<(u64, usize)>,
    ) -> Result<()> {
        if request.len() != axes.len() {
            return Ok(());
        }
        // Pairs of (request index, selection index) per axis.
        let mut pairs = Vec::with_capacity(axes.len());
        for (dim, (axis, coords)) in axes.iter().zip(request).enumerate() {
            let Some(mut end) = axis.end() else {
                return Ok(());
            };
            if let Some(clip) = clip {
                end = end.min(clip[dim]);
            }
            let low = coords.partition_point(|&coord| coord < axis.start);
            let high = coords.partition_point(|&coord| coord < end).max(low);
            let window = &coords[low..high];
            let (Some(&first), Some(&last)) = (window.first(), window.last()) else {
                return Ok(());
            };
            let indexes = axis.index_range(first, last);
            let mut axis_pairs = Vec::new();
            if u64::try_from(window.len()).is_ok_and(|len| len <= indexes.end - indexes.start) {
                for (offset, &coord) in window.iter().enumerate() {
                    if let Some(index) = axis.index(coord) {
                        axis_pairs.push((low + offset, index));
                    }
                }
            } else {
                for index in indexes {
                    if let Ok(offset) = window.binary_search(&axis.coordinate(index)) {
                        axis_pairs.push((low + offset, index));
                    }
                }
            }
            if axis_pairs.is_empty() {
                return Ok(());
            }
            pairs.push(axis_pairs);
        }

        let mut request_strides = vec![1usize; axes.len()];
        let mut selection_strides = vec![1u64; axes.len()];
        for dim in (1..axes.len()).rev() {
            request_strides[dim - 1] = request_strides[dim]
                .checked_mul(request[dim].len())
                .ok_or_else(request_size_mismatch)?;
            selection_strides[dim - 1] = selection_strides[dim]
                .checked_mul(axes[dim].len)
                .ok_or_else(ordinal_overflow)?;
        }
        let total = pairs.iter().map(Vec::len).product::<usize>();
        matched.reserve(total);
        let mut cursor = vec![0usize; pairs.len()];
        loop {
            let mut ordinal = 0u64;
            let mut dest = 0usize;
            for (dim, &at) in cursor.iter().enumerate() {
                let (request_index, index) = pairs[dim][at];
                ordinal = index
                    .checked_mul(selection_strides[dim])
                    .and_then(|offset| ordinal.checked_add(offset))
                    .ok_or_else(ordinal_overflow)?;
                dest += request_index * request_strides[dim];
            }
            matched.push((ordinal, dest));
            let mut dim = cursor.len();
            loop {
                if dim == 0 {
                    return Ok(());
                }
                dim -= 1;
                cursor[dim] += 1;
                if cursor[dim] < pairs[dim].len() {
                    break;
                }
                cursor[dim] = 0;
            }
        }
    }

    fn match_regular_points(
        points: &VirtualRequestedPoints,
        axes: &[VirtualSelectionAxis],
        clip: Option<&[u64]>,
        matched: &mut Vec<(u64, usize)>,
    ) -> Result<()> {
        if points.rank != axes.len() {
            return Ok(());
        }
        let Some((low, high)) = &points.bounds else {
            return Ok(());
        };
        let mut ends = Vec::with_capacity(axes.len());
        for (dim, axis) in axes.iter().enumerate() {
            let Some(mut end) = axis.end() else {
                return Ok(());
            };
            if let Some(clip) = clip {
                end = end.min(clip[dim]);
            }
            ends.push(end);
        }
        let candidates = match axes.first() {
            Some(axis) => points.first_axis_positions(axis.start..ends[0]),
            None => points.first_axis_positions(0..0),
        };
        if candidates.is_empty() {
            return Ok(());
        }
        // Enumerate the selection inside the request's bounding box instead
        // when that visits fewer coordinates than the candidate points.
        let ranges = axes
            .iter()
            .zip(low.iter().zip(high))
            .zip(&ends)
            .map(|((axis, (&low, &high)), &end)| {
                if low >= end {
                    0..0
                } else {
                    axis.index_range(low, high.min(end - 1))
                }
            })
            .collect::<Vec<_>>();
        let enumerated = ranges.iter().try_fold(1u64, |total, range| {
            total.checked_mul(range.end - range.start)
        });
        if enumerated.is_some_and(|total| total < candidates.len() as u64) {
            return Self::match_enumerated_points(points, axes, &ranges, matched);
        }
        for &dest in candidates {
            let point = points.point(dest);
            if point.iter().zip(&ends).any(|(&coord, &end)| coord >= end) {
                continue;
            }
            let mut ordinal = Some(0u64);
            for (axis, &coord) in axes.iter().zip(point) {
                let Some(index) = axis.index(coord) else {
                    ordinal = None;
                    break;
                };
                ordinal = Some(
                    ordinal
                        .and_then(|ordinal| ordinal.checked_mul(axis.len))
                        .and_then(|ordinal| ordinal.checked_add(index))
                        .ok_or_else(ordinal_overflow)?,
                );
            }
            if let Some(ordinal) = ordinal {
                matched.push((ordinal, dest));
            }
        }
        Ok(())
    }

    fn match_enumerated_points(
        points: &VirtualRequestedPoints,
        axes: &[VirtualSelectionAxis],
        ranges: &[Range<u64>],
        matched: &mut Vec<(u64, usize)>,
    ) -> Result<()> {
        if ranges.iter().any(|range| range.start >= range.end) {
            return Ok(());
        }
        let mut cursor = ranges.iter().map(|range| range.start).collect::<Vec<_>>();
        let mut point = vec![0u64; axes.len()];
        loop {
            let mut ordinal = 0u64;
            for ((axis, &index), coord) in axes.iter().zip(&cursor).zip(&mut point) {
                *coord = axis.coordinate(index);
                ordinal = ordinal
                    .checked_mul(axis.len)
                    .and_then(|ordinal| ordinal.checked_add(index))
                    .ok_or_else(ordinal_overflow)?;
            }
            matched.extend(
                points
                    .positions_of(&point)
                    .iter()
                    .map(|&dest| (ordinal, dest)),
            );
            let mut dim = cursor.len();
            loop {
                if dim == 0 {
                    return Ok(());
                }
                dim -= 1;
                cursor[dim] += 1;
                if cursor[dim] < ranges[dim].end {
                    break;
                }
                cursor[dim] = ranges[dim].start;
            }
        }
    }

    /// Append `(selection ordinal, output position)` pairs for a selection
    /// that is only available point by point, visited in selection order.
    pub(super) fn match_visited(
        &self,
        clip: Option<&[u64]>,
        visit_selection: impl FnOnce(&mut RequestPointVisitor<'_>) -> Result<()>,
        matched: &mut Vec<(u64, usize)>,
    ) -> Result<()> {
        let mut ordinal = 0u64;
        let mut request_strides = Vec::new();
        if let Self::Product(request) = self {
            request_strides = vec![1usize; request.len()];
            for dim in (1..request.len()).rev() {
                request_strides[dim - 1] = request_strides[dim]
                    .checked_mul(request[dim].len())
                    .ok_or_else(request_size_mismatch)?;
            }
        }
        visit_selection(&mut |point| {
            let current = ordinal;
            ordinal = ordinal.checked_add(1).ok_or_else(ordinal_overflow)?;
            if clip.is_some_and(|clip| {
                point.len() != clip.len() || point.iter().zip(clip).any(|(c, d)| c >= d)
            }) {
                return Ok(());
            }
            match self {
                Self::Product(request) => {
                    if point.len() != request.len() {
                        return Ok(());
                    }
                    let mut dest = 0usize;
                    for ((coords, &coord), &stride) in
                        request.iter().zip(point).zip(&request_strides)
                    {
                        let Ok(index) = coords.binary_search(&coord) else {
                            return Ok(());
                        };
                        dest += index * stride;
                    }
                    matched.push((current, dest));
                }
                Self::Points(points) => {
                    if point.len() == points.rank {
                        matched.extend(
                            points
                                .positions_of(point)
                                .iter()
                                .map(|&dest| (current, dest)),
                        );
                    }
                }
            }
            Ok(())
        })
    }
}
