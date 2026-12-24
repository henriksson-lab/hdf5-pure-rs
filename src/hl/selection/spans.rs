//! Span-tree representation of irregular hyperslab selections.
//!
//! This mirrors libhdf5's `H5S_hyper_span_info_t` / `H5S_hyper_span_t`
//! (H5Shyper.c): each dimension is a sorted list of disjoint, non-adjacent
//! inclusive coordinate spans, and every span of a non-final dimension points
//! at the span list of the next dimension. Identical lower-dimension lists are
//! shared, so memory follows the number of distinct runs rather than the
//! number of selected elements.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use crate::{Error, Result};

/// Set operation applied by [`HyperslabSpans::combine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SpanOp {
    Or,
    And,
    Xor,
    AndNot,
}

impl SpanOp {
    fn apply(self, in_a: bool, in_b: bool) -> bool {
        match self {
            SpanOp::Or => in_a || in_b,
            SpanOp::And => in_a && in_b,
            SpanOp::Xor => in_a != in_b,
            SpanOp::AndNot => in_a && !in_b,
        }
    }
}

/// Irregular hyperslab selection stored as a span tree.
///
/// Selected coordinates are visited in row-major order. Two values compare
/// equal exactly when they select the same coordinates: span lists are kept
/// canonical (adjacent spans with equal lower dimensions are merged).
#[derive(Clone, PartialEq, Eq)]
pub struct HyperslabSpans {
    rank: usize,
    root: Option<Arc<SpanNode>>,
}

#[derive(PartialEq, Eq)]
struct SpanNode {
    spans: Vec<Span>,
    /// Element count before each span, for random access.
    starts: Vec<u64>,
    nelem: u64,
    nblocks: u64,
}

#[derive(Clone, PartialEq, Eq)]
struct Span {
    low: u64,
    /// Inclusive upper coordinate.
    high: u64,
    /// Span list of the next dimension; `None` in the last dimension.
    down: Option<Arc<SpanNode>>,
}

impl fmt::Debug for HyperslabSpans {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HyperslabSpans")
            .field("rank", &self.rank)
            .field("nelem", &self.nelem())
            .field("nblocks", &self.nblocks())
            .finish()
    }
}

fn overflow(context: &str) -> Error {
    Error::InvalidFormat(format!("hyperslab span {context} overflow"))
}

fn span_width(span: &Span) -> Result<u64> {
    (span.high - span.low)
        .checked_add(1)
        .ok_or_else(|| overflow("width"))
}

fn make_node(spans: Vec<Span>) -> Result<Option<Arc<SpanNode>>> {
    if spans.is_empty() {
        return Ok(None);
    }
    let mut starts = Vec::with_capacity(spans.len());
    let mut nelem = 0u64;
    let mut nblocks = 0u64;
    for span in &spans {
        starts.push(nelem);
        let (child_elems, child_blocks) = span
            .down
            .as_ref()
            .map_or((1, 1), |down| (down.nelem, down.nblocks));
        let elems = span_width(span)?
            .checked_mul(child_elems)
            .ok_or_else(|| overflow("element count"))?;
        nelem = nelem
            .checked_add(elems)
            .ok_or_else(|| overflow("element count"))?;
        nblocks = nblocks.saturating_add(child_blocks);
    }
    Ok(Some(Arc::new(SpanNode {
        spans,
        starts,
        nelem,
        nblocks,
    })))
}

fn same_down(a: &Option<Arc<SpanNode>>, b: &Option<Arc<SpanNode>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
        _ => false,
    }
}

/// Append a span, merging it into the previous one when they touch and
/// select the same lower-dimension coordinates.
fn push_span(spans: &mut Vec<Span>, low: u64, high: u64, down: Option<Arc<SpanNode>>) {
    if let Some(last) = spans.last_mut() {
        if last.high.checked_add(1) == Some(low) && same_down(&last.down, &down) {
            last.high = high;
            return;
        }
    }
    spans.push(Span { low, high, down });
}

fn node_key(node: Option<&Arc<SpanNode>>) -> usize {
    node.map_or(0, |node| Arc::as_ptr(node) as usize)
}

struct Combiner {
    op: SpanOp,
    memo: HashMap<(usize, usize), Option<Arc<SpanNode>>>,
}

impl Combiner {
    fn combine(
        &mut self,
        a: Option<&Arc<SpanNode>>,
        b: Option<&Arc<SpanNode>>,
    ) -> Result<Option<Arc<SpanNode>>> {
        match (a, b) {
            (None, None) => return Ok(None),
            (Some(a), None) => {
                return Ok(self.op.apply(true, false).then(|| a.clone()));
            }
            (None, Some(b)) => {
                return Ok(self.op.apply(false, true).then(|| b.clone()));
            }
            (Some(a), Some(b)) if Arc::ptr_eq(a, b) => {
                return Ok(self.op.apply(true, true).then(|| a.clone()));
            }
            _ => {}
        }
        let key = (node_key(a), node_key(b));
        if let Some(result) = self.memo.get(&key) {
            return Ok(result.clone());
        }
        let result = self.sweep(a.unwrap(), b.unwrap())?;
        self.memo.insert(key, result.clone());
        Ok(result)
    }

    /// Walk both span lists of one dimension in coordinate order, splitting
    /// them into segments covered by a constant pair of input spans.
    fn sweep(&mut self, a: &SpanNode, b: &SpanNode) -> Result<Option<Arc<SpanNode>>> {
        let leaf = a.spans[0].down.is_none();
        let mut out = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        let mut pos = 0u64;
        while i < a.spans.len() || j < b.spans.len() {
            let a_span = a.spans.get(i);
            let b_span = b.spans.get(j);
            let a_low = a_span.map(|span| span.low.max(pos));
            let b_low = b_span.map(|span| span.low.max(pos));
            let start = match (a_low, b_low) {
                (Some(x), Some(y)) => x.min(y),
                (Some(x), None) => x,
                (None, Some(y)) => y,
                (None, None) => break,
            };
            let a_active = a_low == Some(start);
            let b_active = b_low == Some(start);
            let mut end = u64::MAX;
            for (span, active) in [(a_span, a_active), (b_span, b_active)] {
                if let Some(span) = span {
                    end = end.min(if active { span.high } else { span.low - 1 });
                }
            }
            let down = if leaf {
                None
            } else {
                self.combine(
                    a_span.filter(|_| a_active).and_then(|s| s.down.as_ref()),
                    b_span.filter(|_| b_active).and_then(|s| s.down.as_ref()),
                )?
            };
            let present = if leaf {
                self.op.apply(a_active, b_active)
            } else {
                down.is_some()
            };
            if present {
                push_span(&mut out, start, end, down);
            }
            if a_active && a_span.is_some_and(|span| span.high == end) {
                i += 1;
            }
            if b_active && b_span.is_some_and(|span| span.high == end) {
                j += 1;
            }
            match end.checked_add(1) {
                Some(next) => pos = next,
                None => break,
            }
        }
        make_node(out)
    }
}

impl HyperslabSpans {
    /// Build the span tree of a regular selection given per-dimension
    /// `(start, stride, count, block)` with non-overlapping blocks.
    pub(super) fn from_regular(dims: &[(u64, u64, u64, u64)]) -> Result<Self> {
        let rank = dims.len();
        if dims
            .iter()
            .any(|&(_, _, count, block)| count == 0 || block == 0)
        {
            return Ok(Self { rank, root: None });
        }
        let mut down: Option<Arc<SpanNode>> = None;
        for &(start, stride, count, block) in dims.iter().rev() {
            let last_start = (count - 1)
                .checked_mul(stride)
                .and_then(|offset| start.checked_add(offset))
                .ok_or_else(|| overflow("coordinate"))?;
            let last_end = last_start
                .checked_add(block - 1)
                .ok_or_else(|| overflow("coordinate"))?;
            let mut spans = Vec::new();
            if count == 1 || stride == block {
                spans.push(Span {
                    low: start,
                    high: last_end,
                    down: down.clone(),
                });
            } else {
                spans
                    .try_reserve_exact(usize::try_from(count).map_err(|_| overflow("count"))?)
                    .map_err(|err| {
                        Error::InvalidFormat(format!("hyperslab span allocation failed: {err}"))
                    })?;
                for index in 0..count {
                    let low = start + index * stride;
                    spans.push(Span {
                        low,
                        high: low + (block - 1),
                        down: down.clone(),
                    });
                }
            }
            down = make_node(spans)?;
        }
        Ok(Self { rank, root: down })
    }

    /// Combine two span trees of the same rank with a set operation.
    pub(super) fn combine(&self, other: &Self, op: SpanOp) -> Result<Self> {
        if self.rank != other.rank {
            return Err(Error::InvalidFormat(format!(
                "hyperslab span ranks {} and {} differ",
                self.rank, other.rank
            )));
        }
        let mut combiner = Combiner {
            op,
            memo: HashMap::new(),
        };
        let root = combiner.combine(self.root.as_ref(), other.root.as_ref())?;
        Ok(Self {
            rank: self.rank,
            root,
        })
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Return true if no coordinate is selected.
    pub fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    /// Number of selected elements.
    pub fn nelem(&self) -> u64 {
        self.root.as_ref().map_or(0, |root| root.nelem)
    }

    /// Number of blocks in the HDF5 block-list view of this selection.
    pub fn nblocks(&self) -> u64 {
        self.root.as_ref().map_or(0, |root| root.nblocks)
    }

    /// Visit every selected coordinate in row-major order.
    pub fn visit_points<F>(&self, callback: &mut F) -> Result<()>
    where
        F: FnMut(&[u64]) -> Result<()>,
    {
        let Some(root) = &self.root else {
            return Ok(());
        };
        let mut coords = vec![0u64; self.rank];
        visit_node_points(root, 0, &mut coords, callback)
    }

    /// Visit every block as inclusive `start`/`end` corners, in row-major
    /// order of the block starts.
    pub fn visit_blocks<F>(&self, callback: &mut F) -> Result<()>
    where
        F: FnMut(&[u64], &[u64]) -> Result<()>,
    {
        let Some(root) = &self.root else {
            return Ok(());
        };
        let mut start = vec![0u64; self.rank];
        let mut end = vec![0u64; self.rank];
        visit_node_blocks(root, 0, &mut start, &mut end, callback)
    }

    /// Write the coordinate of the `index`th selected element (row-major).
    pub(super) fn coordinate_at(&self, mut index: u64, out: &mut Vec<u64>) -> Result<()> {
        out.clear();
        let mut node = self.root.as_ref();
        while let Some(current) = node {
            if index >= current.nelem {
                return Err(Error::InvalidFormat(
                    "hyperslab span index out of range".into(),
                ));
            }
            let span_index = current.starts.partition_point(|&start| start <= index) - 1;
            let span = &current.spans[span_index];
            let child_elems = span.down.as_ref().map_or(1, |down| down.nelem);
            let offset = index - current.starts[span_index];
            out.push(span.low + offset / child_elems);
            index = offset % child_elems;
            node = span.down.as_ref();
        }
        Ok(())
    }

    /// Inclusive per-dimension bounds, or `None` when empty.
    pub fn bounds(&self) -> Option<(Vec<u64>, Vec<u64>)> {
        let root = self.root.as_ref()?;
        let mut start = vec![u64::MAX; self.rank];
        let mut end = vec![0u64; self.rank];
        let mut seen = HashSet::new();
        node_bounds(root, 0, &mut start, &mut end, &mut seen);
        Some((start, end))
    }

    /// Return true if `coord` is selected.
    pub fn contains(&self, coord: &[u64]) -> bool {
        if coord.len() != self.rank {
            return false;
        }
        let mut node = self.root.as_ref();
        for &value in coord {
            let Some(current) = node else {
                return false;
            };
            let index = current.spans.partition_point(|span| span.high < value);
            match current.spans.get(index) {
                Some(span) if span.low <= value => node = span.down.as_ref(),
                _ => return false,
            }
        }
        true
    }

    /// Translate every coordinate with `map(dim, coord)`, which must be
    /// strictly increasing in `coord` for each dimension.
    pub(super) fn map_coords(&self, map: &impl Fn(usize, u64) -> Result<u64>) -> Result<Self> {
        let root = match &self.root {
            Some(root) => {
                let mut memo = HashMap::new();
                Some(map_node(root, 0, map, &mut memo)?)
            }
            None => None,
        };
        Ok(Self {
            rank: self.rank,
            root,
        })
    }

    /// Serialize as rank followed by a pre-order span listing.
    pub(super) fn serialize_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.rank as u64).to_le_bytes());
        match &self.root {
            Some(root) => serialize_node(root, out),
            None => out.extend_from_slice(&0u64.to_le_bytes()),
        }
    }

    /// Serialized payload length in bytes.
    pub(super) fn serial_size(&self) -> Result<usize> {
        let mut memo = HashMap::new();
        let words = match &self.root {
            Some(root) => node_serial_words(root, &mut memo)?,
            None => 1,
        };
        words
            .checked_add(1)
            .and_then(|words| words.checked_mul(8))
            .ok_or_else(|| overflow("serialization size"))
    }

    /// Decode a payload written by [`Self::serialize_into`].
    pub(super) fn deserialize(bytes: &[u8]) -> Result<Self> {
        let mut offset = 0usize;
        let rank = read_word(bytes, &mut offset)?;
        let rank = usize::try_from(rank).map_err(|_| overflow("rank"))?;
        if rank == 0 {
            return Err(Error::InvalidFormat(
                "hyperslab span serialization has zero rank".into(),
            ));
        }
        let root = deserialize_node(bytes, &mut offset, rank)?;
        if offset != bytes.len() {
            return Err(Error::InvalidFormat(
                "hyperslab span serialization has trailing bytes".into(),
            ));
        }
        Ok(Self { rank, root })
    }
}

fn visit_node_points<F>(
    node: &SpanNode,
    dim: usize,
    coords: &mut [u64],
    callback: &mut F,
) -> Result<()>
where
    F: FnMut(&[u64]) -> Result<()>,
{
    for span in &node.spans {
        for coord in span.low..=span.high {
            coords[dim] = coord;
            match &span.down {
                Some(down) => visit_node_points(down, dim + 1, coords, callback)?,
                None => callback(coords)?,
            }
        }
    }
    Ok(())
}

fn visit_node_blocks<F>(
    node: &SpanNode,
    dim: usize,
    start: &mut [u64],
    end: &mut [u64],
    callback: &mut F,
) -> Result<()>
where
    F: FnMut(&[u64], &[u64]) -> Result<()>,
{
    for span in &node.spans {
        start[dim] = span.low;
        end[dim] = span.high;
        match &span.down {
            Some(down) => visit_node_blocks(down, dim + 1, start, end, callback)?,
            None => callback(start, end)?,
        }
    }
    Ok(())
}

fn node_bounds(
    node: &Arc<SpanNode>,
    dim: usize,
    start: &mut [u64],
    end: &mut [u64],
    seen: &mut HashSet<usize>,
) {
    if !seen.insert(Arc::as_ptr(node) as usize) {
        return;
    }
    start[dim] = start[dim].min(node.spans[0].low);
    end[dim] = end[dim].max(node.spans[node.spans.len() - 1].high);
    for span in &node.spans {
        if let Some(down) = &span.down {
            node_bounds(down, dim + 1, start, end, seen);
        }
    }
}

fn map_node(
    node: &Arc<SpanNode>,
    dim: usize,
    map: &impl Fn(usize, u64) -> Result<u64>,
    memo: &mut HashMap<usize, Arc<SpanNode>>,
) -> Result<Arc<SpanNode>> {
    let key = Arc::as_ptr(node) as usize;
    if let Some(mapped) = memo.get(&key) {
        return Ok(mapped.clone());
    }
    let mut spans = Vec::with_capacity(node.spans.len());
    for span in &node.spans {
        let down = match &span.down {
            Some(down) => Some(map_node(down, dim + 1, map, memo)?),
            None => None,
        };
        spans.push(Span {
            low: map(dim, span.low)?,
            high: map(dim, span.high)?,
            down,
        });
    }
    let mapped = make_node(spans)?.expect("mapped span list is non-empty");
    memo.insert(key, mapped.clone());
    Ok(mapped)
}

fn serialize_node(node: &SpanNode, out: &mut Vec<u8>) {
    out.extend_from_slice(&(node.spans.len() as u64).to_le_bytes());
    for span in &node.spans {
        out.extend_from_slice(&span.low.to_le_bytes());
        out.extend_from_slice(&span.high.to_le_bytes());
        if let Some(down) = &span.down {
            serialize_node(down, out);
        }
    }
}

fn node_serial_words(node: &Arc<SpanNode>, memo: &mut HashMap<usize, usize>) -> Result<usize> {
    let key = Arc::as_ptr(node) as usize;
    if let Some(&words) = memo.get(&key) {
        return Ok(words);
    }
    let mut words = 1usize;
    for span in &node.spans {
        let child = match &span.down {
            Some(down) => node_serial_words(down, memo)?,
            None => 0,
        };
        words = words
            .checked_add(2)
            .and_then(|words| words.checked_add(child))
            .ok_or_else(|| overflow("serialization size"))?;
    }
    memo.insert(key, words);
    Ok(words)
}

fn read_word(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::InvalidFormat("hyperslab span serialization is truncated".into()))?;
    let value = u64::from_le_bytes(bytes[*offset..end].try_into().unwrap());
    *offset = end;
    Ok(value)
}

fn deserialize_node(
    bytes: &[u8],
    offset: &mut usize,
    remaining_rank: usize,
) -> Result<Option<Arc<SpanNode>>> {
    let count = read_word(bytes, offset)?;
    let available = (bytes.len() - *offset) / 16;
    if count > available as u64 {
        return Err(Error::InvalidFormat(
            "hyperslab span serialization is truncated".into(),
        ));
    }
    let mut spans = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let low = read_word(bytes, offset)?;
        let high = read_word(bytes, offset)?;
        if high < low || spans.last().is_some_and(|last: &Span| low <= last.high) {
            return Err(Error::InvalidFormat(
                "hyperslab span serialization has unordered spans".into(),
            ));
        }
        let down = if remaining_rank > 1 {
            let down = deserialize_node(bytes, offset, remaining_rank - 1)?;
            if down.is_none() {
                return Err(Error::InvalidFormat(
                    "hyperslab span serialization has an empty span list".into(),
                ));
            }
            down
        } else {
            None
        };
        push_span(&mut spans, low, high, down);
    }
    make_node(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(spans: &HyperslabSpans) -> Vec<Vec<u64>> {
        let mut out = Vec::new();
        spans
            .visit_points(&mut |point| {
                out.push(point.to_vec());
                Ok(())
            })
            .unwrap();
        out
    }

    #[test]
    fn combine_matches_point_sets_and_stays_canonical() {
        let a = HyperslabSpans::from_regular(&[(0, 2, 3, 1), (1, 3, 3, 2)]).unwrap();
        let b = HyperslabSpans::from_regular(&[(1, 1, 1, 4), (0, 1, 1, 6)]).unwrap();
        let pa = points(&a);
        let pb = points(&b);
        for op in [SpanOp::Or, SpanOp::And, SpanOp::Xor, SpanOp::AndNot] {
            let combined = a.combine(&b, op).unwrap();
            let mut expected = Vec::new();
            for r in 0..6u64 {
                for c in 0..10u64 {
                    let p = vec![r, c];
                    if op.apply(pa.contains(&p), pb.contains(&p)) {
                        expected.push(p);
                    }
                }
            }
            assert_eq!(points(&combined), expected, "{op:?}");
            assert_eq!(combined.nelem(), expected.len() as u64);
            for (index, point) in expected.iter().enumerate() {
                let mut coord = Vec::new();
                combined.coordinate_at(index as u64, &mut coord).unwrap();
                assert_eq!(&coord, point);
                assert!(combined.contains(point));
            }
            let mut bytes = Vec::new();
            combined.serialize_into(&mut bytes);
            assert_eq!(bytes.len(), combined.serial_size().unwrap());
            assert_eq!(HyperslabSpans::deserialize(&bytes).unwrap(), combined);
        }
        // Union back with the difference gives the original canonical tree.
        let or = a.combine(&b, SpanOp::Or).unwrap();
        let rebuilt = a
            .combine(&b, SpanOp::AndNot)
            .unwrap()
            .combine(&b, SpanOp::Or)
            .unwrap();
        assert_eq!(rebuilt, or);
    }
}
