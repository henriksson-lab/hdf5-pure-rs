//! Insertion into an existing v1 chunk B-tree, node by node, as libhdf5's
//! `H5B_insert` does: nodes split when full and the root grows to any
//! depth while staying at its address.
//!
//! The nodes a batch of insertions touches are decoded once and kept in
//! memory; each modified node is written back in place when the batch
//! finishes. Only nodes created by a split are appended to the file.

use std::collections::{BTreeSet, HashMap};
use std::io::{Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::io::reader::{is_undef_addr, UNDEF_ADDR};

use super::MutableFile;

/// libhdf5's default B-tree split ratios (`H5D_XFER_BTREE_SPLIT_RATIO_DEF`)
/// for left-most, middle and right-most nodes.
const BTREE_SPLIT_RATIOS: [f64; 3] = [0.1, 0.5, 0.9];

/// A native chunk B-tree key (`H5D_btree_key_t`). `scaled` holds one
/// scaled offset per dataset dimension plus the datatype dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkKey {
    nbytes: u32,
    filter_mask: u32,
    scaled: Vec<u64>,
}

/// A decoded v1 B-tree node: `keys` has one more entry than `children`
/// unless the node is empty.
#[derive(Debug, Clone)]
struct ChunkNode {
    level: u8,
    left: u64,
    right: u64,
    keys: Vec<ChunkKey>,
    children: Vec<u64>,
}

/// The chunk being inserted (the B-tree part of `H5D_chunk_ud_t`).
struct ChunkInsert {
    scaled: Vec<u64>,
    nbytes: u32,
    filter_mask: u32,
    addr: u64,
}

/// What an insertion did to a node (`H5B_ins_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Insertion {
    Noop,
    Change,
    Left,
    Right,
}

/// An open v1 chunk B-tree with the nodes read so far.
pub(super) struct BTreeV1ChunkEditor {
    root_addr: u64,
    /// Chunk dimensions followed by the datatype size (the layout dims).
    layout_dims: Vec<u64>,
    two_k: usize,
    node_size: usize,
    sizeof_addr: usize,
    nodes: HashMap<u64, ChunkNode>,
    dirty: BTreeSet<u64>,
}

impl MutableFile {
    /// Open the v1 chunk B-tree rooted at `root_addr` for insertion.
    pub(super) fn open_btree_v1_chunk_editor(
        &self,
        root_addr: u64,
        chunk_dims: &[u64],
        element_size: u32,
    ) -> Result<BTreeV1ChunkEditor> {
        let mut editor = self.new_btree_v1_chunk_editor(root_addr, chunk_dims, element_size)?;
        self.load_btree_v1_editor_node(&mut editor, root_addr, None)?;
        Ok(editor)
    }

    /// Start a v1 chunk B-tree whose empty root leaf is at `root_addr`
    /// (already allocated, written when the editor finishes).
    pub(super) fn create_btree_v1_chunk_editor(
        &self,
        root_addr: u64,
        chunk_dims: &[u64],
        element_size: u32,
    ) -> Result<BTreeV1ChunkEditor> {
        let mut editor = self.new_btree_v1_chunk_editor(root_addr, chunk_dims, element_size)?;
        editor.nodes.insert(
            root_addr,
            ChunkNode {
                level: 0,
                left: UNDEF_ADDR,
                right: UNDEF_ADDR,
                keys: Vec::new(),
                children: Vec::new(),
            },
        );
        editor.dirty.insert(root_addr);
        Ok(editor)
    }

    fn new_btree_v1_chunk_editor(
        &self,
        root_addr: u64,
        chunk_dims: &[u64],
        element_size: u32,
    ) -> Result<BTreeV1ChunkEditor> {
        if is_undef_addr(root_addr) {
            return Err(Error::InvalidFormat(
                "v1 chunk B-tree root address is undefined".into(),
            ));
        }
        let two_k = self.chunk_btree_node_capacity()?;
        let sizeof_addr = usize::from(self.superblock.sizeof_addr);
        let node_size = Self::chunk_btree_node_size(chunk_dims.len(), sizeof_addr, two_k)?;
        let mut layout_dims = chunk_dims.to_vec();
        layout_dims.push(u64::from(element_size));
        if layout_dims.contains(&0) {
            return Err(Error::InvalidFormat(
                "v1 chunk B-tree layout dimension is zero".into(),
            ));
        }
        Ok(BTreeV1ChunkEditor {
            root_addr,
            layout_dims,
            two_k,
            node_size,
            sizeof_addr,
            nodes: HashMap::new(),
            dirty: BTreeSet::new(),
        })
    }

    /// Insert or replace the chunk at `chunk_coords` (`H5B_insert` with the
    /// chunk B-tree class).
    pub(super) fn insert_btree_v1_chunk(
        &mut self,
        editor: &mut BTreeV1ChunkEditor,
        chunk_coords: &[u64],
        nbytes: u32,
        filter_mask: u32,
        chunk_addr: u64,
    ) -> Result<()> {
        let udata =
            Self::btree_v1_chunk_insert(editor, chunk_coords, nbytes, filter_mask, chunk_addr)?;
        let rank = editor.layout_dims.len();
        let mut lt_key = ChunkKey::zero(rank);
        let mut md_key = ChunkKey::zero(rank);
        let mut rt_key = ChunkKey::zero(rank);
        let mut lt_key_changed = false;
        let mut rt_key_changed = false;
        let root_addr = editor.root_addr;
        let (insertion, split_addr) = self.btree_v1_insert_helper(
            editor,
            root_addr,
            &mut lt_key,
            &mut lt_key_changed,
            &mut md_key,
            &udata,
            &mut rt_key,
            &mut rt_key_changed,
        )?;
        let split_addr = match (insertion, split_addr) {
            (Insertion::Noop, None) => return Ok(()),
            (Insertion::Right, Some(addr)) => addr,
            _ => {
                return Err(Error::InvalidFormat(
                    "v1 chunk B-tree root insertion returned an invalid operation".into(),
                ))
            }
        };

        // The root split: move the old root elsewhere and make a new root
        // at the old address, so the B-tree does not move.
        let mut old_root = editor
            .nodes
            .remove(&root_addr)
            .ok_or_else(|| Error::InvalidFormat("v1 chunk B-tree root is not loaded".into()))?;
        let split = editor.nodes.get(&split_addr).ok_or_else(|| {
            Error::InvalidFormat("split v1 chunk B-tree node is not loaded".into())
        })?;
        if !lt_key_changed {
            lt_key = old_root.keys[0].clone();
        }
        if !rt_key_changed {
            rt_key = split.keys[split.children.len()].clone();
        }
        let level = old_root
            .level
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("v1 chunk B-tree depth overflow".into()))?;
        let old_root_addr = self.allocate_btree_v1_editor_node(editor)?;
        old_root.left = UNDEF_ADDR;
        editor.nodes.insert(old_root_addr, old_root);
        editor.dirty.insert(old_root_addr);
        if let Some(split) = editor.nodes.get_mut(&split_addr) {
            split.left = old_root_addr;
        }
        editor.dirty.insert(split_addr);
        editor.nodes.insert(
            root_addr,
            ChunkNode {
                level,
                left: UNDEF_ADDR,
                right: UNDEF_ADDR,
                keys: vec![lt_key, md_key, rt_key],
                children: vec![old_root_addr, split_addr],
            },
        );
        editor.dirty.insert(root_addr);
        Ok(())
    }

    /// Write every node the editor changed or created back to the file.
    pub(super) fn finish_btree_v1_chunk_editor(
        &mut self,
        editor: BTreeV1ChunkEditor,
    ) -> Result<()> {
        let mut image = Vec::with_capacity(editor.node_size);
        for &addr in &editor.dirty {
            let node = editor.nodes.get(&addr).ok_or_else(|| {
                Error::InvalidFormat("dirty v1 chunk B-tree node is not loaded".into())
            })?;
            Self::encode_btree_v1_chunk_node_into(
                node,
                &editor.layout_dims,
                editor.node_size,
                editor.sizeof_addr,
                &mut image,
            )?;
            let physical = self.physical_addr(addr, "v1 chunk B-tree node")?;
            self.write_handle.seek(SeekFrom::Start(physical))?;
            self.write_handle.write_all(&image)?;
        }
        Ok(())
    }

    fn btree_v1_chunk_insert(
        editor: &BTreeV1ChunkEditor,
        chunk_coords: &[u64],
        nbytes: u32,
        filter_mask: u32,
        addr: u64,
    ) -> Result<ChunkInsert> {
        let data_rank = editor.layout_dims.len() - 1;
        if chunk_coords.len() != data_rank {
            return Err(Error::InvalidFormat(format!(
                "chunk coordinate rank {} does not match v1 chunk B-tree rank {data_rank}",
                chunk_coords.len()
            )));
        }
        let mut scaled = Vec::with_capacity(data_rank + 1);
        for (&coord, &dim) in chunk_coords.iter().zip(&editor.layout_dims) {
            if coord % dim != 0 {
                return Err(Error::InvalidFormat(format!(
                    "chunk coordinate {coord} is not aligned to chunk size {dim}"
                )));
            }
            scaled.push(coord / dim);
        }
        scaled.push(0);
        if nbytes == 0 || is_undef_addr(addr) {
            return Err(Error::InvalidFormat(
                "v1 chunk B-tree insertion needs an allocated chunk".into(),
            ));
        }
        Ok(ChunkInsert {
            scaled,
            nbytes,
            filter_mask,
            addr,
        })
    }

    /// `H5B__insert_helper`: insert into the subtree at `addr`, whose
    /// bounding keys in its parent are `lt_key` and `rt_key`. Returns the
    /// operation for the parent and, when this node split, the new right
    /// sibling, whose left key is left in `md_key`.
    #[allow(clippy::too_many_arguments)]
    fn btree_v1_insert_helper(
        &mut self,
        editor: &mut BTreeV1ChunkEditor,
        addr: u64,
        lt_key: &mut ChunkKey,
        lt_key_changed: &mut bool,
        md_key: &mut ChunkKey,
        udata: &ChunkInsert,
        rt_key: &mut ChunkKey,
        rt_key_changed: &mut bool,
    ) -> Result<(Insertion, Option<u64>)> {
        *lt_key_changed = false;
        *rt_key_changed = false;
        let mut node = editor
            .nodes
            .remove(&addr)
            .ok_or_else(|| Error::InvalidFormat("v1 chunk B-tree node is not loaded".into()))?;
        let result = self.btree_v1_insert_into_node(
            editor,
            addr,
            &mut node,
            lt_key,
            lt_key_changed,
            md_key,
            udata,
            rt_key,
            rt_key_changed,
        );
        editor.nodes.insert(addr, node);
        let (insertion, dirty, split_addr) = result?;
        if dirty {
            editor.dirty.insert(addr);
        }
        Ok((insertion, split_addr))
    }

    #[allow(clippy::too_many_arguments)]
    fn btree_v1_insert_into_node(
        &mut self,
        editor: &mut BTreeV1ChunkEditor,
        addr: u64,
        node: &mut ChunkNode,
        lt_key: &mut ChunkKey,
        lt_key_changed: &mut bool,
        md_key: &mut ChunkKey,
        udata: &ChunkInsert,
        rt_key: &mut ChunkKey,
        rt_key_changed: &mut bool,
    ) -> Result<(Insertion, bool, Option<u64>)> {
        // Binary search for the child that receives the new chunk.
        let nchildren = node.children.len();
        let (mut lo, mut hi, mut idx, mut cmp) = (0, nchildren, 0, -1);
        while lo < hi && cmp != 0 {
            idx = (lo + hi) / 2;
            cmp = Self::btree_v1_chunk_cmp3(&node.keys[idx], &udata.scaled, &node.keys[idx + 1]);
            if cmp < 0 {
                hi = idx;
            } else {
                lo = idx + 1;
            }
        }

        let mut dirty = false;
        let mut new_child = UNDEF_ADDR;
        let insertion = if nchildren == 0 {
            // The only chunk in the tree; the node must be a leaf.
            if node.level != 0 {
                return Err(Error::InvalidFormat(
                    "empty v1 chunk B-tree node is not a leaf".into(),
                ));
            }
            let mut first = ChunkKey::zero(udata.scaled.len());
            let mut next = ChunkKey::zero(udata.scaled.len());
            Self::btree_v1_chunk_new_node(Insertion::Noop, &mut first, udata, &mut next)?;
            node.keys = vec![first, next];
            node.children = vec![udata.addr];
            dirty = true;
            idx = 0;
            Insertion::Noop
        } else if cmp < 0 && idx == 0 {
            if node.level > 0 {
                let (insertion, split) = self.btree_v1_insert_into_child(
                    editor,
                    node,
                    idx,
                    lt_key_changed,
                    md_key,
                    udata,
                    rt_key_changed,
                )?;
                new_child = split.unwrap_or(UNDEF_ADDR);
                insertion
            } else {
                // Before every chunk in the tree: a new minimum leaf entry.
                *md_key = node.keys[idx].clone();
                Self::btree_v1_chunk_new_node(Insertion::Left, &mut node.keys[idx], udata, md_key)?;
                new_child = udata.addr;
                *lt_key_changed = true;
                Insertion::Left
            }
        } else if cmp > 0 && idx + 1 >= nchildren {
            idx = nchildren - 1;
            if node.level > 0 {
                let (insertion, split) = self.btree_v1_insert_into_child(
                    editor,
                    node,
                    idx,
                    lt_key_changed,
                    md_key,
                    udata,
                    rt_key_changed,
                )?;
                new_child = split.unwrap_or(UNDEF_ADDR);
                insertion
            } else {
                // After every chunk in the tree: a new maximum leaf entry.
                *md_key = node.keys[idx + 1].clone();
                Self::btree_v1_chunk_new_node(
                    Insertion::Right,
                    md_key,
                    udata,
                    &mut node.keys[idx + 1],
                )?;
                new_child = udata.addr;
                *rt_key_changed = true;
                Insertion::Right
            }
        } else if cmp != 0 {
            return Err(Error::InvalidFormat(
                "v1 chunk B-tree keys do not determine which branch to follow".into(),
            ));
        } else if node.level > 0 {
            let (insertion, split) = self.btree_v1_insert_into_child(
                editor,
                node,
                idx,
                lt_key_changed,
                md_key,
                udata,
                rt_key_changed,
            )?;
            new_child = split.unwrap_or(UNDEF_ADDR);
            insertion
        } else {
            let (left, right) = node.keys.split_at_mut(idx + 1);
            let insertion = Self::btree_v1_chunk_insert_leaf(
                &mut left[idx],
                lt_key_changed,
                md_key,
                udata,
                &right[0],
            )?;
            new_child = udata.addr;
            insertion
        };

        // Pass changed bounding keys up to the parent.
        if *lt_key_changed {
            dirty = true;
            if idx > 0 {
                *lt_key_changed = false;
            } else {
                *lt_key = node.keys[idx].clone();
            }
        }
        if *rt_key_changed {
            dirty = true;
            if idx + 1 < node.children.len() {
                *rt_key_changed = false;
            } else {
                *rt_key = node.keys[idx + 1].clone();
            }
        }

        let mut split_addr = None;
        match insertion {
            Insertion::Noop => {}
            Insertion::Change => {
                if node.level != 0 {
                    return Err(Error::InvalidFormat(
                        "v1 chunk B-tree changed a child address above the leaves".into(),
                    ));
                }
                node.children[idx] = new_child;
                dirty = true;
            }
            Insertion::Left | Insertion::Right => {
                if is_undef_addr(new_child) {
                    return Err(Error::InvalidFormat(
                        "v1 chunk B-tree insertion lost the new child".into(),
                    ));
                }
                dirty = true;
                if node.children.len() == editor.two_k {
                    // Full: split before inserting the new child.
                    let (addr_right, mut right) =
                        self.btree_v1_split_node(editor, addr, node, idx)?;
                    if idx < node.children.len() {
                        Self::btree_v1_insert_child(node, idx, new_child, insertion, md_key);
                    } else {
                        let idx = idx - node.children.len();
                        Self::btree_v1_insert_child(&mut right, idx, new_child, insertion, md_key);
                    }
                    *md_key = right.keys[0].clone();
                    editor.nodes.insert(addr_right, right);
                    editor.dirty.insert(addr_right);
                    split_addr = Some(addr_right);
                } else {
                    Self::btree_v1_insert_child(node, idx, new_child, insertion, md_key);
                }
            }
        }
        let insertion = if split_addr.is_some() {
            Insertion::Right
        } else {
            Insertion::Noop
        };
        Ok((insertion, dirty, split_addr))
    }

    /// Recurse into `node.children[idx]`, handing it the node's keys
    /// around that child as its bounding keys.
    #[allow(clippy::too_many_arguments)]
    fn btree_v1_insert_into_child(
        &mut self,
        editor: &mut BTreeV1ChunkEditor,
        node: &mut ChunkNode,
        idx: usize,
        lt_key_changed: &mut bool,
        md_key: &mut ChunkKey,
        udata: &ChunkInsert,
        rt_key_changed: &mut bool,
    ) -> Result<(Insertion, Option<u64>)> {
        let child = node.children[idx];
        self.load_btree_v1_editor_node(editor, child, Some(node.level - 1))?;
        let mut child_lt = node.keys[idx].clone();
        let mut child_rt = node.keys[idx + 1].clone();
        let result = self.btree_v1_insert_helper(
            editor,
            child,
            &mut child_lt,
            lt_key_changed,
            md_key,
            udata,
            &mut child_rt,
            rt_key_changed,
        )?;
        node.keys[idx] = child_lt;
        node.keys[idx + 1] = child_rt;
        Ok(result)
    }

    /// `H5D__btree_insert`: the chunk falls under the leaf entry whose
    /// keys are `lt_key` and `rt_key`.
    fn btree_v1_chunk_insert_leaf(
        lt_key: &mut ChunkKey,
        lt_key_changed: &mut bool,
        md_key: &mut ChunkKey,
        udata: &ChunkInsert,
        rt_key: &ChunkKey,
    ) -> Result<Insertion> {
        if Self::btree_v1_chunk_cmp3(lt_key, &udata.scaled, rt_key) < 0 {
            return Err(Error::InvalidFormat(
                "v1 chunk B-tree leaf entry precedes the inserted chunk".into(),
            ));
        }
        if lt_key.scaled == udata.scaled && lt_key.nbytes > 0 {
            // The chunk exists; its data was written to a new address.
            if lt_key.nbytes != udata.nbytes || lt_key.filter_mask != udata.filter_mask {
                lt_key.nbytes = udata.nbytes;
                lt_key.filter_mask = udata.filter_mask;
                *lt_key_changed = true;
            }
            Ok(Insertion::Change)
        } else if Self::btree_v1_chunks_disjoint(&lt_key.scaled, &udata.scaled) {
            // A new entry to the right of this one, starting at the chunk.
            *md_key = ChunkKey {
                nbytes: udata.nbytes,
                filter_mask: udata.filter_mask,
                scaled: udata.scaled.clone(),
            };
            Ok(Insertion::Right)
        } else {
            Err(Error::InvalidFormat(
                "inserted chunk overlaps a v1 chunk B-tree entry".into(),
            ))
        }
    }

    /// `H5D__btree_new_node`: set the left key to the chunk and, unless
    /// the entry goes to the left, the right key just past it.
    fn btree_v1_chunk_new_node(
        op: Insertion,
        lt_key: &mut ChunkKey,
        udata: &ChunkInsert,
        rt_key: &mut ChunkKey,
    ) -> Result<()> {
        lt_key.nbytes = udata.nbytes;
        lt_key.filter_mask = udata.filter_mask;
        lt_key.scaled.clone_from(&udata.scaled);
        if op != Insertion::Left {
            rt_key.nbytes = 0;
            rt_key.filter_mask = 0;
            rt_key.scaled.clear();
            for &scaled in &udata.scaled {
                rt_key.scaled.push(scaled.checked_add(1).ok_or_else(|| {
                    Error::InvalidFormat("v1 chunk B-tree key coordinate overflow".into())
                })?);
            }
        }
        Ok(())
    }

    /// `H5D__btree_cmp3`: where the chunk falls relative to the entry with
    /// keys `lt_key` and `rt_key`.
    fn btree_v1_chunk_cmp3(lt_key: &ChunkKey, scaled: &[u64], rt_key: &ChunkKey) -> i32 {
        use std::cmp::Ordering;
        if scaled.len() == 2 {
            // libhdf5's 1-D fast path (the second dimension is the datatype).
            if scaled[0] > rt_key.scaled[0]
                || scaled[0] == rt_key.scaled[0] && scaled[1] >= rt_key.scaled[1]
            {
                1
            } else if scaled[0] < lt_key.scaled[0] {
                -1
            } else {
                0
            }
        } else if scaled.cmp(rt_key.scaled.as_slice()) != Ordering::Less {
            1
        } else if scaled.cmp(lt_key.scaled.as_slice()) == Ordering::Less {
            -1
        } else {
            0
        }
    }

    /// `H5D__chunk_disjoint`.
    fn btree_v1_chunks_disjoint(left: &[u64], right: &[u64]) -> bool {
        left.iter()
            .zip(right)
            .any(|(&a, &b)| a.saturating_add(1) <= b || b.saturating_add(1) <= a)
    }

    /// `H5B__insert_child`: add `child` to the left or right of
    /// `children[idx]`, with `md_key` between them.
    fn btree_v1_insert_child(
        node: &mut ChunkNode,
        idx: usize,
        child: u64,
        anchor: Insertion,
        md_key: &ChunkKey,
    ) {
        node.keys.insert(idx + 1, md_key.clone());
        let at = if anchor == Insertion::Right {
            idx + 1
        } else {
            idx
        };
        node.children.insert(at, child);
    }

    /// `H5B__split`: move the upper part of the full `node` (at `addr`)
    /// into a new right sibling, keeping the child at `idx` and its new
    /// neighbor together.
    fn btree_v1_split_node(
        &mut self,
        editor: &mut BTreeV1ChunkEditor,
        addr: u64,
        node: &mut ChunkNode,
        idx: usize,
    ) -> Result<(u64, ChunkNode)> {
        let two_k = editor.two_k;
        let ratio = if is_undef_addr(node.right) {
            BTREE_SPLIT_RATIOS[2]
        } else if is_undef_addr(node.left) {
            BTREE_SPLIT_RATIOS[0]
        } else {
            BTREE_SPLIT_RATIOS[1]
        };
        // Truncation, as libhdf5's cast to unsigned.
        let mut nleft = (two_k as f64 * ratio) as usize;
        if idx < nleft && nleft == two_k {
            nleft -= 1;
        } else if idx >= nleft && nleft == 0 {
            nleft += 1;
        }

        let new_addr = self.allocate_btree_v1_editor_node(editor)?;
        if !is_undef_addr(node.right) {
            self.load_btree_v1_editor_node(editor, node.right, Some(node.level))?;
            let sibling = editor.nodes.get_mut(&node.right).ok_or_else(|| {
                Error::InvalidFormat("v1 chunk B-tree right sibling is not loaded".into())
            })?;
            sibling.left = new_addr;
            editor.dirty.insert(node.right);
        }
        let right = ChunkNode {
            level: node.level,
            left: addr,
            right: node.right,
            keys: node.keys.split_off(nleft),
            children: node.children.split_off(nleft),
        };
        node.keys.push(right.keys[0].clone());
        node.right = new_addr;
        Ok((new_addr, right))
    }

    /// Allocate file space for a new node at the end of the file.
    fn allocate_btree_v1_editor_node(&mut self, editor: &BTreeV1ChunkEditor) -> Result<u64> {
        self.validate_new_btree_v1_append(editor.node_size, 1)?;
        let physical = self.append_aligned_zeros(editor.node_size, 8)?;
        self.logical_addr_from_physical(physical, "v1 chunk B-tree node address")
    }

    /// Read and decode the node at `addr` unless the editor has it.
    fn load_btree_v1_editor_node(
        &self,
        editor: &mut BTreeV1ChunkEditor,
        addr: u64,
        expected_level: Option<u8>,
    ) -> Result<()> {
        let node = match editor.nodes.get(&addr) {
            Some(node) => node,
            None => {
                if is_undef_addr(addr) {
                    return Err(Error::InvalidFormat(
                        "v1 chunk B-tree child address is undefined".into(),
                    ));
                }
                let mut image = vec![0; editor.node_size];
                {
                    let mut guard = self.inner.lock();
                    guard.reader.seek(addr)?;
                    guard.reader.read_bytes_into(&mut image)?;
                }
                let node = Self::decode_btree_v1_chunk_node(
                    &image,
                    &editor.layout_dims,
                    editor.two_k,
                    editor.sizeof_addr,
                )?;
                editor.nodes.entry(addr).or_insert(node)
            }
        };
        if expected_level.is_some_and(|level| level != node.level) {
            return Err(Error::InvalidFormat(format!(
                "v1 chunk B-tree node level {} does not match expected level {}",
                node.level,
                expected_level.unwrap_or_default()
            )));
        }
        Ok(())
    }

    /// Decode a v1 chunk B-tree node image (`H5B__cache_deserialize`).
    fn decode_btree_v1_chunk_node(
        image: &[u8],
        layout_dims: &[u64],
        two_k: usize,
        sizeof_addr: usize,
    ) -> Result<ChunkNode> {
        let mut pos = 0;
        let mut take = |len: usize| Self::take_btree_v1_image_bytes(image, &mut pos, len);
        if take(4)? != b"TREE" {
            return Err(Error::InvalidFormat("invalid chunk B-tree magic".into()));
        }
        let node_type = take(1)?[0];
        if node_type != 1 {
            return Err(Error::InvalidFormat(format!(
                "expected raw-data chunk B-tree, got type {node_type}"
            )));
        }
        let level = take(1)?[0];
        let entries = usize::from(u16::from_le_bytes([take(1)?[0], take(1)?[0]]));
        if entries > two_k {
            return Err(Error::InvalidFormat(format!(
                "chunk B-tree node entry count {entries} exceeds v1 node capacity"
            )));
        }
        let left = Self::decode_btree_v1_addr(take(sizeof_addr)?);
        let right = Self::decode_btree_v1_addr(take(sizeof_addr)?);
        let mut keys = Vec::with_capacity(entries + 1);
        let mut children = Vec::with_capacity(entries);
        let key_count = if entries == 0 { 0 } else { entries + 1 };
        for index in 0..key_count {
            let nbytes = u32::from_le_bytes(take(4)?.try_into().expect("four bytes"));
            let filter_mask = u32::from_le_bytes(take(4)?.try_into().expect("four bytes"));
            let mut scaled = Vec::with_capacity(layout_dims.len());
            for &dim in layout_dims {
                let offset = u64::from_le_bytes(take(8)?.try_into().expect("eight bytes"));
                if offset % dim != 0 {
                    return Err(Error::InvalidFormat(
                        "bad v1 chunk B-tree key coordinate offset".into(),
                    ));
                }
                scaled.push(offset / dim);
            }
            keys.push(ChunkKey {
                nbytes,
                filter_mask,
                scaled,
            });
            if index < entries {
                let child = Self::decode_btree_v1_addr(take(sizeof_addr)?);
                if is_undef_addr(child) {
                    return Err(Error::InvalidFormat(
                        "chunk B-tree child address is undefined".into(),
                    ));
                }
                children.push(child);
            }
        }
        Ok(ChunkNode {
            level,
            left,
            right,
            keys,
            children,
        })
    }

    fn take_btree_v1_image_bytes<'a>(
        image: &'a [u8],
        pos: &mut usize,
        len: usize,
    ) -> Result<&'a [u8]> {
        let bytes = pos
            .checked_add(len)
            .and_then(|end| image.get(*pos..end))
            .ok_or_else(|| Error::InvalidFormat("truncated v1 chunk B-tree node".into()))?;
        *pos += len;
        Ok(bytes)
    }

    fn decode_btree_v1_addr(bytes: &[u8]) -> u64 {
        if bytes.iter().all(|&byte| byte == u8::MAX) {
            return UNDEF_ADDR;
        }
        bytes
            .iter()
            .rev()
            .fold(0, |value, &byte| (value << 8) | u64::from(byte))
    }

    /// Encode a v1 chunk B-tree node (`H5B__cache_serialize`), zero-padded
    /// to the node size.
    fn encode_btree_v1_chunk_node_into(
        node: &ChunkNode,
        layout_dims: &[u64],
        node_size: usize,
        sizeof_addr: usize,
        image: &mut Vec<u8>,
    ) -> Result<()> {
        image.clear();
        image.extend_from_slice(b"TREE");
        image.extend_from_slice(&[1, node.level]);
        let entries = Self::usize_to_u16(node.children.len(), "chunk B-tree entry count")?;
        image.extend_from_slice(&entries.to_le_bytes());
        let mut addr_bytes = [0u8; 8];
        for sibling in [node.left, node.right] {
            image.extend_from_slice(Self::encode_btree_v1_addr(
                sibling,
                &mut addr_bytes,
                sizeof_addr,
            )?);
        }
        if !node.children.is_empty() {
            if node.keys.len() != node.children.len() + 1 {
                return Err(Error::InvalidFormat(
                    "v1 chunk B-tree node key count does not match its children".into(),
                ));
            }
            for (index, key) in node.keys.iter().enumerate() {
                image.extend_from_slice(&key.nbytes.to_le_bytes());
                image.extend_from_slice(&key.filter_mask.to_le_bytes());
                if key.scaled.len() != layout_dims.len() {
                    return Err(Error::InvalidFormat(
                        "v1 chunk B-tree key rank does not match the layout".into(),
                    ));
                }
                for (&scaled, &dim) in key.scaled.iter().zip(layout_dims) {
                    let offset = scaled.checked_mul(dim).ok_or_else(|| {
                        Error::InvalidFormat("v1 chunk B-tree key offset overflow".into())
                    })?;
                    image.extend_from_slice(&offset.to_le_bytes());
                }
                if let Some(&child) = node.children.get(index) {
                    image.extend_from_slice(Self::encode_btree_v1_addr(
                        child,
                        &mut addr_bytes,
                        sizeof_addr,
                    )?);
                }
            }
        }
        if image.len() > node_size {
            return Err(Error::InvalidFormat(
                "v1 chunk B-tree node exceeds its node size".into(),
            ));
        }
        image.resize(node_size, 0);
        Ok(())
    }

    fn encode_btree_v1_addr<'a>(
        addr: u64,
        out: &'a mut [u8; 8],
        sizeof_addr: usize,
    ) -> Result<&'a [u8]> {
        if is_undef_addr(addr) {
            Self::undefined_addr_bytes_into(out, sizeof_addr, "v1 chunk B-tree address")
        } else {
            Self::encode_uint_le_into(addr, out, sizeof_addr, "v1 chunk B-tree address")
        }
    }
}

impl ChunkKey {
    fn zero(rank: usize) -> Self {
        Self {
            nbytes: 0,
            filter_mask: 0,
            scaled: vec![0; rank],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(keys: &[(u32, &[u64])], children: &[u64]) -> ChunkNode {
        ChunkNode {
            level: 0,
            left: UNDEF_ADDR,
            right: UNDEF_ADDR,
            keys: keys
                .iter()
                .map(|&(nbytes, scaled)| ChunkKey {
                    nbytes,
                    filter_mask: 0,
                    scaled: scaled.to_vec(),
                })
                .collect(),
            children: children.to_vec(),
        }
    }

    #[test]
    fn chunk_node_round_trips_through_its_image() {
        let node = leaf(&[(40, &[0, 0]), (40, &[1, 0]), (0, &[2, 1])], &[100, 200]);
        let dims = [10, 4];
        let size = MutableFile::chunk_btree_node_size(1, 8, 4).unwrap();
        let mut image = Vec::new();
        MutableFile::encode_btree_v1_chunk_node_into(&node, &dims, size, 8, &mut image).unwrap();
        assert_eq!(image.len(), size);
        let decoded = MutableFile::decode_btree_v1_chunk_node(&image, &dims, 4, 8).unwrap();
        assert_eq!(decoded.keys, node.keys);
        assert_eq!(decoded.children, node.children);
        assert!(is_undef_addr(decoded.left) && is_undef_addr(decoded.right));
    }

    #[test]
    fn chunk_node_decode_rejects_misaligned_offsets() {
        let node = leaf(&[(40, &[0, 0]), (0, &[1, 1])], &[100]);
        let size = MutableFile::chunk_btree_node_size(1, 8, 4).unwrap();
        let mut image = Vec::new();
        MutableFile::encode_btree_v1_chunk_node_into(&node, &[10, 4], size, 8, &mut image).unwrap();
        let err = MutableFile::decode_btree_v1_chunk_node(&image, &[3, 4], 4, 8).unwrap_err();
        assert!(err.to_string().contains("coordinate offset"), "{err}");
    }

    #[test]
    fn chunk_cmp3_matches_libhdf5_bounds() {
        let lt = ChunkKey {
            nbytes: 1,
            filter_mask: 0,
            scaled: vec![2, 0, 0],
        };
        let rt = ChunkKey {
            nbytes: 0,
            filter_mask: 0,
            scaled: vec![3, 1, 1],
        };
        assert_eq!(MutableFile::btree_v1_chunk_cmp3(&lt, &[1, 5, 0], &rt), -1);
        assert_eq!(MutableFile::btree_v1_chunk_cmp3(&lt, &[2, 7, 0], &rt), 0);
        assert_eq!(MutableFile::btree_v1_chunk_cmp3(&lt, &[3, 1, 1], &rt), 1);
    }
}
