//! Insertion into an existing v2 chunk B-tree, as libhdf5's `H5B2_update`
//! does for `H5D__bt2_idx_insert`: full children are redistributed among
//! their siblings or split on the way down, and the root splits when it
//! fills, so the tree stays balanced without being rebuilt.
//!
//! The nodes a batch of insertions touches are decoded once and kept in
//! memory; each modified node is written back in place when the batch
//! finishes. Only nodes created by a split are appended to the file.

use std::collections::{BTreeSet, HashMap};
use std::io::{Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::btree_v2::BTreeV2Header;
use crate::format::checksum::checksum_metadata;
use crate::io::reader::is_undef_addr;

use super::chunk_btree_v2::{BTreeV2MutableNodeInfo, BuiltBTreeV2Node};
use super::MutableFile;

/// A decoded v2 B-tree node. Leaves (depth 0) have no children; an
/// internal node has one more child than records.
#[derive(Debug, Clone)]
struct BTreeV2EditorNode {
    depth: u16,
    records: Vec<Vec<u8>>,
    children: Vec<BuiltBTreeV2Node>,
}

/// The outcome of an update below a node (`H5B2_update_status_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpdateStatus {
    ModifyDone,
    InsertDone,
    InsertChildFull,
}

/// The chunk record being stored, with its scaled coordinates.
struct ChunkRecord {
    scaled: Vec<u64>,
    bytes: Vec<u8>,
}

/// An open v2 chunk B-tree with the nodes read so far.
pub(super) struct BTreeV2ChunkEditor {
    header_addr: u64,
    header: BTreeV2Header,
    root: BuiltBTreeV2Node,
    node_info: Vec<BTreeV2MutableNodeInfo>,
    nodes: HashMap<u64, BTreeV2EditorNode>,
    dirty: BTreeSet<u64>,
    header_dirty: bool,
    filtered: bool,
    chunk_size_len: usize,
    sizeof_addr: usize,
}

impl MutableFile {
    /// Open the v2 chunk B-tree whose header is at `header_addr`.
    pub(super) fn open_btree_v2_chunk_editor(
        &self,
        header_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        ndims: usize,
        unfiltered_chunk_bytes: usize,
    ) -> Result<BTreeV2ChunkEditor> {
        let filtered = info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty());
        let chunk_size_len = if filtered {
            Self::filtered_chunk_size_len(
                info.layout.version,
                unfiltered_chunk_bytes,
                self.superblock.sizeof_size,
            )
        } else {
            0
        };
        let sizeof_addr = usize::from(self.superblock.sizeof_addr);
        let expected_record_size =
            Self::btree_v2_chunk_record_size(sizeof_addr, filtered, chunk_size_len, ndims)?;
        let header = {
            let mut guard = self.inner.lock();
            BTreeV2Header::read_at(&mut guard.reader, header_addr)?
        };
        if usize::from(header.record_size) != expected_record_size {
            return Err(Error::InvalidFormat(format!(
                "v2 B-tree chunk record size {} does not match expected {expected_record_size}",
                header.record_size
            )));
        }
        let expected_type = if filtered { 11 } else { 10 };
        if header.tree_type != expected_type {
            return Err(Error::Unsupported(format!(
                "write_chunk cannot update v2 B-tree type {} chunk indexes",
                header.tree_type
            )));
        }
        let node_info =
            Self::btree_v2_mutable_node_info_for_depth(&header, sizeof_addr, header.depth)?;
        let root = BuiltBTreeV2Node {
            addr: header.root_addr,
            nrecords: header.root_nrecords,
            total_records: header.total_records,
        };
        Ok(BTreeV2ChunkEditor {
            header_addr,
            header,
            root,
            node_info,
            nodes: HashMap::new(),
            dirty: BTreeSet::new(),
            header_dirty: false,
            filtered,
            chunk_size_len,
            sizeof_addr,
        })
    }

    /// Insert or replace the record of the chunk at `chunk_coords`
    /// (`H5B2_update` with `H5D__bt2_mod_cb`).
    pub(super) fn insert_btree_v2_chunk(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_size: u64,
        chunk_addr: u64,
    ) -> Result<()> {
        let scaled = Self::scaled_chunk_coords(chunk_coords, chunk_dims)?;
        let bytes = Self::encode_btree_v2_chunk_record(
            chunk_addr,
            chunk_size,
            &scaled,
            editor.filtered,
            editor.chunk_size_len,
            editor.sizeof_addr,
        )?;
        let record = ChunkRecord { scaled, bytes };

        if is_undef_addr(editor.root.addr) {
            // An empty tree: its root is a new leaf.
            let addr = self.allocate_btree_v2_editor_node(editor)?;
            editor.nodes.insert(
                addr,
                BTreeV2EditorNode {
                    depth: 0,
                    records: Vec::new(),
                    children: Vec::new(),
                },
            );
            editor.dirty.insert(addr);
            editor.root = BuiltBTreeV2Node {
                addr,
                nrecords: 0,
                total_records: 0,
            };
            editor.header_dirty = true;
        }
        let mut root = editor.root;
        let depth = editor.header.depth;
        let status = if depth > 0 {
            self.update_btree_v2_internal(editor, depth, &mut root, &record)
        } else {
            self.update_btree_v2_leaf(editor, &mut root, &record)
        };
        editor.root = root;
        match status? {
            UpdateStatus::ModifyDone => {}
            UpdateStatus::InsertDone => editor.header_dirty = true,
            UpdateStatus::InsertChildFull => {
                self.insert_btree_v2_record(editor, &record)?;
                editor.header_dirty = true;
            }
        }
        Ok(())
    }

    /// Write every node the editor changed or created, then the header.
    pub(super) fn finish_btree_v2_chunk_editor(
        &mut self,
        editor: BTreeV2ChunkEditor,
    ) -> Result<()> {
        for &addr in &editor.dirty {
            let node = editor
                .nodes
                .get(&addr)
                .ok_or_else(|| Error::InvalidFormat("dirty v2 B-tree node is not loaded".into()))?;
            let image = if node.depth == 0 {
                Self::encode_btree_v2_leaf(&editor.header, &node.records)?
            } else {
                let separators = node.records.iter().map(Vec::as_slice).collect::<Vec<_>>();
                self.encode_btree_v2_internal(
                    &editor.header,
                    &editor.node_info,
                    node.depth,
                    &separators,
                    &node.children,
                )?
            };
            let physical = self.physical_addr(addr, "v2 B-tree node")?;
            self.write_handle.seek(SeekFrom::Start(physical))?;
            self.write_handle.write_all(&image)?;
        }
        if editor.header_dirty {
            self.rewrite_btree_v2_header_root(
                editor.header_addr,
                &editor.header,
                editor.header.depth,
                editor.root.addr,
                editor.root.nrecords,
                editor.root.total_records,
            )?;
        }
        Ok(())
    }

    /// `H5B2__insert`: insert a record known to be new, splitting the root
    /// first if it is full.
    fn insert_btree_v2_record(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        record: &ChunkRecord,
    ) -> Result<()> {
        let depth = usize::from(editor.header.depth);
        if usize::from(editor.root.nrecords) == editor.node_info[depth].split_nrec {
            self.split_btree_v2_root(editor)?;
        }
        let mut root = editor.root;
        let depth = editor.header.depth;
        let inserted = if depth > 0 {
            self.insert_btree_v2_internal(editor, depth, &mut root, record)
        } else {
            self.insert_btree_v2_leaf(editor, &mut root, record)
        };
        editor.root = root;
        inserted
    }

    /// `H5B2__update_leaf`.
    fn update_btree_v2_leaf(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        node_ptr: &mut BuiltBTreeV2Node,
        record: &ChunkRecord,
    ) -> Result<UpdateStatus> {
        self.load_btree_v2_editor_node(editor, node_ptr, 0)?;
        let split_nrec = editor.node_info[0].split_nrec;
        let (filtered, size_len, sizeof_addr) =
            (editor.filtered, editor.chunk_size_len, editor.sizeof_addr);
        let leaf = Self::btree_v2_editor_node_mut(editor, node_ptr.addr)?;
        match Self::find_btree_v2_chunk_record_index(
            &leaf.records,
            &record.scaled,
            filtered,
            size_len,
            sizeof_addr,
        )? {
            Ok(idx) => {
                if leaf.records[idx] != record.bytes {
                    leaf.records[idx].clone_from(&record.bytes);
                    editor.dirty.insert(node_ptr.addr);
                }
                Ok(UpdateStatus::ModifyDone)
            }
            Err(_) if usize::from(node_ptr.nrecords) == split_nrec => {
                Ok(UpdateStatus::InsertChildFull)
            }
            Err(idx) => {
                leaf.records.insert(idx, record.bytes.clone());
                Self::count_btree_v2_insert(node_ptr, true)?;
                editor.dirty.insert(node_ptr.addr);
                Ok(UpdateStatus::InsertDone)
            }
        }
    }

    /// `H5B2__update_internal`.
    fn update_btree_v2_internal(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node_ptr: &mut BuiltBTreeV2Node,
        record: &ChunkRecord,
    ) -> Result<UpdateStatus> {
        self.load_btree_v2_editor_node(editor, node_ptr, depth)?;
        let mut node = editor
            .nodes
            .remove(&node_ptr.addr)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree internal node is not loaded".into()))?;
        let updated =
            self.update_btree_v2_internal_node(editor, depth, node_ptr, &mut node, record);
        editor.nodes.insert(node_ptr.addr, node);
        match updated? {
            Some(status) => Ok(status),
            None => {
                // The child is full: insert through this node instead,
                // splitting or redistributing its children.
                self.insert_btree_v2_internal(editor, depth, node_ptr, record)?;
                Ok(UpdateStatus::InsertDone)
            }
        }
    }

    /// The body of `H5B2__update_internal` for a node taken out of the
    /// editor. `None` asks the caller to insert through this node.
    fn update_btree_v2_internal_node(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node_ptr: &mut BuiltBTreeV2Node,
        node: &mut BTreeV2EditorNode,
        record: &ChunkRecord,
    ) -> Result<Option<UpdateStatus>> {
        let idx = match Self::find_btree_v2_chunk_record_index(
            &node.records,
            &record.scaled,
            editor.filtered,
            editor.chunk_size_len,
            editor.sizeof_addr,
        )? {
            Ok(idx) => {
                if node.records[idx] != record.bytes {
                    node.records[idx].clone_from(&record.bytes);
                    editor.dirty.insert(node_ptr.addr);
                }
                return Ok(Some(UpdateStatus::ModifyDone));
            }
            Err(idx) => idx,
        };
        let status = if depth > 1 {
            self.update_btree_v2_internal(editor, depth - 1, &mut node.children[idx], record)?
        } else {
            self.update_btree_v2_leaf(editor, &mut node.children[idx], record)?
        };
        match status {
            UpdateStatus::ModifyDone => Ok(Some(status)),
            UpdateStatus::InsertDone => {
                editor.dirty.insert(node_ptr.addr);
                Self::count_btree_v2_insert(node_ptr, false)?;
                Ok(Some(status))
            }
            UpdateStatus::InsertChildFull => {
                let depth_index = usize::from(depth);
                if node.records.len() == editor.node_info[depth_index].split_nrec {
                    // Punt to the parent when this full node may have to
                    // split for the child.
                    let close_to_full = 2 * editor.node_info[depth_index - 1].split_nrec - 1;
                    let pair = |left: usize, right: usize| {
                        usize::from(node.children[left].nrecords)
                            + usize::from(node.children[right].nrecords)
                            >= close_to_full
                    };
                    let could_split = if idx == 0 {
                        pair(idx, idx + 1)
                    } else if idx == node.records.len() {
                        pair(idx - 1, idx)
                    } else {
                        pair(idx - 1, idx) || pair(idx, idx + 1)
                    };
                    if could_split {
                        return Ok(Some(UpdateStatus::InsertChildFull));
                    }
                }
                Ok(None)
            }
        }
    }

    /// `H5B2__insert_internal`: insert a new record below the internal node,
    /// first making room in the child it goes to.
    fn insert_btree_v2_internal(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node_ptr: &mut BuiltBTreeV2Node,
        record: &ChunkRecord,
    ) -> Result<()> {
        self.load_btree_v2_editor_node(editor, node_ptr, depth)?;
        let mut node = editor
            .nodes
            .remove(&node_ptr.addr)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree internal node is not loaded".into()))?;
        let inserted =
            self.insert_btree_v2_internal_node(editor, depth, node_ptr, &mut node, record);
        editor.nodes.insert(node_ptr.addr, node);
        editor.dirty.insert(node_ptr.addr);
        inserted
    }

    fn insert_btree_v2_internal_node(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node_ptr: &mut BuiltBTreeV2Node,
        node: &mut BTreeV2EditorNode,
        record: &ChunkRecord,
    ) -> Result<()> {
        let mut idx = self.locate_btree_v2_insert_child(editor, node, record)?;
        // Retry redistribution twice: it can move the insertion point into
        // another full child. Then split.
        let mut retries = 2u32;
        let split_nrec = editor.node_info[usize::from(depth) - 1].split_nrec;
        while usize::from(node.children[idx].nrecords) == split_nrec {
            let last = node.records.len();
            let below = |i: usize| usize::from(node.children[i].nrecords) < split_nrec;
            if idx == 0 {
                if retries > 0 && below(idx + 1) {
                    self.redistribute_btree_v2_pair(editor, depth, node, idx)?;
                } else {
                    self.split_btree_v2_child(editor, depth, node_ptr, node, idx)?;
                }
            } else if idx == last {
                if retries > 0 && below(idx - 1) {
                    self.redistribute_btree_v2_pair(editor, depth, node, idx - 1)?;
                } else {
                    self.split_btree_v2_child(editor, depth, node_ptr, node, idx)?;
                }
            } else if retries > 0 && (below(idx + 1) || below(idx - 1)) {
                self.redistribute_btree_v2_triple(editor, depth, node, idx)?;
            } else {
                self.split_btree_v2_child(editor, depth, node_ptr, node, idx)?;
            }
            idx = self.locate_btree_v2_insert_child(editor, node, record)?;
            retries = retries.saturating_sub(1);
        }
        if depth > 1 {
            self.insert_btree_v2_internal(editor, depth - 1, &mut node.children[idx], record)?;
        } else {
            self.insert_btree_v2_leaf(editor, &mut node.children[idx], record)?;
        }
        Self::count_btree_v2_insert(node_ptr, false)
    }

    /// The child of `node` a new record goes to.
    fn locate_btree_v2_insert_child(
        &self,
        editor: &BTreeV2ChunkEditor,
        node: &BTreeV2EditorNode,
        record: &ChunkRecord,
    ) -> Result<usize> {
        match Self::find_btree_v2_chunk_record_index(
            &node.records,
            &record.scaled,
            editor.filtered,
            editor.chunk_size_len,
            editor.sizeof_addr,
        )? {
            Ok(_) => Err(Error::InvalidFormat(
                "chunk record is already in the v2 B-tree".into(),
            )),
            Err(idx) => Ok(idx),
        }
    }

    /// `H5B2__insert_leaf`.
    fn insert_btree_v2_leaf(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        node_ptr: &mut BuiltBTreeV2Node,
        record: &ChunkRecord,
    ) -> Result<()> {
        self.load_btree_v2_editor_node(editor, node_ptr, 0)?;
        let (filtered, size_len, sizeof_addr) =
            (editor.filtered, editor.chunk_size_len, editor.sizeof_addr);
        let leaf = Self::btree_v2_editor_node_mut(editor, node_ptr.addr)?;
        let idx = match Self::find_btree_v2_chunk_record_index(
            &leaf.records,
            &record.scaled,
            filtered,
            size_len,
            sizeof_addr,
        )? {
            Ok(_) => {
                return Err(Error::InvalidFormat(
                    "chunk record is already in the v2 B-tree".into(),
                ))
            }
            Err(idx) => idx,
        };
        leaf.records.insert(idx, record.bytes.clone());
        editor.dirty.insert(node_ptr.addr);
        Self::count_btree_v2_insert(node_ptr, true)
    }

    /// Count one more record below `node_ptr`, and in the node itself when
    /// it is the node the record went into.
    fn count_btree_v2_insert(node_ptr: &mut BuiltBTreeV2Node, in_node: bool) -> Result<()> {
        node_ptr.total_records = node_ptr
            .total_records
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree record count overflow".into()))?;
        if in_node {
            node_ptr.nrecords = node_ptr
                .nrecords
                .checked_add(1)
                .ok_or_else(|| Error::InvalidFormat("v2 B-tree node record overflow".into()))?;
        }
        Ok(())
    }

    /// `H5B2__split_root`: grow the tree by one level.
    fn split_btree_v2_root(&mut self, editor: &mut BTreeV2ChunkEditor) -> Result<()> {
        let depth = editor
            .header
            .depth
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree depth overflow".into()))?;
        editor.node_info =
            Self::btree_v2_mutable_node_info_for_depth(&editor.header, editor.sizeof_addr, depth)?;
        editor.header.depth = depth;
        let old_root = editor.root;
        let addr = self.allocate_btree_v2_editor_node(editor)?;
        let mut node = BTreeV2EditorNode {
            depth,
            records: Vec::new(),
            children: vec![old_root],
        };
        let mut root = BuiltBTreeV2Node {
            addr,
            nrecords: 0,
            total_records: old_root.total_records,
        };
        let split = self.split_btree_v2_child(editor, depth, &mut root, &mut node, 0);
        editor.nodes.insert(addr, node);
        editor.dirty.insert(addr);
        editor.root = root;
        editor.header_dirty = true;
        split
    }

    /// `H5B2__split1`: split the full child `idx` of `node` in two around
    /// its middle record, which moves up into `node`.
    fn split_btree_v2_child(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node_ptr: &mut BuiltBTreeV2Node,
        node: &mut BTreeV2EditorNode,
        idx: usize,
    ) -> Result<()> {
        let child_depth = depth - 1;
        self.load_btree_v2_editor_node(editor, &node.children[idx], child_depth)?;
        let right_addr = self.allocate_btree_v2_editor_node(editor)?;
        let left_addr = node.children[idx].addr;
        let left = Self::btree_v2_editor_node_mut(editor, left_addr)?;
        let mid = left.records.len() / 2;
        let mut right_records = left.records.split_off(mid);
        let promoted = right_records.remove(0);
        let right_children = if child_depth > 0 {
            left.children.split_off(mid + 1)
        } else {
            Vec::new()
        };
        let right = BTreeV2EditorNode {
            depth: child_depth,
            records: right_records,
            children: right_children,
        };
        let left_ptr = Self::btree_v2_node_ptr(left_addr, left)?;
        let right_ptr = Self::btree_v2_node_ptr(right_addr, &right)?;
        editor.nodes.insert(right_addr, right);
        editor.dirty.insert(left_addr);
        editor.dirty.insert(right_addr);

        node.records.insert(idx, promoted);
        node.children[idx] = left_ptr;
        node.children.insert(idx + 1, right_ptr);
        node_ptr.nrecords = node_ptr
            .nrecords
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree node record overflow".into()))?;
        Ok(())
    }

    /// `H5B2__redistribute2`: even out the records of children `idx` and
    /// `idx + 1`, rotating through the separator between them.
    fn redistribute_btree_v2_pair(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node: &mut BTreeV2EditorNode,
        idx: usize,
    ) -> Result<()> {
        let left = usize::from(node.children[idx].nrecords);
        let right = usize::from(node.children[idx + 1].nrecords);
        let total = left + right;
        let new_left = if left < right {
            total - total / 2
        } else {
            total / 2
        };
        self.redistribute_btree_v2_children(editor, depth, node, idx, &[new_left, total - new_left])
    }

    /// `H5B2__redistribute3`: even out the records of children `idx - 1`,
    /// `idx` and `idx + 1`.
    fn redistribute_btree_v2_triple(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node: &mut BTreeV2EditorNode,
        idx: usize,
    ) -> Result<()> {
        let total = (idx - 1..=idx + 1)
            .map(|child| usize::from(node.children[child].nrecords))
            .sum::<usize>();
        let new_middle = total / 3;
        let new_left = (total - new_middle) / 2;
        let new_right = total - new_left - new_middle;
        self.redistribute_btree_v2_children(
            editor,
            depth,
            node,
            idx - 1,
            &[new_left, new_middle, new_right],
        )
    }

    /// Lay the records of `counts.len()` adjacent children of `node`,
    /// starting at child `first`, and the separators between them out
    /// again in order with the given record counts.
    fn redistribute_btree_v2_children(
        &mut self,
        editor: &mut BTreeV2ChunkEditor,
        depth: u16,
        node: &mut BTreeV2EditorNode,
        first: usize,
        counts: &[usize],
    ) -> Result<()> {
        let child_depth = depth - 1;
        let span = first..first + counts.len();
        let mut records = Vec::new();
        let mut pointers = Vec::new();
        let mut children = Vec::with_capacity(counts.len());
        for child in span.clone() {
            self.load_btree_v2_editor_node(editor, &node.children[child], child_depth)?;
            let addr = node.children[child].addr;
            let mut loaded = editor
                .nodes
                .remove(&addr)
                .ok_or_else(|| Error::InvalidFormat("v2 B-tree child node is not loaded".into()))?;
            records.append(&mut loaded.records);
            pointers.append(&mut loaded.children);
            if child + 1 < span.end {
                records.push(node.records[child].clone());
            }
            children.push((addr, loaded));
        }
        let mut records = records.into_iter();
        let mut pointers = pointers.into_iter();
        for (offset, ((addr, mut child), &count)) in children.into_iter().zip(counts).enumerate() {
            child.records.extend(records.by_ref().take(count));
            if child_depth > 0 {
                child.children.extend(pointers.by_ref().take(count + 1));
            }
            if offset + 1 < counts.len() {
                node.records[first + offset] = records.next().ok_or_else(|| {
                    Error::InvalidFormat("v2 B-tree redistribution ran out of records".into())
                })?;
            }
            node.children[first + offset] = Self::btree_v2_node_ptr(addr, &child)?;
            editor.nodes.insert(addr, child);
            editor.dirty.insert(addr);
        }
        if records.next().is_some() || pointers.next().is_some() {
            return Err(Error::InvalidFormat(
                "v2 B-tree redistribution left records over".into(),
            ));
        }
        Ok(())
    }

    /// The pointer to a node from its contents: its record count and, for
    /// an internal node, the records below it.
    fn btree_v2_node_ptr(addr: u64, node: &BTreeV2EditorNode) -> Result<BuiltBTreeV2Node> {
        let nrecords = Self::usize_to_u16(node.records.len(), "v2 B-tree node record count")?;
        let mut total_records = u64::from(nrecords);
        for child in &node.children {
            total_records = total_records
                .checked_add(child.total_records)
                .ok_or_else(|| Error::InvalidFormat("v2 B-tree record count overflow".into()))?;
        }
        Ok(BuiltBTreeV2Node {
            addr,
            nrecords,
            total_records,
        })
    }

    fn btree_v2_editor_node_mut(
        editor: &mut BTreeV2ChunkEditor,
        addr: u64,
    ) -> Result<&mut BTreeV2EditorNode> {
        editor
            .nodes
            .get_mut(&addr)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree node is not loaded".into()))
    }

    /// Allocate file space for a new node at the end of the file.
    fn allocate_btree_v2_editor_node(&mut self, editor: &BTreeV2ChunkEditor) -> Result<u64> {
        let node_size = Self::btree_v2_node_size(&editor.header)?;
        self.append_btree_v2_image(&vec![0; node_size])
    }

    /// Read and decode the node `node_ptr` points to unless the editor
    /// has it.
    fn load_btree_v2_editor_node(
        &self,
        editor: &mut BTreeV2ChunkEditor,
        node_ptr: &BuiltBTreeV2Node,
        depth: u16,
    ) -> Result<()> {
        if let Some(node) = editor.nodes.get(&node_ptr.addr) {
            if node.depth != depth {
                return Err(Error::InvalidFormat(
                    "v2 B-tree node depth does not match its parent".into(),
                ));
            }
            return Ok(());
        }
        if is_undef_addr(node_ptr.addr) {
            return Err(Error::InvalidFormat(
                "v2 B-tree node address is undefined".into(),
            ));
        }
        let nrecords = usize::from(node_ptr.nrecords);
        let record_size = usize::from(editor.header.record_size);
        let (pointer_size, child_all_size) = Self::btree_v2_editor_pointer_sizes(editor, depth)?;
        // The record count comes from the parent or the header; a node cannot
        // hold more than the capacity for its depth (verify_chksum callbacks).
        if nrecords > editor.node_info[usize::from(depth)].max_nrec {
            return Err(Error::InvalidFormat(
                "v2 B-tree node record count exceeds the node capacity".into(),
            ));
        }
        let overflow = || Error::InvalidFormat("v2 B-tree node image size overflow".into());
        let pointers = if depth == 0 { 0 } else { nrecords + 1 };
        let compact_len = nrecords
            .checked_mul(record_size)
            .and_then(|bytes| bytes.checked_add(pointers.checked_mul(pointer_size)?))
            .and_then(|bytes| bytes.checked_add(10))
            .ok_or_else(overflow)?;
        if compact_len > Self::btree_v2_node_size(&editor.header)? {
            return Err(Error::InvalidFormat(
                "v2 B-tree node records exceed the node size".into(),
            ));
        }
        let mut image = vec![0; compact_len];
        {
            let mut guard = self.inner.lock();
            guard.reader.seek(node_ptr.addr)?;
            guard.reader.read_bytes_into(&mut image)?;
        }
        let node = if depth == 0 {
            let records = Self::decode_btree_v2_leaf_image(&image, &editor.header, nrecords)?;
            BTreeV2EditorNode {
                depth,
                records,
                children: Vec::new(),
            }
        } else {
            let child_info = &editor.node_info[usize::from(depth) - 1];
            let (records, children) = Self::decode_btree_v2_internal_image(
                &image,
                &editor.header,
                nrecords,
                node_ptr.total_records,
                editor.sizeof_addr,
                pointer_size - editor.sizeof_addr - child_all_size,
                child_all_size,
                (child_info.max_nrec, child_info.cum_max_nrec),
            )?;
            BTreeV2EditorNode {
                depth,
                records,
                children,
            }
        };
        editor.nodes.insert(node_ptr.addr, node);
        Ok(())
    }

    /// The encoded size of a child pointer in an internal node at `depth`,
    /// and of its total-records field.
    fn btree_v2_editor_pointer_sizes(
        editor: &BTreeV2ChunkEditor,
        depth: u16,
    ) -> Result<(usize, usize)> {
        if depth == 0 {
            return Ok((0, 0));
        }
        let depth = usize::from(depth);
        if depth >= editor.node_info.len() {
            return Err(Error::InvalidFormat(
                "v2 B-tree node depth exceeds the tree depth".into(),
            ));
        }
        let child_nrec_size = Self::bytes_needed(Self::usize_to_u64(
            editor.node_info[0].max_nrec,
            "v2 B-tree leaf capacity",
        )?);
        let child_all_size = if depth > 1 {
            editor.node_info[depth - 1].cum_max_nrec_size
        } else {
            0
        };
        Ok((
            editor.sizeof_addr + child_nrec_size + child_all_size,
            child_all_size,
        ))
    }

    /// Check a node image's magic, version, type and checksum, returning
    /// its payload (`H5B2__cache_leaf_deserialize` / `_int_deserialize`).
    fn verify_btree_v2_node_image<'a>(
        image: &'a [u8],
        magic: &[u8; 4],
        header: &BTreeV2Header,
    ) -> Result<&'a [u8]> {
        let checksum_at = image
            .len()
            .checked_sub(4)
            .filter(|&at| at >= 6)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree node image is too short".into()))?;
        if &image[..4] != magic {
            return Err(Error::InvalidFormat("invalid v2 B-tree node magic".into()));
        }
        if image[4] != 0 || image[5] != header.tree_type {
            return Err(Error::InvalidFormat(
                "v2 B-tree node version or type does not match its header".into(),
            ));
        }
        let stored = u32::from_le_bytes(image[checksum_at..].try_into().expect("four bytes"));
        if checksum_metadata(&image[..checksum_at]) != stored {
            return Err(Error::InvalidFormat(
                "v2 B-tree node checksum does not match".into(),
            ));
        }
        Ok(&image[6..checksum_at])
    }

    fn decode_btree_v2_leaf_image(
        image: &[u8],
        header: &BTreeV2Header,
        nrecords: usize,
    ) -> Result<Vec<Vec<u8>>> {
        let payload = Self::verify_btree_v2_node_image(image, b"BTLF", header)?;
        let record_size = usize::from(header.record_size);
        if payload.len() != nrecords * record_size {
            return Err(Error::InvalidFormat(
                "v2 B-tree leaf size does not match its record count".into(),
            ));
        }
        Ok(payload
            .chunks_exact(record_size)
            .map(<[u8]>::to_vec)
            .collect())
    }

    /// `total_records` is the record total the parent recorded for this
    /// node; `child_capacity` is `(max_nrec, cum_max_nrec)` one level down.
    #[allow(clippy::too_many_arguments)]
    fn decode_btree_v2_internal_image(
        image: &[u8],
        header: &BTreeV2Header,
        nrecords: usize,
        total_records: u64,
        sizeof_addr: usize,
        child_nrec_size: usize,
        child_all_size: usize,
        child_capacity: (usize, u64),
    ) -> Result<(Vec<Vec<u8>>, Vec<BuiltBTreeV2Node>)> {
        let payload = Self::verify_btree_v2_node_image(image, b"BTIN", header)?;
        let record_size = usize::from(header.record_size);
        let (record_bytes, mut pointer_bytes) = payload
            .split_at_checked(nrecords * record_size)
            .ok_or_else(|| Error::InvalidFormat("truncated v2 B-tree internal node".into()))?;
        let records = record_bytes
            .chunks_exact(record_size)
            .map(<[u8]>::to_vec)
            .collect();
        let mut take = |len: usize| -> Result<u64> {
            let (field, rest) = pointer_bytes.split_at_checked(len).ok_or_else(|| {
                Error::InvalidFormat("truncated v2 B-tree internal node pointer".into())
            })?;
            pointer_bytes = rest;
            Self::read_le_uint(field)
        };
        let mut children = Vec::with_capacity(nrecords + 1);
        let mut tot_all_nrec = nrecords as u64;
        for _ in 0..=nrecords {
            let addr = take(sizeof_addr)?;
            let addr = if sizeof_addr < 8 && addr == (1u64 << (sizeof_addr * 8)) - 1 {
                u64::MAX
            } else {
                addr
            };
            if is_undef_addr(addr) {
                return Err(Error::InvalidFormat(
                    "v2 B-tree internal child address is undefined".into(),
                ));
            }
            let nrecords = Self::u64_to_usize(take(child_nrec_size)?, "v2 B-tree child records")?;
            if nrecords > child_capacity.0 {
                return Err(Error::InvalidFormat(
                    "v2 B-tree child node record count exceeds the node capacity".into(),
                ));
            }
            let nrecords = Self::usize_to_u16(nrecords, "v2 B-tree child records")?;
            let total_records = if child_all_size > 0 {
                take(child_all_size)?
            } else {
                u64::from(nrecords)
            };
            if total_records < u64::from(nrecords) || total_records > child_capacity.1 {
                return Err(Error::InvalidFormat(
                    "v2 B-tree child total record count is out of range".into(),
                ));
            }
            tot_all_nrec = tot_all_nrec.checked_add(total_records).ok_or_else(|| {
                Error::InvalidFormat("v2 B-tree internal node record total overflow".into())
            })?;
            children.push(BuiltBTreeV2Node {
                addr,
                nrecords,
                total_records,
            });
        }
        if tot_all_nrec != total_records {
            return Err(Error::InvalidFormat(
                "v2 B-tree internal node record totals do not match its parent".into(),
            ));
        }
        Ok((records, children))
    }
}
