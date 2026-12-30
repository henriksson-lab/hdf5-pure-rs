use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::fs;
use std::io::{BufReader, Read, Seek};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{Error, Result};
use crate::format::btree_v2;
use crate::format::checksum::checksum_lookup3;
use crate::format::fractal_heap::{FractalHeapHeader, FractalHeapManagedObjectCache};
use crate::format::messages::attribute::AttributeMessage;
use crate::format::messages::attribute_info::AttributeInfoMessage;
use crate::format::messages::dataspace::{DataspaceMessage, DataspaceType};
use crate::format::messages::datatype::{ByteOrder, DatatypeClass, DatatypeMessage};
use crate::format::object_header::{
    self, resolve_shared_payload, resolve_sohm_payload, ObjectHeader, RawMessage, MSG_ATTRIBUTE,
    MSG_FLAG_SHARED,
};
use crate::hl::dataspace::Dataspace;
use crate::hl::datatype::Datatype;
use crate::hl::file::{register_open_object, unregister_open_object, FileInner, OpenObjectKind};
use crate::io::reader::HdfReader;

/// An HDF5 attribute, parsed from an object header.
pub struct Attribute {
    pub msg: AttributeMessage,
    creation_order: Option<u64>,
    inner: Option<Arc<Mutex<FileInner<BufReader<fs::File>>>>>,
    object_id: Option<u64>,
}

/// Basic attribute metadata, mirroring the read-side subset of `H5Aget_info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttributeInfo {
    pub creation_order_valid: bool,
    pub creation_order: u64,
    pub char_encoding: u8,
    pub data_size: usize,
}

#[derive(Debug, Clone)]
pub struct AttributeTableEntry {
    pub attr: AttributeMessage,
    pub creation_order: Option<u64>,
    pub shared_refcount: u32,
}

#[derive(Debug, Clone, Default)]
pub struct AttributeTable {
    attrs: Vec<AttributeTableEntry>,
    version: u8,
    closed: bool,
}

impl AttributeTable {
    /// Create an empty attribute table at the latest (v3) attribute encoding.
    pub fn new() -> Self {
        Self {
            attrs: Vec::new(),
            version: 3,
            closed: false,
        }
    }

    /// Return an error if the table has been closed; otherwise `Ok(())`.
    fn ensure_open(&self) -> Result<()> {
        if self.closed {
            Err(Error::InvalidFormat("attribute table is closed".into()))
        } else {
            Ok(())
        }
    }

    /// Locate the slot of an attribute by exact name match.
    fn find_index(&self, name: &str) -> Option<usize> {
        self.attrs.iter().position(|entry| entry.attr.name == name)
    }

    /// Compute the next creation-order index to assign (one past the current
    /// maximum, saturating on overflow).
    fn next_creation_order(&self) -> u64 {
        self.attrs
            .iter()
            .filter_map(|entry| entry.creation_order)
            .max()
            .map_or(0, |value| value.saturating_add(1))
    }

    /// Iterate over table entries without cloning the attribute messages.
    pub fn iter(&self) -> Result<impl Iterator<Item = &AttributeTableEntry> + '_> {
        self.ensure_open()?;
        Ok(self.attrs.iter())
    }

    /// Iterate over table entry names as borrowed strings.
    pub fn names(&self) -> Result<impl Iterator<Item = &str> + '_> {
        self.ensure_open()?;
        Ok(self.attrs.iter().map(|entry| entry.attr.name.as_str()))
    }
}

/// Describe raw bytes as unsigned eight-bit elements, with a null dataspace
/// for an empty payload.
fn default_attribute_message(name: &str, data: Vec<u8>) -> Result<AttributeMessage> {
    let data_len = u64::try_from(data.len())
        .map_err(|_| Error::InvalidFormat("attribute data length exceeds u64".into()))?;
    let (space_type, dims) = if data.is_empty() {
        (DataspaceType::Null, Vec::new())
    } else {
        (DataspaceType::Simple, vec![data_len])
    };
    Ok(AttributeMessage {
        version: 3,
        name: name.to_string(),
        char_encoding: 0,
        datatype: DatatypeMessage {
            version: 1,
            class: DatatypeClass::FixedPoint,
            class_bits: [0, 0, 0],
            size: 1,
            properties: vec![0, 0, 8, 0],
        },
        dataspace: DataspaceMessage {
            version: 2,
            space_type,
            ndims: u8::from(!dims.is_empty()),
            dims,
            max_dims: None,
        },
        data,
    })
}

/// Initialize the attribute interface. Stub for parity with libhdf5's
/// `H5A_init` — no per-interface state to set up in this port.
#[allow(non_snake_case)]
pub fn H5A_init() -> bool {
    true
}

/// Package-level initialization hook. Mirrors `H5A__init_package`; defers
/// to `H5A_init` in this port.
#[allow(non_snake_case)]
pub fn H5A__init_package() -> bool {
    H5A_init()
}

/// First-phase interface shutdown. Mirrors `H5A_top_term_package`; nothing
/// to release in this port.
#[allow(non_snake_case)]
pub fn H5A_top_term_package() {}

/// Second-phase interface shutdown. Mirrors `H5A_term_package`; nothing to
/// release in this port.
#[allow(non_snake_case)]
pub fn H5A_term_package() {}

/// Insert a fully-built attribute message into `table`, rejecting duplicate
/// names and assigning the next available creation-order index. Mirrors the
/// internals of libhdf5's `H5A__create`.
#[allow(non_snake_case)]
pub fn H5A__create(table: &mut AttributeTable, attr: AttributeMessage) -> Result<()> {
    table.ensure_open()?;
    if table.find_index(&attr.name).is_some() {
        return Err(Error::InvalidFormat(format!(
            "attribute '{}' already exists",
            attr.name
        )));
    }
    let creation_order = Some(table.next_creation_order());
    table.attrs.push(AttributeTableEntry {
        attr,
        creation_order,
        shared_refcount: 1,
    });
    Ok(())
}

/// Create a named in-memory attribute from raw bytes using an unsigned-byte
/// datatype and a null dataspace when the payload is empty.
#[allow(non_snake_case)]
pub fn H5A__create_by_name(table: &mut AttributeTable, name: &str, data: Vec<u8>) -> Result<()> {
    H5A__create(table, default_attribute_message(name, data)?)
}

/// Common API entry point for attribute creation. Mirrors
/// `H5A__create_api_common`.
#[allow(non_snake_case)]
pub fn H5A__create_api_common(table: &mut AttributeTable, name: &str, data: Vec<u8>) -> Result<()> {
    H5A__create_by_name(table, name, data)
}

/// Common API entry point for attribute creation by object name. Mirrors
/// `H5A__create_by_name_api_common`.
#[allow(non_snake_case)]
pub fn H5A__create_by_name_api_common(
    table: &mut AttributeTable,
    name: &str,
    data: Vec<u8>,
) -> Result<()> {
    H5A__create_by_name(table, name, data)
}

/// Look up an attribute by name and borrow its table entry.
#[allow(non_snake_case)]
pub fn H5A__open_common_ref<'a>(
    table: &'a AttributeTable,
    name: &str,
) -> Result<&'a AttributeTableEntry> {
    table.ensure_open()?;
    table
        .attrs
        .iter()
        .find(|entry| entry.attr.name == name)
        .ok_or_else(|| Error::InvalidFormat(format!("attribute '{name}' not found")))
}

/// Open an attribute by name, borrowing the table entry.
#[allow(non_snake_case)]
pub fn H5A__open_ref<'a>(table: &'a AttributeTable, name: &str) -> Result<&'a AttributeTableEntry> {
    H5A__open_common_ref(table, name)
}

/// Common API entry point for borrowing an attribute by name.
#[allow(non_snake_case)]
pub fn H5A__open_api_common_ref<'a>(
    table: &'a AttributeTable,
    name: &str,
) -> Result<&'a AttributeTableEntry> {
    H5A__open_common_ref(table, name)
}

/// Common API entry point for borrowing an attribute on a named object.
#[allow(non_snake_case)]
pub fn H5A__open_by_name_api_common_ref<'a>(
    table: &'a AttributeTable,
    name: &str,
) -> Result<&'a AttributeTableEntry> {
    H5A__open_common_ref(table, name)
}

/// Open an attribute by its index, borrowing the table entry.
#[allow(non_snake_case)]
pub fn H5A__open_by_idx_ref(table: &AttributeTable, index: usize) -> Result<&AttributeTableEntry> {
    table.ensure_open()?;
    table
        .attrs
        .get(index)
        .ok_or_else(|| Error::InvalidFormat(format!("attribute index {index} out of range")))
}

/// Common API entry point for borrowing an attribute by index.
#[allow(non_snake_case)]
pub fn H5A__open_by_idx_api_common_ref(
    table: &AttributeTable,
    index: usize,
) -> Result<&AttributeTableEntry> {
    H5A__open_by_idx_ref(table, index)
}

/// Return the attribute's name. Mirrors `H5A__get_name`.
#[allow(non_snake_case)]
pub fn H5A__get_name(entry: &AttributeTableEntry) -> &str {
    &entry.attr.name
}

/// Retrieve an attribute's name. Mirrors `H5Aget_name`.
#[allow(non_snake_case)]
pub fn H5Aget_name(entry: &AttributeTableEntry) -> &str {
    H5A__get_name(entry)
}

/// Borrow the dataspace message of an attribute.
#[allow(non_snake_case)]
pub fn H5A_get_space_ref(entry: &AttributeTableEntry) -> &DataspaceMessage {
    &entry.attr.dataspace
}

/// Borrow the datatype message of an attribute.
#[allow(non_snake_case)]
pub fn H5A__get_type_ref(entry: &AttributeTableEntry) -> &DatatypeMessage {
    &entry.attr.datatype
}

/// Borrow the datatype for an attribute.
#[allow(non_snake_case)]
pub fn H5Aget_type_ref(entry: &AttributeTableEntry) -> &DatatypeMessage {
    H5A__get_type_ref(entry)
}

/// Return a copy of the attribute's creation property list. Mirrors
/// `H5A__get_create_plist`.
#[allow(non_snake_case)]
pub fn H5A__get_create_plist(
    entry: &AttributeTableEntry,
) -> crate::hl::plist::attribute_create::AttributeCreate {
    let attr = Attribute {
        msg: entry.attr.clone(),
        creation_order: entry.creation_order,
        inner: None,
        object_id: None,
    };
    attr.create_plist()
}

/// Get a copy of the creation property list for an attribute. Mirrors
/// `H5Aget_create_plist`.
#[allow(non_snake_case)]
pub fn H5Aget_create_plist(
    entry: &AttributeTableEntry,
) -> crate::hl::plist::attribute_create::AttributeCreate {
    H5A__get_create_plist(entry)
}

/// Retrieve metadata about an attribute (creation order, character encoding,
/// data size). Mirrors `H5A__get_info`.
#[allow(non_snake_case)]
pub fn H5A__get_info(entry: &AttributeTableEntry) -> AttributeInfo {
    AttributeInfo {
        creation_order_valid: entry.creation_order.is_some(),
        creation_order: entry.creation_order.unwrap_or(0),
        char_encoding: entry.attr.char_encoding,
        data_size: entry.attr.data.len(),
    }
}

/// Retrieve information about an attribute looked up by name. Mirrors
/// `H5Aget_info_by_name`.
#[allow(non_snake_case)]
pub fn H5Aget_info_by_name(table: &AttributeTable, name: &str) -> Result<AttributeInfo> {
    H5A__open_common_ref(table, name).map(H5A__get_info)
}

/// Borrow the attribute's raw value bytes without copying.
#[allow(non_snake_case)]
pub fn H5A__read_bytes(entry: &AttributeTableEntry) -> &[u8] {
    &entry.attr.data
}

/// Copy the attribute's raw bytes into caller-provided storage. Mirrors the
/// caller-buffer shape of `H5Aread`.
#[allow(non_snake_case)]
pub fn H5A__read_into(entry: &AttributeTableEntry, out: &mut [u8]) -> Result<()> {
    if out.len() != entry.attr.data.len() {
        return Err(Error::InvalidFormat(format!(
            "attribute output buffer has {} bytes, expected {}",
            out.len(),
            entry.attr.data.len()
        )));
    }
    out.copy_from_slice(&entry.attr.data);
    Ok(())
}

/// Replace the declared value bytes or the existing raw span, including any
/// alignment bytes. An incompatible length leaves the attribute unchanged.
#[allow(non_snake_case)]
pub fn H5A__write(entry: &mut AttributeTableEntry, data: &[u8]) {
    let _ = write_attribute_bytes(entry, data);
}

fn write_attribute_bytes(entry: &mut AttributeTableEntry, data: &[u8]) -> Result<()> {
    let value_size = entry.attr.data_size()?;
    let raw = &mut entry.attr.data;
    if data.len() < value_size || (data.len() != value_size && data.len() != raw.len()) {
        return Err(Error::InvalidFormat(format!(
            "attribute '{}' cannot be written with {} bytes (declared value size is {value_size})",
            entry.attr.name,
            data.len()
        )));
    }
    if raw.len() < data.len() {
        raw.resize(data.len(), 0);
    }
    raw[..data.len()].copy_from_slice(data);
    Ok(())
}

/// Borrow an attribute table entry where ownership is not required.
#[allow(non_snake_case)]
pub fn H5A__copy_ref(entry: &AttributeTableEntry) -> &AttributeTableEntry {
    entry
}

/// Copy an attribute table entry into caller-provided storage.
#[allow(non_snake_case)]
pub fn H5A__copy_into(entry: &AttributeTableEntry, out: &mut AttributeTableEntry) {
    out.clone_from(entry);
}

/// Release the shared part of an attribute, dropping its reference count to
/// zero. Mirrors `H5A__shared_free`.
#[allow(non_snake_case)]
pub fn H5A__shared_free(entry: &mut AttributeTableEntry) {
    entry.shared_refcount = 0;
}

/// Called when the ref count reaches zero on an attribute's ID. Mirrors
/// `H5A__close_cb`.
#[allow(non_snake_case)]
pub fn H5A__close_cb(entry: &mut AttributeTableEntry) {
    entry.shared_refcount = entry.shared_refcount.saturating_sub(1);
}

/// Release an attribute and its associated resources. Mirrors `H5A__close`.
#[allow(non_snake_case)]
pub fn H5A__close(entry: &mut AttributeTableEntry) {
    H5A__close_cb(entry);
}

/// Return the object location for the attribute's parent object. Mirrors
/// `H5A_oloc`; always `None` in this port because table entries don't carry
/// the back-reference.
#[allow(non_snake_case)]
pub fn H5A_oloc(_entry: &AttributeTableEntry) -> Option<u64> {
    None
}

/// Return the group hierarchy name for the attribute (here, just the
/// attribute name itself). Mirrors `H5A_nameof`.
#[allow(non_snake_case)]
pub fn H5A_nameof(entry: &AttributeTableEntry) -> &str {
    H5A__get_name(entry)
}

/// Check whether an attribute with the given name exists. Mirrors
/// `H5A__exists_by_name`.
#[allow(non_snake_case)]
pub fn H5A__exists_by_name(table: &AttributeTable, name: &str) -> Result<bool> {
    table.ensure_open()?;
    Ok(table.find_index(name).is_some())
}

/// Common API entry point for `H5Aexists`. Mirrors `H5A__exists_api_common`.
#[allow(non_snake_case)]
pub fn H5A__exists_api_common(table: &AttributeTable, name: &str) -> Result<bool> {
    H5A__exists_by_name(table, name)
}

/// Common API entry point for `H5Aexists_by_name`. Mirrors
/// `H5A__exists_by_name_api_common`.
#[allow(non_snake_case)]
pub fn H5A__exists_by_name_api_common(table: &AttributeTable, name: &str) -> Result<bool> {
    H5A__exists_by_name(table, name)
}

/// Visit compact-storage attributes without materializing a cloned table.
#[allow(non_snake_case)]
pub fn H5A__compact_visit_table<F>(table: &AttributeTable, mut visitor: F) -> Result<()>
where
    F: FnMut(&AttributeTableEntry) -> Result<()>,
{
    table.ensure_open()?;
    for entry in &table.attrs {
        visitor(entry)?;
    }
    Ok(())
}

/// Object-header iterator callback that borrows a compact attribute entry.
#[allow(non_snake_case)]
pub fn H5A__compact_build_table_cb_ref(entry: &AttributeTableEntry) -> &AttributeTableEntry {
    entry
}

/// Visit dense-storage attributes without materializing a cloned table.
#[allow(non_snake_case)]
pub fn H5A__dense_visit_table<F>(table: &AttributeTable, visitor: F) -> Result<()>
where
    F: FnMut(&AttributeTableEntry) -> Result<()>,
{
    H5A__compact_visit_table(table, visitor)
}

/// Callback used while visiting dense storage without cloning the entry.
#[allow(non_snake_case)]
pub fn H5A__dense_build_table_cb_ref(entry: &AttributeTableEntry) -> &AttributeTableEntry {
    entry
}

/// Comparator that orders attributes by name in decreasing alphabetic order.
/// Mirrors `H5A__attr_cmp_name_dec`.
#[allow(non_snake_case)]
pub fn H5A__attr_cmp_name_dec(
    left: &AttributeTableEntry,
    right: &AttributeTableEntry,
) -> std::cmp::Ordering {
    right.attr.name.cmp(&left.attr.name)
}

/// Comparator that orders attributes by creation order, decreasing.
/// Mirrors `H5A__attr_cmp_corder_dec`.
#[allow(non_snake_case)]
pub fn H5A__attr_cmp_corder_dec(
    left: &AttributeTableEntry,
    right: &AttributeTableEntry,
) -> std::cmp::Ordering {
    right.creation_order.cmp(&left.creation_order)
}

/// Return the number of attributes attached to the object. Mirrors
/// `H5A__get_ainfo` (which retrieves the AINFO message and resolves the
/// attribute count for either compact or dense storage).
#[allow(non_snake_case)]
pub fn H5A__get_ainfo(table: &AttributeTable) -> Result<usize> {
    table.ensure_open()?;
    Ok(table.attrs.len())
}

/// Retrieve the borrowed name of the attribute at `index` in iteration order.
#[allow(non_snake_case)]
pub fn H5Aget_name_by_idx_ref(table: &AttributeTable, index: usize) -> Result<&str> {
    Ok(H5A__open_by_idx_ref(table, index)?.attr.name.as_str())
}

/// Asynchronous variant of `H5Aexists`. Mirrors `H5Aexists_async`; this
/// port runs the query synchronously.
#[allow(non_snake_case)]
pub fn H5Aexists_async(table: &AttributeTable, name: &str) -> Result<bool> {
    H5A__exists_by_name(table, name)
}

/// Asynchronous variant of `H5Aexists_by_name`. Mirrors
/// `H5Aexists_by_name_async`; this port runs the query synchronously.
#[allow(non_snake_case)]
pub fn H5Aexists_by_name_async(table: &AttributeTable, name: &str) -> Result<bool> {
    H5A__exists_by_name(table, name)
}

/// Set the on-disk encoding version for new attributes in this table.
/// Mirrors `H5A__set_version`.
#[allow(non_snake_case)]
pub fn H5A__set_version(table: &mut AttributeTable, version: u8) {
    table.version = version;
}

/// Borrow an attribute during parent-object copy planning.
#[allow(non_snake_case)]
pub fn H5A__attr_copy_file_ref(entry: &AttributeTableEntry) -> &AttributeTableEntry {
    entry
}

/// Copy an attribute into caller-provided storage during parent-object copy.
#[allow(non_snake_case)]
pub fn H5A__attr_copy_file_into(entry: &AttributeTableEntry, out: &mut AttributeTableEntry) {
    out.clone_from(entry);
}

/// Finish copying an attribute between files (bumps shared refcount).
/// Mirrors `H5A__attr_post_copy_file`.
#[allow(non_snake_case)]
pub fn H5A__attr_post_copy_file(entry: &mut AttributeTableEntry) {
    entry.shared_refcount = entry.shared_refcount.saturating_add(1);
}

/// Per-attribute callback for the dense post-copy pass. Mirrors
/// `H5A__dense_post_copy_file_cb`.
#[allow(non_snake_case)]
pub fn H5A__dense_post_copy_file_cb(entry: &mut AttributeTableEntry) {
    H5A__attr_post_copy_file(entry);
}

/// Run the dense post-copy callback over every attribute in the table.
/// Mirrors `H5A__dense_post_copy_file_all`.
#[allow(non_snake_case)]
pub fn H5A__dense_post_copy_file_all(table: &mut AttributeTable) {
    for entry in &mut table.attrs {
        H5A__dense_post_copy_file_cb(entry);
    }
}

/// Iterate over borrowed attribute names in stored order.
#[allow(non_snake_case)]
pub fn H5A__iter_names(table: &AttributeTable) -> Result<impl Iterator<Item = &str> + '_> {
    table.names()
}

/// Invoke `visitor` for each borrowed attribute name in stored order.
#[allow(non_snake_case)]
pub fn H5A__iterate_common_cb<F>(table: &AttributeTable, mut visitor: F) -> Result<()>
where
    F: FnMut(&str) -> Result<()>,
{
    table.ensure_open()?;
    for entry in &table.attrs {
        visitor(&entry.attr.name)?;
    }
    Ok(())
}

/// Iterate over borrowed attribute names of an object.
#[allow(non_snake_case)]
pub fn H5A__iterate_cb<F>(table: &AttributeTable, visitor: F) -> Result<()>
where
    F: FnMut(&str) -> Result<()>,
{
    H5A__iterate_common_cb(table, visitor)
}

/// Iterate over borrowed attribute names of an object identified by name.
#[allow(non_snake_case)]
pub fn H5Aiterate_by_name_cb<F>(table: &AttributeTable, visitor: F) -> Result<()>
where
    F: FnMut(&str) -> Result<()>,
{
    H5A__iterate_common_cb(table, visitor)
}

/// Remove the attribute at the given index from the table and return it.
/// Mirrors `H5A__delete_by_idx`.
#[allow(non_snake_case)]
pub fn H5A__delete_by_idx(table: &mut AttributeTable, index: usize) -> Result<AttributeTableEntry> {
    table.ensure_open()?;
    if index >= table.attrs.len() {
        return Err(Error::InvalidFormat(format!(
            "attribute index {index} out of range"
        )));
    }
    Ok(table.attrs.remove(index))
}

/// Public entry point to delete an attribute by index. Mirrors
/// `H5Adelete_by_idx`.
#[allow(non_snake_case)]
pub fn H5Adelete_by_idx(table: &mut AttributeTable, index: usize) -> Result<AttributeTableEntry> {
    H5A__delete_by_idx(table, index)
}

/// Delete an attribute by name. Mirrors `H5Adelete`.
#[allow(non_snake_case)]
pub fn H5Adelete(table: &mut AttributeTable, name: &str) -> Result<AttributeTableEntry> {
    let index = table
        .find_index(name)
        .ok_or_else(|| Error::InvalidFormat(format!("attribute '{name}' not found")))?;
    H5A__delete_by_idx(table, index)
}

/// Delete an attribute by name on a named object. Mirrors
/// `H5Adelete_by_name`.
#[allow(non_snake_case)]
pub fn H5Adelete_by_name(table: &mut AttributeTable, name: &str) -> Result<AttributeTableEntry> {
    H5Adelete(table, name)
}

/// Private version of `H5Adelete_by_name`. Mirrors `H5A__delete_by_name`.
#[allow(non_snake_case)]
pub fn H5A__delete_by_name(table: &mut AttributeTable, name: &str) -> Result<AttributeTableEntry> {
    H5Adelete_by_name(table, name)
}

/// Rename an attribute in place, rejecting collisions with an existing
/// attribute of the new name. Mirrors `H5A__rename_common`.
#[allow(non_snake_case)]
pub fn H5A__rename_common(
    table: &mut AttributeTable,
    old_name: &str,
    new_name: &str,
) -> Result<()> {
    table.ensure_open()?;
    if table.find_index(new_name).is_some() {
        return Err(Error::InvalidFormat(format!(
            "attribute '{new_name}' already exists"
        )));
    }
    let index = table
        .find_index(old_name)
        .ok_or_else(|| Error::InvalidFormat(format!("attribute '{old_name}' not found")))?;
    table.attrs[index].attr.name = new_name.to_string();
    Ok(())
}

/// Common API entry point for `H5Arename`. Mirrors `H5A__rename_api_common`.
#[allow(non_snake_case)]
pub fn H5A__rename_api_common(
    table: &mut AttributeTable,
    old_name: &str,
    new_name: &str,
) -> Result<()> {
    H5A__rename_common(table, old_name, new_name)
}

/// Common API entry point for `H5Arename_by_name`. Mirrors
/// `H5A__rename_by_name_api_common`.
#[allow(non_snake_case)]
pub fn H5A__rename_by_name_api_common(
    table: &mut AttributeTable,
    old_name: &str,
    new_name: &str,
) -> Result<()> {
    H5A__rename_common(table, old_name, new_name)
}

/// Private version of `H5Arename_by_name`. Mirrors `H5A__rename_by_name`.
#[allow(non_snake_case)]
pub fn H5A__rename_by_name(
    table: &mut AttributeTable,
    old_name: &str,
    new_name: &str,
) -> Result<()> {
    H5A__rename_common(table, old_name, new_name)
}

/// Callback invoked when an attribute is located in a dense index, borrowing
/// the matching entry.
#[allow(non_snake_case)]
pub fn H5A__dense_fnd_cb_ref<'a>(
    table: &'a AttributeTable,
    name: &str,
) -> Result<Option<&'a AttributeTableEntry>> {
    table.ensure_open()?;
    Ok(table.attrs.iter().find(|entry| entry.attr.name == name))
}

/// Open an attribute stored in dense storage by name, borrowing the entry.
#[allow(non_snake_case)]
pub fn H5A__dense_open_ref<'a>(
    table: &'a AttributeTable,
    name: &str,
) -> Result<&'a AttributeTableEntry> {
    H5A__open_common_ref(table, name)
}

/// Insert a new attribute into dense storage. Mirrors `H5A__dense_insert`.
#[allow(non_snake_case)]
pub fn H5A__dense_insert(table: &mut AttributeTable, attr: AttributeMessage) -> Result<()> {
    H5A__create(table, attr)
}

/// v2 B-tree modify callback that borrows the encoded name bytes.
#[allow(non_snake_case)]
pub fn H5A__dense_write_bt2_cb_bytes(entry: &AttributeTableEntry) -> &[u8] {
    H5A__dense_btree2_name_encode_bytes(entry)
}

/// Update the value of an existing dense attribute, preserving its datatype,
/// dataspace and table entry metadata. Mirrors `H5A__dense_write`.
#[allow(non_snake_case)]
pub fn H5A__dense_write(table: &mut AttributeTable, attr: AttributeMessage) -> Result<()> {
    table.ensure_open()?;
    let index = table
        .find_index(&attr.name)
        .ok_or_else(|| Error::InvalidFormat(format!("attribute '{}' not found", attr.name)))?;
    let entry = &mut table.attrs[index];
    let current_type = &entry.attr.datatype;
    let new_type = &attr.datatype;
    if current_type.class != new_type.class
        || current_type.size != new_type.size
        || current_type.class_bits != new_type.class_bits
        || current_type.properties != new_type.properties
    {
        return Err(Error::InvalidFormat(format!(
            "replacement datatype differs for attribute '{}'",
            attr.name
        )));
    }

    let current_space = &entry.attr.dataspace;
    let new_space = &attr.dataspace;
    if current_space.space_type != new_space.space_type
        || current_space.ndims != new_space.ndims
        || current_space.dims != new_space.dims
    {
        return Err(Error::InvalidFormat(format!(
            "replacement dataspace differs for attribute '{}'",
            attr.name
        )));
    }
    write_attribute_bytes(entry, &attr.data)
}

/// Fractal-heap callback that borrows the attribute entry.
#[allow(non_snake_case)]
pub fn H5A__dense_copy_fh_cb_ref(entry: &AttributeTableEntry) -> &AttributeTableEntry {
    entry
}

/// Iterate over dense-storage attributes with borrowed names.
#[allow(non_snake_case)]
pub fn H5A__dense_iterate_cb<F>(table: &AttributeTable, visitor: F) -> Result<()>
where
    F: FnMut(&str) -> Result<()>,
{
    H5A__iterate_common_cb(table, visitor)
}

/// v2 B-tree callback that borrows the dense storage name-index key.
#[allow(non_snake_case)]
pub fn H5A__dense_iterate_bt2_cb_ref(entry: &AttributeTableEntry) -> &str {
    entry.attr.name.as_str()
}

/// Check whether an attribute exists in dense storage. Mirrors
/// `H5A__dense_exists`.
#[allow(non_snake_case)]
pub fn H5A__dense_exists(table: &AttributeTable, name: &str) -> Result<bool> {
    H5A__exists_by_name(table, name)
}

/// v2 B-tree callback used when removing an entry from dense storage.
/// Mirrors `H5A__dense_remove_bt2_cb`.
#[allow(non_snake_case)]
pub fn H5A__dense_remove_bt2_cb(
    table: &mut AttributeTable,
    name: &str,
) -> Result<AttributeTableEntry> {
    H5Adelete(table, name)
}

/// Remove an attribute from dense storage by name. Mirrors
/// `H5A__dense_remove`.
#[allow(non_snake_case)]
pub fn H5A__dense_remove(table: &mut AttributeTable, name: &str) -> Result<AttributeTableEntry> {
    H5Adelete(table, name)
}

/// v2 B-tree callback used when removing an entry by index. Mirrors
/// `H5A__dense_remove_by_idx_bt2_cb`.
#[allow(non_snake_case)]
pub fn H5A__dense_remove_by_idx_bt2_cb(
    table: &mut AttributeTable,
    index: usize,
) -> Result<AttributeTableEntry> {
    H5A__delete_by_idx(table, index)
}

/// Remove an attribute from dense storage by index. Mirrors
/// `H5A__dense_remove_by_idx`.
#[allow(non_snake_case)]
pub fn H5A__dense_remove_by_idx(
    table: &mut AttributeTable,
    index: usize,
) -> Result<AttributeTableEntry> {
    H5A__delete_by_idx(table, index)
}

/// Tear down all dense-storage structures for attributes on an object.
/// Mirrors `H5A__dense_delete`.
#[allow(non_snake_case)]
pub fn H5A__dense_delete(table: &mut AttributeTable) {
    table.attrs.clear();
}

/// Test hook: true if the attribute is currently shared (refcount > 1).
/// Mirrors `H5A__is_shared_test`.
#[allow(non_snake_case)]
pub fn H5A__is_shared_test(entry: &AttributeTableEntry) -> bool {
    entry.shared_refcount > 1
}

/// Test hook: return the current shared refcount of an attribute. Mirrors
/// `H5A__get_shared_rc_test`.
#[allow(non_snake_case)]
pub fn H5A__get_shared_rc_test(entry: &AttributeTableEntry) -> u32 {
    entry.shared_refcount
}

/// Compare two attributes by name, used as a fractal-heap object comparator
/// for dense attribute storage. Mirrors `H5A__dense_fh_name_cmp`.
#[allow(non_snake_case)]
pub fn H5A__dense_fh_name_cmp(
    left: &AttributeTableEntry,
    right: &AttributeTableEntry,
) -> std::cmp::Ordering {
    left.attr.name.cmp(&right.attr.name)
}

/// Borrow user information for the dense-storage name v2 B-tree.
#[allow(non_snake_case)]
pub fn H5A__dense_btree2_name_store_bytes(entry: &AttributeTableEntry) -> &[u8] {
    H5A__dense_btree2_name_encode_bytes(entry)
}

/// Compare two name-index v2 B-tree records by attribute name. Mirrors
/// `H5A__dense_btree2_name_compare`.
#[allow(non_snake_case)]
pub fn H5A__dense_btree2_name_compare(
    left: &AttributeTableEntry,
    right: &AttributeTableEntry,
) -> std::cmp::Ordering {
    left.attr.name.cmp(&right.attr.name)
}

/// Borrow the native name-index v2 B-tree record bytes.
#[allow(non_snake_case)]
pub fn H5A__dense_btree2_name_encode_bytes(entry: &AttributeTableEntry) -> &[u8] {
    entry.attr.name.as_bytes()
}

/// Store creation-order B-tree record bytes into caller-provided storage.
#[allow(non_snake_case)]
pub fn H5A__dense_btree2_corder_store_into(
    entry: &AttributeTableEntry,
    out: &mut [u8],
) -> Result<()> {
    H5A__dense_btree2_corder_encode_into(entry, out)
}

/// Compare two creation-order v2 B-tree records. Mirrors
/// `H5A__dense_btree2_corder_compare`.
#[allow(non_snake_case)]
pub fn H5A__dense_btree2_corder_compare(
    left: &AttributeTableEntry,
    right: &AttributeTableEntry,
) -> std::cmp::Ordering {
    left.creation_order.cmp(&right.creation_order)
}

/// Encode the creation-order v2 B-tree record into caller-provided storage.
#[allow(non_snake_case)]
pub fn H5A__dense_btree2_corder_encode_into(
    entry: &AttributeTableEntry,
    out: &mut [u8],
) -> Result<()> {
    let bytes = entry.creation_order.unwrap_or(0).to_le_bytes();
    if out.len() != bytes.len() {
        return Err(Error::InvalidFormat(format!(
            "creation-order output buffer has {} bytes, expected {}",
            out.len(),
            bytes.len()
        )));
    }
    out.copy_from_slice(&bytes);
    Ok(())
}

/// Write a creation-order v2 B-tree record debug representation into
/// caller-provided formatting storage.
#[allow(non_snake_case)]
pub fn H5A__dense_btree2_corder_fmt(
    entry: &AttributeTableEntry,
    out: &mut impl fmt::Write,
) -> fmt::Result {
    write!(
        out,
        "AttributeCOrder(name={}, corder={})",
        entry.attr.name,
        entry.creation_order.unwrap_or(0)
    )
}

impl std::fmt::Debug for Attribute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Attribute")
            .field("msg", &self.msg)
            .finish_non_exhaustive()
    }
}

impl Clone for Attribute {
    fn clone(&self) -> Self {
        let object_id = self
            .inner
            .as_ref()
            .map(|inner| register_open_object(inner, OpenObjectKind::Attribute));
        Self {
            msg: self.msg.clone(),
            creation_order: self.creation_order,
            inner: self.inner.clone(),
            object_id,
        }
    }
}

impl Drop for Attribute {
    fn drop(&mut self) {
        if let (Some(inner), Some(object_id)) = (self.inner.as_ref(), self.object_id) {
            unregister_open_object(inner, object_id);
        }
    }
}

impl Attribute {
    /// Construct an `Attribute` handle from a decoded message and register
    /// the new handle with the owning file's open-object tracker.
    pub(crate) fn from_message(
        msg: AttributeMessage,
        creation_order: Option<u64>,
        inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    ) -> Self {
        let object_id = Some(register_open_object(inner, OpenObjectKind::Attribute));
        Self {
            msg,
            creation_order,
            inner: Some(inner.clone()),
            object_id,
        }
    }

    /// Get the attribute name.
    pub fn name(&self) -> &str {
        &self.msg.name
    }

    /// Return this attribute handle's high-level object id, when the attribute
    /// came from an open file.
    pub fn object_id(&self) -> Option<u64> {
        self.object_id
    }

    /// Attribute creation order if tracked by the file.
    pub fn creation_order(&self) -> Option<u64> {
        self.creation_order
    }

    /// Get basic attribute metadata.
    pub fn info(&self) -> AttributeInfo {
        AttributeInfo {
            creation_order_valid: self.creation_order.is_some(),
            creation_order: self.creation_order.unwrap_or(0),
            char_encoding: self.msg.char_encoding,
            data_size: self.msg.data.len(),
        }
    }

    /// Get attribute creation properties.
    pub fn create_plist(&self) -> crate::hl::plist::attribute_create::AttributeCreate {
        crate::hl::plist::attribute_create::AttributeCreate::from_attribute(self)
    }

    /// Get the raw data bytes of the attribute value.
    pub fn raw_data(&self) -> &[u8] {
        &self.msg.data
    }

    /// Copy the raw data bytes of the attribute value into caller-provided storage.
    pub fn read_raw_into(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.msg.data.len() {
            return Err(Error::InvalidFormat(format!(
                "attribute raw output buffer has {} bytes, expected {}",
                out.len(),
                self.msg.data.len()
            )));
        }
        out.copy_from_slice(&self.msg.data);
        Ok(())
    }

    fn typed_data(&self) -> Result<&[u8]> {
        // Object-header alignment can leave bytes after the declared value.
        // Raw access retains them, while typed reads use the dataspace size.
        checked_window(
            &self.msg.data,
            0,
            self.msg.data_size()?,
            "attribute typed data",
        )
    }

    /// Get the datatype size in bytes.
    pub fn element_size(&self) -> usize {
        match usize::try_from(self.msg.datatype.size) {
            Ok(size) => size,
            Err(_) => usize::MAX,
        }
    }

    /// Get the shape of the attribute.
    pub fn shape(&self) -> &[u64] {
        &self.msg.dataspace.dims
    }

    /// Get the parsed datatype descriptor for this attribute.
    pub fn dtype(&self) -> Datatype {
        Datatype::from_message(self.msg.datatype.clone())
    }

    /// Get the parsed dataspace descriptor for this attribute.
    pub fn space(&self) -> Dataspace {
        Dataspace::from_message(self.msg.dataspace.clone())
    }

    /// Return the parsed low-level datatype message for this attribute.
    pub fn raw_datatype_message(&self) -> DatatypeMessage {
        self.msg.datatype.clone()
    }

    /// Borrow the parsed low-level datatype message for this attribute.
    pub fn raw_datatype_message_ref(&self) -> &DatatypeMessage {
        &self.msg.datatype
    }

    /// Return the parsed low-level dataspace message for this attribute.
    pub fn raw_dataspace_message(&self) -> DataspaceMessage {
        self.msg.dataspace.clone()
    }

    /// Borrow the parsed low-level dataspace message for this attribute.
    pub fn raw_dataspace_message_ref(&self) -> &DataspaceMessage {
        &self.msg.dataspace
    }

    /// Try to read the attribute as a single f64 scalar.
    pub fn read_scalar_f64(&self) -> Option<f64> {
        self.read_scalar::<f64>().ok()
    }

    /// Try to read the attribute as a single i64 scalar.
    pub fn read_scalar_i64(&self) -> Option<i64> {
        self.read_scalar::<i64>().ok()
    }

    /// Read a scalar FALSE/TRUE enum attribute as a Rust boolean.
    pub fn read_scalar_bool(&self) -> Result<bool> {
        if self.msg.datatype.class != DatatypeClass::Enum {
            return Err(Error::Unsupported(format!(
                "attribute '{}' is not a FALSE/TRUE enum attribute",
                self.msg.name
            )));
        }
        let elem_size = self.element_size();
        let base = self.msg.datatype.enum_base()?;
        let packed = base.bit_offset().unwrap_or(0) != 0
            || base
                .precision()
                .is_some_and(|precision| usize::from(precision) != elem_size.saturating_mul(8));
        let false_value = self.msg.datatype.enum_valueof("FALSE")?;
        let true_value = self.msg.datatype.enum_valueof("TRUE")?;
        let false_is_zero = match false_value {
            Some(0) => true,
            Some(stored) if packed && (1..=8).contains(&elem_size) => {
                // Enum member metadata retains its on-disk representation.
                // Recover the base type's bytes before interpreting the label.
                let conversion = crate::hl::conversion::ReadConversion::for_dataset::<u64>(&base)?;
                let logical = if base.byte_order() == Some(ByteOrder::BigEndian) {
                    conversion
                        .bytes_to_scalar_from_slice::<u64>(&stored.to_be_bytes()[8 - elem_size..])?
                } else {
                    conversion
                        .bytes_to_scalar_from_slice::<u64>(&stored.to_le_bytes()[..elem_size])?
                };
                logical == 0
            }
            _ => false,
        };
        if !false_is_zero || true_value.is_none() {
            return Err(Error::Unsupported(format!(
                "attribute '{}' is not a FALSE/TRUE enum attribute",
                self.msg.name
            )));
        }

        if elem_size == 0 {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' has zero-sized enum datatype",
                self.msg.name
            )));
        }
        let data = self.typed_data()?;
        if data.len() != elem_size {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' boolean scalar has {} bytes, expected {elem_size}",
                self.msg.name,
                data.len()
            )));
        }

        if packed {
            Ok(self.read_scalar::<u128>()? != 0)
        } else {
            Ok(data.iter().any(|&byte| byte != 0))
        }
    }

    /// Read the attribute value as a typed Vec.
    pub fn read<T: crate::hl::types::H5Type>(&self) -> crate::Result<Vec<T>> {
        self.read_vec()
    }

    fn read_vec<T: crate::hl::types::H5Type>(&self) -> crate::Result<Vec<T>> {
        let conversion =
            crate::hl::conversion::ReadConversion::for_dataset::<T>(&self.msg.datatype)?;
        let data = self.typed_data()?;
        let elem_size = self.element_size();
        let count = if elem_size == 0 {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' has zero-sized datatype",
                self.msg.name
            )));
        } else {
            data.len() / elem_size
        };
        if !data.len().is_multiple_of(elem_size) {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' data length {} is not a multiple of element size {}",
                self.msg.name,
                data.len(),
                elem_size
            )));
        }

        if conversion.is_same_size_bytes() {
            let mut values = Vec::<T>::with_capacity(count);
            let raw_out = crate::hl::types::initialized_spare_bytes(
                &mut values.spare_capacity_mut()[..count],
            );
            raw_out.copy_from_slice(data);
            conversion.convert_bytes_in_place(raw_out);
            T::validate_byte_slice(raw_out)?;
            unsafe {
                values.set_len(count);
            }
            return Ok(values);
        }

        let mut values = Vec::with_capacity(count);
        for chunk in data.chunks_exact(elem_size) {
            values.push(conversion.bytes_to_scalar_from_slice(chunk)?);
        }
        Ok(values)
    }

    /// Read the attribute value into caller-provided typed storage.
    pub fn read_into<T: crate::hl::types::H5Type>(&self, out: &mut [T]) -> crate::Result<()> {
        let conversion =
            crate::hl::conversion::ReadConversion::for_dataset::<T>(&self.msg.datatype)?;
        let data = self.typed_data()?;
        let elem_size = self.element_size();
        let count = if elem_size == 0 {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' has zero-sized datatype",
                self.msg.name
            )));
        } else {
            data.len() / elem_size
        };
        if !data.len().is_multiple_of(elem_size) {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' data length {} is not a multiple of element size {}",
                self.msg.name,
                data.len(),
                elem_size
            )));
        }
        if out.len() != count {
            return Err(Error::InvalidFormat(format!(
                "attribute typed output buffer has {} elements, expected {count}",
                out.len()
            )));
        }

        conversion.bytes_into_slice(data, out)
    }

    /// Read the attribute as a typed scalar.
    pub fn read_scalar<T: crate::hl::types::H5Type>(&self) -> crate::Result<T> {
        let conversion =
            crate::hl::conversion::ReadConversion::for_dataset::<T>(&self.msg.datatype)?;
        let data = self.typed_data()?;
        conversion.bytes_to_scalar_from_slice(data)
    }

    /// Read the attribute's first string element. Errors (a non-string
    /// attribute, a broken heap reference) are returned rather than turned
    /// into an empty string.
    pub fn read_string(&self) -> Result<String> {
        self.read_string_cow().map(Cow::into_owned)
    }

    /// Read the first string element, borrowing fixed-length string data when
    /// possible and allocating only for variable-length strings.
    pub fn read_string_cow(&self) -> Result<Cow<'_, str>> {
        if self.msg.datatype.is_variable_string() {
            let mut out = String::new();
            self.read_string_into(&mut out)?;
            return Ok(Cow::Owned(out));
        }

        if self.msg.datatype.class != DatatypeClass::String {
            return Err(Error::Unsupported(format!(
                "attribute '{}' is not a string attribute",
                self.msg.name
            )));
        }

        let elem_size = self.element_size();
        if elem_size == 0 {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' has zero-sized string datatype",
                self.msg.name
            )));
        }
        let data = self.typed_data()?;
        if !data.len().is_multiple_of(elem_size) {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' string data length {} is not a multiple of element size {}",
                self.msg.name,
                data.len(),
                elem_size
            )));
        }

        let Some(chunk) = data.chunks_exact(elem_size).next() else {
            return Ok(Cow::Borrowed(""));
        };
        let padding = self.msg.datatype.string_padding().unwrap_or(1);
        decode_fixed_string_slice_with_padding(chunk, padding)
    }

    /// Read the first string element into caller-provided storage.
    pub fn read_string_into(&self, out: &mut String) -> Result<()> {
        let mut next = String::new();
        let mut seen = false;
        self.visit_strings(|value| {
            if !seen {
                next.push_str(value);
                seen = true;
            }
            Ok(())
        })?;
        *out = next;
        Ok(())
    }

    /// Read the attribute as string elements.
    pub fn read_strings(&self) -> Result<Vec<String>> {
        let mut strings = Vec::new();
        self.visit_strings(|value| {
            strings.push(value.to_string());
            Ok(())
        })?;
        Ok(strings)
    }

    /// Visit each string element without collecting the result into a Vec.
    pub fn visit_strings<F>(&self, mut visitor: F) -> Result<()>
    where
        F: FnMut(&str) -> Result<()>,
    {
        if self.msg.datatype.is_variable_string() {
            return self.visit_vlen_strings(visitor);
        }

        if self.msg.datatype.class != DatatypeClass::String {
            return Err(Error::Unsupported(format!(
                "attribute '{}' is not a string attribute",
                self.msg.name
            )));
        }

        let elem_size = self.element_size();
        if elem_size == 0 {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' has zero-sized string datatype",
                self.msg.name
            )));
        }
        let data = self.typed_data()?;
        if !data.len().is_multiple_of(elem_size) {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' string data length {} is not a multiple of element size {}",
                self.msg.name,
                data.len(),
                elem_size
            )));
        }

        let padding = self.msg.datatype.string_padding().unwrap_or(1);
        for chunk in data.chunks_exact(elem_size) {
            visitor(&decode_fixed_string_slice_with_padding(chunk, padding)?)?;
        }
        Ok(())
    }

    /// Visit variable-length string elements by walking their global-heap
    /// references and decoding each payload as UTF-8.
    fn visit_vlen_strings<F>(&self, mut visitor: F) -> Result<()>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let inner = self.inner.as_ref().ok_or_else(|| {
            Error::Unsupported(format!(
                "attribute '{}' has no file context for variable-length string read",
                self.msg.name
            ))
        })?;
        let file_addr_width = usize::from(inner.lock().superblock.sizeof_addr);
        let sizeof_addr =
            crate::hl::value::vlen_string_address_width(file_addr_width, self.element_size())?;
        let ref_size = 4usize
            .checked_add(sizeof_addr)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| Error::InvalidFormat("vlen string reference size overflow".into()))?;
        let descriptors = self.typed_data()?;
        if !descriptors.len().is_multiple_of(ref_size) {
            return Err(Error::InvalidFormat(format!(
                "attribute '{}' vlen string data length {} is not a multiple of reference size {}",
                self.msg.name,
                descriptors.len(),
                ref_size
            )));
        }

        let mut heap_cache = crate::format::global_heap::GlobalHeapObjectCache::new();
        for chunk in descriptors.chunks_exact(ref_size) {
            let (seq_len, addr, index) = decode_vlen_string_ref(chunk, sizeof_addr)?;

            if addr == 0 || crate::io::reader::is_undef_addr(addr) {
                visitor("")?;
                continue;
            }

            let gh_ref = crate::format::global_heap::GlobalHeapRef {
                collection_addr: addr,
                object_index: index,
            };
            let data = {
                let mut guard = inner.lock();
                heap_cache.read_object_bytes(&mut guard.reader, &gh_ref)?
            };
            let bytes = data.get(..seq_len).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "attribute '{}' vlen string payload too short: expected {} bytes, got {}",
                    self.msg.name,
                    seq_len,
                    data.len()
                ))
            })?;
            visitor(&crate::hl::value::decode_vlen_string(bytes))?;
        }
        Ok(())
    }
}

/// Decode a single vlen-string descriptor (sequence length, global-heap
/// collection address, object index) out of one element-sized chunk.
fn decode_vlen_string_ref(chunk: &[u8], sizeof_addr: usize) -> Result<(usize, u64, u32)> {
    let addr_start = 4usize;
    let addr_end = addr_start
        .checked_add(sizeof_addr)
        .ok_or_else(|| Error::InvalidFormat("vlen string address offset overflow".into()))?;
    let index_end = addr_end
        .checked_add(4)
        .ok_or_else(|| Error::InvalidFormat("vlen string index offset overflow".into()))?;
    if chunk.len() < index_end {
        return Err(Error::InvalidFormat(
            "vlen string reference is truncated".into(),
        ));
    }

    let seq_len_u32 = read_u32_le_at(chunk, 0, "vlen string sequence length")?;
    let seq_len = usize::try_from(seq_len_u32)
        .map_err(|_| Error::InvalidFormat("vlen string sequence length exceeds usize".into()))?;
    let mut addr = 0u64;
    for (i, byte) in checked_window(chunk, addr_start, sizeof_addr, "vlen string address")?
        .iter()
        .enumerate()
    {
        addr |= u64::from(*byte) << (i * 8);
    }
    let index = read_u32_le_at(chunk, addr_end, "vlen string heap index")?;

    Ok((seq_len, addr, index))
}

/// Return `data[pos..pos+len]`, mapping out-of-range/overflow errors to a
/// context-annotated `Error`.
fn checked_window<'a>(data: &'a [u8], pos: usize, len: usize, context: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))?;
    data.get(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

/// Read a little-endian u32 at `data[pos..pos+4]` with a contextual error.
fn read_u32_le_at(data: &[u8], pos: usize, context: &str) -> Result<u32> {
    let bytes = checked_window(data, pos, 4, context)?;
    let bytes: [u8; 4] = bytes
        .try_into()
        .map_err(|_| Error::InvalidFormat(format!("{context} is truncated")))?;
    Ok(u32::from_le_bytes(bytes))
}

/// Read a little-endian u16 at `data[pos..pos+2]` with a contextual error.
fn read_u16_le_at(data: &[u8], pos: usize, context: &str) -> Result<u16> {
    let bytes = checked_window(data, pos, 2, context)?;
    let bytes: [u8; 2] = bytes
        .try_into()
        .map_err(|_| Error::InvalidFormat(format!("{context} is truncated")))?;
    Ok(u16::from_le_bytes(bytes))
}

#[cfg(test)]
fn decode_fixed_string_with_padding(bytes: &[u8], padding: u8) -> Result<String> {
    Ok(decode_fixed_string_slice_with_padding(bytes, padding)?.into_owned())
}

/// Decode a fixed-length string element as a borrowed `str`.
fn decode_fixed_string_slice_with_padding(bytes: &[u8], padding: u8) -> Result<Cow<'_, str>> {
    crate::hl::value::decode_fixed_string(bytes, padding, "attribute fixed string payload")
}

/// Borrow just the name field from an encoded attribute message.
fn attribute_message_name(raw: &[u8]) -> Result<Cow<'_, str>> {
    if raw.len() < 6 {
        return Err(Error::InvalidFormat("attribute message too short".into()));
    }

    let version = raw[0];
    let (name_size, pos) = match version {
        1 => {
            checked_window(raw, 0, 8, "attribute v1 header")?;
            let name_size = usize::from(read_u16_le_at(raw, 2, "attribute v1 name size")?);
            let name_padded = align8(name_size, "attribute v1 name")?;
            checked_window(raw, 8, name_padded, "attribute v1 padded name")?;
            (name_size, 8)
        }
        2 => {
            checked_window(raw, 0, 8, "attribute v2 header")?;
            if raw[1] & !0x03 != 0 {
                return Err(Error::InvalidFormat(format!(
                    "attribute message flags {:#x} are invalid",
                    raw[1]
                )));
            }
            (
                usize::from(read_u16_le_at(raw, 2, "attribute v2 name size")?),
                8,
            )
        }
        3 => {
            checked_window(raw, 0, 9, "attribute v3 header")?;
            if raw[1] & !0x03 != 0 {
                return Err(Error::InvalidFormat(format!(
                    "attribute message flags {:#x} are invalid",
                    raw[1]
                )));
            }
            if raw[8] > 1 {
                return Err(Error::InvalidFormat(format!(
                    "invalid attribute character encoding {}",
                    raw[8]
                )));
            }
            (
                usize::from(read_u16_le_at(raw, 2, "attribute v3 name size")?),
                9,
            )
        }
        _ => {
            return Err(Error::InvalidFormat(format!(
                "attribute message version {version}"
            )));
        }
    };

    decode_attribute_name_slice(raw, pos, name_size)
}

/// Names are decoded lossily, as AttributeMessage::decode does, so one
/// name that is not UTF-8 does not make an object's attributes unlistable.
fn decode_attribute_name_slice(raw: &[u8], pos: usize, name_size: usize) -> Result<Cow<'_, str>> {
    if name_size <= 1 {
        return Err(Error::InvalidFormat(
            "attribute message name length is invalid".into(),
        ));
    }
    let name_bytes = checked_window(raw, pos, name_size, "attribute name")?;
    let name_text = &name_bytes[..name_size - 1];
    if name_text.contains(&0) || name_bytes[name_size - 1] != 0 {
        return Err(Error::InvalidFormat(
            "attribute name has different length than stored length".into(),
        ));
    }
    Ok(String::from_utf8_lossy(name_text))
}

fn align8(len: usize, context: &str) -> Result<usize> {
    len.checked_add(7)
        .map(|value| value & !7)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} padded size overflow")))
}

/// Collect all attributes from an object header at the given address.
pub(crate) fn collect_attributes(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
) -> Result<Vec<Attribute>> {
    let mut attrs = Vec::new();
    collect_attributes_into(inner, addr, &mut attrs)?;
    Ok(attrs)
}

/// Append all attributes from an object header at the given address.
pub(crate) fn collect_attributes_into(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    out: &mut Vec<Attribute>,
) -> Result<()> {
    let start = out.len();
    let result = collect_attributes_into_impl(inner, addr, out);
    if result.is_err() {
        out.truncate(start);
    }
    result
}

fn collect_attributes_into_impl(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    out: &mut Vec<Attribute>,
) -> Result<()> {
    visit_decoded_attributes(inner, addr, |message, order| {
        out.push(Attribute::from_message(message, order, inner));
        Ok(())
    })
}

pub(crate) fn visit_decoded_attributes(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    mut visitor: impl FnMut(AttributeMessage, Option<u64>) -> Result<()>,
) -> Result<()> {
    visit_encoded_attributes(inner, addr, |raw, order| {
        // A corrupt attribute fails the iteration (as H5Aiterate does)
        // instead of silently disappearing from the list.
        let attr = decode_attribute_in_file(&mut inner.lock().reader, raw)?;
        visitor(attr, order)
    })
}

fn visit_encoded_attributes(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    mut visitor: impl FnMut(&[u8], Option<u64>) -> Result<()>,
) -> Result<()> {
    let (header, sizeof_addr) = {
        let mut guard = inner.lock();
        let header = ObjectHeader::read_at(&mut guard.reader, addr)?;
        (header, guard.superblock.sizeof_addr)
    };
    let mut sequence = 0u64;
    for msg in &header.messages {
        if msg.msg_type == MSG_ATTRIBUTE {
            let raw = compact_attribute_payload(&mut inner.lock().reader, msg)?;
            visitor(
                &raw,
                compact_attribute_creation_order(&header, msg, sequence),
            )?;
            sequence += 1;
        }
    }

    for msg in &header.messages {
        if msg.msg_type != object_header::MSG_ATTR_INFO {
            continue;
        }
        let info = AttributeInfoMessage::decode(&msg.data, sizeof_addr)?;
        if !info.has_dense_storage() {
            continue;
        }
        let (heap, heap_refs) = {
            let mut guard = inner.lock();
            let heap = FractalHeapHeader::read_at(&mut guard.reader, info.fractal_heap_addr)?;
            let mut refs = Vec::new();
            collect_dense_attribute_heap_refs(
                &mut guard.reader,
                info.name_btree_addr,
                usize::from(heap.heap_id_len),
                &mut refs,
            )?;
            (heap, refs)
        };
        let mut cache = FractalHeapManagedObjectCache::new();
        for entry in heap_refs {
            // An unreadable attribute fails the listing, as in libhdf5,
            // rather than silently shrinking it.
            let raw = dense_attribute_payload(&mut inner.lock().reader, &heap, &entry, &mut cache)?;
            visitor(&raw, entry.creation_order)?;
        }
    }
    Ok(())
}

pub(crate) fn decode_attribute_in_file<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    raw: &[u8],
) -> Result<AttributeMessage> {
    AttributeMessage::decode_with_shared(raw, reader.sizeof_size(), |msg_type, bytes| {
        resolve_shared_payload(reader, msg_type, bytes)
    })
}

fn compact_attribute_payload<'a, R: Read + Seek>(
    reader: &mut HdfReader<R>,
    msg: &'a RawMessage,
) -> Result<Cow<'a, [u8]>> {
    if msg.flags & MSG_FLAG_SHARED != 0 {
        resolve_shared_payload(reader, MSG_ATTRIBUTE, &msg.data).map(Cow::Owned)
    } else {
        Ok(Cow::Borrowed(&msg.data))
    }
}

fn dense_attribute_payload<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    heap: &FractalHeapHeader,
    entry: &DenseAttributeHeapRef,
    cache: &mut FractalHeapManagedObjectCache,
) -> Result<Vec<u8>> {
    if entry.shared {
        let heap_id = entry.heap_id.as_slice().try_into().map_err(|_| {
            Error::InvalidFormat("shared dense attribute heap ID must have eight bytes".into())
        })?;
        resolve_sohm_payload(reader, MSG_ATTRIBUTE, heap_id)
    } else {
        heap.read_managed_object_cached(reader, &entry.heap_id, cache)
    }
}

/// H5O_MAX_CRT_ORDER_IDX: the creation index of an attribute whose header
/// doesn't track creation order (H5A__get_info reports it as not valid).
const MAX_CRT_ORDER_IDX: u64 = 0xffff;

/// Creation order of a compact attribute, as H5A__get_info reports it. A
/// v1 header, or one that doesn't track creation order, numbers attributes
/// by their position among the header's attribute messages
/// (H5O__attr_open_by_name_cb, H5A__compact_build_table_cb).
fn compact_attribute_creation_order(
    header: &ObjectHeader,
    msg: &object_header::RawMessage,
    sequence: u64,
) -> Option<u64> {
    if header.version == 1 || header.flags & object_header::HDR_ATTR_CRT_ORDER_TRACKED == 0 {
        return Some(sequence);
    }
    msg.creation_index
        .map(u64::from)
        .filter(|&order| order != MAX_CRT_ORDER_IDX)
}

/// Extract the 4-byte creation-order index that follows the heap ID and
/// flags byte in a dense-attribute name-index v2 B-tree record. The
/// "untracked" value H5O_MAX_CRT_ORDER_IDX is reported as not valid.
fn dense_attribute_record_creation_order(record: &[u8], heap_id_len: usize) -> Option<u64> {
    let start = heap_id_len.checked_add(1)?;
    let bytes = checked_window(record, start, 4, "dense attribute creation order").ok()?;
    Some(u64::from(u32::from_le_bytes(bytes.try_into().ok()?)))
        .filter(|&order| order != MAX_CRT_ORDER_IDX)
}

fn dense_attribute_record_name_hash(record: &[u8], heap_id_len: usize) -> Option<u32> {
    let start = heap_id_len.checked_add(1)?.checked_add(4)?;
    let bytes = checked_window(record, start, 4, "dense attribute name hash").ok()?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

struct DenseAttributeHeapRef {
    heap_id: Vec<u8>,
    shared: bool,
    creation_order: Option<u64>,
}

/// Heap reference of a dense attribute index record. Both index classes
/// (`H5A__dense_btree2_name_decode` and `_corder_decode`) start with heap
/// ID, flags and creation order; a record too short for them is an error,
/// as libhdf5's bounded record decode makes it.
fn dense_attribute_heap_ref_from_record(
    record: &[u8],
    heap_id_len: usize,
) -> Result<DenseAttributeHeapRef> {
    let min_len = heap_id_len
        .checked_add(1 + 4)
        .ok_or_else(|| Error::InvalidFormat("dense attribute heap ID length overflow".into()))?;
    if record.len() < min_len {
        return Err(Error::InvalidFormat(
            "ran off end of buffer while decoding dense attribute record".into(),
        ));
    }
    let flags = record[heap_id_len];
    let mut heap_id = Vec::new();
    heap_id.try_reserve_exact(heap_id_len).map_err(|err| {
        Error::InvalidFormat(format!("dense attribute heap-id allocation failed: {err}"))
    })?;
    heap_id.extend_from_slice(&record[..heap_id_len]);
    Ok(DenseAttributeHeapRef {
        heap_id,
        shared: flags & MSG_FLAG_SHARED != 0,
        creation_order: dense_attribute_record_creation_order(record, heap_id_len),
    })
}

fn collect_dense_attribute_heap_refs<R>(
    reader: &mut crate::io::reader::HdfReader<R>,
    btree_addr: u64,
    heap_id_len: usize,
    out: &mut Vec<DenseAttributeHeapRef>,
) -> Result<()>
where
    R: std::io::Read + std::io::Seek,
{
    let mut next = Vec::new();
    btree_v2::visit_all_records(reader, btree_addr, |record| {
        let heap_ref = dense_attribute_heap_ref_from_record(record, heap_id_len)?;
        next.try_reserve_exact(1).map_err(|err| {
            Error::InvalidFormat(format!(
                "dense attribute heap-ref output allocation failed: {err}"
            ))
        })?;
        next.push(heap_ref);
        Ok(())
    })?;
    *out = next;
    Ok(())
}

fn collect_matching_dense_attribute_heap_refs<R>(
    reader: &mut crate::io::reader::HdfReader<R>,
    btree_addr: u64,
    heap_id_len: usize,
    target_hash: u32,
    out: &mut Vec<DenseAttributeHeapRef>,
) -> Result<()>
where
    R: std::io::Read + std::io::Seek,
{
    let mut next = Vec::new();
    // libhdf5 decodes every record of a node it loads, so a name record too
    // short for its class (heap ID, flags, creation order, hash) fails the
    // lookup even when it does not match.
    let short_record = std::cell::Cell::new(false);
    btree_v2::visit_matching_records(
        reader,
        btree_addr,
        |record| match dense_attribute_record_name_hash(record, heap_id_len) {
            Some(hash) => hash.cmp(&target_hash),
            None => {
                short_record.set(true);
                Ordering::Less
            }
        },
        |record| {
            let heap_ref = dense_attribute_heap_ref_from_record(record, heap_id_len)?;
            next.try_reserve_exact(1).map_err(|err| {
                Error::InvalidFormat(format!(
                    "dense attribute heap-ref output allocation failed: {err}"
                ))
            })?;
            next.push(heap_ref);
            Ok(())
        },
    )?;
    if short_record.get() {
        return Err(Error::InvalidFormat(
            "ran off end of buffer while decoding dense attribute record".into(),
        ));
    }
    *out = next;
    Ok(())
}

fn find_dense_attribute_by_name<R>(
    reader: &mut crate::io::reader::HdfReader<R>,
    attr_info: &AttributeInfoMessage,
    name: &str,
) -> Result<Option<(AttributeMessage, Option<u64>)>>
where
    R: std::io::Read + std::io::Seek,
{
    let heap = FractalHeapHeader::read_at(reader, attr_info.fractal_heap_addr)?;
    let heap_id_len = usize::from(heap.heap_id_len);
    let target_hash = checksum_lookup3(name.as_bytes(), 0);
    let mut heap_refs = Vec::new();
    collect_matching_dense_attribute_heap_refs(
        reader,
        attr_info.name_btree_addr,
        heap_id_len,
        target_hash,
        &mut heap_refs,
    )?;

    let mut cache = FractalHeapManagedObjectCache::new();
    for heap_ref in heap_refs {
        let attr_data = dense_attribute_payload(reader, &heap, &heap_ref, &mut cache);
        if let Ok(attr_data) = attr_data {
            match attribute_message_name(&attr_data) {
                Ok(attr_name) if attr_name == name => {
                    return decode_attribute_in_file(reader, &attr_data)
                        .map(|attr_msg| Some((attr_msg, heap_ref.creation_order)));
                }
                // Lookup by name: an entry whose name can't be decoded can't
                // be the match; skip it.
                Ok(_) | Err(_) => {}
            }
        }
    }

    Ok(None)
}

fn dense_attribute_exists_by_name<R>(
    reader: &mut crate::io::reader::HdfReader<R>,
    attr_info: &AttributeInfoMessage,
    name: &str,
) -> Result<bool>
where
    R: std::io::Read + std::io::Seek,
{
    let heap = FractalHeapHeader::read_at(reader, attr_info.fractal_heap_addr)?;
    let heap_id_len = usize::from(heap.heap_id_len);
    let target_hash = checksum_lookup3(name.as_bytes(), 0);
    let mut heap_refs = Vec::new();
    collect_matching_dense_attribute_heap_refs(
        reader,
        attr_info.name_btree_addr,
        heap_id_len,
        target_hash,
        &mut heap_refs,
    )?;

    let mut cache = FractalHeapManagedObjectCache::new();
    for heap_ref in heap_refs {
        let attr_data = dense_attribute_payload(reader, &heap, &heap_ref, &mut cache);
        if let Ok(attr_data) = attr_data {
            match attribute_message_name(&attr_data) {
                Ok(attr_name) if attr_name == name => return Ok(true),
                // Lookup by name: an entry whose name can't be decoded can't
                // be the match; skip it.
                Ok(_) | Err(_) => {}
            }
        }
    }

    Ok(false)
}

/// Collect attributes sorted by tracked creation order.
pub(crate) fn collect_attributes_by_creation_order(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
) -> Result<Vec<Attribute>> {
    let mut attrs = Vec::new();
    collect_attributes_by_creation_order_into(inner, addr, &mut attrs)?;
    Ok(attrs)
}

/// Append attributes sorted by creation order (H5_INDEX_CRT_ORDER).
pub(crate) fn collect_attributes_by_creation_order_into(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    out: &mut Vec<Attribute>,
) -> Result<()> {
    let start = out.len();
    collect_attributes_into(inner, addr, out)?;
    // libhdf5 iterates by creation order even when it isn't tracked:
    // compact attributes then carry their header position, and dense ones
    // the H5O_MAX_CRT_ORDER_IDX sentinel, which sorts last.
    out[start..].sort_by_key(|attr| attr.creation_order.unwrap_or(u64::MAX));
    Ok(())
}

/// Visit attribute names from an object header without collecting them first.
pub(crate) fn visit_attribute_names<F>(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    mut visitor: F,
) -> Result<()>
where
    F: FnMut(&str) -> Result<()>,
{
    visit_encoded_attributes(inner, addr, |raw, _| visitor(&attribute_message_name(raw)?))
}

/// Get attribute names from an object header.
pub(crate) fn attr_names(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
) -> Result<Vec<String>> {
    let mut names = Vec::new();
    visit_attribute_names(inner, addr, |name| {
        names.push(name.to_string());
        Ok(())
    })?;
    Ok(names)
}

/// Check whether a specific attribute exists on an object.
pub(crate) fn attr_exists(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    name: &str,
) -> Result<bool> {
    let mut guard = inner.lock();
    let sizeof_addr = guard.superblock.sizeof_addr;
    let oh = ObjectHeader::read_at(&mut guard.reader, addr)?;

    for msg in &oh.messages {
        if msg.msg_type == object_header::MSG_ATTRIBUTE {
            let Ok(raw) = compact_attribute_payload(&mut guard.reader, msg) else {
                continue;
            };
            match attribute_message_name(&raw) {
                Ok(attr_name) if attr_name == name => return Ok(true),
                // Lookup by name: an entry whose name can't be decoded can't
                // be the match; skip it.
                Ok(_) | Err(_) => {}
            }
        }
    }

    for msg in &oh.messages {
        if msg.msg_type == object_header::MSG_ATTR_INFO {
            let attr_info = AttributeInfoMessage::decode(&msg.data, sizeof_addr)?;
            if attr_info.has_dense_storage()
                && dense_attribute_exists_by_name(&mut guard.reader, &attr_info, name)?
            {
                return Ok(true);
            }
        }
    }

    Ok(false)
}

/// Get a specific attribute by name.
pub(crate) fn get_attr(
    inner: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    addr: u64,
    name: &str,
) -> Result<Attribute> {
    let mut guard = inner.lock();
    let sizeof_addr = guard.superblock.sizeof_addr;
    let oh = ObjectHeader::read_at(&mut guard.reader, addr)?;

    let mut sequence = 0u64;
    for msg in &oh.messages {
        if msg.msg_type == object_header::MSG_ATTRIBUTE {
            let this_sequence = sequence;
            sequence += 1;
            let Ok(raw) = compact_attribute_payload(&mut guard.reader, msg) else {
                continue;
            };
            match attribute_message_name(&raw) {
                Ok(attr_name) if attr_name == name => {
                    let attr_msg = decode_attribute_in_file(&mut guard.reader, &raw)?;
                    let creation_order = compact_attribute_creation_order(&oh, msg, this_sequence);
                    drop(guard);
                    return Ok(Attribute::from_message(attr_msg, creation_order, inner));
                }
                // Lookup by name: an entry whose name can't be decoded can't
                // be the match; skip it.
                Ok(_) | Err(_) => {}
            }
        }
    }

    for msg in &oh.messages {
        if msg.msg_type == object_header::MSG_ATTR_INFO {
            let attr_info = AttributeInfoMessage::decode(&msg.data, sizeof_addr)?;
            if !attr_info.has_dense_storage() {
                continue;
            }
            if let Some((attr_msg, creation_order)) =
                find_dense_attribute_by_name(&mut guard.reader, &attr_info, name)?
            {
                drop(guard);
                return Ok(Attribute::from_message(attr_msg, creation_order, inner));
            }
        }
    }

    Err(Error::InvalidFormat(format!(
        "attribute '{name}' not found"
    )))
}

#[cfg(test)]
mod tests {
    use super::{
        checked_window, decode_fixed_string_with_padding, decode_vlen_string_ref,
        default_attribute_message, dense_attribute_heap_ref_from_record, Attribute, AttributeTable,
        H5A__compact_visit_table, H5A__copy_into, H5A__create, H5A__create_by_name,
        H5A__dense_btree2_corder_fmt, H5A__get_type_ref, H5A__iter_names, H5A__open_by_idx_ref,
        H5A__open_common_ref, H5A__read_bytes, H5A__read_into, H5A__write, H5A_get_space_ref,
        H5Aget_name_by_idx_ref,
    };
    use crate::format::messages::dataspace::{DataspaceMessage, DataspaceType};
    use crate::format::messages::datatype::{DatatypeClass, DatatypeMessage};
    use std::borrow::Cow;

    #[test]
    fn dense_attribute_heap_ref_rejects_short_record() {
        // Upstream 82232f282bd bounds each record decode to the record size:
        // heap ID (8) + flags + creation order needs 13 bytes.
        let err = match dense_attribute_heap_ref_from_record(&[0; 12], 8) {
            Err(err) => err,
            Ok(_) => panic!("short record accepted"),
        };
        assert!(err.to_string().contains("ran off end of buffer"), "{err}");
        assert!(dense_attribute_heap_ref_from_record(&[0; 13], 8).is_ok());
    }

    #[test]
    fn decode_vlen_string_ref_rejects_truncated_descriptor() {
        let err = decode_vlen_string_ref(&[0; 11], 4).unwrap_err();
        assert!(
            err.to_string()
                .contains("vlen string reference is truncated"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn decode_vlen_string_ref_decodes_descriptor() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());
        let (seq_len, addr, index) = decode_vlen_string_ref(&bytes, 4).unwrap();
        assert_eq!(seq_len, 3);
        assert_eq!(addr, 0x1122_3344);
        assert_eq!(index, 7);
    }

    #[test]
    fn default_attribute_metadata_roundtrips_raw_bytes() {
        use crate::engine::object_api::H5O__dtype_encode;
        use crate::format::messages::attribute::AttributeMessage;

        let payload = vec![1, 128, 255];
        let cases = [
            ("bytes", payload, DataspaceType::Simple, vec![3]),
            ("empty", Vec::new(), DataspaceType::Null, Vec::new()),
        ];
        let mut table = AttributeTable::new();
        for (name, data, expected_space, expected_dims) in cases {
            H5A__create_by_name(&mut table, name, data.clone()).unwrap();
            let entry = H5A__open_common_ref(&table, name).unwrap();
            let msg = &entry.attr;
            assert_eq!(msg.datatype.size, 1);
            assert_eq!(msg.datatype.precision(), Some(8));
            assert_eq!(msg.dataspace.space_type, expected_space);
            assert_eq!(msg.dataspace.dims, expected_dims);
            assert_eq!(msg.data_size().unwrap(), data.len());
            assert_eq!(H5A__read_bytes(entry), data);

            let dtype = H5O__dtype_encode(&msg.datatype).unwrap();
            let space = msg.dataspace.encode().unwrap();
            let mut raw = vec![msg.version, 0];
            for len in [msg.name.len() + 1, dtype.len(), space.len()] {
                raw.extend_from_slice(&u16::try_from(len).unwrap().to_le_bytes());
            }
            raw.push(msg.char_encoding);
            raw.extend_from_slice(msg.name.as_bytes());
            raw.push(0);
            raw.extend_from_slice(&dtype);
            raw.extend_from_slice(&space);
            raw.extend_from_slice(&msg.data);
            let decoded = Attribute {
                msg: AttributeMessage::decode(&raw).unwrap(),
                creation_order: None,
                inner: None,
                object_id: None,
            };
            assert_eq!(decoded.read::<u8>().unwrap(), data);
            assert_eq!(
                decoded.read::<u16>().unwrap(),
                data.into_iter().map(u16::from).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn raw_attribute_write_preserves_extent_and_alignment() {
        let mut table = AttributeTable::new();
        let mut message = default_attribute_message("values", vec![1, 0, 2, 0]).unwrap();
        message.datatype.size = 2;
        message.datatype.properties = vec![0, 0, 16, 0];
        message.dataspace.dims = vec![2];
        H5A__create(&mut table, message).unwrap();
        let mut entry = H5A__open_common_ref(&table, "values").unwrap().clone();

        for data in [&[12, 0][..], &[12, 0, 13, 0, 14, 0]] {
            H5A__write(&mut entry, data);
            assert_eq!(H5A__read_bytes(&entry), [1, 0, 2, 0]);
            assert_eq!(entry.attr.data_size().unwrap(), 4);
        }
        H5A__write(&mut entry, &[12, 0, 13, 0]);
        assert_eq!(H5A__read_bytes(&entry), [12, 0, 13, 0]);

        entry.attr.data.extend_from_slice(&[0; 4]);
        H5A__write(&mut entry, &[3, 0, 4, 0, 5, 0]);
        assert_eq!(H5A__read_bytes(&entry), [12, 0, 13, 0, 0, 0, 0, 0]);
        H5A__write(&mut entry, &[3, 0, 4, 0]);
        assert_eq!(H5A__read_bytes(&entry), [3, 0, 4, 0, 0, 0, 0, 0]);
        H5A__write(&mut entry, &[5, 0, 6, 0, 0, 0, 0, 0]);
        let mut out = [0; 8];
        H5A__read_into(&entry, &mut out).unwrap();
        assert_eq!(out, [5, 0, 6, 0, 0, 0, 0, 0]);
        assert_eq!(entry.attr.data_size().unwrap(), 4);

        H5A__create_by_name(&mut table, "empty", Vec::new()).unwrap();
        let mut empty = H5A__open_common_ref(&table, "empty").unwrap().clone();
        H5A__write(&mut empty, &[1]);
        assert!(H5A__read_bytes(&empty).is_empty());
        assert_eq!(empty.attr.data_size().unwrap(), 0);
    }

    #[test]
    fn dense_attribute_write_updates_existing_value_only() {
        use super::{H5A__dense_insert, H5A__dense_write};

        let mut table = AttributeTable::new();
        let original = default_attribute_message("dense", vec![1, 2]).unwrap();
        H5A__dense_insert(&mut table, original.clone()).unwrap();
        H5A__dense_insert(
            &mut table,
            default_attribute_message("other", vec![7]).unwrap(),
        )
        .unwrap();
        table.attrs[0].shared_refcount = 3;

        let mut updated = original.clone();
        updated.data = vec![3, 4];
        H5A__dense_write(&mut table, updated.clone()).unwrap();

        let mut wrong_type = updated.clone();
        wrong_type.datatype.class_bits[0] = 0x08;
        let mut wrong_shape = updated.clone();
        wrong_shape.dataspace.ndims = 2;
        wrong_shape.dataspace.dims = vec![1, 2];
        let mut short = updated.clone();
        short.data = vec![10];
        let mut missing = updated;
        missing.name = "missing".into();

        for invalid in [wrong_type, wrong_shape, short, missing] {
            assert!(H5A__dense_write(&mut table, invalid).is_err());
            assert_eq!(
                table.names().unwrap().collect::<Vec<_>>(),
                ["dense", "other"]
            );
            let entry = H5A__open_common_ref(&table, "dense").unwrap();
            assert_eq!(entry.creation_order, Some(0));
            assert_eq!(entry.shared_refcount, 3);
            assert_eq!(entry.attr.datatype.class_bits, original.datatype.class_bits);
            assert_eq!(entry.attr.dataspace, original.dataspace);
            assert_eq!(H5A__read_bytes(entry), [3, 4]);
            assert_eq!(
                H5A__read_bytes(H5A__open_common_ref(&table, "other").unwrap()),
                [7]
            );
        }
    }

    #[test]
    fn checked_window_rejects_offset_overflow() {
        let err = checked_window(&[], usize::MAX, 1, "vlen string test").unwrap_err();
        assert!(
            err.to_string().contains("vlen string test offset overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn attribute_string_decoder_replaces_invalid_utf8() {
        assert_eq!(
            decode_fixed_string_with_padding(b"alpha\0tail", 1).unwrap(),
            "alpha"
        );
        assert_eq!(
            decode_fixed_string_with_padding(b"alpha   ", 2).unwrap(),
            "alpha"
        );
        assert_eq!(
            decode_fixed_string_with_padding(&[0xff, 0], 1).unwrap(),
            "\u{fffd}"
        );
    }

    #[test]
    fn borrowed_table_helpers_avoid_cloning_names_and_data() {
        let mut table = AttributeTable::new();
        H5A__create_by_name(&mut table, "alpha", vec![1, 2, 3]).unwrap();
        H5A__create_by_name(&mut table, "beta", vec![4]).unwrap();

        assert_eq!(
            H5A__open_common_ref(&table, "alpha").unwrap().attr.data,
            [1, 2, 3]
        );
        assert_eq!(H5A__open_by_idx_ref(&table, 1).unwrap().attr.name, "beta");
        assert_eq!(H5Aget_name_by_idx_ref(&table, 0).unwrap(), "alpha");

        let names = H5A__iter_names(&table).unwrap().collect::<Vec<_>>();
        assert_eq!(names, vec!["alpha", "beta"]);

        let mut visited = Vec::new();
        H5A__compact_visit_table(&table, |entry| {
            visited.push(entry.attr.name.clone());
            Ok(())
        })
        .unwrap();
        assert_eq!(visited, vec!["alpha", "beta"]);

        let entry = H5A__open_common_ref(&table, "alpha").unwrap();
        assert_eq!(H5A__read_bytes(entry), &[1, 2, 3]);
        let mut out = [0; 3];
        H5A__read_into(entry, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3]);

        assert_eq!(H5A__get_type_ref(entry).size, 1);
        assert_eq!(H5A_get_space_ref(entry).dims.as_slice(), &[3]);

        let mut copied = H5A__open_common_ref(&table, "beta").unwrap().clone();
        H5A__copy_into(entry, &mut copied);
        assert_eq!(copied.attr.name, "alpha");
    }

    #[test]
    fn attribute_string_visit_and_read_into_use_caller_storage() {
        let attr = Attribute {
            msg: crate::format::messages::attribute::AttributeMessage {
                version: 3,
                name: "labels".to_string(),
                char_encoding: 0,
                datatype: DatatypeMessage {
                    version: 1,
                    class: DatatypeClass::String,
                    class_bits: [0, 0, 0],
                    size: 4,
                    properties: vec![1, 0, 0, 0],
                },
                dataspace: DataspaceMessage {
                    version: 2,
                    space_type: DataspaceType::Simple,
                    ndims: 1,
                    dims: vec![2],
                    max_dims: None,
                },
                data: b"hi\0\0rust".to_vec(),
            },
            creation_order: None,
            inner: None,
            object_id: None,
        };

        let mut strings = Vec::new();
        attr.visit_strings(|value| {
            strings.push(value.to_string());
            Ok(())
        })
        .unwrap();
        assert_eq!(strings, vec!["hi", "rust"]);

        let mut first = String::from("previous");
        attr.read_string_into(&mut first).unwrap();
        assert_eq!(first, "hi");

        assert!(matches!(
            attr.read_string_cow().unwrap(),
            Cow::Borrowed("hi")
        ));
        assert_eq!(attr.raw_datatype_message_ref().class, DatatypeClass::String);
        assert_eq!(attr.raw_dataspace_message_ref().dims, &[2]);
    }

    #[test]
    fn attribute_caller_owned_reads_preserve_output_on_errors() {
        let invalid_string_attr = Attribute {
            msg: crate::format::messages::attribute::AttributeMessage {
                version: 3,
                name: "labels".to_string(),
                char_encoding: 0,
                datatype: DatatypeMessage {
                    version: 1,
                    class: DatatypeClass::String,
                    class_bits: [0, 0, 0],
                    size: 4,
                    properties: vec![1, 0, 0, 0],
                },
                dataspace: DataspaceMessage {
                    version: 2,
                    space_type: DataspaceType::Simple,
                    ndims: 1,
                    dims: vec![2],
                    max_dims: None,
                },
                data: b"ok\0\0\xff\0\0\0".to_vec(),
            },
            creation_order: None,
            inner: None,
            object_id: None,
        };
        // Bytes that aren't UTF-8 are replaced rather than failing the read.
        assert_eq!(
            invalid_string_attr.read_strings().unwrap(),
            ["ok", "\u{fffd}"]
        );

        let mut scalar = default_attribute_message("count", 42i32.to_le_bytes().to_vec()).unwrap();
        scalar.datatype.size = 4;
        scalar.datatype.properties = vec![0, 0, 32, 0];
        scalar.dataspace.space_type = DataspaceType::Scalar;
        scalar.dataspace.ndims = 0;
        scalar.dataspace.dims.clear();
        let numeric_attr = Attribute {
            msg: scalar,
            creation_order: None,
            inner: None,
            object_id: None,
        };
        let mut text = String::from("stale");
        let err = numeric_attr
            .read_string_into(&mut text)
            .expect_err("numeric attribute should not decode as a string");
        assert!(err.to_string().contains("not a string attribute"));
        assert_eq!(text, "stale");

        let mut raw = [9u8; 3];
        let err = numeric_attr
            .read_raw_into(&mut raw)
            .expect_err("wrong raw output size should fail");
        assert!(err.to_string().contains("raw output buffer"));
        assert_eq!(raw, [9, 9, 9]);

        let mut typed = [7i16; 2];
        let err = numeric_attr
            .read_into(&mut typed)
            .expect_err("wrong typed output size should fail");
        assert!(err.to_string().contains("output buffer"));
        assert_eq!(typed, [7, 7]);

        let invalid_float_attr = Attribute {
            msg: crate::format::messages::attribute::AttributeMessage {
                version: 3,
                name: "half".to_string(),
                char_encoding: 0,
                datatype: DatatypeMessage {
                    version: 1,
                    class: DatatypeClass::FloatingPoint,
                    class_bits: [0, 0, 0],
                    size: 2,
                    properties: vec![0, 0, 0, 0],
                },
                dataspace: DataspaceMessage {
                    version: 2,
                    space_type: DataspaceType::Simple,
                    ndims: 1,
                    dims: vec![1],
                    max_dims: None,
                },
                data: 1.0f32.to_le_bytes()[..2].to_vec(),
            },
            creation_order: None,
            inner: None,
            object_id: None,
        };
        let mut converted = [123i16];
        let err = invalid_float_attr
            .read_into(&mut converted)
            .expect_err("attribute with missing float layout should fail");
        assert!(
            err.to_string()
                .contains("floating-point datatype fields are missing"),
            "unexpected error: {err}"
        );
        assert_eq!(converted, [123]);
    }

    #[test]
    fn dense_corder_debug_writes_to_caller_storage() {
        let mut table = AttributeTable::new();
        H5A__create_by_name(&mut table, "alpha", vec![1]).unwrap();
        let entry = H5A__open_common_ref(&table, "alpha").unwrap();

        let mut out = String::from("prefix:");
        H5A__dense_btree2_corder_fmt(entry, &mut out).unwrap();
        assert_eq!(out, "prefix:AttributeCOrder(name=alpha, corder=0)");
    }
}
