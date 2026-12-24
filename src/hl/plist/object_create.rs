/// `H5P_CRT_ORDER_TRACKED` (H5Ppublic.h).
pub const CRT_ORDER_TRACKED: u32 = 0x0001;
/// `H5P_CRT_ORDER_INDEXED` (H5Ppublic.h).
pub const CRT_ORDER_INDEXED: u32 = 0x0002;

/// Object (and group) creation properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectCreate {
    track_times: bool,
    attr_phase_change: (u32, u32),
    attr_creation_order: u32,
    local_heap_size_hint: usize,
    link_phase_change: (u32, u32),
    est_link_info: (u32, u32),
    link_creation_order: u32,
}

/// Validate a compact/dense phase change the way `H5Pset_attr_phase_change`
/// (H5Pocpl.c) and `H5Pset_link_phase_change` (H5Pgcpl.c) do.
fn valid_phase_change(max_compact: u32, min_dense: u32) -> bool {
    max_compact >= min_dense && max_compact <= 65535 && min_dense <= 65535
}

/// Validate creation-order flags: indexing requires tracking
/// (`H5Pset_attr_creation_order` / `H5Pset_link_creation_order`).
fn valid_creation_order(flags: u32) -> bool {
    flags & !(CRT_ORDER_TRACKED | CRT_ORDER_INDEXED) == 0
        && (flags & CRT_ORDER_INDEXED == 0 || flags & CRT_ORDER_TRACKED != 0)
}

impl Default for ObjectCreate {
    fn default() -> Self {
        Self {
            track_times: true,
            attr_phase_change: (8, 6),
            attr_creation_order: 0,
            local_heap_size_hint: 0,
            link_phase_change: (8, 6),
            est_link_info: (4, 8),
            link_creation_order: 0,
        }
    }
}

impl ObjectCreate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether object timestamps are tracked.
    pub fn obj_track_times(&self) -> bool {
        self.track_times
    }

    /// Set whether object timestamps are tracked.
    pub fn set_obj_track_times(&mut self, track_times: bool) {
        self.track_times = track_times;
    }

    /// Attribute compact/dense phase-change thresholds.
    pub fn attr_phase_change(&self) -> (u32, u32) {
        self.attr_phase_change
    }

    /// Set attribute compact/dense phase-change thresholds.
    ///
    /// Mirrors `H5Pset_attr_phase_change` (H5Pocpl.c): `max_compact` must be
    /// at least `min_dense` and both below 65536. Rejected values leave the
    /// thresholds unchanged. Returns whether they were stored.
    pub fn set_attr_phase_change(&mut self, max_compact: u32, min_dense: u32) -> bool {
        if !valid_phase_change(max_compact, min_dense) {
            return false;
        }
        self.attr_phase_change = (max_compact, min_dense);
        true
    }

    /// Attribute creation-order tracking/indexing flags.
    pub fn attr_creation_order(&self) -> u32 {
        self.attr_creation_order
    }

    /// Set attribute creation-order tracking/indexing flags.
    ///
    /// Mirrors `H5Pset_attr_creation_order` (H5Pocpl.c): `INDEXED` requires
    /// `TRACKED`; unknown bits are also rejected. Returns whether the flags
    /// were stored.
    pub fn set_attr_creation_order(&mut self, flags: u32) -> bool {
        if !valid_creation_order(flags) {
            return false;
        }
        self.attr_creation_order = flags;
        true
    }

    /// Link creation-order tracking/indexing flags (groups only).
    pub fn link_creation_order(&self) -> u32 {
        self.link_creation_order
    }

    /// Set link creation-order tracking/indexing flags.
    ///
    /// Mirrors `H5Pset_link_creation_order` (H5Pgcpl.c): `INDEXED` requires
    /// `TRACKED`. Returns whether the flags were stored.
    pub fn set_link_creation_order(&mut self, flags: u32) -> bool {
        if !valid_creation_order(flags) {
            return false;
        }
        self.link_creation_order = flags;
        true
    }

    /// Local heap size hint for old-style groups.
    pub fn local_heap_size_hint(&self) -> usize {
        self.local_heap_size_hint
    }

    /// Set local heap size hint for old-style groups.
    pub fn set_local_heap_size_hint(&mut self, size_hint: usize) {
        self.local_heap_size_hint = size_hint;
    }

    /// Link compact/dense phase-change thresholds.
    pub fn link_phase_change(&self) -> (u32, u32) {
        self.link_phase_change
    }

    /// Set link compact/dense phase-change thresholds.
    ///
    /// Mirrors `H5Pset_link_phase_change` (H5Pgcpl.c). Rejected values leave
    /// the thresholds unchanged. Returns whether they were stored.
    pub fn set_link_phase_change(&mut self, max_compact: u32, min_dense: u32) -> bool {
        if !valid_phase_change(max_compact, min_dense) {
            return false;
        }
        self.link_phase_change = (max_compact, min_dense);
        true
    }

    /// Estimated link count and average name length.
    pub fn est_link_info(&self) -> (u32, u32) {
        self.est_link_info
    }

    /// Set estimated link count and average name length.
    ///
    /// Mirrors `H5Pset_est_link_info` (H5Pgcpl.c): both must be below
    /// 65536. Returns whether they were stored.
    pub fn set_est_link_info(&mut self, link_count: u32, name_length: u32) -> bool {
        if link_count > 65535 || name_length > 65535 {
            return false;
        }
        self.est_link_info = (link_count, name_length);
        true
    }

    /// Build the creation properties of a group from its object header,
    /// following `H5G__get_create_plist` (H5Gint.c) and
    /// `H5O_get_create_plist` (H5Oint.c): link creation order from the Link
    /// Info message, link phase change and size estimates from the Group
    /// Info message, attribute phase change, attribute creation order and
    /// time tracking from the object header itself.
    pub(crate) fn from_group_header(
        oh: &crate::format::object_header::ObjectHeader,
        sizeof_addr: u8,
    ) -> crate::Result<Self> {
        use crate::format::object_header::{MSG_GROUP_INFO, MSG_LINK_INFO};

        let mut plist = Self::from_object_header(oh);
        for msg in &oh.messages {
            if msg.msg_type == MSG_LINK_INFO {
                let linfo = crate::format::messages::link_info::LinkInfoMessage::decode(
                    &msg.data,
                    sizeof_addr,
                )?;
                let mut flags = 0;
                if linfo.flags & 0x01 != 0 {
                    flags |= CRT_ORDER_TRACKED;
                }
                if linfo.flags & 0x02 != 0 {
                    flags |= CRT_ORDER_INDEXED;
                }
                plist.link_creation_order = flags;
            } else if msg.msg_type == MSG_GROUP_INFO {
                let (phase_change, est) = decode_group_info_message(&msg.data)?;
                if let Some(phase_change) = phase_change {
                    plist.link_phase_change = phase_change;
                }
                if let Some(est) = est {
                    plist.est_link_info = est;
                }
            }
        }
        Ok(plist)
    }

    /// Object-header-level creation properties (`H5O_get_create_plist`).
    fn from_object_header(oh: &crate::format::object_header::ObjectHeader) -> Self {
        let mut plist = Self::default();
        if oh.version >= 2 {
            // H5O_HDR_STORE_TIMES, H5O_HDR_ATTR_CRT_ORDER_TRACKED/INDEXED.
            plist.track_times = oh.flags & 0x20 != 0;
            let mut order = 0;
            if oh.flags & 0x04 != 0 {
                order |= CRT_ORDER_TRACKED;
            }
            if oh.flags & 0x08 != 0 {
                order |= CRT_ORDER_INDEXED;
            }
            plist.attr_creation_order = order;
        }
        if let (Some(max_compact), Some(min_dense)) = (oh.max_compact_attrs, oh.min_dense_attrs) {
            plist.attr_phase_change = (u32::from(max_compact), u32::from(min_dense));
        }
        plist
    }
}

/// Decode a Group Info message (H5Oginfo.c): version 0, flags, then the
/// link phase change (flag bit 0) and the entry estimates (flag bit 1).
#[allow(clippy::type_complexity)]
fn decode_group_info_message(
    data: &[u8],
) -> crate::Result<(Option<(u32, u32)>, Option<(u32, u32)>)> {
    let invalid = |what: &str| crate::Error::InvalidFormat(format!("group info message {what}"));
    let version = *data.first().ok_or_else(|| invalid("is truncated"))?;
    if version != 0 {
        return Err(invalid(&format!("version {version}")));
    }
    let flags = *data.get(1).ok_or_else(|| invalid("is truncated"))?;
    if flags & !0x03 != 0 {
        return Err(invalid(&format!("flags {flags:#x} are invalid")));
    }
    let mut pos = 2usize;
    let mut read_pair = || -> crate::Result<(u32, u32)> {
        let bytes = data
            .get(pos..pos + 4)
            .ok_or_else(|| invalid("is truncated"))?;
        pos += 4;
        Ok((
            u32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
            u32::from(u16::from_le_bytes([bytes[2], bytes[3]])),
        ))
    };
    let phase_change = if flags & 0x01 != 0 {
        Some(read_pair()?)
    } else {
        None
    };
    let est = if flags & 0x02 != 0 {
        Some(read_pair()?)
    } else {
        None
    };
    Ok((phase_change, est))
}
