# Deviations from HDF5

- Format: 1
- Upstream: HDF5 2.4.0-dev (develop), commit 0419178bd240
- Audited: 2027-01-02, one round, made afterwards from notes and code differences
- Not covered: features that the port does not have at all, which are in `analysis/unsupported_features.md`; the layout of written files, which is valid but not the same byte for byte; messages and error codes; names and behaviour of the Rust API

Bugs of the original that the port does not repeat are in `UPSTREAM_BUGS.md`. The list was compiled by an AI model and has not been checked by a person.

### HDF5-D001: Halfway values are rounded to even in all floating-point conversions
- Reason: precision
- Output: numeric
- Upstream: the hardware rounds to even for little-endian data; the software converter, used for big-endian data, rounds them up
- Here: to even in both cases

The same numbers now give the same result whatever the byte order of the file. Seen with libhdf5 2.4.0: big-endian 16777217.0 as a 32-bit float gives 16777218, here 16777216. The lost carry for subnormal results is a bug, HDF5-B012. For layouts that are not IEEE, the port follows the software converter.

### HDF5-D002: A resize that fails part-way is undone
- Reason: safety
- Output: none
- Upstream: keeps what had already been written
- Here: the file is as it was before the call

Applies to `resize_dataset`. The same for writing chunks and for changes of links and attributes is prepared but not released; until then, a failed write to a dataset with a fixed array index can leave part of the change in the file.

### HDF5-D003: Removing the last hard link leaves the object in the file
- Reason: unsupported
- Output: none
- Upstream: frees the header and the storage of the object
- Here: they stay as unused space

The object can no longer be reached, but its space is not reclaimed, so the file does not become smaller.

### HDF5-D004: Reading a whole dataset is limited to 4 GiB per call
- Reason: safety
- Output: content
- Upstream: no limit except memory
- Here: error; larger datasets have to be read in parts

The same limit applies to single heap objects.

### HDF5-D005: Compound and enumerated types are limited to 4096 members
- Reason: safety
- Output: content
- Upstream: up to 65535 members
- Here: error

`MAX_DATATYPE_MEMBERS` in `src/format/messages/datatype.rs`.

### HDF5-D006: Nesting of datatypes and virtual datasets is limited
- Reason: safety
- Output: content
- Upstream: no limit, until the stack is full (HDF5-B028, HDF5-B029)
- Here: error for datatypes deeper than 64 and virtual datasets deeper than 32

### HDF5-D007: Chunks beyond index 1,000,000 cannot be added to an extensible array
- Reason: unsupported
- Output: content
- Upstream: allowed
- Here: error when adding the chunk to an existing file; such files can be read

### HDF5-D008: Values that are not a member of the source enumeration are an error
- Reason: safety
- Output: content
- Upstream: converted to a value with all bits set, unless a callback is installed
- Here: error when reading

### HDF5-D009: Enumerations can be read if the destination lacks unused members
- Reason: api
- Output: content
- Upstream: meant to be an error when the conversion is set up, but this check does not work at present (HDF5-B009)
- Here: error only if an element has such a member

### HDF5-D010: Zstandard chunks can have several frames or no stated size
- Reason: feature
- Output: content
- Upstream: the Zstandard plugin gives an error
- Here: are read

This is the plugin of HDF Group and hdf5plugin, not a part of the library.
