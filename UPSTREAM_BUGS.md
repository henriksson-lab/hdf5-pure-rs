# Bugs in upstream HDF5

- Format: 1
- Upstream: HDF5 2.4.0-dev (develop), commit 0419178bd240
- Audited: 2027-01-02, one round, made afterwards from notes and code differences
- Not covered: everything that the port does not have: parallel HDF5 and MPI-IO, subfiling, VOL connectors, the onion, ROS3, HDFS, multi and family drivers, the tools, the high-level library, the C++, Fortran and Java interfaces; also the metadata cache at run time, SWMR, free-space managers in files, page buffering, mounting, and the property list and other API code. The rest was not compared line by line: reading of metadata, chunks, filters and conversions was checked at the places where the port differs or has a stricter check, and writing only for a few cases. The codecs (zlib, libaec, Zstandard, LZ4, Blosc, bitshuffle, ZFP, SZ3) are separate projects

Collected on 2027-01-02, after the port had been hardened, by comparing the C code with the port and its history, and from upstream's public issues and pull requests. Each entry was checked in the source of the commit above. Entries with the evidence `reproduced` were run with a release build of 2.4.0 from a slightly older commit (e31c05781f0), with valid data only, unless the text says otherwise. Linked pull requests were open when this was written, and can differ from what is merged. Bugs that were fixed upstream before the commit above are not listed. The list gives cause, consequence and place only. It was compiled by an AI model and has not been checked by a person.

### HDF5-B001: N-bit range checks wrap around in 32 bits and let the decoder write outside of the chunk
- Type: integer (CWE-190)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5Znbit.c:1415, H5Z__nbit_decompress; H5Znbit.c:1226, H5Z__nbit_decompress_one_array; H5Znbit.c:1323 and 1339, H5Z__nbit_decompress_one_compound
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7029
- Port: fixed

Precision, offset and sizes come from the filter parameters in the file. `precision + offset` and `member_offset + member_size` are sums of `unsigned` values, so a large offset passes the comparison with the size. The offset is then used to address the output buffer. The pull request covers precision and offset, not the member offset.

### HDF5-B002: N-bit decoder divides by an element size of zero
- Type: validation (CWE-369)
- Effect: crash
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: H5Znbit.c:1229, 1242 and 1259, H5Z__nbit_decompress_one_array
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/6614
- Port: fixed

The size of the base type of an array is taken from the filter parameters in the file and is used as the divisor without a check.

### HDF5-B003: N-bit, scale-offset and szip decoders trust the output size in the file
- Type: validation (CWE-789)
- Effect: resource-exhaustion
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: possible
- Evidence: read
- Location: H5Znbit.c:1005, H5Z__filter_nbit; H5Zscaleoffset.c:1293, H5Z__filter_scaleoffset; H5Zszip.c:334, H5Z__filter_szip
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

The output is allocated from the element count and size in the filter parameters, or from the size in front of the szip data, and is not compared with the size of the chunk, which the library knows. For N-bit and for scale-offset with zero bits the whole buffer is also written. With scale-offset and more than 4 GiB, the loop at line 1335 has a 32-bit counter and never ends.

### HDF5-B004: Deflate decoder doubles its output without a limit
- Type: resource (CWE-409)
- Effect: resource-exhaustion
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: possible
- Evidence: read
- Location: H5Zdeflate.c:157, H5Z__filter_deflate
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

The size of the chunk is known, but it is only compared with the result after everything has been decompressed. A small chunk can therefore use about a thousand times its size in memory.

### HDF5-B005: N-bit and scale-offset encoders use memory outside of their buffers if they are not the first filter
- Type: validation (CWE-787)
- Effect: memory-write
- Trigger: option
- Input: option
- Severity: medium
- Security: possible
- Evidence: read
- Location: H5Znbit.c:1019, H5Z__filter_nbit; H5Zscaleoffset.c:1363, H5Z__filter_scaleoffset
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/6771
- Port: fixed

Both encoders need exactly one chunk of elements. After a filter that makes the chunk smaller, such as deflate, the output buffer has the smaller size but all elements are packed. Only an `assert` checks the length, and release builds do not have it. The port's encoders check the length; its dataset writer does not offer these two filters.

### HDF5-B006: Scale-offset filter loses NaN values, or the whole chunk
- Type: numeric
- Effect: false-success
- Trigger: option
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Zscaleoffset.c:630, H5Z_scaleoffset_precompress_3
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: partial

With the D-scale method, the span is computed from a minimum and maximum that ignore or start with NaN, and NaN is passed to `lround`. Seen with libhdf5 2.4.0 and 1.14.5 for 32-bit floats and a scale factor of 2: writing `NaN, 1, 2, 3` succeeds, but the chunk cannot be read; `1, NaN, 2, 3` reads back as `1, 1, 2, 3`. Expected: an error when writing, or the chunk stored without this filter.

The chunk stays readable with the port's encoder, but NaN still becomes the minimum. The port reads what is in the file.

### HDF5-B007: Scale-offset filter loses signed 16-bit integers that use the full range
- Type: integer
- Effect: wrong-result
- Trigger: option
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Zscaleoffset.c:447, H5Z_scaleoffset_check_2
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/issues/7056
- Port: fixed

For `short`, both operands are promoted to `int` before the subtraction, so the test for a span that needs all bits fails and too few bits are stored. The 8-bit types have a separate check and are not affected. Seen with 2.4.0: the 16-bit values -32768, 32767, 0, 5 are written and read without an error and come back as 0, 0, 0, 0. A fix is proposed in https://github.com/HDFGroup/hdf5/pull/7058.

### HDF5-B008: Szip filter accepts 3-byte integers but does not store them correctly
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Zszip.c:120, H5Z__can_apply_szip; H5Zszip.c:191, H5Z__set_local_szip
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: not-applicable

The filter asks for 24 bits per pixel and passes 3-byte elements. The szip library takes pixels of more than 16 bits from 4-byte words, so other values are stored. The dataset is written without an error and reads back different (`scripts/generate-szip-fixtures.c`, `tests/szip_test.rs`; the version of libhdf5 used for the fixtures is not recorded).

The port does not write szip data. Existing files are read as libhdf5 reads them, since the original values are not in the file. An szip encoder that refuses 3-byte elements is prepared but not released.

### HDF5-B009: Conversion between enumerated types maps members to the wrong values
- Type: logic
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: possible
- Evidence: reproduced
- Location: H5Tconv_enum.c:115, H5T__conv_enum_init; H5Tconv_enum.c:426, H5T__conv_enum
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/issues/7013
- Port: fixed

`dst_sh` is set from the source type, so the source members are compared with themselves. If the destination has other members in between, values are mapped by position instead of by name. Seen with 2.4.0: source `b=10, c=20`, destination `a=999, b=100, c=200`; 10 and 20 become 999 and 100, without an error.

If the source has more members than the destination, which can come from a file, the position can also be after the last value of the destination, and line 426 copies from there. That part was only read, not run.

### HDF5-B010: Integer conversion that changes the byte order ignores precision and sign
- Type: logic
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Tconv.c:333, H5T__conv_order; H5Tconv.c:509, H5T__conv_order_opt
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/6940
- Port: fixed

Integers of the same size and opposite byte order are only swapped. Seen with 2.4.0 on a little-endian computer: unsigned big-endian 4294967295 read as a signed 32-bit integer gives -1, while the little-endian type gives 2147483647; -1 in a signed big-endian 24-bit type stored in 4 bytes gives 16777215.

### HDF5-B011: Floating-point value just above the largest integer is converted to the smallest
- Type: portability
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Tconv_macros.h:841, H5T_CONV_Fx_NOEX_CORE
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7070
- Port: fixed

The maximum of the integer type is rounded up when it is converted to the floating-point type, and the comparison is `>`. A value equal to the rounded maximum is cast out of range, which is undefined behaviour. Seen with 2.4.0 on x86-64: 2147483648.0 as `float` gives -2147483648, while 4e9 gives 2147483647 as documented.

### HDF5-B012: Rounding up a subnormal number gives half of the value
- Type: numeric
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Tconv_float.c:494, H5T__conv_f_f_loop
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

For subnormal results, the carry of `H5T__bit_inc` is dropped. If the mantissa is all ones it becomes zero and the exponent is not increased. This is the software converter, used for example for big-endian data. Seen with 2.4.0: big-endian 1.4693679378436316e-39 as a 32-bit float gives 2^-130 instead of 2^-129.

### HDF5-B013: H5Tget_native_type writes outside of a buffer for an enumerated type with reduced precision
- Type: memory (CWE-787)
- Effect: memory-write
- Trigger: rare-valid-input
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5Tnative.c:352, H5T__get_native_type
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7034
- Port: fixed

A member value is copied with the size of the original base type to a buffer with the size of the native type. The native type is chosen by precision, so for a 4-byte integer with 16 bits of precision the buffer has 2 bytes. `h5dump` calls this function for every dataset.

### HDF5-B014: Unlimited dimension is lost in files with 2- or 4-byte lengths
- Type: integer
- Effect: false-success
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Osdspace.c:303, H5O__sdspace_encode
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/issues/6864
- Port: fixed

`H5S_UNLIMITED` is a 64-bit value with all bits set. It is cut to the length size when written, and not extended when read. Seen with 2.4.0 after `H5Pset_sizes(fcpl, 8, 4)`: with the latest file format, the dataset is created without an error and cannot be opened again; with the earliest one, the maximum is 4294967295 instead of unlimited. The port reads such a value as unlimited.

### HDF5-B015: Files with 2-byte lengths cannot store dense attributes, links or shared messages
- Type: validation
- Effect: false-success
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5HFcache.c:344, H5HF__dtable_encode; H5HFhdr.c:328, H5HF__hdr_create
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

The largest direct block of these heaps is 64 KiB (`H5Adense.c`, `H5Gdense.c`, `H5SM.c`), which becomes 0 in 2 bytes. The parameters of the heap are only checked in debug builds. Seen with 2.4.0: twelve attributes are written without an error, and cannot be opened after the file is closed. The port gives an error when writing.

### HDF5-B016: A dataset stored as one large chunk loses its data if no fill value is written
- Type: logic
- Effect: false-success
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Dchunk.c:4110 and 4287, H5D__chunk_write; H5Dsingle.c:286, H5D__single_idx_insert
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/issues/7092
- Port: fixed

When the address of the chunk is added to the index from these two places, the dataset is passed as `NULL`, so the layout is not marked as changed and the address never gets into the file. Seen with 2.4.0: one chunk of 16 MB, which is too large for the chunk cache, latest file format and `H5D_FILL_TIME_NEVER`. Writing and closing succeed, but the storage size is then 0 and all values read as 0.

### HDF5-B017: Creating a file empties it before finding out that another process has it locked
- Type: error-handling
- Effect: wrong-result
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: H5Fint.c:1980, H5F_open; H5FDsec2.c:276, H5FD__sec2_open
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/issues/6919
- Port: fixed

`H5Fcreate` with `H5F_ACC_TRUNC` opens the file with `O_TRUNC` and takes the lock after that. Seen with 2.4.0 while another process had the file open: the call fails, but the file is empty and the data is gone. The port takes the lock first.

### HDF5-B018: Wrong data after a failed read of a contiguous dataset
- Type: error-handling
- Effect: wrong-result
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: read
- Location: H5Dcontig.c:1080, 1153, 1343 and 1457, H5D__contig_readvv_sieve_cb and H5D__contig_writevv_sieve_cb
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/issues/7090
- Port: fixed

The position and size of the sieve buffer are set before the read. If the read fails, they stay, although the buffer has other content. If the program tries again, it gets that content without an error, and after a write it can be stored in the file.

### HDF5-B019: Chunk size in bytes wraps around and the chunk buffers are too small
- Type: integer (CWE-190)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5Dchunk.c:919, H5D__chunk_set_sizes; H5Olayout.c:201, 317 and 374, H5O__layout_decode
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7064
- Port: fixed

The size is the product of the dimensions of the chunk and the size of the datatype, without an overflow check. The comment there says that 64 bits are enough to detect large chunks, but the product itself can exceed them. The chunk buffer then has the wrapped size, while elements are addressed with the real dimensions. Reading uses memory after the buffer, writing to such a dataset changes it.

### HDF5-B020: Fixed array index is read and written beyond the number of elements in its header
- Type: validation (CWE-787)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5FA.c:335, H5FA_set; H5FA.c:441, H5FA_get; H5FAdblock.c:140, H5FA__dblock_alloc; H5Dfarray.c, H5D__farray_idx_get_addr
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/6883
- Port: fixed

The array is allocated from the element count in its own header. The index comes from the dimensions of the dataset, and the two are never compared; `H5FA_set` has an `assert`, `H5FA_get` nothing. Reading a dataset takes chunk addresses from outside of the buffer, and adding a chunk writes there. The product at `H5FAdblock.c:140` can also wrap around, and the shift at `H5FAcache.c:316` uses a byte from the file; the pull request is about these two.

### HDF5-B021: Extensible array index goes beyond the super block table of its header
- Type: validation (CWE-787)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5EA.c:382, 408 and 460, H5EA__lookup_elmt; H5EAhdr.c:185, H5EA__hdr_init
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

The number of super blocks follows from the `max_nelmts_bits` in the header of the array. It is not compared with the same value in the layout message, nor with the largest index in the header. For a larger chunk index, the entry of `sblk_info` is outside of the table, and with the result addresses are read from, or when writing stored in, the arrays of the index block.

### HDF5-B022: Filtered huge object in a fractal heap is copied with its decompressed size into a buffer of the stated size
- Type: memory (CWE-787)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5HFhuge.c:762, H5HF__huge_op_real; H5Oshared.c:147, H5O__shared_read
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7033
- Port: fixed

The file has the size of the object in memory, and the caller allocates this much. The size of the data that the filters return is not compared with it. In `H5O__shared_read` the buffer can be on the stack.

### HDF5-B023: Heap offset is looked up beyond the rows of a fractal heap's indirect block
- Type: validation (CWE-787)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5HFdblock.c:519 to 572, H5HF__man_dblock_locate; H5HFdtable.c:92, H5HF__dtable_init
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

The row is computed from the offset in the object's ID. The offset is only compared with the heap size in the header, and the row is not compared with the number of rows of the block (only an `assert` for child blocks). The address is then taken from outside of `ents`. If it happens to be undefined, a new block is created and its address is stored there. The header itself is not checked for consistency either: the maximum heap size can be smaller than the first row, which makes the number of rows wrap around.

### HDF5-B024: v2 B-tree node that is used twice is read with the record count of the wrong pointer
- Type: validation (CWE-787)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5B2int.c:1595, H5B2__iterate_node; H5B2leaf.c:165, H5B2__protect_leaf; H5B2int.c, H5B2__protect_internal
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7059
- Port: fixed

The number of records in a node is stored in the pointer to it, and is checked when the node is loaded. If a second pointer with a larger number leads to a node that is in the cache, the check does not run. `H5B2__iterate_node` then copies that number of records from the node into a buffer for the largest valid number.

### HDF5-B025: Table of dense attributes or links overflows if the B-tree has more records than stated
- Type: validation (CWE-787)
- Effect: memory-write
- Trigger: malformed-file
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5Aint.c:1616, H5A__dense_build_table_cb; H5Gdense.c:723, H5G__dense_build_table_cb
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7043
- Port: fixed

The table is allocated from the record count in the header of the B-tree, or for links from the count in the link info message, and is filled while walking over the nodes. Only an `assert` compares the two.

### HDF5-B026: Loading a cache image writes outside of a buffer in files with 2- or 4-byte addresses
- Type: memory (CWE-787)
- Effect: memory-write
- Trigger: rare-valid-input
- Input: user
- Severity: high
- Security: possible
- Evidence: read
- Location: H5Cimage.c:2858, H5C__reconstruct_cache_entry; H5Cimage.c:1496, H5C__decode_cache_image_entry
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/pull/7060
- Port: fixed

The array of parent addresses is allocated with the address size of the file instead of `sizeof(haddr_t)`. Files written by the library itself are enough.

### HDF5-B027: Range check of a cache image entry uses the size before it is read
- Type: logic
- Effect: none
- Trigger: malformed-file
- Input: user
- Severity: low
- Security: no
- Evidence: read
- Location: H5Cimage.c:2832, H5C__reconstruct_cache_entry
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

`addr + size` is compared with the end of the file while `size` is still 0. An entry that starts inside the file and ends after it is accepted.

### HDF5-B028: Virtual dataset that maps to itself recurses until the stack is full
- Type: resource (CWE-674)
- Effect: crash
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: possible
- Evidence: reproduced
- Location: H5Dvirtual.c:3379, H5D__virtual_read_one_src
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

There is no check for loops and no limit on depth when the source of a virtual dataset is virtual. That the library crashes is recorded in the history of the port (commit f61cfdf); it was not repeated for this list. The port reports loops, and nesting deeper than 32.

### HDF5-B029: Nested datatype is decoded by recursion over its depth
- Type: resource (CWE-674)
- Effect: crash
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: possible
- Evidence: read
- Location: H5Odtype.c:120, H5O__dtype_decode_helper
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: https://github.com/HDFGroup/hdf5/issues/7005
- Port: fixed

The function calls itself for members and base types (lines 472, 655, 730, 787 and 851) without a limit. A message in an object header is at most 64 KiB, but a shared message in a fractal heap can be larger. The port stops at a depth of 64.

### HDF5-B030: B-tree nodes with several parents are visited again for each of them
- Type: resource (CWE-407)
- Effect: hang
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: possible
- Evidence: read
- Location: H5B.c:1160, H5B__iterate_helper; H5B2int.c:1673 and 1684, H5B2__iterate_node
- Upstream: found in 0419178bd240; latest checked: 0419178bd240 (2026-12-29); reported: unknown
- Port: fixed

The level of each node is checked, so a loop is found, but not a node to which all entries of its parent lead. The number of visits is then the fan-out to the power of the depth, from a small file. The port refuses a node that is referenced twice.
