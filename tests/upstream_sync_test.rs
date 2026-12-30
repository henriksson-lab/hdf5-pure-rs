//! Regression tests for behavior changes translated from upstream libhdf5
//! commits (see analysis/upstream_sync.md). Fixtures are written with h5py at
//! test time; a test is skipped when python3/h5py is not available.

use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::checksum::checksum_metadata;
use hdf5_pure_rust::File;

/// Run an h5py script with `path` as `sys.argv[1]`; false if h5py is missing.
fn h5py_write(path: &Path, script: &str) -> bool {
    let out = Command::new("python3")
        .arg("-c")
        .arg(format!(
            "import sys\ntry:\n    import h5py, numpy as np\nexcept ImportError:\n    sys.exit(77)\n\
             path = sys.argv[1]\n{script}\n"
        ))
        .arg(path)
        .output();
    match out {
        Ok(out) if out.status.success() => true,
        Ok(out) if out.status.code() == Some(77) => false,
        Ok(out) => panic!(
            "h5py fixture script failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(_) => false,
    }
}

/// Upstream 01b7084924: reading a chunked variable-length dataset with a
/// non-default fill value and unwritten chunks returns the fill value
/// (libhdf5 1.14.x failed with "no write intent on file" in read-only mode).
#[test]
fn vlen_fill_value_for_unwritten_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_fill.h5");
    if !h5py_write(
        &path,
        "with h5py.File(path, 'w') as f:\n\
         \x20   d = f.create_dataset('s', shape=(10,), chunks=(5,), dtype=h5py.string_dtype(), fillvalue=b'fill')\n\
         \x20   d[0:5] = ['a', 'b', 'c', 'd', 'e']",
    ) {
        return;
    }
    let file = File::open(&path).unwrap();
    let strings = file.dataset("s").unwrap().read_strings().unwrap();
    assert_eq!(
        strings,
        ["a", "b", "c", "d", "e", "fill", "fill", "fill", "fill", "fill"]
    );
}

/// Upstream 7d3f2397e2: a VDS mapping whose source selection lies outside
/// the source dataset's extent, or has a different rank, fails with an error
/// naming the source dataset (libhdf5 1.14.x read wrong elements or crashed).
#[test]
fn vds_source_selection_checked_against_source_extent_and_rank() {
    let dir = tempfile::tempdir().unwrap();
    let vds = dir.path().join("vds.h5");
    if !h5py_write(
        &vds,
        "import os\n\
         src = os.path.join(os.path.dirname(path), 'vsrc.h5')\n\
         with h5py.File(src, 'w') as f:\n\
         \x20   f['small'] = np.arange(5, dtype=np.int32)\n\
         \x20   f['twod'] = np.arange(10, dtype=np.int32).reshape(2, 5)\n\
         with h5py.File(path, 'w') as f:\n\
         \x20   for name, source in [('oob', 'small'), ('rank', 'twod')]:\n\
         \x20       lay = h5py.VirtualLayout(shape=(10,), dtype=np.int32)\n\
         \x20       lay[0:10] = h5py.VirtualSource('vsrc.h5', source, shape=(10,))[0:10]\n\
         \x20       f.create_virtual_dataset(name, lay, fillvalue=-1)",
    ) {
        return;
    }
    let file = File::open(&vds).unwrap();
    let err = file.dataset("oob").unwrap().read::<i32>().unwrap_err();
    assert!(
        err.to_string()
            .contains("outside the extent of source dataset 'small'"),
        "{err}"
    );
    let err = file.dataset("rank").unwrap().read::<i32>().unwrap_err();
    assert!(
        err.to_string()
            .contains("rank of source selection doesn't match rank of source dataset 'twod'"),
        "{err}"
    );
}

/// Upstream 9f6e03133e: negative floats with magnitude below 1 convert to 0
/// in a signed integer destination (libhdf5 1.14.x's software conversion,
/// used for non-native byte order, returned the type's minimum for -0.25).
#[test]
fn small_negative_floats_convert_to_zero() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("conv.h5");
    if !h5py_write(
        &path,
        "with h5py.File(path, 'w') as f:\n\
         \x20   vals = [-0.25, -0.75, -1.5, 0.25, -0.0]\n\
         \x20   f.create_dataset('be', data=np.array(vals, dtype='>f8'))\n\
         \x20   f.create_dataset('le', data=np.array(vals, dtype='<f8'))",
    ) {
        return;
    }
    let file = File::open(&path).unwrap();
    for name in ["be", "le"] {
        let values = file.dataset(name).unwrap().read::<i32>().unwrap();
        assert_eq!(values, [0, 0, -1, 0, 0], "{name}");
        let values = file.dataset(name).unwrap().read::<i8>().unwrap();
        assert_eq!(values, [0, 0, -1, 0, 0], "{name}");
    }
}

/// Upstream 1325d30b21 and f8f0379c7c: ROS3 block caching FAPL parameters.
#[test]
fn ros3_block_caching_fapl_parameters() {
    use hdf5_pure_rust::engine::vfd::Ros3Config;
    use hdf5_pure_rust::hl::plist::file_access::{
        FileAccess, Ros3BlockCaching, HDF5_ROS3_VFD_DEFAULT_BLOCK_CACHE_SIZE,
        HDF5_ROS3_VFD_DEFAULT_BLOCK_SIZE,
    };

    let mut fapl = FileAccess::default();
    assert!(fapl.set_fapl_ros3_block_caching(1, 2, false).is_err());
    assert!(fapl.fapl_ros3_block_caching().is_err());

    fapl.set_fapl_ros3(Ros3Config {
        endpoint: None,
        region: None,
        token: None,
    });
    assert_eq!(
        fapl.fapl_ros3_block_caching().unwrap(),
        Ros3BlockCaching {
            block_size: HDF5_ROS3_VFD_DEFAULT_BLOCK_SIZE,
            block_cache_size: HDF5_ROS3_VFD_DEFAULT_BLOCK_CACHE_SIZE,
            lock_superblock: true,
        }
    );

    // A block larger than the cache is reduced to the cache size.
    fapl.set_fapl_ros3_block_caching(4096, 1024, false).unwrap();
    assert_eq!(
        fapl.fapl_ros3_block_caching().unwrap(),
        Ros3BlockCaching {
            block_size: 1024,
            block_cache_size: 1024,
            lock_superblock: false,
        }
    );
    // A zero size disables the adjustment.
    fapl.set_fapl_ros3_block_caching(4096, 0, true).unwrap();
    assert_eq!(fapl.fapl_ros3_block_caching().unwrap().block_size, 4096);
}

/// Dense link storage whose fractal heap is deflate-filtered and has grown an
/// indirect root block (written by libhdf5 2.4.0, `H5Pset_deflate` on the
/// gcpl plus `H5Pset_link_phase_change(0, 0)`, 3000 links). Objects past the
/// first direct block must be located at their real heap offsets.
#[test]
fn filtered_dense_links_with_indirect_root_read() {
    let file = hdf5_pure_rust::File::open("tests/data/hdf5_ref/filtered_dense_links.h5").unwrap();
    let group = file.group("filtered_links").unwrap();
    let mut names = Vec::new();
    group
        .visit_member_names(|name| {
            names.push(name.to_string());
            Ok(())
        })
        .unwrap();
    assert_eq!(names.len(), 3000);
    names.sort();
    for (i, name) in names.iter().enumerate() {
        assert_eq!(
            name,
            &format!("link_{i:05}_padding_to_make_names_long_enough")
        );
    }
    assert!(group
        .group("link_02999_padding_to_make_names_long_enough")
        .is_ok());
}

// ---------------------------------------------------------------------------
// Upstream sync e31c05781f → 0419178bd24
// ---------------------------------------------------------------------------

fn find_magic(image: &[u8], magic: &[u8; 4]) -> Vec<usize> {
    image
        .windows(4)
        .enumerate()
        .filter(|(_, window)| window == magic)
        .map(|(pos, _)| pos)
        .collect()
}

/// Write `patch` at `offset` in the metadata block of `len` bytes at
/// `block`, then store the checksum of the block's first `len - 4` bytes.
fn patch_metadata_block(image: &mut [u8], block: usize, len: usize, offset: usize, patch: &[u8]) {
    image[block + offset..block + offset + patch.len()].copy_from_slice(patch);
    let chk = checksum_metadata(&image[block..block + len - 4]);
    image[block + len - 4..block + len].copy_from_slice(&chk.to_le_bytes());
}

fn le_u16(image: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes(image[pos..pos + 2].try_into().unwrap())
}

fn le_u32(image: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(image[pos..pos + 4].try_into().unwrap())
}

fn le_u64(image: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(image[pos..pos + 8].try_into().unwrap())
}

// v2 B-tree header fields (file format specification); 8-byte addresses
// and lengths.
const BT2_NODE_SIZE: usize = 6;
const BT2_RREC_SIZE: usize = 10;
const BT2_DEPTH: usize = 12;
const BT2_MERGE: usize = 15;
const BT2_ROOT_ADDR: usize = 16;
const BT2_ROOT_NREC: usize = 24;
const BT2_ALL_NREC: usize = 26;
const BT2_HDR_SIZE: usize = 38;

/// A depth-1 v2 B-tree chunk index (300 chunks of one element) written by
/// h5py; returns the file image and the header position.
fn depth1_btree_v2_chunk_index(path: &Path) -> Option<(Vec<u8>, usize)> {
    if !h5py_write(
        path,
        "with h5py.File(path, 'w', libver='latest') as f:\n\
         \x20   d = f.create_dataset('d', shape=(1, 300), maxshape=(None, None), chunks=(1, 1), dtype='<i4')\n\
         \x20   d[...] = np.arange(300, dtype='<i4').reshape(1, 300)",
    ) {
        return None;
    }
    let image = std::fs::read(path).unwrap();
    let headers = find_magic(&image, b"BTHD");
    assert_eq!(headers.len(), 1);
    let hdr = headers[0];
    assert_eq!(
        le_u16(&image, hdr + BT2_DEPTH),
        1,
        "fixture must have depth 1"
    );
    Some((image, hdr))
}

fn read_d(path: &Path) -> hdf5_pure_rust::Result<Vec<i32>> {
    File::open(path)?.dataset("d")?.read::<i32>()
}

/// Upstream 6ce44690985 (test_corrupt_header): counts and sizes decoded
/// from a corrupt v2 B-tree header are refused instead of reaching
/// division, allocation or buffer arithmetic.
#[test]
fn corrupt_btree_v2_header_counts_and_sizes_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bt2_hdr.h5");
    let Some((pristine, hdr)) = depth1_btree_v2_chunk_index(&path) else {
        return;
    };
    let expected: Vec<i32> = (0..300).collect();
    let total = le_u64(&pristine, hdr + BT2_ALL_NREC);
    let cases: &[(&str, usize, Vec<u8>, Option<&str>)] = &[
        // An unmodified header (with a recomputed checksum) still works.
        ("pristine", BT2_DEPTH, vec![1, 0], None),
        ("zero record size", BT2_RREC_SIZE, vec![0, 0], Some("")),
        (
            "node smaller than its prefix",
            BT2_NODE_SIZE,
            vec![5, 0, 0, 0],
            Some(""),
        ),
        (
            "zero merge percent",
            BT2_MERGE,
            vec![0],
            Some("merge percent"),
        ),
        // Merge percent must stay below half the split percent (100).
        (
            "merge percent 50",
            BT2_MERGE,
            vec![50],
            Some("merge percent"),
        ),
        ("huge depth", BT2_DEPTH, vec![0xff, 0xff], Some("")),
        (
            "root record count above node capacity",
            BT2_ROOT_NREC,
            vec![0xff, 0xff],
            Some("root node record count"),
        ),
        (
            "total record count disagrees with the root node",
            BT2_ALL_NREC,
            (total + 5).to_le_bytes().to_vec(),
            Some("do not match its parent"),
        ),
    ];
    for (what, offset, patch, refusal) in cases {
        let mut image = pristine.clone();
        patch_metadata_block(&mut image, hdr, BT2_HDR_SIZE, *offset, patch);
        std::fs::write(&path, &image).unwrap();
        match (read_d(&path), refusal) {
            (Ok(values), None) => assert_eq!(values, expected, "{what}"),
            (Err(err), Some(needle)) => {
                assert!(err.to_string().contains(needle), "{what}: {err}")
            }
            (result, _) => panic!("{what}: unexpected {result:?}"),
        }
    }
}

/// Upstream 6ce44690985 (test_corrupt_child_nrec): a child pointer in the
/// root internal node that claims more records than a leaf can hold is
/// refused when the internal node is loaded.
#[test]
fn btree_v2_child_record_count_above_capacity_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bt2_child.h5");
    let Some((mut image, hdr)) = depth1_btree_v2_chunk_index(&path) else {
        return;
    };
    let node_size = le_u32(&image, hdr + BT2_NODE_SIZE) as usize;
    let rrec = usize::from(le_u16(&image, hdr + BT2_RREC_SIZE));
    let root = le_u64(&image, hdr + BT2_ROOT_ADDR) as usize;
    let root_nrec = usize::from(le_u16(&image, hdr + BT2_ROOT_NREC));
    assert_eq!(&image[root..root + 4], b"BTIN");
    let leaf_max = (node_size - 10) / rrec;
    assert!(leaf_max < 255, "one-byte record counts expected");
    // Depth 1: a child pointer is an address and a one-byte record count.
    let int_len = 6 + root_nrec * rrec + (root_nrec + 1) * 9 + 4;
    let child_nrec_off = 6 + root_nrec * rrec + 8;
    patch_metadata_block(
        &mut image,
        root,
        int_len,
        child_nrec_off,
        &[(leaf_max + 1) as u8],
    );
    std::fs::write(&path, &image).unwrap();
    let err = read_d(&path).unwrap_err();
    assert!(
        err.to_string()
            .contains("child node record count exceeds the node capacity"),
        "{err}"
    );
}

/// Upstream 6ce44690985 (test_corrupt_attr_index): the root record count of
/// a dense attribute name index is checked against the node capacity, so
/// listing the attributes fails instead of overrunning.
#[test]
fn corrupt_dense_attribute_name_index_root_count_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_attr.h5");
    if !h5py_write(
        &path,
        "with h5py.File(path, 'w', libver='latest') as f:\n\
         \x20   dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)\n\
         \x20   dcpl.set_attr_phase_change(0, 0)\n\
         \x20   space = h5py.h5s.create(h5py.h5s.SCALAR)\n\
         \x20   d = h5py.Dataset(h5py.h5d.create(f.id, b'd', h5py.h5t.STD_I32LE, space, dcpl=dcpl))\n\
         \x20   for u in range(20):\n\
         \x20       d.attrs['a%02d' % u] = np.int32(u)",
    ) {
        return;
    }
    let names = File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .attr_names()
        .unwrap();
    assert_eq!(names.len(), 20);

    let mut image = std::fs::read(&path).unwrap();
    let headers = find_magic(&image, b"BTHD");
    assert_eq!(headers.len(), 1);
    patch_metadata_block(
        &mut image,
        headers[0],
        BT2_HDR_SIZE,
        BT2_ROOT_NREC,
        &[0xff, 0xff],
    );
    std::fs::write(&path, &image).unwrap();
    let err = File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .attr_names()
        .unwrap_err();
    assert!(err.to_string().contains("root node record count"), "{err}");
}
