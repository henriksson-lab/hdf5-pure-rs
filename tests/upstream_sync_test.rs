//! Regression tests for behavior changes translated from upstream libhdf5
//! commits (see analysis/upstream_sync.md). Fixtures are written with h5py at
//! test time; a test is skipped when python3/h5py is not available.

use std::path::Path;
use std::process::Command;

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
