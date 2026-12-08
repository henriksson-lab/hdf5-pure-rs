use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{Error, File, MutableFile};

fn h5py(directory: &Path, script: &str) {
    let output = Command::new("python3")
        .args(["-c", script])
        .arg(directory)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "HDF5 empty v1 B-tree comparison failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn empty_early_btree_v1_growth_builds_native_leaf_and_two_level_indexes() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import ctypes
import math
import pathlib
import shutil
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
set_k = ctypes.CDLL(h5py.h5p.__file__).H5Pset_istore_k
set_k.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_k.restype = ctypes.c_int
for name, v18, target, k, filters, never, early, width in (
    ('earliest', False, (3, 3, 3), 32, False, False, True, 8),
    ('v18', True, (3, 3, 3), 32, True, True, True, 4),
    ('split', True, (5, 3, 3), 2, True, False, True, 8),
    ('incremental', True, (3, 3, 3), 32, True, False, False, 8),
    ('rejected', True, (7, 7, 3), 2, True, False, True, 8),
):
    path = root / (name + '.h5')
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, 8)
    fcpl.set_userblock(512)
    assert set_k(fcpl.id, k) == 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    if v18:
        fapl.set_libver_bounds(h5py.h5f.LIBVER_V18, h5py.h5f.LIBVER_V18)
    with h5py.File(h5py.h5f.create(str(path).encode(), fcpl=fcpl, fapl=fapl)) as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2, 2))
        dcpl.set_fill_value(np.array(-58, dtype='>i4'))
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER if never else h5py.h5d.FILL_TIME_ALLOC)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY if early else h5py.h5d.ALLOC_TIME_INCR)
        if filters:
            dcpl.set_deflate(4)
        space = h5py.h5s.create_simple((2, 0, 2), (8, 8, 8))
        d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32BE, space, dcpl=dcpl))
        assert d.id.get_num_chunks() == 0
    native = root / (name + '.native.h5')
    shutil.copyfile(path, native)
    with h5py.File(native, 'r+') as f:
        d = f['data']
        d.resize(target)
        assert d.id.get_num_chunks() == (math.prod((n + 1) // 2 for n in target) if early else 0)
        np.testing.assert_array_equal(d[:], np.full(target, -58))
"#,
    );

    for (name, target) in [
        ("earliest", [3, 3, 3]),
        ("v18", [3, 3, 3]),
        ("split", [5, 3, 3]),
        ("incremental", [3, 3, 3]),
    ] {
        let path = dir.path().join(format!("{name}.h5"));
        {
            let mut file = MutableFile::open_rw(&path).unwrap();
            let dataset = file.dataset("data").unwrap();
            let info = dataset.info().unwrap();
            assert_eq!(dataset.shape().unwrap(), [2, 0, 2]);
            assert_eq!(info.layout.version, 3);
            assert_eq!(info.layout.chunk_index_type, None);
            assert_eq!(info.layout.chunk_index_addr, Some(u64::MAX));
            file.resize_dataset("data", &target).unwrap();
            let dataset = file.dataset("data").unwrap();
            assert_eq!(dataset.read_cell::<i32>(&[2, 2, 2]).unwrap(), -58, "{name}");
            let root = dataset.info().unwrap().layout.chunk_index_addr.unwrap();
            assert_eq!(root == u64::MAX, name == "incremental");
            if name == "split" {
                let bytes = std::fs::read(&path).unwrap();
                let physical = usize::try_from(root + 512).unwrap();
                assert_eq!(&bytes[physical..physical + 6], b"TREE\x01\x01");
            }
        }
        let file = File::open(&path).unwrap();
        assert_eq!(file.eoa(), std::fs::metadata(path).unwrap().len());
    }

    let path = dir.path().join("rejected.h5");
    let original = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    let result = file.resize_dataset("data", &[7, 7, 3]);
    assert!(
        matches!(result, Err(Error::Unsupported(message)) if message.contains("two-level root"))
    );
    assert_eq!(std::fs::read(path).unwrap(), original);

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name in ('earliest', 'v18', 'split', 'incremental'):
    actual = root / (name + '.h5')
    reference = root / (name + '.native.h5')
    with h5py.File(actual, 'r+') as a, h5py.File(reference, 'r+') as b:
        d, native = a['data'], b['data']
        np.testing.assert_array_equal(d[:], native[:])
        assert d.id.get_num_chunks() == native.id.get_num_chunks(), name
        for i in range(native.id.get_num_chunks()):
            coord = native.id.get_chunk_info(i).chunk_offset
            native_info = native.id.get_chunk_info_by_coord(coord)
            actual_info = d.id.get_chunk_info_by_coord(coord)
            assert actual_info.filter_mask == native_info.filter_mask, (name, coord)
            assert (actual_info.size == 32) == (native_info.size == 32), (name, coord)
        for dataset in (d, native):
            x, y, z = dataset.shape
            dataset.resize((x + 2, y, z))
            dataset[2, 2, 2] = 123
            dataset[x + 1, 0, 2] = 77
    with h5py.File(actual) as a, h5py.File(reference) as b:
        np.testing.assert_array_equal(a['data'][:], b['data'][:])
        assert a['data'].id.get_num_chunks() == b['data'].id.get_num_chunks(), name
"#,
    );
}
