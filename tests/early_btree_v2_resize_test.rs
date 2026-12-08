use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};

fn h5py(directory: &Path, script: &str) {
    let result = Command::new("python3")
        .args(["-c", script])
        .arg(directory)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "HDF5 empty v2 B-tree comparison failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn empty_early_btree_v2_resize_materializes_a_native_chunk_index() {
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
set_opts = ctypes.CDLL(h5py.h5p.__file__).H5Pset_chunk_opts
set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_opts.restype = ctypes.c_int
unlimited = h5py.h5s.UNLIMITED
for name, target, filtered, flagged, early, width in (
    ('raw', (3, 3, 3), False, False, True, 8),
    ('partial', (3, 3, 3), True, True, True, 4),
    ('internal', (11, 7, 7), True, False, True, 8),
    ('incremental', (3, 3, 3), True, False, False, 8),
):
    path = root / (name + '.h5')
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, width)
    fcpl.set_userblock(512)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    with h5py.File(h5py.h5f.create(str(path).encode(), fcpl=fcpl, fapl=fapl)) as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2, 2))
        dcpl.set_fill_value(np.array(-58, dtype='>i4'))
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER if flagged else h5py.h5d.FILL_TIME_ALLOC)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY if early else h5py.h5d.ALLOC_TIME_INCR)
        if filtered:
            dcpl.set_deflate(4)
        if flagged:
            assert set_opts(dcpl.id, 2) == 0
        space = h5py.h5s.create_simple((2, 0, 2), (unlimited, unlimited, 8))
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
        ("raw", [3, 3, 3]),
        ("partial", [3, 3, 3]),
        ("internal", [11, 7, 7]),
        ("incremental", [3, 3, 3]),
    ] {
        let path = dir.path().join(format!("{name}.h5"));
        {
            let mut file = MutableFile::open_rw(&path).unwrap();
            let dataset = file.dataset("data").unwrap();
            let info = dataset.info().unwrap();
            assert_eq!(dataset.shape().unwrap(), [2, 0, 2]);
            assert_eq!(info.layout.chunk_index_type, Some(ChunkIndexType::BTreeV2));
            assert_eq!(info.layout.chunk_index_addr, Some(u64::MAX));
            file.resize_dataset("data", &target).unwrap();
            let dataset = file.dataset("data").unwrap();
            assert_eq!(dataset.read_cell::<i32>(&[2, 2, 2]).unwrap(), -58, "{name}");
            assert_eq!(
                dataset.info().unwrap().layout.chunk_index_addr == Some(u64::MAX),
                name == "incremental"
            );
        }
        let data = File::open(&path).unwrap();
        assert_eq!(data.eoa(), std::fs::metadata(path).unwrap().len());
    }

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name in ('raw', 'partial', 'internal', 'incremental'):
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
            rows, y, z = dataset.shape
            dataset.resize((rows + 2, y, z))
            dataset[rows + 1, 0, 0] = 123
    with h5py.File(actual) as a, h5py.File(reference) as b:
        np.testing.assert_array_equal(a['data'][:], b['data'][:])
        assert a['data'].id.get_num_chunks() == b['data'].id.get_num_chunks(), name
"#,
    );
}
