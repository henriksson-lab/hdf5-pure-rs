use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::MutableFile;

fn h5py(directory: &Path, script: &str) {
    let output = Command::new("python3")
        .args(["-c", script])
        .arg(directory)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "HDF5 single-chunk comparison failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn single_chunk_regrowth_initializes_early_storage_from_zero_extent() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import ctypes
import pathlib
import shutil
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
path = root / 'single.h5'
set_opts = ctypes.CDLL(h5py.h5p.__file__).H5Pset_chunk_opts
set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_opts.restype = ctypes.c_int
with h5py.File(path, 'w', libver=('v110', 'v110'), userblock_size=512) as f:
    for name in ('partial', 'full', 'undefined', 'incremental'):
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((4, 4))
        dcpl.set_deflate(4)
        dcpl.set_fill_value(np.array(-58, dtype='>i4'))
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER if name == 'partial' else h5py.h5d.FILL_TIME_ALLOC)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_INCR if name == 'incremental' else h5py.h5d.ALLOC_TIME_EARLY)
        if name in ('partial', 'incremental'):
            assert set_opts(dcpl.id, 2) == 0
        space = h5py.h5s.create_simple((4, 4), (4, 4))
        d = h5py.Dataset(h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32BE, space, dcpl=dcpl))
        d[:] = np.arange(16).reshape((4, 4))
        if name != 'undefined':
            d.resize((0, 4))
            assert d.id.get_num_chunks() == 0
native = root / 'single.native.h5'
shutil.copyfile(path, native)
with h5py.File(native, 'r+') as f:
    f['undefined'].resize((0, 4))
with h5py.File(native, 'r+') as f:
    for name, target in [('partial', (1, 3)), ('full', (4, 4)),
                         ('undefined', (4, 4)), ('incremental', (3, 2))]:
        d = f[name]
        d.resize(target)
        assert d.id.get_num_chunks() == (0 if name == 'incremental' else 1)
        np.testing.assert_array_equal(d[:], np.full(target, -58))
"#,
    );

    {
        let mut file = MutableFile::open_rw(dir.path().join("single.h5")).unwrap();
        file.resize_dataset("undefined", &[0, 4]).unwrap();
        for (name, target) in [
            ("partial", [1, 3]),
            ("full", [4, 4]),
            ("undefined", [4, 4]),
            ("incremental", [3, 2]),
        ] {
            let dataset = file.dataset(name).unwrap();
            assert_eq!(dataset.shape().unwrap(), [0, 4]);
            assert_eq!(
                dataset.info().unwrap().layout.chunk_index_type,
                Some(ChunkIndexType::SingleChunk),
                "{name}"
            );
            file.resize_dataset(name, &target).unwrap();
            let dataset = file.dataset(name).unwrap();
            assert_eq!(dataset.read_cell::<i32>(&[0, 0]).unwrap(), -58, "{name}");
        }
    }

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
with h5py.File(root / 'single.h5') as actual, h5py.File(root / 'single.native.h5') as reference:
    for name in actual:
        d, native = actual[name], reference[name]
        np.testing.assert_array_equal(d[:], native[:])
        assert d.id.get_num_chunks() == native.id.get_num_chunks(), name
        if d.id.get_num_chunks():
            actual_mask, actual_raw = d.id.read_direct_chunk((0, 0))
            native_mask, native_raw = native.id.read_direct_chunk((0, 0))
            assert actual_mask == native_mask == 0, name
            assert (len(actual_raw) == 64) == (len(native_raw) == 64), name
"#,
    );
}
