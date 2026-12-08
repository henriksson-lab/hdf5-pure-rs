use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{Error, File, MutableFile};

fn h5py(directory: &Path, script: &str) {
    let output = Command::new("python3")
        .args(["-c", script])
        .arg(directory)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "HDF5 implicit resize comparison failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn growing_an_empty_implicit_dataset_allocates_its_full_grid() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import shutil
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name, width in [('default', 8), ('custom', 4), ('never', 8)]:
    path = root / (name + '.h5')
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, width)
    fcpl.set_userblock(512)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    with h5py.File(h5py.h5f.create(str(path).encode(), fcpl=fcpl, fapl=fapl)) as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2, 2))
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER if name == 'never' else h5py.h5d.FILL_TIME_IFSET)
        if name != 'default':
            dcpl.set_fill_value(np.array(-17, dtype='>i4'))
        space = h5py.h5s.create_simple((3, 0, 3), (7, 8, 7))
        d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32BE, space, dcpl=dcpl))
        assert d.id.get_num_chunks() == 0
    native = root / (name + '.native.h5')
    shutil.copyfile(path, native)
    with h5py.File(native, 'r+') as f:
        d = f['data']
        d.resize((3, 5, 3))
        assert d.id.get_num_chunks() == 12
        np.testing.assert_array_equal(d[:], np.full(d.shape, -17 if name == 'custom' else 0))
        d.resize((2, 2, 2))
        d.resize((4, 7, 6))
"#,
    );

    for (name, initial_fill) in [("default", 0), ("custom", -17), ("never", 0)] {
        let path = dir.path().join(format!("{name}.h5"));
        let initial_len = std::fs::metadata(&path).unwrap().len();
        let mut file = MutableFile::open_rw(&path).unwrap();
        let info = file.dataset("data").unwrap().info().unwrap();
        assert_eq!(info.layout.chunk_index_type, Some(ChunkIndexType::Implicit));
        assert_eq!(info.layout.chunk_index_addr, Some(u64::MAX));
        file.resize_dataset("data", &[3, 5, 3]).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(dataset.num_chunks().unwrap(), 12);
        assert_eq!(dataset.read::<i32>().unwrap(), vec![initial_fill; 45]);
        let addr = dataset.info().unwrap().layout.chunk_index_addr.unwrap();
        assert_eq!(addr + 512, initial_len);
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            initial_len + 64 * 32
        );
        file.resize_dataset("data", &[2, 2, 2]).unwrap();
        file.resize_dataset("data", &[4, 7, 6]).unwrap();
        assert_eq!(file.dataset("data").unwrap().num_chunks().unwrap(), 24);
        let read = File::open(&path).unwrap();
        assert_eq!(read.eoa(), initial_len + 64 * 32);
    }

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name in ('default', 'custom', 'never'):
    actual = root / (name + '.h5')
    native = root / (name + '.native.h5')
    with h5py.File(actual, 'r+') as a, h5py.File(native, 'r+') as b:
        d, expected = a['data'], b['data']
        np.testing.assert_array_equal(d[:], expected[:], err_msg=name)
        assert d.id.get_storage_size() == expected.id.get_storage_size() == 24 * 32
        for dataset in (d, expected):
            dataset[2, 6, 4] = 123
    with h5py.File(actual) as a, h5py.File(native) as b:
        np.testing.assert_array_equal(a['data'][:], b['data'][:], err_msg=name)
"#,
    );
}

#[test]
fn implicit_growth_rejects_an_unrepresentable_file_end_before_writing() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py

path = pathlib.Path(sys.argv[1]) / 'narrow.h5'
fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_sizes(2, 2)
fcpl.set_userblock(512)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
with h5py.File(h5py.h5f.create(str(path).encode(), fcpl=fcpl, fapl=fapl)) as f:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((2, 2))
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    space = h5py.h5s.create_simple((3, 0), (7, 4096))
    d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32BE, space, dcpl=dcpl))
    assert d.id.get_num_chunks() == 0
with h5py.File(path) as f:
    assert f['data'].shape == (3, 0)
"#,
    );
    let path = dir.path().join("narrow.h5");
    let original = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    let result = file.resize_dataset("data", &[3, 1]);
    assert!(
        matches!(result, Err(Error::InvalidFormat(message)) if message.contains("implicit chunk grid end address"))
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
}
