use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};

fn h5py(directory: &Path, script: &str) {
    let output = Command::new("python3")
        .args(["-c", script])
        .arg(directory)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "HDF5 paged fixed-array comparison failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn first_chunk_write_initializes_only_its_fixed_array_page() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import shutil
import sys
import zlib
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name, width, maximum, target, offset in (
    ('middle', 8, (96, 96), (66, 66), (64, 64)),
    ('last', 4, (66, 94), (66, 94), (64, 92)),
):
    path = root / (name + '.h5')
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, 8)
    fcpl.set_userblock(512)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    with h5py.File(h5py.h5f.create(str(path).encode(), fcpl=fcpl, fapl=fapl)) as f:
        d = f.create_dataset('data', (64, 64), maxshape=maximum, chunks=(2, 2),
                             dtype='<i4', fillvalue=-17, compression='gzip', compression_opts=4)
        d[0, 0] = 77
        assert d.id.get_num_chunks() == 1
    native = root / (name + '.native.h5')
    shutil.copyfile(path, native)
    with h5py.File(native, 'r+') as f:
        d = f['data']
        d.resize(target)
        d.id.write_direct_chunk(offset, zlib.compress(np.full((2,2), 88, dtype='<i4').tobytes()), 0)
        assert d.id.get_num_chunks() == 2
"#,
    );

    for (name, target, offset) in [("middle", [66, 66], [64, 64]), ("last", [66, 94], [64, 92])] {
        let path = dir.path().join(format!("{name}.h5"));
        let mut file = MutableFile::open_rw(&path).unwrap();
        let layout = file.dataset("data").unwrap().info().unwrap().layout;
        assert_eq!(layout.chunk_index_type, Some(ChunkIndexType::FixedArray));
        file.resize_dataset("data", &target).unwrap();
        file.write_chunk("data", &offset, &[88_i32.to_le_bytes(); 4].concat())
            .unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(dataset.shape().unwrap(), target);
        assert_eq!(dataset.num_chunks().unwrap(), 2);
        assert_eq!(
            dataset.info().unwrap().layout.chunk_index_addr,
            layout.chunk_index_addr
        );
        assert_eq!(dataset.read_cell::<i32>(&offset).unwrap(), 88);
        assert_eq!(dataset.read_cell::<i32>(&[0, 0]).unwrap(), 77);
        assert_eq!(dataset.read_cell::<i32>(&[64, 4]).unwrap(), -17);
        assert_eq!(
            File::open(&path).unwrap().eoa(),
            std::fs::metadata(path).unwrap().len()
        );
    }

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import zlib
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name in ('middle', 'last'):
    path, native = root / (name + '.h5'), root / (name + '.native.h5')
    with h5py.File(path, 'r+') as a, h5py.File(native, 'r+') as b:
        d, expected = a['data'], b['data']
        np.testing.assert_array_equal(d[:], expected[:])
        assert d.id.get_num_chunks() == expected.id.get_num_chunks() == 2
        for dataset in (d, expected):
            raw = zlib.compress(np.full((2,2), 99, dtype='<i4').tobytes())
            dataset.id.write_direct_chunk((64,4), raw, 0)
    with h5py.File(path) as a, h5py.File(native) as b:
        np.testing.assert_array_equal(a['data'][:], b['data'][:])
        assert a['data'].id.get_num_chunks() == b['data'].id.get_num_chunks() == 3
"#,
    );
}
