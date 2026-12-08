use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};

fn run_h5py(path: &Path, width: u8, script: &str) -> bool {
    let Ok(result) = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .arg(width.to_string())
        .output()
    else {
        return false;
    };
    if result.status.code() == Some(77) {
        return false;
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    true
}

#[test]
fn vlen_fill_resize_preserves_heap_independence_for_native_writes() {
    let dir = tempfile::tempdir().unwrap();
    for width in [4, 8] {
        let path = dir.path().join(format!("vlen_fill_resize_{width}.h5"));
        if !run_h5py(
            &path,
            width,
            r#"
import os
import sys
try:
    import h5py
    import numpy as np
except ImportError:
    sys.exit(77)

fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_userblock(512)
fcpl.set_sizes(int(sys.argv[2]), 8)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
with h5py.File(h5py.h5f.create(os.fsencode(sys.argv[1]), h5py.h5f.ACC_TRUNC,
                              fcpl=fcpl, fapl=fapl)) as f:
    for name, maximum, compression in [('fixed', 8, None), ('single', 4, 'gzip'),
                                       ('extensible', None, 'gzip')]:
        dataset = f.create_dataset(name, (4,), maxshape=(maximum,), chunks=(4,),
                                   dtype=h5py.string_dtype(), fillvalue='fallback',
                                   compression=compression)
        dataset[:] = ['one', 'two', 'three', 'four']

    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((4,))
    dcpl.set_fill_value(np.array('fallback', dtype=h5py.string_dtype()))
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    dcpl.set_fill_time(h5py.h5d.FILL_TIME_ALLOC)
    dataset = h5py.Dataset(h5py.h5d.create(
        f.id, b'implicit', h5py.h5t.py_create(h5py.string_dtype(), logical=True),
        h5py.h5s.create_simple((4,), (8,)), dcpl=dcpl))
    dataset[:] = ['one', 'two', 'three', 'four']
"#,
        ) {
            return;
        }

        let prefix = [0x73; 512];
        let mut image = fs::read(&path).unwrap();
        image[..prefix.len()].copy_from_slice(&prefix);
        fs::write(&path, image).unwrap();

        let cases = [
            ("fixed", ChunkIndexType::FixedArray),
            ("single", ChunkIndexType::SingleChunk),
            ("extensible", ChunkIndexType::ExtensibleArray),
            ("implicit", ChunkIndexType::Implicit),
        ];
        {
            let mut file = MutableFile::open_rw(&path).unwrap();
            for (name, index_type) in cases {
                let info = file.dataset(name).unwrap().info().unwrap();
                assert_eq!(info.layout.chunk_index_type, Some(index_type), "{name}");
                file.resize_dataset(name, &[1]).unwrap();
                assert_eq!(file.dataset(name).unwrap().read_strings().unwrap(), ["one"]);
                let grown = if name == "implicit" { 8 } else { 4 };
                file.resize_dataset(name, &[grown]).unwrap();
                let mut expected = vec!["fallback"; grown as usize];
                expected[0] = "one";
                assert_eq!(
                    file.dataset(name).unwrap().read_strings().unwrap(),
                    expected,
                    "{name}"
                );
            }
        }
        assert_eq!(&fs::read(&path).unwrap()[..prefix.len()], &prefix);
        assert_eq!(
            File::open(&path).unwrap().eoa(),
            fs::metadata(&path).unwrap().len()
        );

        run_h5py(
            &path,
            width,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as f:
    for name in ('fixed', 'single', 'extensible', 'implicit'):
        dataset = f[name]
        assert dataset.fillvalue == b'fallback'
        assert dataset.asstr()[:].tolist() == ['one'] + ['fallback'] * (len(dataset) - 1)
        dataset[1] = 'replacement'
        if name == 'implicit':
            dataset[4] = 'growth'
with h5py.File(sys.argv[1]) as f:
    for name in ('fixed', 'single', 'extensible', 'implicit'):
        dataset = f[name]
        assert dataset.fillvalue == b'fallback', name
        expected = ['one', 'replacement'] + ['fallback'] * (len(dataset) - 2)
        if name == 'implicit':
            expected[4] = 'growth'
        assert dataset.asstr()[:].tolist() == expected, name
"#,
        );
    }
}

#[test]
fn vlen_numeric_fill_resize_preserves_heap_independence() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_numeric_fill_resize.h5");
    if !run_h5py(
        &path,
        8,
        r#"
import ctypes
import sys
try:
    import h5py
    import numpy as np
    set_fill = ctypes.CDLL(h5py.h5p.__file__).H5Pset_fill_value
except (ImportError, OSError, AttributeError):
    sys.exit(77)

class Sequence(ctypes.Structure):
    _fields_ = [('count', ctypes.c_size_t), ('data', ctypes.POINTER(ctypes.c_int32))]

set_fill.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
set_fill.restype = ctypes.c_int
values = (ctypes.c_int32 * 2)(17, 19)
fill = Sequence(2, values)
with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110')) as f:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((4,))
    memory_type = h5py.h5t.vlen_create(h5py.h5t.NATIVE_INT32)
    disk_type = h5py.h5t.vlen_create(h5py.h5t.STD_I32LE)
    assert set_fill(dcpl.id, memory_type.id, ctypes.byref(fill)) == 0
    dataset = h5py.Dataset(h5py.h5d.create(
        f.id, b'values', disk_type, h5py.h5s.create_simple((4,), (8,)), dcpl=dcpl))
    for i in range(4):
        dataset[i] = np.array([i + 1], dtype=np.int32)
"#,
    ) {
        return;
    }

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.resize_dataset("values", &[1]).unwrap();
        file.resize_dataset("values", &[4]).unwrap();
    }

    run_h5py(
        &path,
        8,
        r#"
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], 'r+') as f:
    dataset = f['values']
    assert [item.tolist() for item in dataset[:]] == [[1], [17, 19], [17, 19], [17, 19]]
    dataset[1] = np.array([88], dtype=np.int32)
with h5py.File(sys.argv[1], 'r+') as f:
    dataset = f['values']
    dataset.resize((8,))
    assert [item.tolist() for item in dataset[:]] == [[1], [88]] + [[17, 19]] * 6
"#,
    );
}
