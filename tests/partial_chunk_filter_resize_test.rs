use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{File, MutableFile};

fn h5py(path: &Path, script: &str) {
    let result = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "libhdf5 partial chunk resize failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn resize_switches_flagged_array_edges_between_raw_and_filtered() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_partial_filter.h5");
    let names = ["fixed", "extensible", "btree2"];
    h5py(
        &path,
        r#"
import ctypes, sys, h5py, numpy as np
set_opts = ctypes.CDLL(h5py.h5p.__file__).H5Pset_chunk_opts
set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_opts.restype = ctypes.c_int
unlimited = h5py.h5s.UNLIMITED
with h5py.File(sys.argv[1], 'w', libver=('v110','v110'), userblock_size=512) as f:
    for name, maximum in [('fixed',(6,8)), ('extensible',(unlimited,8)),
                          ('btree2',(unlimited,unlimited))]:
        props = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        props.set_chunk((3,4))
        props.set_deflate(4)
        props.set_fill_value(np.array(-9, dtype='<i4'))
        assert set_opts(props.id, 2) == 0
        space = h5py.h5s.create_simple((6,8), maximum)
        d = h5py.Dataset(h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE, space, dcpl=props))
        d[:] = np.arange(48,dtype=np.int32).reshape(6,8)
"#,
    );

    let shrunk: Vec<i32> = (0..5)
        .flat_map(|row| (0..7).map(move |col| row * 8 + col))
        .collect();
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for name in names {
            file.resize_dataset(name, &[5, 7]).unwrap();
            assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), shrunk);
        }
    }
    h5py(
        &path,
        r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1]) as f:
    for d in f.values():
        np.testing.assert_array_equal(d[:], np.arange(48).reshape(6,8)[:5,:7])
        mask, raw = d.id.read_direct_chunk((0,0))
        assert mask == 0 and len(raw) < 48
        for coord in ((0,4),(3,0),(3,4)):
            mask, raw = d.id.read_direct_chunk(coord)
            assert mask == 0 and len(raw) == 48
"#,
    );

    let grown: Vec<i32> = (0..6)
        .flat_map(|row| {
            (0..8).map(move |col| {
                if row == 5 || col == 7 {
                    -9
                } else {
                    row * 8 + col
                }
            })
        })
        .collect();
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for name in names {
            file.resize_dataset(name, &[6, 8]).unwrap();
            assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), grown);
        }
    }
    let file = File::open(&path).unwrap();
    assert_eq!(file.eoa(), std::fs::metadata(&path).unwrap().len());
    h5py(
        &path,
        r#"
import sys, h5py, numpy as np
expected = np.full((6,8), -9)
expected[:5,:7] = np.arange(48).reshape(6,8)[:5,:7]
with h5py.File(sys.argv[1]) as f:
    for d in f.values():
        np.testing.assert_array_equal(d[:], expected)
        for coord in ((0,0),(0,4),(3,0),(3,4)):
            mask, raw = d.id.read_direct_chunk(coord)
            assert mask == 0 and len(raw) < 48
"#,
    );
}
