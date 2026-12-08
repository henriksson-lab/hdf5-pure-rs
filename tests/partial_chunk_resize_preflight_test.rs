use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{File, MutableFile};

fn h5py(path: &Path, script: &str) {
    let result = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
        .expect("run h5py reference");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn mixed_partial_chunk_resize_checks_encoder_before_rewriting_edges() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partial_scaleoffset_resize.h5");
    h5py(
        &path,
        r#"
import ctypes, sys, h5py, numpy as np
from h5py import h5d, h5p, h5s, h5t, h5z

set_opts = ctypes.CDLL(h5p.__file__).H5Pset_chunk_opts
set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_opts.restype = ctypes.c_int
dcpl = h5p.create(h5p.DATASET_CREATE)
dcpl.set_chunk((3, 4))
dcpl.set_scaleoffset(h5z.SO_INT, 0)
dcpl.set_fill_value(np.array(-7, dtype="<i4"))
assert set_opts(dcpl.id, 2) == 0
with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    data = h5py.Dataset(h5d.create(f.id, b"data", h5t.STD_I32LE,
                                  h5s.create_simple((5, 8), (9, 12)), dcpl=dcpl))
    data[:] = np.arange(40, dtype="<i4").reshape((5, 8))
with h5py.File(sys.argv[1], "r") as f:
    data = f["data"]
    assert data.id.get_chunk_info_by_coord((0, 4)).size < 48
    assert data.id.get_chunk_info_by_coord((3, 0)).size == 48
    np.testing.assert_array_equal(data[:], np.arange(40).reshape((5, 8)))
"#,
    );
    let original = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    // The top-right chunk would become raw before the bottom-left chunk
    // needs scale-offset encoding, which MutableFile does not implement.
    let err = file.resize_dataset("data", &[6, 7]).unwrap_err();
    assert!(err.to_string().contains("cannot encode filter 6"), "{err}");
    assert_eq!(std::fs::read(&path).unwrap(), original);

    // Rewriting the already raw boundary needs neither filter direction.
    file.resize_dataset("data", &[4, 8]).unwrap();
    file.resize_dataset("data", &[5, 8]).unwrap();
    drop(file);
    let data = File::open(&path).unwrap().dataset("data").unwrap();
    let expected = (0..32).chain([-7; 8]).collect::<Vec<i32>>();
    assert_eq!(data.read::<i32>().unwrap(), expected);
    h5py(
        &path,
        r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    expected = np.arange(40).reshape((5, 8))
    expected[4, :] = -7
    np.testing.assert_array_equal(f["data"][:], expected)
"#,
    );
}
