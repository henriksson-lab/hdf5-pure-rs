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
