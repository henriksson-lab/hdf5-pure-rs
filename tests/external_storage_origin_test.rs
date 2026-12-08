use std::path::{Path, PathBuf};
use std::process::Command;

use hdf5_pure_rust::File;

const ROOT: &str = "HDF5_RUST_EXTERNAL_ORIGIN_TEST_ROOT";
const PREFIX: &str = "HDF5_EXTFILE_PREFIX";
const CONTAINER: &str = "container/data.h5";

#[test]
fn external_origin_child() {
    let Some(root) = std::env::var_os(ROOT).map(PathBuf::from) else {
        return;
    };
    let file = File::open(CONTAINER).unwrap();
    assert_eq!(file.path().as_deref(), Some(Path::new(CONTAINER)));
    let data = file.dataset("data").unwrap();
    assert_eq!(data.read::<i32>().unwrap(), [10, 20, 30, 40]);
    assert_eq!(data.read_slice::<i32, _>(1..3).unwrap(), [20, 30]);

    std::env::set_current_dir(root.join("decoy")).unwrap();
    let expected = match std::env::var(PREFIX).unwrap().as_str() {
        "${ORIGIN}/raw" => [10, 20, 30, 40],
        "container/raw" => [91, 92, 93, 94],
        other => panic!("unexpected prefix {other}"),
    };
    assert_eq!(file.path().as_deref(), Some(Path::new(CONTAINER)));
    assert_eq!(data.read::<i32>().unwrap(), expected);
    let mut selected = [0; 2];
    data.read_slice_into(1..3, &mut selected).unwrap();
    assert_eq!(selected, expected[1..3]);
}

#[test]
fn external_origin_is_relative_to_file_open_directory() {
    let root = tempfile::tempdir().unwrap();
    let setup = Command::new("python3")
        .args([
            "-c",
            r#"import struct
import sys
from pathlib import Path

import h5py

root = Path(sys.argv[1])
for name, values in [("open", [10, 20, 30, 40]), ("decoy", [91, 92, 93, 94])]:
    directory = root / name / "container" / "raw"
    directory.mkdir(parents=True)
    encoded = struct.pack("<4i", *values)
    (directory / "first.bin").write_bytes(b"pad" + encoded[:6])
    (directory / "final.bin").write_bytes(b"x" + encoded[6:])
with h5py.File(root / "open" / "container" / "data.h5", "w") as f:
    f.create_dataset("data", (4,), maxshape=(None,), dtype="<i4",
                     external=[("first.bin", 3, 6), ("final.bin", 1, h5py.h5f.UNLIMITED)])
"#,
        ])
        .arg(root.path())
        .output()
        .unwrap();
    if !setup.status.success() {
        let stderr = String::from_utf8_lossy(&setup.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("native external origin fixture failed: {stderr}");
    }

    for (prefix, expected) in [
        ("${ORIGIN}/raw", "10,20,30,40"),
        ("container/raw", "91,92,93,94"),
    ] {
        let native = Command::new("python3")
            .args([
                "-c",
                r#"import os
import sys
from pathlib import Path

import h5py

with h5py.File("container/data.h5") as f:
    dataset = f["data"]
    assert dataset[:].tolist() == [10, 20, 30, 40]
    assert dataset[1:3].tolist() == [20, 30]
    os.chdir(Path(sys.argv[1]) / "decoy")
    expected = [int(value) for value in sys.argv[2].split(",")]
    assert dataset[:].tolist() == expected
    assert dataset[1:3].tolist() == expected[1:3]
"#,
            ])
            .arg(root.path())
            .arg(expected)
            .current_dir(root.path().join("open"))
            .env(PREFIX, prefix)
            .output()
            .unwrap();
        assert!(
            native.status.success(),
            "native {prefix}: {}",
            String::from_utf8_lossy(&native.stderr)
        );

        let rust = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "external_origin_child"])
            .current_dir(root.path().join("open"))
            .env(ROOT, root.path())
            .env(PREFIX, prefix)
            .output()
            .unwrap();
        assert!(
            rust.status.success(),
            "Rust {prefix}: {}",
            String::from_utf8_lossy(&rust.stdout)
        );
    }
}
