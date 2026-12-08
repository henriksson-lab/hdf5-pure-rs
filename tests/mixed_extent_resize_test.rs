use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};
use std::process::Command;

#[test]
fn mixed_extent_resize_retains_stored_values_on_growing_axis() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Command::new("python3")
        .args([
            "-c",
            r#"import pathlib
import shutil
import sys
import h5py
import numpy as np

directory = pathlib.Path(sys.argv[1])
for name, libver, maximum, chunk in (
    ("btree_v1", "earliest", (16, 16), (4, 4)),
    ("fixed", "latest", (16, 16), (4, 4)),
    ("single", "latest", (8, 8), (8, 8)),
):
    path = directory / (name + ".h5")
    with h5py.File(path, "w", libver=libver) as f:
        initial = maximum if name == "single" else (6, 6)
        dataset = f.create_dataset("data", shape=initial, chunks=chunk,
                                   maxshape=maximum, fillvalue=-2, dtype="<i4")
        dataset.resize((6, 6))
        offset = (0, 0) if name == "single" else (4, 4)
        values = np.arange(10, 10 + chunk[0] * chunk[1], dtype="<i4")
        dataset.id.write_direct_chunk(offset, values.tobytes())
    reference = directory / (name + ".native.h5")
    shutil.copyfile(path, reference)
    with h5py.File(reference, "r+") as f:
        dataset = f["data"]
        dataset.resize((5, 7))
        assert dataset[offset[0], 6] == 10 + 6 - offset[1]
        dataset.resize((8, 8))
        assert dataset[offset[0], 7] == -2 and dataset[5, 6] == -2
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    if !fixture.status.success() {
        let stderr = String::from_utf8_lossy(&fixture.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py mixed extent fixture failed: {stderr}");
    }

    for (name, index_type, row, retained) in [
        ("btree_v1", None, 4, 12),
        ("fixed", Some(ChunkIndexType::FixedArray), 4, 12),
        ("single", Some(ChunkIndexType::SingleChunk), 0, 16),
    ] {
        let path = dir.path().join(format!("{name}.h5"));
        let mut file = MutableFile::open_rw(&path).unwrap();
        assert_eq!(
            file.dataset("data")
                .unwrap()
                .info()
                .unwrap()
                .layout
                .chunk_index_type,
            index_type,
            "{name}"
        );
        file.resize_dataset("data", &[5, 7]).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(
            dataset.read_cell::<i32>(&[row, 6]).unwrap(),
            retained,
            "{name}"
        );
        file.resize_dataset("data", &[8, 8]).unwrap();
    }

    let verify = Command::new("python3")
        .args([
            "-c",
            r#"import pathlib
import sys
import h5py
import numpy as np

directory = pathlib.Path(sys.argv[1])
for name in ("btree_v1", "fixed", "single"):
    with h5py.File(directory / (name + ".h5")) as actual, \
         h5py.File(directory / (name + ".native.h5")) as expected:
        np.testing.assert_array_equal(actual["data"][:], expected["data"][:])
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "HDF5 could not verify resized values: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let dataset = File::open(dir.path().join("single.h5"))
        .unwrap()
        .dataset("data")
        .unwrap();
    assert_eq!(dataset.read_cell::<i32>(&[0, 7]).unwrap(), -2);
}
