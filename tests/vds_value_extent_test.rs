use hdf5_pure_rust::{File, H5Value};

#[test]
fn vds_fixed_value_reads_use_resolved_extent() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
source, target, absent = [root / name for name in ["source.h5", "target.h5", "absent.h5"]]
bounds = ("v110", "v110")
source_record = np.dtype([("id", ">i4"), ("flag", "<i2")])
target_record = np.dtype([("flag", "<i2"), ("id", "<i4")])
unlimited = h5py.h5s.UNLIMITED
with h5py.File(source, "w", libver=bounds) as f:
    f.create_dataset("text", data=np.array([b"a", b"bc", b"def", b"gh"], dtype="S3"),
                     maxshape=(None,))
    f.create_dataset("records",
                     data=np.array([(7, 1), (8, 2), (9, 3), (10, 4)], dtype=source_record),
                     maxshape=(None,))
with h5py.File(target, "w", libver=bounds) as f:
    for name, dtype in [("text", "S5"), ("records", target_record)]:
        layout = h5py.VirtualLayout(shape=(1,), dtype=dtype, maxshape=(None,))
        source_data = h5py.VirtualSource(source, name, shape=(4,), maxshape=(None,))
        layout[:unlimited] = source_data[:unlimited]
        f.create_virtual_dataset(name, layout)
    layout = h5py.VirtualLayout(shape=(2,), dtype="S5")
    layout[:1] = h5py.VirtualSource(source, "text", shape=(4,))[:1]
    layout[1:] = h5py.VirtualSource(absent, "text", shape=(1,))
    f.create_virtual_dataset("independent", layout)

with h5py.File(target, "r") as f:
    assert f["text"].shape == (4,)
    assert f["text"].asstr()[:].tolist() == ["a", "bc", "def", "gh"]
    assert f["records"]["id"].tolist() == [7, 8, 9, 10]
    assert f["independent"].asstr()[0] == "a"
"#,
        ])
        .arg(root.path())
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("native VDS value extent fixture failed: {stderr}");
    }

    let file = File::open(root.path().join("target.h5")).unwrap();
    let text = file.dataset("text").unwrap();
    assert_eq!(text.info().unwrap().dataspace.dims, [1]);
    assert_eq!(text.shape().unwrap(), [4]);
    assert_eq!(text.read_strings().unwrap(), ["a", "bc", "def", "gh"]);
    assert_eq!(text.read_string().unwrap(), "a");

    let records = file.dataset("records").unwrap();
    let mut ids = [0; 4];
    records.read_field_into("id", &mut ids).unwrap();
    assert_eq!(ids, [7i32, 8, 9, 10]);
    let mut raw = [0u8; 16];
    records.read_field_raw_into("id", &mut raw).unwrap();
    assert_eq!(raw, ids.map(i32::to_le_bytes).concat().as_slice());
    assert_eq!(
        records.read_field_values("id").unwrap(),
        ids.map(|id| H5Value::Int(i128::from(id)))
    );
    let mut short = [99i32; 3];
    assert!(records.read_field_into("id", &mut short).is_err());
    assert_eq!(short, [99; 3]);

    let independent = file.dataset("independent").unwrap();
    assert_eq!(independent.read_string().unwrap(), "a");
    let mut strings = vec!["original".to_owned()];
    assert!(independent.read_strings_into(&mut strings).is_err());
    assert_eq!(strings, ["original"]);
}
