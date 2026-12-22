use std::process::Command;

use hdf5_pure_rust::{File, H5Value};

#[test]
fn compound_float_fields_use_the_declared_layout_and_byte_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("compound_float.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys, h5py, numpy as np
from h5py import h5d, h5s, h5t

custom32 = h5t.IEEE_F32LE.copy()
custom32.set_ebias(128)
custom64 = h5t.IEEE_F64BE.copy()
custom64.set_ebias(1024)

memory_type = np.dtype([
    ("custom32", "<f4"),
    ("custom64", "<f8"),
    ("standard32", "<f4"),
    ("standard64", "<f8"),
    ("half", "<f2"),
])
file_type = h5t.create(h5t.COMPOUND, memory_type.itemsize)
for name, datatype in [
    ("custom32", custom32),
    ("custom64", custom64),
    ("standard32", h5t.IEEE_F32BE),
    ("standard64", h5t.IEEE_F64LE),
    ("half", h5t.py_create(np.dtype("<f2"))),
]:
    file_type.insert(name.encode(), memory_type.fields[name][1], datatype)

data = np.empty(3, dtype=memory_type)
data["custom32"] = [1.0, -2.0, 3.5]
data["custom64"] = [2.0, -4.0, 7.0]
data["standard32"] = [-0.0, 0.125, -3.25]
data["standard64"] = [0.0, -0.5, 6.25]
data["half"] = [1.0, -2.0, 3.5]
memory = h5t.py_create(memory_type)

with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    dataset = h5d.create(f.id, b"compound", file_type, h5s.create_simple((3,)))
    dataset.write(h5s.ALL, h5s.ALL, data, mtype=memory)
    extended = np.empty(3, dtype=[("wide", np.longdouble)])
    extended["wide"] = [1.25, -2.0, 3.5]
    f["extended"] = extended
with h5py.File(sys.argv[1], "r") as f:
    observed = np.empty_like(data)
    h5d.open(f.id, b"compound").read(h5s.ALL, h5s.ALL, observed, mtype=memory)
    np.testing.assert_array_equal(observed, data)
    assert np.signbit(observed["standard32"][0])
    np.testing.assert_array_equal(f["extended"]["wide"].astype("f8"), [1.25, -2.0, 3.5])
"#,
        )
        .arg(&path)
        .output()
        .expect("run h5py compound float fixture generator");
    assert!(
        output.status.success(),
        "could not produce reference compound floats: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("compound").unwrap();
    assert_eq!(
        dataset.read_field::<f32>("custom32").unwrap(),
        [1.0, -2.0, 3.5]
    );
    let mut custom64 = [0f64; 3];
    dataset.read_field_into("custom64", &mut custom64).unwrap();
    assert_eq!(custom64, [2.0, -4.0, 7.0]);

    for (name, expected) in [
        ("custom32", [1.0f64, -2.0, 3.5]),
        ("custom64", [2.0, -4.0, 7.0]),
        ("standard32", [-0.0, 0.125, -3.25]),
        ("standard64", [0.0, -0.5, 6.25]),
        ("half", [1.0, -2.0, 3.5]),
    ] {
        let bits: Vec<u64> = dataset
            .read_field_values(name)
            .unwrap()
            .into_iter()
            .map(|value| match value {
                H5Value::Float(value) => value.to_bits(),
                other => panic!("expected a float for {name}, got {other:?}"),
            })
            .collect();
        assert_eq!(bits, expected.map(f64::to_bits), "{name}");
    }

    assert_eq!(
        dataset.read_field_raw("custom32").unwrap(),
        [2.0f32, -4.0, 7.0].map(f32::to_le_bytes)
    );
    // Converted like Dataset::read (truncate, clamp negatives to 0), not
    // the raw bits reinterpreted.
    assert_eq!(dataset.read_field::<u32>("custom32").unwrap(), [1, 0, 3]);
    assert_eq!(
        dataset.read_field_raw("custom64").unwrap(),
        [4.0f64, -8.0, 14.0].map(f64::to_be_bytes)
    );
    assert_eq!(
        dataset.read_field_raw("half").unwrap(),
        [0x3c00u16, 0xc000, 0x4300].map(u16::to_le_bytes)
    );
    assert_eq!(
        file.dataset("extended")
            .unwrap()
            .read_field_values("wide")
            .unwrap(),
        [1.25, -2.0, 3.5].map(H5Value::Float)
    );
}
