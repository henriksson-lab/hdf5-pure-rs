use std::process::Command;

use hdf5_pure_rust::{File, H5Value};

#[test]
fn packed_compound_members_decode_logical_values_and_preserve_raw_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("packed_compound.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys, h5py, numpy as np
from h5py import h5d, h5s, h5t

signed = h5t.STD_I16LE.copy()
signed.set_precision(10)
signed.set_offset(3)
signed.set_pad(h5t.PAD_ONE, h5t.PAD_ONE)

unsigned = h5t.STD_U16BE.copy()
unsigned.set_precision(7)
unsigned.set_offset(4)
unsigned.set_pad(h5t.PAD_ONE, h5t.PAD_ONE)

nested = h5t.create(h5t.COMPOUND, 6)
nested.insert(b"unsigned", 0, unsigned)
nested.insert(b"array", 2, h5t.array_create(signed, (2,)))

file_type = h5t.create(h5t.COMPOUND, 10)
file_type.insert(b"signed", 0, signed)
file_type.insert(b"unsigned", 2, unsigned)
file_type.insert(b"nested", 4, nested)

memory_type = np.dtype([
    ("signed", "<i2"),
    ("unsigned", ">u2"),
    ("nested", [("unsigned", ">u2"), ("array", "<i2", (2,))]),
])
data = np.empty(3, dtype=memory_type)
data["signed"] = [3, -2, 511]
data["unsigned"] = [1, 127, 0]
data["nested"]["unsigned"] = [1, 127, 0]
data["nested"]["array"] = [[5, -2], [-512, 511], [0, -1]]

with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    dataset = h5py.Dataset(h5d.create(f.id, b"compound", file_type, h5s.create_simple((3,))))
    dataset[:] = data
with h5py.File(sys.argv[1], "r") as f:
    np.testing.assert_array_equal(f["compound"][:], data)
"#,
        )
        .arg(&path)
        .output()
        .expect("run h5py packed compound fixture generator");
    assert!(
        output.status.success(),
        "could not produce reference packed compound data: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("compound").unwrap();
    assert_eq!(dataset.read_field::<i16>("signed").unwrap(), [3, -2, 511]);
    let mut unsigned = [0u16; 3];
    dataset.read_field_into("unsigned", &mut unsigned).unwrap();
    assert_eq!(unsigned, [1, 127, 0]);

    assert_eq!(
        dataset.read_field_values("signed").unwrap(),
        [H5Value::Int(3), H5Value::Int(-2), H5Value::Int(511)]
    );
    assert_eq!(
        dataset.read_field_values("unsigned").unwrap(),
        [H5Value::UInt(1), H5Value::UInt(127), H5Value::UInt(0)]
    );
    assert_eq!(
        dataset.read_field_values("nested").unwrap(),
        [(1, [5, -2]), (127, [-512, 511]), (0, [0, -1])].map(|(unsigned, array)| {
            H5Value::Compound(vec![
                ("unsigned".into(), H5Value::UInt(unsigned)),
                (
                    "array".into(),
                    H5Value::Array(array.into_iter().map(H5Value::Int).collect()),
                ),
            ])
        })
    );

    assert_eq!(
        dataset.read_field_raw("signed").unwrap(),
        [[0x1f, 0xe0], [0xf7, 0xff], [0xff, 0xef]]
    );
    let mut raw = [0; 6];
    dataset.read_field_raw_into("unsigned", &mut raw).unwrap();
    assert_eq!(raw, [0xf8, 0x1f, 0xff, 0xff, 0xf8, 0x0f]);
}
