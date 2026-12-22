#![cfg(feature = "derive")]

use hdf5_pure_rust::{DeriveH5Type, File};

#[derive(Clone, Copy, Debug, Eq, PartialEq, DeriveH5Type)]
#[repr(u16)]
enum Swapped {
    Idle = 0x4567,
    Active = 0x1234,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, DeriveH5Type)]
#[repr(u16)]
enum Same {
    Idle = 0x1234,
    Active = 0x4567,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, DeriveH5Type)]
#[repr(u32)]
enum Wider {
    Idle = 100_000,
    Active = 200_000,
}

#[test]
fn typed_enum_fields_convert_by_name_and_use_native_code_bytes() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("enums.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys

import h5py
import numpy as np

path = sys.argv[1]
codes = {"Idle": 0x1234, "Active": 0x4567}
file_enum = h5py.enum_dtype(codes, basetype=">u2")
extended_enum = h5py.enum_dtype(dict(codes, Other=7), basetype=">u2")
with h5py.File(path, "w", libver=("v110", "v110")) as f:
    for name, datatype, values in [
        ("shared", file_enum, [(0x1234, 1), (0x4567, 2)]),
        ("unused", extended_enum, [(0x1234, 1), (0x4567, 2)]),
        ("unshared", extended_enum, [(0x1234, 1), (7, 2)]),
    ]:
        f.create_dataset(name, data=np.array(values, dtype=[("status", datatype), ("index", "<i4")]))

with h5py.File(path, "r") as f:
    for typ, values in [
        (h5py.enum_dtype({"Idle": 0x4567, "Active": 0x1234}, basetype="<u2"), [0x4567, 0x1234]),
        (h5py.enum_dtype(codes, basetype="<u2"), [0x1234, 0x4567]),
        (h5py.enum_dtype({"Idle": 100000, "Active": 200000}, basetype="<u4"), [100000, 200000]),
        (np.dtype("<u2"), [0x1234, 0x4567]),
    ]:
        memory = np.dtype([("status", typ)])
        out = np.zeros(2, dtype=memory)
        dataset = f["shared"].id
        dataset.read(h5py.h5s.ALL, h5py.h5s.ALL, out,
                     mtype=h5py.h5t.py_create(memory, logical=True))
        assert out["status"].tolist() == values, out["status"].tolist()
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("native typed enum field fixture failed: {stderr}");
    }

    let file = File::open(path).unwrap();
    let data = file.dataset("shared").unwrap();
    assert_eq!(
        data.read_field::<Swapped>("status").unwrap(),
        [Swapped::Idle, Swapped::Active]
    );
    assert_eq!(
        data.read_field::<Same>("status").unwrap(),
        [Same::Idle, Same::Active]
    );
    assert_eq!(data.read_field::<u16>("status").unwrap(), [0x1234, 0x4567]);
    // Enum codes widen to a larger integer like a top-level read.
    assert_eq!(data.read_field::<u32>("status").unwrap(), [0x1234, 0x4567]);
    assert_eq!(
        data.read_field_raw("status").unwrap(),
        [0x1234u16, 0x4567].map(u16::to_be_bytes)
    );
    let mut wider = [Wider::Idle; 2];
    data.read_field_into("status", &mut wider).unwrap();
    assert_eq!(wider, [Wider::Idle, Wider::Active]);

    let mut visited = Vec::new();
    file.dataset("unused")
        .unwrap()
        .visit_field("status", |value: Swapped| {
            visited.push(value);
            Ok(())
        })
        .unwrap();
    assert_eq!(visited, [Swapped::Idle, Swapped::Active]);
    let mut unchanged = [Swapped::Active; 2];
    assert!(file
        .dataset("unshared")
        .unwrap()
        .read_field_into("status", &mut unchanged)
        .is_err());
    assert_eq!(unchanged, [Swapped::Active; 2]);
}
