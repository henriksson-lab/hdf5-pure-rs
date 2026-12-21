#![cfg(feature = "derive")]

use hdf5_pure_rust::{DeriveH5Type, File};

#[derive(Clone, Copy, Debug, PartialEq, DeriveH5Type)]
#[repr(C)]
struct Member {
    code: i16,
    value: f32,
}

#[test]
fn typed_nested_compound_projection_converts_named_fields() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("nested.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys

import h5py
import numpy as np

path = sys.argv[1]
inner = np.dtype({"names": ["code", "value"], "formats": ["<i2", "<f4"],
                  "offsets": [0, 4], "itemsize": 8})
reordered = np.dtype({"names": ["value", "code"], "formats": [">f4", ">i2"],
                      "offsets": [0, 4], "itemsize": 8})
expected = [(7, 1.5), (-11, -2.25)]
disk_memory = np.dtype([("id", "<i4"), ("member", inner)])
projected_memory = np.dtype([("member", inner)])
data = np.zeros(2, dtype=disk_memory)
data["id"] = [10, 20]
data["member"]["code"] = [7, -11]
data["member"]["value"] = [1.5, -2.25]

with h5py.File(path, "w", libver=("v110", "v110")) as f:
    for name, file_type in [
        ("big_endian", np.dtype([("id", "<i4"), ("member", inner.newbyteorder(">"))])),
        ("reordered", np.dtype([("id", "<i4"), ("member", reordered)])),
    ]:
        dataset = f.create_dataset(name, shape=(2,), dtype=file_type)
        dataset.id.write(h5py.h5s.ALL, h5py.h5s.ALL, data, mtype=h5py.h5t.py_create(disk_memory))

    custom_float = h5py.h5t.IEEE_F32BE.copy()
    custom_float.set_ebias(128)
    packed_code = h5py.h5t.STD_I16BE.copy()
    packed_code.set_precision(10)
    packed_code.set_offset(3)
    packed = h5py.h5t.create(h5py.h5t.COMPOUND, 8)
    packed.insert(b"value", 0, custom_float)
    packed.insert(b"code", 4, packed_code)
    packed_record = h5py.h5t.create(h5py.h5t.COMPOUND, 12)
    packed_record.insert(b"id", 0, h5py.h5t.STD_I32LE)
    packed_record.insert(b"member", 4, packed)
    dataset = h5py.h5d.create(f.id, b"packed", packed_record, h5py.h5s.create_simple((2,)))
    dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, data, mtype=h5py.h5t.py_create(disk_memory))
    for name, file_type in [
        ("same", inner), ("big_endian", inner.newbyteorder(">")), ("reordered", reordered),
        ("narrow", np.dtype([("value", ">f4"), ("code", ">i2")])),
    ]:
        dataset = f.create_dataset("whole_" + name, shape=(2,), dtype=file_type, chunks=(1,))
        dataset.id.write(h5py.h5s.ALL, h5py.h5s.ALL, data["member"].copy(),
                         mtype=h5py.h5t.py_create(inner))
    narrow = np.dtype([("value", ">f4"), ("code", ">i2")])
    for name, is_attr in [("scalar", False), ("attribute", True)]:
        scalar = h5py.h5s.create(h5py.h5s.SCALAR)
        if is_attr:
            handle = h5py.h5a.create(f.id, name.encode(), h5py.h5t.py_create(narrow), scalar)
            handle.write(np.array(data["member"][0], dtype=inner), mtype=h5py.h5t.py_create(inner))
        else:
            handle = h5py.h5d.create(f.id, name.encode(), h5py.h5t.py_create(narrow), scalar)
            handle.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array(data["member"][0], dtype=inner),
                         mtype=h5py.h5t.py_create(inner))

with h5py.File(path, "r") as f:
    for name in ["big_endian", "reordered", "packed"]:
        dataset = f[name]
        out = np.zeros(2, dtype=projected_memory)
        dataset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, out, mtype=h5py.h5t.py_create(projected_memory))
        assert out["member"].tolist() == expected, (dataset.name, out["member"].tolist())
    for name in ["whole_same", "whole_big_endian", "whole_reordered", "whole_narrow"]:
        dataset = f[name]
        out = np.zeros(2, dtype=inner)
        dataset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, out, mtype=h5py.h5t.py_create(inner))
        assert out.tolist() == expected, (name, out.tolist())
        chosen = dataset.id.get_space()
        chosen.select_hyperslab(start=(1,), count=(1,))
        out = np.zeros(1, dtype=inner)
        dataset.id.read(h5py.h5s.create_simple((1,)), chosen, out, mtype=h5py.h5t.py_create(inner))
        assert out.tolist() == expected[1:]
    out = np.zeros((), dtype=inner)
    f["scalar"].id.read(h5py.h5s.ALL, h5py.h5s.ALL, out, mtype=h5py.h5t.py_create(inner))
    assert out.tolist() == expected[0]
    h5py.h5a.open(f.id, b"attribute").read(out, mtype=h5py.h5t.py_create(inner))
    assert out.tolist() == expected[0]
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
        panic!("native nested compound fixture failed: {stderr}");
    }

    let file = File::open(path).unwrap();
    let expected = [
        Member {
            code: 7,
            value: 1.5,
        },
        Member {
            code: -11,
            value: -2.25,
        },
    ];
    let empty = Member {
        code: 0,
        value: 0.0,
    };
    for name in ["big_endian", "reordered", "packed"] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(
            dataset.read_field::<Member>("member").unwrap(),
            expected,
            "{name}"
        );
        let mut out = [empty; 2];
        dataset.read_field_into("member", &mut out).unwrap();
        assert_eq!(out, expected, "{name}");
        let mut visited = Vec::new();
        dataset
            .visit_field("member", |value: Member| {
                visited.push(value);
                Ok(())
            })
            .unwrap();
        assert_eq!(visited, expected, "{name}");
        let mut short = [empty];
        assert!(dataset.read_field_into("member", &mut short).is_err());
        assert_eq!(short, [empty], "{name}");
        assert_eq!(dataset.read_field::<i32>("id").unwrap(), [10, 20], "{name}");
    }

    let raw = file
        .dataset("reordered")
        .unwrap()
        .read_field_raw("member")
        .unwrap();
    assert_eq!(raw[0][..4], 1.5f32.to_be_bytes());
    assert_eq!(raw[0][4..6], 7i16.to_be_bytes());

    for name in [
        "whole_same",
        "whole_big_endian",
        "whole_reordered",
        "whole_narrow",
    ] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read::<Member>().unwrap(), expected, "{name}");
        let mut out = [empty; 2];
        dataset.read_into(&mut out).unwrap();
        assert_eq!(out, expected, "{name}");
        let mut selected = [empty];
        dataset.read_slice_into(1..2, &mut selected).unwrap();
        assert_eq!(selected, [expected[1]], "{name}");
        assert_eq!(
            dataset.read_slice::<Member, _>(1..2).unwrap(),
            [expected[1]],
            "{name}"
        );
        assert!(dataset.read_into(&mut selected).is_err());
        assert_eq!(selected, [expected[1]], "{name}");
    }
    let reordered = file.dataset("whole_reordered").unwrap();
    let raw = reordered.read_raw().unwrap();
    assert_eq!(raw[..4], 1.5f32.to_be_bytes());
    assert_eq!(raw[4..6], 7i16.to_be_bytes());
    // A compound record is not a number: reading it as u64 must not hand
    // back its raw bytes (libhdf5 has no compound -> integer conversion).
    assert_eq!(raw.len() % 8, 0);
    assert!(reordered.read::<u64>().is_err());
    let scalar = file.dataset("scalar").unwrap();
    assert_eq!(scalar.read_scalar::<Member>().unwrap(), expected[0]);
    let mut out = empty;
    scalar.read_scalar_into(&mut out).unwrap();
    assert_eq!(out, expected[0]);
    assert_eq!(
        file.attr("attribute")
            .unwrap()
            .read_scalar::<Member>()
            .unwrap(),
        expected[0]
    );
}
