use hdf5_pure_rust::{File, H5Value};

#[test]
fn vds_compound_heap_fields_use_each_values_file() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import ctypes
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
left, narrow, inner, outer, absent = [root / name for name in
    ["left.h5", "narrow.h5", "inner.h5", "outer.h5", "absent.h5"]]
bounds = ("v110", "v110")
text = h5py.string_dtype("utf-8")
records = np.dtype([("id", "<i4"), ("name", text)])
text_values = np.array([(1, "α"), (2, ""), (3, "猫")], dtype=records)
seq_dtype = np.dtype([("id", "<i4"), ("values", h5py.vlen_dtype(np.dtype("<i2")))])
nested_dtype = np.dtype([("person", [("name", text), ("code", "<i2")])])
nested_reordered = np.dtype([("person", [("code", "<i2"), ("name", text)])])

with h5py.File(left, "w", libver=bounds) as f:
    f.create_dataset("text", data=text_values, chunks=(2,))
    sequence = np.empty(2, dtype=seq_dtype)
    sequence["id"] = [4, 5]
    sequence["values"][:] = [np.array([3, -6], dtype="<i2"), np.array([100], dtype="<i2")]
    f.create_dataset("sequence", data=sequence, chunks=(2,))
    f.create_dataset("nested", data=np.array([(("ά", 12),), (("魚", 24),)], dtype=nested_dtype))
    f.create_dataset("fixed", data=np.array([(6, "河".encode()), (7, b"pond")],
                     dtype=[("id", "<i4"), ("name", h5py.string_dtype("utf-8", 8))]))

fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_sizes(4, 4)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
with h5py.File(h5py.h5f.create(str(narrow).encode(), fcpl=fcpl, fapl=fapl)) as f:
    f.create_dataset("text", data=text_values, chunks=(2,))

set_fill = ctypes.CDLL(h5py.h5p.__file__).H5Pset_fill_value
set_fill.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
set_fill.restype = ctypes.c_int

def vds(f, name, size, dtype, maps, fill=None):
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dtype_id = h5py.h5t.py_create(dtype, logical=True)
    if fill:
        # Give HDF5 the compound memory type and its live string pointer.
        code, string = fill
        string_bytes = ctypes.create_string_buffer(string.encode())
        record_bytes = ctypes.create_string_buffer(dtype_id.get_size())
        pointer = ctypes.c_void_p(ctypes.addressof(string_bytes))
        record_bytes[:4] = code.to_bytes(4, "little")
        field_offset = dtype_id.get_member_offset(1)
        ctypes.memmove(ctypes.addressof(record_bytes) + field_offset,
                       ctypes.byref(pointer), ctypes.sizeof(pointer))
        assert set_fill(dcpl.id, dtype_id.id, record_bytes) == 0
    for path, source_name, target_start, source_start, count, source_size in maps:
        target = h5py.h5s.create_simple((size,))
        target.select_hyperslab((target_start,), (count,))
        source = h5py.h5s.create_simple((source_size,))
        source.select_hyperslab((source_start,), (count,))
        dcpl.set_virtual(target, str(path).encode(), source_name, source)
    shape = h5py.h5s.create_simple((size,))
    h5py.h5d.create(f.id, name, dtype_id, shape, dcpl=dcpl)

with h5py.File(inner, "w", libver=bounds) as f:
    vds(f, b"text", 5, records, [(left, b"/text", 1, 0, 3, 3)], (9, "空"))
    vds(f, b"narrow", 3, records, [(narrow, b"/text", 0, 0, 3, 3)])
    vds(f, b"sequence", 2, seq_dtype, [(left, b"/sequence", 0, 0, 2, 2)])
    vds(f, b"nested", 2, nested_dtype, [(left, b"/nested", 0, 0, 2, 2)])
    vds(f, b"nested_reordered", 2, nested_reordered, [(left, b"/nested", 0, 0, 2, 2)])
    vds(f, b"fixed", 2, records, [(left, b"/fixed", 0, 0, 2, 2)])
    vds(f, b"missing", 2, records,
        [(left, b"/text", 0, 0, 1, 3), (absent, b"/text", 1, 0, 1, 1)])
with h5py.File(outer, "w", libver=bounds) as f:
    vds(f, b"text", 4, records, [(inner, b"/text", 1, 2, 3, 5)], (10, "外"))
    vds(f, b"nested_restored", 2, nested_dtype,
        [(inner, b"/nested_reordered", 0, 0, 2, 2)])

with h5py.File(inner, "r") as f:
    assert f["text"][:].tolist() == [(9, "空".encode()), (1, "α".encode()), (2, b""),
                                     (3, "猫".encode()), (9, "空".encode())]
    assert f["narrow"][:].tolist() == [(1, "α".encode()), (2, b""), (3, "猫".encode())]
    assert [(r[0], r[1].tolist()) for r in f["sequence"][:]] == [(4, [3, -6]), (5, [100])]
    assert f["nested"][:].tolist() == [(("ά".encode(), 12),), (("魚".encode(), 24),)]
    assert f["nested_reordered"][:].tolist() == [((12, "ά".encode()),), ((24, "魚".encode()),)]
    assert f["fixed"][:].tolist() == [(6, "河".encode()), (7, b"pond")]
with h5py.File(outer, "r") as f:
    assert f["text"][:].tolist() == [(10, "外".encode()), (2, b""), (3, "猫".encode()),
                                     (9, "空".encode())]
    assert f["nested_restored"][:].tolist() == [(("ά".encode(), 12),), (("魚".encode(), 24),)]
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
        panic!("h5py virtual compound VLEN fixture failed: {stderr}");
    }

    let file = File::open(root.path().join("inner.h5")).unwrap();
    let text = file.dataset("text").unwrap();
    let string = |value: &str| H5Value::String(value.to_owned());
    assert_eq!(
        text.read_field_values("name").unwrap(),
        ["空", "α", "", "猫", "空"].map(string)
    );
    assert_eq!(text.read_field::<i32>("id").unwrap(), [9, 1, 2, 3, 9]);
    assert_eq!(text.read_field_raw("name").unwrap().len(), 5);
    assert_eq!(
        file.dataset("narrow")
            .unwrap()
            .read_field_values("name")
            .unwrap(),
        ["α", "", "猫"].map(string)
    );
    assert_eq!(
        file.dataset("sequence")
            .unwrap()
            .read_field_values("values")
            .unwrap(),
        [
            H5Value::VarLen(vec![H5Value::Int(3), H5Value::Int(-6)]),
            H5Value::VarLen(vec![H5Value::Int(100)])
        ]
    );
    let nested = [
        H5Value::Compound(vec![
            ("name".into(), string("ά")),
            ("code".into(), H5Value::Int(12)),
        ]),
        H5Value::Compound(vec![
            ("name".into(), string("魚")),
            ("code".into(), H5Value::Int(24)),
        ]),
    ];
    assert_eq!(
        file.dataset("nested")
            .unwrap()
            .read_field_values("person")
            .unwrap(),
        nested
    );
    let reordered = file.dataset("nested_reordered").unwrap();
    assert_eq!(
        reordered.read_field_values("person").unwrap(),
        [
            H5Value::Compound(vec![
                ("code".into(), H5Value::Int(12)),
                ("name".into(), string("ά"))
            ]),
            H5Value::Compound(vec![
                ("code".into(), H5Value::Int(24)),
                ("name".into(), string("魚"))
            ]),
        ]
    );
    let raw = reordered.read_field_raw("person").unwrap();
    assert_eq!(raw[0][..2], 12i16.to_le_bytes());
    assert_eq!(raw[1][..2], 24i16.to_le_bytes());
    assert_eq!(
        file.dataset("fixed")
            .unwrap()
            .read_field_values("name")
            .unwrap(),
        ["河", "pond"].map(string)
    );
    let outer = File::open(root.path().join("outer.h5")).unwrap();
    assert_eq!(
        outer
            .dataset("nested_restored")
            .unwrap()
            .read_field_values("person")
            .unwrap(),
        nested
    );
    let mut visited = Vec::new();
    outer
        .dataset("text")
        .unwrap()
        .visit_field_values("name", |value| {
            visited.push(value);
            Ok(())
        })
        .unwrap();
    assert_eq!(visited, ["外", "", "猫", "空"].map(string));
    let mut unchanged = vec![H5Value::Empty];
    assert!(file
        .dataset("missing")
        .unwrap()
        .read_field_values_into("name", &mut unchanged)
        .is_err());
    assert_eq!(unchanged, [H5Value::Empty]);
}
