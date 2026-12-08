use hdf5_pure_rust::File;

#[test]
fn variable_virtual_strings_use_source_and_fill_heaps() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
from pathlib import Path
import h5py
import numpy as np

root = Path(sys.argv[1])
left, right, fixed, inner, outer, missing = [
    str(root / name) for name in
    ["left.h5", "right.h5", "fixed.h5", "inner.h5", "outer.h5", "missing.h5"]
]
revision = ("v110", "v110")
dtype = h5py.string_dtype("utf-8")
with h5py.File(left, "w", libver=revision) as f:
    f.create_dataset("text", data=["a", "δ", ""], dtype=dtype, chunks=(2,))
fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_sizes(4, 4)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
with h5py.File(h5py.h5f.create(right.encode(), fcpl=fcpl, fapl=fapl)) as f:
    f.create_dataset("text", data=["猫", "é"], dtype=dtype, chunks=(2,))
with h5py.File(fixed, "w", libver=revision) as f:
    f.create_dataset("text", data=["河".encode(), b"lake"], dtype=h5py.string_dtype("utf-8", 8))

def create_virtual(f, name, size, mappings, fill):
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if fill is not None:
        dcpl.set_fill_value(np.array(fill, dtype=dtype))
    for path, target_start, source_start, length, source_size in mappings:
        target = h5py.h5s.create_simple((size,))
        target.select_hyperslab((target_start,), (length,))
        source = h5py.h5s.create_simple((source_size,))
        source.select_hyperslab((source_start,), (length,))
        dcpl.set_virtual(target, path.encode(), b"/text", source)
    shape = h5py.h5s.create_simple((size,))
    h5py.h5d.create(f.id, name, h5py.h5t.py_create(dtype, logical=True), shape, dcpl=dcpl)

with h5py.File(inner, "w", libver=revision) as f:
    create_virtual(f, b"text", 7, [(left, 0, 0, 3, 3), (right, 4, 0, 2, 2)], "空")
    create_virtual(f, b"missing", 3, [(left, 0, 0, 1, 3), (missing, 1, 0, 2, 2)], None)
    create_virtual(f, b"fixed", 2, [(fixed, 0, 0, 2, 2)], None)
with h5py.File(outer, "w", libver=revision) as f:
    create_virtual(f, b"text", 5, [(inner, 1, 1, 4, 7)], "外")

with h5py.File(inner, "r") as f:
    assert f["text"].asstr()[:].tolist() == ["a", "δ", "", "空", "猫", "é", "空"]
    assert f["missing"].asstr()[0] == "a"
    assert f["fixed"].asstr()[:].tolist() == ["河", "lake"]
with h5py.File(outer, "r") as f:
    assert f["text"].asstr()[:].tolist() == ["外", "δ", "", "空", "猫"]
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
        panic!("h5py variable-length VDS string fixture failed: {stderr}");
    }

    let inner = File::open(root.path().join("inner.h5")).unwrap();
    let text = inner.dataset("text").unwrap();
    assert_eq!(
        text.read_strings().unwrap(),
        ["a", "δ", "", "空", "猫", "é", "空"]
    );
    let mut visited = Vec::new();
    text.visit_strings(|value| {
        visited.push(value.to_owned());
        Ok(())
    })
    .unwrap();
    assert_eq!(visited, ["a", "δ", "", "空", "猫", "é", "空"]);
    assert_eq!(
        inner.dataset("fixed").unwrap().read_strings().unwrap(),
        ["河", "lake"]
    );

    let outer = File::open(root.path().join("outer.h5")).unwrap();
    let nested = outer.dataset("text").unwrap();
    assert_eq!(nested.read_strings().unwrap(), ["外", "δ", "", "空", "猫"]);
    assert_eq!(nested.read_string().unwrap(), "外");

    let missing = inner.dataset("missing").unwrap();
    let mut first = "original first".to_owned();
    missing.read_string_into(&mut first).unwrap();
    assert_eq!(first, "a");
    let mut strings = vec!["original list".to_owned()];
    assert!(missing.read_strings_into(&mut strings).is_err());
    assert_eq!(strings, ["original list"]);
}
