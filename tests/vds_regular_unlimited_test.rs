use hdf5_pure_rust::{DatasetAccess, File, Selection, SliceInfo, VdsView};

#[test]
fn vds_regular_unlimited_geometry_matches_native_selections() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
source, target = root / "source.h5", root / "target.h5"
bounds = ("v110", "v110")
u = h5py.h5s.UNLIMITED
i32 = h5py.h5t.STD_I32LE
text = h5py.h5t.py_create(np.dtype("S6"))
with h5py.File(source, "w", libver=bounds) as f:
    grid = np.arange(1, 17, dtype="<i4")
    f.create_dataset("grid", data=grid.reshape(2, 8), maxshape=(2, None))
    f.create_dataset("grid_t", data=grid.reshape(8, 2), maxshape=(None, 2))
    for name, array in [("short", [[1, 2, 3]]), ("long", [[10, 20, 30, 40, 50, 60]])]:
        f.create_dataset(name, data=np.array(array, dtype="<i4"), maxshape=(1, None))
    data = np.array([[b"a", b"bc", b"def", b"ghi"], [b"j", b"kl", b"mno", b"pqr"]], dtype="S3")
    f.create_dataset("text", data=data, maxshape=(2, None))

def space(shape, maxshape, start, stride, count, block):
    result = h5py.h5s.create_simple(shape, maxshape)
    result.select_hyperslab(start=start, stride=stride, count=count, block=block)
    return result

def create(f, name, dtype, maps):
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if dtype == i32:
        dcpl.set_fill_value(np.array(-1, dtype="<i4"))
    for dataset, virtual, src in maps:
        dcpl.set_virtual(virtual, str(source).encode(), dataset.encode(), src)
    h5py.h5d.create(f.id, name.encode(), dtype, h5py.h5s.create_simple((2, 1), (2, u)), dcpl=dcpl)

def cols(shape, start, stride, block, row=0, rows=2):
    return space(shape, (shape[0], u), (row, start), (1, stride), (1, u), (rows, block))

with h5py.File(target, "w", libver=bounds) as f:
    full_grid = cols((2, 8), 0, 1, 1)
    every_other = cols((2, 8), 0, 2, 1)
    create(f, "gaps_source", i32, [("grid", cols((2, 1), 0, 1, 1), every_other)])
    create(f, "gaps_target", i32, [("grid", cols((2, 1), 1, 2, 1), full_grid)])
    create(f, "shifted_both", i32, [("grid", cols((2, 1), 2, 3, 1), every_other)])
    create(f, "moved_axis", i32, [("grid_t", cols((2, 1), 0, 1, 1),
           space((8, 2), (u, 2), (0, 0), (1, 1), (u, 1), (1, 2)))])
    create(f, "partial", i32, [("grid", cols((2, 1), 1, 4, 3), cols((2, 8), 2, 4, 3))])
    create(f, "empty", i32, [("grid", cols((2, 1), 2, 2, 1), cols((2, 8), 10, 1, 1))])
    create(f, "text", text, [("text", cols((2, 1), 0, 2, 1), cols((2, 4), 0, 1, 1))])
    create(f, "views", i32, [
        ("short", cols((2, 1), 0, 2, 1, row=0, rows=1), cols((1, 3), 0, 1, 1, rows=1)),
        ("long", cols((2, 1), 0, 2, 1, row=1, rows=1), cols((1, 6), 0, 1, 1, rows=1)),
    ])

expected = {
    "gaps_source": [[1, 3, 5, 7], [9, 11, 13, 15]],
    "gaps_target": [[value for first in range(base, base + 8) for value in [-1, first]]
                    for base in [1, 9]],
    "shifted_both": [[value for first in range(base, base + 8, 2) for value in [-1, -1, first]]
                     for base in [1, 9]],
    "moved_axis": [list(range(1, 9)), list(range(9, 17))],
    "partial": [[-1, 3, 4, 5, -1, 7, 8], [-1, 11, 12, 13, -1, 15, 16]],
    "empty": [[], []],
    "views": [[1, -1, 2, -1, 3, -1, -1, -1, -1, -1, -1],
              [10, -1, 20, -1, 30, -1, 40, -1, 50, -1, 60]],
}
with h5py.File(target, "r") as f:
    for name, values in expected.items():
        dataset = f[name]
        assert dataset.shape == (2, len(values[0])), (name, dataset.shape, dataset[:].tolist())
        assert dataset[:].tolist() == values, (name, dataset[:].tolist())
        (root / (name + ".raw")).write_bytes(dataset[:].astype("<i4").tobytes())
        (root / (name + ".step")).write_bytes(dataset[:, ::2].astype("<i4").tobytes())
    assert f["text"].asstr()[:].tolist() == [
        ["a", "", "bc", "", "def", "", "ghi"], ["j", "", "kl", "", "mno", "", "pqr"]]

with h5py.File(target, "r") as f:
    access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
    access.set_virtual_view(h5py.h5d.VDS_FIRST_MISSING)
    dataset = h5py.Dataset(h5py.h5d.open(f.id, b"views", access))
    assert dataset.shape == (2, 6)
    assert dataset[:].tolist() == [[1, -1, 2, -1, 3, -1], [10, -1, 20, -1, 30, -1]]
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
        panic!("native regular unlimited VDS fixture failed: {stderr}");
    }

    let file = File::open(root.path().join("target.h5")).unwrap();
    for (name, width) in [
        ("gaps_source", 4),
        ("gaps_target", 16),
        ("shifted_both", 12),
        ("moved_axis", 8),
        ("partial", 7),
        ("empty", 0),
        ("views", 11),
    ] {
        let data = file.dataset(name).unwrap();
        assert_eq!(data.shape().unwrap(), [2, width], "{name}");
        let raw = std::fs::read(root.path().join(format!("{name}.raw"))).unwrap();
        assert_eq!(data.read_raw().unwrap(), raw, "{name}");
        let mut into = vec![0x7d; raw.len()];
        data.read_raw_into(&mut into).unwrap();
        assert_eq!(into, raw, "{name}");
        let step = Selection::Slice(vec![
            SliceInfo::new(0, 2),
            SliceInfo::with_step(0, width, 2),
        ]);
        let selected = data.read_slice::<i32, _>(step).unwrap();
        let selected: Vec<u8> = selected.into_iter().flat_map(i32::to_le_bytes).collect();
        assert_eq!(
            selected,
            std::fs::read(root.path().join(format!("{name}.step"))).unwrap(),
            "{name}"
        );
    }

    let views = file.dataset("views").unwrap();
    let first = DatasetAccess::new().with_virtual_view(VdsView::FirstMissing);
    assert_eq!(views.shape_with_access(&first).unwrap(), [2, 6]);
    assert_eq!(
        views.read_with_access::<i32>(&first).unwrap(),
        [1, -1, 2, -1, 3, -1, 10, -1, 20, -1, 30, -1]
    );
    let text = file.dataset("text").unwrap();
    assert_eq!(text.shape().unwrap(), [2, 7]);
    assert_eq!(
        text.read_strings().unwrap(),
        ["a", "", "bc", "", "def", "", "ghi", "j", "", "kl", "", "mno", "", "pqr"]
    );
    assert_eq!(text.read_string().unwrap(), "a");
}
