use hdf5_pure_rust::{File, Selection};

#[test]
fn nested_virtual_sources_use_stored_extent_and_preserve_row_stride() {
    let root = tempfile::tempdir().unwrap();
    let base = root.path().join("base.h5");
    let inner = root.path().join("inner.h5");
    let outer = root.path().join("outer.h5");
    let output = std::process::Command::new("python3")
        .args(["-c", r#"import sys
import h5py
import numpy as np

base, inner, outer = sys.argv[1:]
unlimited = h5py.h5s.UNLIMITED
bounds = ("v110", "v110")
with h5py.File(base, "w", libver=bounds) as f:
    f.create_dataset("line", data=[7, 11, 13, 17], dtype="<i4", maxshape=(None,))
    f.create_dataset("grid", data=np.array([[7, 11, 13, 17],
                                           [23, 29, 31, 33],
                                           [37, 41, 43, 47]], dtype="<i4"),
                     maxshape=(3, None))

for path, source, source_width in [(inner, base, 4), (outer, inner, 1)]:
    with h5py.File(path, "w", libver=bounds) as f:
        line = h5py.VirtualLayout(shape=(1,), dtype="<i4", maxshape=(None,))
        source_line = h5py.VirtualSource(source, "line", shape=(source_width,), maxshape=(None,))
        line[:unlimited] = source_line[:unlimited]
        f.create_virtual_dataset("line", line, fillvalue=-7)
        grid = h5py.VirtualLayout(shape=(3, 1), dtype="<i4", maxshape=(3, None))
        source_grid = h5py.VirtualSource(source, "grid", shape=(3, source_width), maxshape=(3, None))
        grid[:, :unlimited] = source_grid[:, :unlimited]
        f.create_virtual_dataset("grid", grid, fillvalue=-7)
        if path == outer:
            fixed_line = h5py.VirtualLayout(shape=(4,), dtype="<i4")
            fixed_line[:] = h5py.VirtualSource(inner, "line", shape=(4,))[:4]
            f.create_virtual_dataset("fixed_line", fixed_line, fillvalue=-99)
            fixed_grid = h5py.VirtualLayout(shape=(3, 5), dtype="<f8")
            fixed_grid[:, 1:] = h5py.VirtualSource(inner, "grid", shape=(3, 4))[:, :4]
            f.create_virtual_dataset("fixed_grid", fixed_grid, fillvalue=-99)

with h5py.File(inner, "r") as f:
    assert f["line"][:].tolist() == [7, 11, 13, 17]
    assert f["grid"].shape == (3, 4)
with h5py.File(outer, "r") as f:
    assert f["line"][:].tolist() == [7]
    assert f["grid"][:].tolist() == [[7], [23], [37]]
"#])
        .args([&base, &inner, &outer])
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py nested VDS fixture failed: {stderr}");
    }

    let inner = File::open(&inner).unwrap();
    let inner = inner.dataset("grid").unwrap();
    assert_eq!(inner.info().unwrap().dataspace.dims, [3, 1]);
    assert_eq!(inner.shape().unwrap(), [3, 4]);
    assert_eq!(
        inner.read::<i32>().unwrap(),
        [7, 11, 13, 17, 23, 29, 31, 33, 37, 41, 43, 47]
    );

    let outer = File::open(&outer).unwrap();
    let line = outer.dataset("line").unwrap();
    assert_eq!(line.shape().unwrap(), [1]);
    assert_eq!(line.read::<i32>().unwrap(), [7]);
    let grid = outer.dataset("grid").unwrap();
    assert_eq!(grid.shape().unwrap(), [3, 1]);
    assert_eq!(grid.read::<i32>().unwrap(), [7, 23, 37]);
    let mut output = [0; 3];
    grid.read_into(&mut output).unwrap();
    assert_eq!(output, [7, 23, 37]);
    // fixed_line and fixed_grid select 4 columns of inner VDSs whose stored
    // extent is 1 column. libhdf5 1.14.x filled the missing elements; since
    // upstream 7d3f2397e2 the source selection is checked against the source
    // extent and the read fails (libhdf5 2.4.0 reports the same error).
    let outside = |err: hdf5_pure_rust::Error, source: &str| {
        assert!(
            err.to_string().contains(&format!(
                "virtual dataset mapping selects elements outside the extent of source dataset '{source}'"
            )),
            "{err}"
        );
    };
    outside(
        outer
            .dataset("fixed_line")
            .unwrap()
            .read::<i32>()
            .unwrap_err(),
        "line",
    );
    let fixed = outer.dataset("fixed_grid").unwrap();
    outside(fixed.read::<f64>().unwrap_err(), "grid");
    outside(
        fixed.read_slice::<f64, _>((1..3, 1..3)).unwrap_err(),
        "grid",
    );
}

#[test]
fn nested_virtual_projection_skips_unselected_external_sources() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
from pathlib import Path

import h5py

root = Path(sys.argv[1])
good, bad, inner, outer = [str(root / name) for name in
                          ["good.h5", "bad.h5", "inner.h5", "outer.h5"]]
bounds = ("v110", "v110")
with h5py.File(good, "w", libver=bounds) as f:
    f.create_dataset("data", data=[7, 8], dtype=">i4")
with h5py.File(bad, "w", libver=bounds) as f:
    f.create_dataset("data", shape=(2,), dtype=">i4",
                     external=[(str(root / "absent.bin"), 0, 8)])
with h5py.File(inner, "w", libver=bounds) as f:
    layout = h5py.VirtualLayout(shape=(5,), dtype="<i4")
    layout[:2] = h5py.VirtualSource(good, "data", shape=(2,))[:]
    layout[3:] = h5py.VirtualSource(bad, "data", shape=(2,))[:]
    f.create_virtual_dataset("data", layout, fillvalue=-11)
with h5py.File(outer, "w", libver=bounds) as f:
    source = h5py.VirtualSource(inner, "data", shape=(5,))
    small = h5py.VirtualLayout(shape=(3,), dtype="<i8")
    small[:] = source[:3]
    f.create_virtual_dataset("small", small, fillvalue=-99)
    large = h5py.VirtualLayout(shape=(5,), dtype="<i8")
    large[:] = source
    f.create_virtual_dataset("large", large, fillvalue=-99)

with h5py.File(outer, "r") as f:
    assert f["small"][:].tolist() == [7, 8, -11]
    assert f["large"][:3].tolist() == [7, 8, -11]
    assert f["large"][:3:2].tolist() == [7, -11]
    try:
        f["large"][1:4]
    except OSError:
        pass
    else:
        raise AssertionError("read should need the absent external data")
"#,
        ])
        .arg(root.path())
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") {
            return;
        }
        panic!("h5py nested VDS projection fixture failed: {stderr}");
    }

    let outer = File::open(root.path().join("outer.h5")).unwrap();
    assert_eq!(
        outer.dataset("small").unwrap().read::<i64>().unwrap(),
        [7, 8, -11]
    );
    let large = outer.dataset("large").unwrap();
    assert_eq!(large.read_slice::<i64, _>(0..3).unwrap(), [7, 8, -11]);
    let points = Selection::Points(vec![vec![2], vec![0], vec![0], vec![1]]);
    assert_eq!(large.read_slice::<i64, _>(points).unwrap(), [-11, 7, 7, 8]);
    let mut output = [99i64; 3];
    assert!(large.read_slice_into(1..4, &mut output).is_err());
    assert_eq!(output, [99; 3]);
}
