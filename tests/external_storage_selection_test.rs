use std::process::Command;

use hdf5_pure_rust::hl::selection::{HyperslabDim, Selection, SliceInfo};
use hdf5_pure_rust::{Error, File};

#[test]
fn selected_external_reads_only_require_their_intersecting_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("external_selections.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import os, sys, h5py, numpy as np
from h5py import h5s

with h5py.File(sys.argv[1], "w") as f:
    data = f.create_dataset("linear", shape=(12,), dtype=">i4",
                            external=[("first.bin", 5, 16), ("middle.bin", 0, 16), ("last.bin", 3, 16)])
    data[:4] = [1, 2, 3, 4]
    data[8:] = [9, 10, 11, 12]
    grid = f.create_dataset("grid", shape=(3, 4), dtype="<i4",
                            external=[("grid_early.bin", 0, 32), ("grid_later.bin", 0, 16)])
    grid[:2] = np.arange(10, 18).reshape((2, 4))

assert not os.path.exists("middle.bin")
assert not os.path.exists("grid_later.bin")
with h5py.File(sys.argv[1], "r") as f:
    np.testing.assert_array_equal(f["linear"][1:3], [2, 3])
    np.testing.assert_array_equal(f["linear"][9:12:2], [10, 12])
    np.testing.assert_array_equal(f["grid"][:2, 1::2], [[11, 13], [15, 17]])
    np.testing.assert_array_equal(f["grid"][:2, h5py.MultiBlockSlice(start=0, stride=2, count=2, block=1)],
                                  [[10, 12], [14, 16]])
    points = f["grid"].id.get_space()
    points.select_elements([(1, 3), (0, 1), (1, 3), (0, 2)])
    actual = np.empty(4, dtype=np.int32)
    f["grid"].id.read(h5s.create_simple((4,)), points, actual)
    np.testing.assert_array_equal(actual, [17, 11, 17, 12])
"#,
        )
        .arg(&path)
        .current_dir(dir.path())
        .env_remove("HDF5_EXTFILE_PREFIX")
        .output()
        .expect("run h5py external selection fixture generator");
    assert!(
        output.status.success(),
        "could not produce reference external selections: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    let linear = file.dataset("linear").unwrap();
    assert_eq!(linear.read_slice::<i32, _>(1..3).unwrap(), [2, 3]);
    let huge_step = Selection::Slice(vec![SliceInfo::with_step(1, 3, u64::MAX)]);
    assert_eq!(linear.read_slice::<i32, _>(huge_step).unwrap(), [2]);
    let mut later = [0; 2];
    linear
        .read_slice_into(
            Selection::Slice(vec![SliceInfo::with_step(9, 12, 2)]),
            &mut later,
        )
        .unwrap();
    assert_eq!(later, [10, 12]);
    assert_eq!(linear.read_cell::<i32>(&[9]).unwrap(), 10);

    let grid = file.dataset("grid").unwrap();
    let columns = Selection::Slice(vec![SliceInfo::new(0, 2), SliceInfo::with_step(1, 4, 2)]);
    assert_eq!(
        grid.read_slice::<i32, _>(columns).unwrap(),
        [11, 13, 15, 17]
    );
    let slab = Selection::Hyperslab(vec![
        HyperslabDim::new(0, 2, 1, 2),
        HyperslabDim::new(0, 2, 2, 1),
    ]);
    let mut slab_values = [0; 4];
    grid.read_selection_into(&[3, 4], &slab, &mut slab_values)
        .unwrap();
    assert_eq!(slab_values, [10, 12, 14, 16]);

    let points = Selection::Points(vec![vec![1, 3], vec![0, 1], vec![1, 3], vec![0, 2]]);
    let mut point_values = [0f64; 4];
    grid.read_slice_into(points, &mut point_values).unwrap();
    assert_eq!(point_values, [17.0, 11.0, 17.0, 12.0]);

    let mut untouched = [99; 3];
    let failing = Selection::Points(vec![vec![1], vec![9], vec![5]]);
    assert!(matches!(
        linear.read_slice_into(failing, &mut untouched),
        Err(Error::Io(err)) if err.kind() == std::io::ErrorKind::NotFound
    ));
    assert_eq!(untouched, [99; 3]);
    assert!(matches!(
        linear.read::<i32>(),
        Err(Error::Io(err)) if err.kind() == std::io::ErrorKind::NotFound
    ));
}
