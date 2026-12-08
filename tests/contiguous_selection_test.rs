use hdf5_pure_rust::format::messages::data_layout::LayoutClass;
use hdf5_pure_rust::hl::selection::{HyperslabDim, Selection, SliceInfo};
use hdf5_pure_rust::{Error, File};
use std::process::Command;

#[test]
fn selected_contiguous_reads_follow_dataset_coordinates() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("contiguous_selection.h5");
    let fixture = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w", userblock_size=512) as f:
    f.create_dataset("grid", data=np.arange(24, dtype=">i4").reshape((4, 6)))
    f.create_dataset("linear", data=np.arange(10, dtype="<u2"))
    f.create_dataset("scalar", data=np.int32(36))
    f.create_dataset("fill_only", shape=(4, 6), dtype=">i4", fillvalue=-7)
with h5py.File(sys.argv[1], "r") as f:
    grid = f["grid"]
    assert grid.chunks is None
    assert grid[1:4, 2:5].flatten().tolist() == [8, 9, 10, 14, 15, 16, 20, 21, 22]
    assert grid[::2, 1::2].flatten().tolist() == [1, 3, 5, 13, 15, 17]
    columns = h5py.MultiBlockSlice(start=1, stride=3, count=2, block=2)
    assert grid[1:3, columns].flatten().tolist() == [7, 8, 10, 11, 13, 14, 16, 17]
    points = grid.id.get_space()
    points.select_elements([(3, 5), (0, 1), (0, 2), (3, 5)])
    selected = np.empty(4, dtype=np.int32)
    grid.id.read(h5py.h5s.create_simple((4,)), points, selected)
    assert selected.tolist() == [23, 1, 2, 23]
    fill_only = f["fill_only"]
    assert fill_only.id.get_storage_size() == 0
    assert fill_only[3, 5] == -7
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !fixture.status.success() {
        let stderr = String::from_utf8_lossy(&fixture.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py contiguous selection fixture failed: {stderr}");
    }

    let file = File::open(path).unwrap();
    let grid = file.dataset("grid").unwrap();
    assert_eq!(
        grid.info().unwrap().layout.layout_class,
        LayoutClass::Contiguous
    );
    assert_eq!(
        grid.read_slice::<i32, _>((1..4, 2..5)).unwrap(),
        [8, 9, 10, 14, 15, 16, 20, 21, 22]
    );
    let stepped = Selection::Slice(vec![
        SliceInfo::with_step(0, 4, 2),
        SliceInfo::with_step(1, 6, 2),
    ]);
    assert_eq!(
        grid.read_slice::<i32, _>(stepped).unwrap(),
        [1, 3, 5, 13, 15, 17]
    );
    let slab = Selection::Hyperslab(vec![
        HyperslabDim::new(1, 2, 1, 2),
        HyperslabDim::new(1, 3, 2, 2),
    ]);
    let mut slab_values = [-1; 8];
    grid.read_selection_into(&[4, 6], &slab, &mut slab_values)
        .unwrap();
    assert_eq!(slab_values, [7, 8, 10, 11, 13, 14, 16, 17]);

    let mut points = [-1.0; 4];
    grid.read_slice_into(
        Selection::Points(vec![vec![3, 5], vec![0, 1], vec![0, 2], vec![3, 5]]),
        &mut points,
    )
    .unwrap();
    assert_eq!(points, [23.0, 1.0, 2.0, 23.0]);
    assert_eq!(grid.read_cell::<i32>(&[1, 1]).unwrap(), 7);
    let mut untouched = [-1];
    let point = Selection::Points(vec![vec![1, 1]]);
    assert!(matches!(
        grid.read_selection_into(&[3, 8], &point, &mut untouched),
        Err(Error::InvalidFormat(message)) if message.contains("selection shape")
    ));
    assert_eq!(untouched, [-1]);
    let points = Selection::Points(vec![vec![1, 1], vec![4, 3]]);
    let mut untouched = [-1, -2];
    assert!(grid.read_slice_into(points, &mut untouched).is_err());
    assert_eq!(untouched, [-1, -2]);

    let linear = file.dataset("linear").unwrap();
    assert_eq!(linear.read_slice::<u16, _>(3..6).unwrap(), [3, 4, 5]);
    let scalar = file.dataset("scalar").unwrap();
    assert_eq!(scalar.read_slice::<i32, _>(Selection::All).unwrap(), [36]);
    assert_eq!(scalar.read_cell::<i32>(&[]).unwrap(), 36);
    let fill_only = file.dataset("fill_only").unwrap();
    assert_eq!(
        fill_only.read_slice::<i32, _>((2..4, 0..2)).unwrap(),
        [-7; 4]
    );
}
