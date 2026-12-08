use std::process::Command;

use hdf5_pure_rust::hl::selection::{HyperslabDim, Selection};
use hdf5_pure_rust::File;

#[test]
fn regular_hyperslabs_handle_empty_and_overlapping_blocks_like_hdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("regular_hyperslabs.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys, h5py, numpy as np
from h5py import h5s

with h5py.File(sys.argv[1], "w") as f:
    f["data"] = np.arange(64, dtype="<i4").reshape((8, 8))

for start, count, block in [
    ((200, 0), (4, 3), (0, 2)),   # first axis is empty before the second can overlap
    ((200, 100), (1, 0), (2, 1)), # an empty count discards out-of-bounds coordinates
]:
    selection = h5s.create_simple((8, 8))
    selection.select_hyperslab(start, count, stride=(1, 1), block=block)
    assert selection.select_valid() and selection.get_select_npoints() == 0

for count, stride, block, expected in [
    ((3, 0), (1, 1), (2, 1), "overlap"),
    ((3, 1), (1, 1), (2, 1), "overlap"),
    ((0, 1), (1, 0), (1, 1), "stride"),
]:
    selection = h5s.create_simple((8, 8))
    try:
        selection.select_hyperslab((0, 0), count, stride=stride, block=block)
    except (ValueError, RuntimeError) as err:
        assert expected in str(err)
    else:
        raise AssertionError(f"expected HDF5 to reject {expected}")

with h5py.File(sys.argv[1], "r") as f:
    selection = f["data"].id.get_space()
    selection.select_hyperslab((0, 0), (1, 1), stride=(1, 1), block=(2, 2))
    result = np.empty(4, dtype="<i4")
    f["data"].id.read(h5s.create_simple((4,)), selection, result)
    np.testing.assert_array_equal(result, [0, 1, 8, 9])
"#,
        )
        .arg(&path)
        .output()
        .expect("run h5py hyperslab reference");
    assert!(
        output.status.success(),
        "could not produce reference hyperslab results: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    let shape = [8, 8];
    let one_block = Selection::Hyperslab(vec![
        HyperslabDim::new(0, 1, 1, 2),
        HyperslabDim::new(0, 1, 1, 2),
    ]);
    assert_eq!(
        dataset.read_slice::<i32, _>(one_block.clone()).unwrap(),
        [0, 1, 8, 9]
    );

    for dims in [
        [
            HyperslabDim::new(200, 1, 4, 0),
            HyperslabDim::new(0, 1, 3, 2),
        ],
        [
            HyperslabDim::new(200, 1, 1, 2),
            HyperslabDim::new(100, 1, 0, 1),
        ],
    ] {
        let empty = Selection::Hyperslab(dims.to_vec());
        assert!(empty.select_valid(&shape));
        assert_eq!(empty.selected_count(&shape), Some(0));
        assert_eq!(empty.hyperslab_block_count(&shape), Some(0));
        assert_eq!(empty.select_iter_init(&shape).unwrap().len(), 0);
        assert!(empty
            .visit_points(&shape, |_| panic!("empty hyperslab yielded a point"))
            .is_ok());
        assert_eq!(
            empty
                .combine_or(&one_block, &shape)
                .unwrap()
                .selected_count(&shape),
            Some(4)
        );
        assert!(dataset
            .read_slice::<i32, _>(empty.clone())
            .unwrap()
            .is_empty());
        dataset
            .read_selection_into::<i32>(&shape, &empty, &mut [])
            .unwrap();
    }

    for (dims, message) in [
        (
            [HyperslabDim::new(0, 1, 3, 2), HyperslabDim::new(0, 1, 0, 1)],
            "overlap",
        ),
        (
            [HyperslabDim::new(0, 1, 3, 2), HyperslabDim::new(0, 1, 1, 1)],
            "overlap",
        ),
        (
            [HyperslabDim::new(0, 1, 0, 1), HyperslabDim::new(0, 0, 1, 1)],
            "stride",
        ),
    ] {
        let invalid = Selection::Hyperslab(dims.to_vec());
        assert!(!invalid.select_valid(&shape));
        assert_eq!(invalid.selected_count(&shape), None);
        assert_eq!(invalid.hyperslab_block_count(&shape), None);
        assert!(invalid.select_iter_init(&shape).is_err());
        assert!(invalid.visit_points(&shape, |_| Ok(())).is_err());
        let error = dataset.read_slice::<i32, _>(invalid.clone()).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        let mut unchanged = [99; 6];
        let error = dataset
            .read_slice_into(invalid, &mut unchanged)
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        assert_eq!(unchanged, [99; 6]);
    }
}
