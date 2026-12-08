use hdf5_pure_rust::{DataspaceType, File, Selection};

#[test]
fn null_dataset_selections_remain_empty_without_changing_scalar_reads() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("null-selections.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w") as f:
    f.create_dataset("null", dtype="<i4")
    f.create_dataset("scalar", data=np.int32(41))
    f.create_dataset("zero", shape=(0,), dtype="<i4")
with h5py.File(sys.argv[1], "r") as f:
    for name, space_type, count in [("null", h5py.h5s.NULL, 0),
                                     ("scalar", h5py.h5s.SCALAR, 1),
                                     ("zero", h5py.h5s.SIMPLE, 0)]:
        space = f[name].id.get_space()
        space.select_all()
        assert space.get_simple_extent_type() == space_type
        assert space.get_select_npoints() == count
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
        panic!("h5py dataspace fixture failed: {stderr}");
    }

    let file = File::open(&path).unwrap();
    let null = file.dataset("null").unwrap();
    let shape = null.shape().unwrap();
    assert_eq!(
        null.info().unwrap().dataspace.space_type,
        DataspaceType::Null
    );
    assert!(shape.is_empty());
    assert!(null.read::<i32>().unwrap().is_empty());
    assert!(null.read_slice::<i32, _>(..).unwrap().is_empty());
    null.read_slice_into::<i32, _>(.., &mut []).unwrap();
    null.read_selection_into::<i32>(&shape, &Selection::All, &mut [])
        .unwrap();
    for empty in [
        Selection::None,
        Selection::Slice(Vec::new()),
        Selection::Points(Vec::new()),
    ] {
        assert!(null.read_slice::<i32, _>(empty.clone()).unwrap().is_empty());
        null.read_selection_into::<i32>(&shape, &empty, &mut [])
            .unwrap();
    }
    let mut buffer = [123_i32];
    assert!(null.read_slice_into(.., &mut buffer).is_err());
    assert_eq!(buffer, [123]);
    assert!(null
        .read_slice::<i32, _>(Selection::Hyperslab(Vec::new()))
        .is_err());
    assert!(null.read_cell::<i32>(&[]).is_err());
    assert!(null.read_scalar::<i32>().is_err());
    let mut value = 123_i32;
    assert!(null.read_cell_into(&[], &mut value).is_err());
    assert!(null.read_scalar_into(&mut value).is_err());
    assert_eq!(value, 123);

    let scalar = file.dataset("scalar").unwrap();
    assert_eq!(scalar.shape().unwrap(), shape);
    assert_eq!(scalar.read_slice::<i32, _>(..).unwrap(), [41]);
    scalar
        .read_selection_into(&shape, &Selection::All, &mut buffer)
        .unwrap();
    assert_eq!(buffer, [41]);
    assert_eq!(scalar.read_cell::<i32>(&[]).unwrap(), 41);
    assert_eq!(scalar.read_scalar::<i32>().unwrap(), 41);
    scalar.read_cell_into(&[], &mut value).unwrap();
    assert_eq!(value, 41);

    let zero = file.dataset("zero").unwrap();
    assert_eq!(zero.shape().unwrap(), [0]);
    assert!(zero.read_slice::<i32, _>(..).unwrap().is_empty());
    zero.read_slice_into::<i32, _>(0..0, &mut []).unwrap();
    assert!(zero.read_cell::<i32>(&[0]).is_err());
    assert!(zero.read_scalar::<i32>().is_err());
}
