//! File- and property-level behaviour checked against libhdf5/h5py.

use hdf5_pure_rust::File;

#[test]
fn chunk_dims_exclude_the_v4_element_size_dimension() {
    // h5py (libver latest, v4 layout) reports chunks (2, 3) for this i32
    // dataset; the stored layout also holds the element size (4).
    let file = File::open("tests/data/hdf5_ref/v4_extensible_array_2d_unlimited_edges.h5").unwrap();
    let dataset = file.dataset("extensible_array_2d_unlimited_edges").unwrap();
    assert_eq!(dataset.chunk().unwrap(), Some(vec![2, 3]));
    let mut dims = Vec::new();
    assert!(dataset.chunk_into(&mut dims).unwrap());
    assert_eq!(dims, [2, 3]);
    assert_eq!(dataset.create_plist().unwrap().chunk_dims, Some(vec![2, 3]));

    // A v3 layout already strips it.
    let file = File::open("tests/data/datasets_v0.h5").unwrap();
    assert_eq!(
        file.dataset("chunked").unwrap().chunk().unwrap(),
        Some(vec![10])
    );
}
