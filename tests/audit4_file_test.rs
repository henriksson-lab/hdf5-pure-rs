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

#[test]
fn group_members_come_in_name_order_like_libhdf5() {
    // h5py/h5ls list compact (header order) and dense (hash order) groups
    // by name.
    let file = File::open("tests/data/hdf5_ref/audit4_link_name_order.h5").unwrap();
    assert_eq!(
        file.group("compact").unwrap().member_names().unwrap(),
        ["Mid", "_x", "alpha", "beta", "zeta"]
    );
    let expected = "n013807,n015882,n068711,n136758,n157932,n158987,n201058,n243187,n245713,n249523,n271952,n387926,n408878,n416425,n492025,n493107,n497081,n499492,n548595,n567252,n570665,n576330,n577539,n609067,n621429,n633256,n635017,n656115,n665699,n670111,n704025,n751984,n777258,n877093,n878149,n902847,n910211,n952965,n960437,n970808";
    let dense = file.group("dense").unwrap();
    assert_eq!(dense.member_names().unwrap().join(","), expected);
    let linked: Vec<String> = dense.links().unwrap().into_iter().map(|l| l.name).collect();
    assert_eq!(linked.join(","), expected);
}
