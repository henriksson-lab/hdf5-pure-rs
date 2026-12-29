//! Format-decoding defects found by fuzzing, checked against libhdf5.

use hdf5_pure_rust::File;

fn open(name: &str) -> File {
    File::open(format!("tests/data/hdf5_ref/{name}")).unwrap()
}

#[test]
fn negative_v2_fill_value_size_means_no_fill_value() {
    // Upstream's bad_fill_value.h5 case: libhdf5 decodes the v2 size as
    // signed and reads the data (10, 20, 30, 40).
    let file = open("audit4_F_fill_negative_size.h5");
    assert_eq!(
        file.dataset("dset").unwrap().read::<i32>().unwrap(),
        [10, 20, 30, 40]
    );
}

#[test]
fn attribute_creation_order_matches_h5aget_info() {
    // Untracked compact attributes are numbered by header position.
    let file = open("audit4_F_attr_corder_compact.h5");
    for (name, order) in [("a", 1), ("b", 0), ("c", 2)] {
        let attr = file.attr(name).unwrap();
        assert_eq!(attr.creation_order(), Some(order), "{name}");
    }
    let mut listed: Vec<_> = file
        .attrs()
        .unwrap()
        .into_iter()
        .map(|a| (a.name().to_string(), a.creation_order()))
        .collect();
    listed.sort();
    assert_eq!(
        listed,
        [
            ("a".to_string(), Some(1)),
            ("b".to_string(), Some(0)),
            ("c".to_string(), Some(2))
        ]
    );

    // Untracked dense attributes store the 0xffff sentinel: not valid.
    let file = open("audit4_F_attr_corder_dense_untracked.h5");
    let group = file.group("g").unwrap();
    for i in 0..10 {
        let attr = group.attr(&format!("a{i}")).unwrap();
        assert!(!attr.info().creation_order_valid, "a{i}");
    }
    assert!(group
        .attrs()
        .unwrap()
        .iter()
        .all(|a| a.creation_order().is_none()));
}

#[test]
fn huge_v2_btree_node_sizes_are_errors_before_allocation() {
    // A 63 KB file whose v2 B-tree claims 4 GiB nodes.
    let file = open("audit4_F_bt2_huge_node_alloc.h5");
    let mut failed = false;
    let _ = file.root_group().and_then(|root| {
        root.visit_links(|_| Ok(()))
            .inspect_err(|_| failed = true)?;
        for name in root.member_names()? {
            if let Ok(ds) = file.dataset(&name) {
                failed |= ds.read_raw().is_err();
            }
        }
        Ok(())
    });
    assert!(failed);
}

#[test]
fn nested_virtual_slices_of_mutually_referencing_datasets_fail() {
    let file = open("audit2_mutual_vds.h5");
    let dataset = file.dataset("a").unwrap();
    assert!(dataset.read_slice::<u8, _>(1..3).is_err());
}

#[test]
fn a_corrupt_virtual_source_is_not_allocated_at_its_declared_size() {
    // Source /s1 claims 3.4 GB in 20 bytes of storage; libhdf5 can't open
    // it, so its mapping reads as the fill value (-1).
    use hdf5_pure_rust::{DatasetAccess, VdsMissingSourcePolicy};
    let file = open("audit4_N_vds_source_full_alloc.h5");
    let dataset = file.dataset("d").unwrap();
    // The crate reports missing sources unless asked to fill them.
    assert!(dataset.read::<i16>().is_err());
    let access =
        DatasetAccess::new().with_virtual_missing_source_policy(VdsMissingSourcePolicy::Fill);
    let values = dataset.read_with_access::<i16>(&access).unwrap();
    let mut expected: Vec<i16> = (0..10).collect();
    expected.extend([-1; 20]);
    assert_eq!(values, expected);
}

#[test]
fn overwritten_link_name_is_an_error() {
    // One of three names is all zeros; the group must not just look smaller.
    let file = open("v1_group_zeroed_link_name.h5");
    let error = file.group("/").and_then(|root| root.member_names());
    assert!(error.unwrap_err().to_string().contains("empty name"));
}

#[test]
fn truncated_file_is_refused() {
    // libhdf5 refuses these on opening too, whatever is missing at the end
    let dir = tempfile::tempdir().unwrap();
    for name in ["chunk_lookup_btree_v1.h5", "chunk_lookup_index_types.h5"] {
        let bytes = std::fs::read(format!("tests/data/hdf5_ref/{name}")).unwrap();
        let path = dir.path().join(name);
        for missing in [1, 20, bytes.len() / 2] {
            std::fs::write(&path, &bytes[..bytes.len() - missing]).unwrap();
            let error = File::open(&path).err().expect("truncated file");
            assert!(error.to_string().contains("truncated file"), "{error}");
        }
    }
}
