//! Regression tests for the second post-sync audit (on-disk metadata).
//! Fixtures `audit2_*.h5` were written by libhdf5 2.4.0 (some patched),
//! and libhdf5 reads every one of them except the family-driver file.

use hdf5_pure_rust::{Error, File};

const DIR: &str = "tests/data/hdf5_ref";

fn open(name: &str) -> hdf5_pure_rust::Result<File> {
    File::open(format!("{DIR}/{name}"))
}

#[test]
fn soft_links_in_old_style_groups_are_soft() {
    let file = open("audit2_oldsoft.h5").unwrap();
    let root = file.root_group().unwrap();
    assert_eq!(root.soft_link_target("softgood").unwrap(), "/ok");
    file.group("/softgood").expect("soft link resolves to /ok");
}

#[test]
fn superblock_after_prepended_userblock_sets_the_base_address() {
    // Base address 0 is stored, but a userblock was prepended afterwards.
    let file = open("audit2_jammed_v0.h5").unwrap();
    let ints = file.dataset("/grp/ints").unwrap();
    assert_eq!(
        ints.read::<i32>().unwrap(),
        (0..10).map(|i| 1 + 3 * i).collect::<Vec<_>>()
    );
}

#[test]
fn non_utf8_names_do_not_hide_the_rest_of_the_object() {
    let file = open("audit2_latin1_l1.h5").unwrap();
    let names = file.member_names().unwrap();
    assert_eq!(names.len(), 3, "{names:?}");
    assert!(names.iter().any(|name| name == "ok"));
    let ok = file.group("/ok").unwrap();
    assert_eq!(ok.attr("good").unwrap().read_scalar::<i32>().unwrap(), 1);
}

#[test]
fn dataspace_v1_permutation_flag_is_ignored() {
    let file = open("audit2_ds_perm.h5").unwrap();
    assert_eq!(
        file.dataset("/chunked").unwrap().read::<i32>().unwrap(),
        (0..10).map(|i| i * i).collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("/grp/ints")
            .unwrap()
            .read::<i32>()
            .unwrap()
            .len(),
        10
    );
}

#[test]
fn v1_attribute_data_excludes_alignment_padding() {
    let file = open("audit2_misc_l0.h5").unwrap();
    let attr = file.dataset("/typed").unwrap().attr("tattr").unwrap();
    assert_eq!(attr.raw_data().len(), 10);
    assert_eq!(attr.read::<i16>().unwrap(), [1, 2, 3, 4, 5]);
}

#[test]
fn family_driver_files_are_refused() {
    let Err(err) = open("audit2_fam0.h5") else {
        panic!("family member file should not open");
    };
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}

#[test]
fn v1_headers_report_modification_time_messages_as_ctime() {
    // Values from H5Oget_info3 (libhdf5 2.4.0).
    for (name, expected) in [("tmtimeo.h5", 1_055_531_866), ("tmtimen.h5", 1_041_606_478)] {
        let file = open(name).unwrap();
        let info = file.root_group().unwrap().object_info_by_idx(0).unwrap();
        assert_eq!(info.header_version, 1);
        assert_eq!(info.ctime, Some(expected), "{name}");
    }
}

#[test]
fn self_referencing_virtual_datasets_fail_instead_of_overflowing_the_stack() {
    for (name, dataset) in [("audit2_self_vds.h5", "v"), ("audit2_mutual_vds.h5", "a")] {
        let file = open(name).unwrap();
        let err = file.dataset(dataset).unwrap().read_raw().unwrap_err();
        assert!(err.to_string().contains("nest too deeply"), "{name}: {err}");
    }
}

#[test]
fn copying_points_stops_when_the_buffer_is_full() {
    use hdf5_pure_rust::{HyperslabDim, Selection};
    // u64::MAX points would take forever to walk to the end.
    let shape = [u64::MAX];
    let selection = Selection::Hyperslab(vec![HyperslabDim::new(0, 1, u64::MAX, 1)]);
    let mut out = [0u64; 3];
    assert_eq!(selection.copy_points_into(&shape, &mut out).unwrap(), 3);
    assert_eq!(out, [0, 1, 2]);
    assert!(Selection::All.select_valid(&[u64::MAX, u64::MAX]));
}

#[test]
fn datatype_message_version_5_is_read() {
    // Written with libver bounds LATEST by libhdf5 2.4.0.
    let file = open("audit2_values_v5.h5").unwrap();
    assert_eq!(file.dataset("enum").unwrap().read::<i8>().unwrap(), [1, 0]);
    assert_eq!(file.dataset("int").unwrap().read::<i32>().unwrap(), [5, 6]);
}

#[test]
fn new_style_references_do_not_hide_sibling_fields() {
    let file = open("audit2_values_c.h5").unwrap();
    let values = file
        .dataset("cmp_newref")
        .unwrap()
        .read_field::<i32>("i")
        .unwrap();
    assert_eq!(values, [1, 2]);
}

#[test]
fn region_references_keep_their_identity_in_values() {
    use hdf5_pure_rust::H5Value;
    let file = open("audit2_values_r4.h5").unwrap();
    let refs = file.dataset("c").unwrap().read_field_values("rr").unwrap();
    assert_eq!(refs.len(), 2);
    assert!(matches!(refs[0], H5Value::Raw(_)), "{:?}", refs[0]);
    assert_ne!(refs[0], refs[1], "distinct region references must differ");
}
