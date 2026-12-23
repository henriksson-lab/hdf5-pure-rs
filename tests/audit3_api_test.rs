//! Read-side API behaviour checked against libhdf5. The fixture
//! audit3_api.h5 was written by libhdf5 1.14.5 (h5py).

use hdf5_pure_rust::{DeriveH5Type, Error, File, WritableFile};

const FIXTURE: &str = "tests/data/hdf5_ref/audit3_api.h5";

#[derive(Copy, Clone, Debug, PartialEq, DeriveH5Type)]
#[repr(C)]
struct Pair {
    x: f64,
    y: f64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, DeriveH5Type)]
#[repr(u8)]
enum Code {
    A = 10,
    B = 20,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, DeriveH5Type)]
#[repr(u8)]
#[allow(dead_code)] // only read into, never constructed
enum Small {
    A = 0,
    B = 1,
}

#[test]
fn non_compound_data_is_not_reinterpreted_as_a_struct() {
    let file = File::open(FIXTURE).unwrap();
    // libhdf5 has no array-to-compound or string-to-compound conversion.
    for name in ["pair_be", "str16"] {
        let result = file.dataset(name).unwrap().read::<Pair>();
        assert!(
            matches!(result, Err(Error::Unsupported(_))),
            "{name}: {result:?}"
        );
    }
}

#[test]
fn enum_values_that_are_not_members_are_refused() {
    let file = File::open(FIXTURE).unwrap();
    assert_eq!(
        file.dataset("enum_ok").unwrap().read::<Code>().unwrap(),
        [Code::B, Code::A]
    );
    // Raw value 1 is no member of {A=10, B=20}; it must not become any
    // destination member, whatever the destination's numeric codes.
    assert!(file.dataset("enum").unwrap().read::<Code>().is_err());
    assert!(file.dataset("enum").unwrap().read::<Small>().is_err());
}

#[test]
fn member_listings_skip_dangling_links() {
    let file = File::open(FIXTURE).unwrap();
    let g = file.group("g").unwrap();
    // "sub" and the soft link "alias" to it; both dangling links skipped.
    assert_eq!(g.groups().unwrap().len(), 2);
    assert_eq!(g.datasets().unwrap().len(), 1);
    assert!(g.named_datatypes().unwrap().is_empty());
}

#[test]
fn soft_link_chains_follow_libhdf5s_default_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chain.h5");
    {
        let mut file = WritableFile::create(&path).unwrap();
        file.create_group("target").unwrap();
        file.link_soft("l0", "/target").unwrap();
        for i in 1..=17 {
            file.link_soft(&format!("l{i}"), &format!("/l{}", i - 1))
                .unwrap();
        }
        file.close().unwrap();
    }
    let file = File::open(&path).unwrap();
    // H5L_NUM_LINKS: 16 soft links may be followed, not 17.
    assert!(file.group("l15").is_ok());
    assert!(file.group("l16").is_err());
}
