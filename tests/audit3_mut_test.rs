//! In-place mutation behaviour checked against libhdf5. Fixtures:
//! audit3_corder_tracked.h5 (libhdf5 2.4.0: group /g tracking but not
//! indexing link creation order, links c03, c02, c01 in that order) and
//! audit3_ext_{main,other}.h5 (libhdf5 1.14.5 / h5py: /e and /eg in main
//! are external links to /d and /g in other).

use std::fs;

use hdf5_pure_rust::{Error, File, MutableFile};

fn copy_fixture(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    fs::copy(format!("tests/data/hdf5_ref/{name}"), &path).unwrap();
    path
}

#[test]
fn new_links_get_the_next_creation_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(dir.path(), "audit3_corder_tracked.h5");
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.create_compact_group_link("/g", "new").unwrap();
        file.create_compact_soft_link("/g", "s", "/g").unwrap();
    }
    let file = File::open(&path).unwrap();
    let names: Vec<_> = file
        .group("g")
        .unwrap()
        .links_by_creation_order()
        .unwrap()
        .into_iter()
        .map(|link| link.name)
        .collect();
    assert_eq!(names, ["c03", "c02", "c01", "new", "s"]);
}

#[test]
fn mutations_through_external_links_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let main = copy_fixture(dir.path(), "audit3_ext_main.h5");
    let other = copy_fixture(dir.path(), "audit3_ext_other.h5");
    let (main_before, other_before) = (fs::read(&main).unwrap(), fs::read(&other).unwrap());
    let mut file = MutableFile::open_rw(&main).unwrap();
    // Reading through the link still works.
    assert_eq!(file.dataset("e").unwrap().read::<i64>().unwrap()[0], 100);
    let chunk: Vec<u8> = [7i64; 5].iter().flat_map(|v| v.to_le_bytes()).collect();
    for result in [
        file.resize_dataset("/e", &[25]),
        file.write_chunk("/e", &[0], &chunk),
        file.delete_dataset_attr("/e", "tag"),
        file.delete_group_attr("/eg", "tag"),
        file.unlink_group_link("/eg", "o1"),
        file.rename_group_link("/eg", "o1", "zz"),
    ] {
        assert!(matches!(result, Err(Error::Unsupported(_))), "{result:?}");
    }
    drop(file);
    assert_eq!(fs::read(&main).unwrap(), main_before);
    assert_eq!(fs::read(&other).unwrap(), other_before);
}

#[test]
fn refused_creation_and_missing_rename_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(dir.path(), "audit3_ext_main.h5");
    let before = fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    // Same-name rename of a link that does not exist fails (H5Lmove).
    assert!(file.rename_group_link("/", "missing", "missing").is_err());
    assert!(file.rename_group_link("/", "x", "x").is_ok());
    drop(file);
    assert_eq!(fs::read(&path).unwrap(), before);
}
