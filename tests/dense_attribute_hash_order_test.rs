use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::checksum::checksum_lookup3;
use hdf5_pure_rust::{Error, MutableFile};

fn h5py(path: &Path, script: &str) -> bool {
    let Ok(result) = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
    else {
        return false;
    };
    if result.status.code() == Some(77) {
        return false;
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    true
}

#[test]
fn dense_rename_preserves_native_lookup_in_hash_collision() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dense-attr-order.h5");
    let renamed = "key076628";
    let existing = "key087076";
    assert_eq!(
        checksum_lookup3(renamed.as_bytes(), 0),
        checksum_lookup3(existing.as_bytes(), 0)
    );
    if !h5py(
        &path,
        r#"
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110'), userblock_size=512) as file:
    for name in (b'unindexed', b'indexed'):
        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        gcpl.set_attr_phase_change(0, 0)
        if name == b'indexed':
            gcpl.set_attr_creation_order(h5py.h5p.CRT_ORDER_TRACKED | h5py.h5p.CRT_ORDER_INDEXED)
        group = h5py.Group(h5py.h5g.create(file.id, name, gcpl=gcpl))
        group.attrs['oldtarget'] = 17
        group.attrs['key087076'] = 29
        group.attrs['neighbor'] = 31
        assert h5py.h5o.get_info(group.id).meta_size.attr.heap_size > 0
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'A' * 512)
"#,
    ) {
        return;
    }

    let mut file = MutableFile::open_rw(&path).unwrap();
    let before = fs::read(&path).unwrap();
    assert!(matches!(
        file.rename_group_attr("indexed", "oldtarget", renamed),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        file.delete_group_attr("indexed", existing),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(fs::read(&path).unwrap(), before);
    file.rename_group_attr("unindexed", "oldtarget", renamed)
        .unwrap();
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'A'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop(file);

    h5py(
        &path,
        r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as file:
    attrs = file['unindexed'].attrs
    assert 'oldtarget' not in attrs
    assert attrs['key076628'] == 17
    assert attrs['key087076'] == 29
    assert attrs['neighbor'] == 31
    del attrs['key076628']
    assert attrs['key087076'] == 29
    assert file['indexed'].attrs['oldtarget'] == 17
    assert file['indexed'].attrs['key087076'] == 29
"#,
    );
}
