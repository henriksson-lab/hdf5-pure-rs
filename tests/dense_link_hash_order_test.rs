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
fn dense_rename_keeps_both_colliding_link_names_reachable() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dense-link-order.h5");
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
    file['payload'] = [29]
    for kind, old in [('equal', 'oldtarget'), ('shorter', 'older_target'),
                      ('indexed', 'oldtarget')]:
        group = file.create_group(kind, track_order=kind == 'indexed')
        group[old] = h5py.SoftLink('/payload')
        group['key087076'] = file['payload']
        for i in range(8):
            group[f'neighbor{i}'] = h5py.SoftLink('/payload')
        assert h5py.h5o.get_info(group.id).meta_size.obj.heap_size > 0
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'L' * 512)
"#,
    ) {
        return;
    }

    let mut file = MutableFile::open_rw(&path).unwrap();
    let before = fs::read(&path).unwrap();
    assert!(matches!(
        file.rename_group_link("equal", "oldtarget", existing),
        Err(Error::InvalidFormat(_))
    ));
    assert!(matches!(
        file.rename_group_link("indexed", "oldtarget", "tiny"),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(fs::read(&path).unwrap(), before);
    for (group, old) in [
        ("/equal", "oldtarget"),
        ("/shorter", "older_target"),
        ("/indexed", "oldtarget"),
    ] {
        file.rename_group_link(group, old, renamed).unwrap();
    }
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'L'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop(file);
    h5py(
        &path,
        r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as file:
    for name in ('equal', 'shorter', 'indexed'):
        group = file[name]
        assert group['key076628'][:].tolist() == [29]
        assert group['key087076'][:].tolist() == [29]
        assert isinstance(group.get('key076628', getlink=True), h5py.SoftLink)
        assert isinstance(group.get('key087076', getlink=True), h5py.HardLink)
        assert group['neighbor0'][:].tolist() == [29]
    assert h5py.h5o.get_info(file['payload'].id).rc == 4
    indexed = file['indexed']
    corder = indexed.id.links.get_info(b'key076628')
    assert corder.corder_valid and corder.corder == 0
    del file['equal']['key076628']
    assert file['equal']['key087076'][:].tolist() == [29]
"#,
    );
}
