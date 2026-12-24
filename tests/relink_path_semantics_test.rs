use std::fs;
use std::process::Command;

use hdf5_pure_rust::{File, MutableFile};

#[test]
fn relink_matches_native_paths_and_preserves_terminal_soft_links() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("paths.h5");
    let Ok(result) = Command::new("python3")
        .args([
            "-c",
            r#"
import os
import shutil
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

directory = os.path.dirname(sys.argv[1])
with h5py.File(os.path.join(directory, 'elsewhere.h5'), 'w') as other:
    other.create_group('child')
with h5py.File(sys.argv[1], 'w', libver=('v110','v110'), userblock_size=512) as file:
    group = file.create_group('g')
    child = group.create_group('child')
    group['same_child'] = h5py.SoftLink('./child')
    group['foreign'] = h5py.ExternalLink('elsewhere.h5', '/child')
    group['missing_parent_fallback'] = h5py.SoftLink('./child/..')
    group['old'] = [27]
    group['old2'] = [29]
    group['old3'] = h5py.SoftLink('./data')
    group['keep'] = [31]
    child['data'] = [37]
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'P' * 512)
shutil.copyfile(sys.argv[1], os.path.join(directory, 'native.h5'))
"#,
        ])
        .arg(&path)
        .output()
    else {
        return;
    };
    if result.status.code() == Some(77) {
        return;
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    let file = File::open_rw(&path).unwrap();
    let group = file.group("/g").unwrap();
    let before = fs::read(&path).unwrap();
    for (old, new) in [
        ("old", "./keep"),
        ("old", "./missing/new"),
        ("old", "./foreign/new"),
        ("old", "child/../new"),
        ("old", "missing_parent_fallback/new"),
        ("old/.", "new"),
        ("old", "new/."),
    ] {
        assert!(group.relink(old, new).is_err(), "{old} -> {new}");
        assert_eq!(fs::read(&path).unwrap(), before);
    }
    group.relink("./old", "./new").unwrap();
    group.relink("./old2", "./child//.hidden").unwrap();
    group.relink("./old3", "./same_child//soft").unwrap();

    let mut mutable = MutableFile::open_rw(&path).unwrap();
    mutable
        .move_group_link("/g//same_child/.", ".hidden", "/g/./child/", "final")
        .unwrap();
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'P'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop((mutable, group, file));

    let result = Command::new("python3")
        .args([
            "-c",
            r#"
import os
import sys
import h5py

control = os.path.join(os.path.dirname(sys.argv[1]), 'native.h5')
with h5py.File(control, 'r+') as file:
    group = file['g']
    for old, new in [('./old', './new'), ('./old2', './child//.hidden'),
                     ('./old3', './same_child//soft'),
                     ('./same_child/.hidden', './child/final')]:
        group.move(old, new)

def snapshot(path):
    with h5py.File(path) as file:
        group, child = file['g'], file['g/child']
        assert len(set(['old', 'old2', 'old3']) & set(group)) == 0
        assert '.hidden' not in child
        soft = child.get('soft', getlink=True)
        assert isinstance(soft, h5py.SoftLink)
        assert group['keep'][:].tolist() == [31]
        assert child['soft'][:].tolist() == [37]
        return (sorted(group), sorted(child), group['new'][:].tolist(),
                child['final'][:].tolist(), soft.path)

assert snapshot(sys.argv[1]) == snapshot(control)
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
