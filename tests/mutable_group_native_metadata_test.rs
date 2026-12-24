use std::fs;
use std::path::Path;
use std::process::Command;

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

fn prepare(path: &Path) -> bool {
    h5py(
        path,
        r#"
import os
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_userblock(512)
fcpl.set_sizes(4, 8)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
with h5py.File(h5py.h5f.create(os.fsencode(sys.argv[1]), h5py.h5f.ACC_TRUNC,
                             fcpl=fcpl, fapl=fapl)) as file:
    file['payload'] = [29, 34]
    for name in ('g', 'other'):
        group = file.create_group(name, track_order=False)
        file[name + '_alias'] = group
        file.attrs[name + '_ref'] = group.ref
        group.attrs['mark'] = 41
        for i in range(9):
            group[f'neighbor{i}'] = h5py.SoftLink('/payload')
        assert h5py.h5o.get_info(group.id).meta_size.obj.heap_size > 0
    file['g']['old'] = file['payload']
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'M' * 512)
"#,
    )
}

#[test]
fn mutating_empty_and_dense_groups_preserves_native_metadata() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append.h5");
    if !prepare(&path) {
        return;
    }
    let mut file = MutableFile::open_rw(&path).unwrap();
    let before = fs::read(&path).unwrap();
    assert!(matches!(
        file.create_root_group_link("payload"),
        Err(Error::InvalidFormat(_))
    ));
    assert_eq!(fs::read(&path).unwrap(), before);
    file.create_root_group_link("empty").unwrap();
    file.create_compact_group_link("/g", "nested_empty")
        .unwrap();
    file.create_compact_soft_link("/g_alias", "soft", "/payload")
        .unwrap();
    let target = file.dataset("payload").unwrap().addr();
    file.create_compact_hard_link("/other", "hard", target)
        .unwrap();
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'M'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop(file);

    h5py(
        &path,
        r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as file:
    for name in ('g', 'other'):
        group = file[name]
        assert group.id == file[name + '_alias'].id == file[file.attrs[name + '_ref']].id
        assert h5py.h5o.get_info(group.id).rc == 2 and group.attrs['mark'] == 41
        assert group['neighbor0'][:].tolist() == [29, 34]
    assert len(file['empty']) == len(file['g_alias']['nested_empty']) == 0
    assert file['g']['soft'][:].tolist() == [29, 34]
    assert file['other_alias']['hard'].id == file['payload'].id
    assert h5py.h5o.get_info(file['payload'].id).rc == 3
    file['g_alias']['nested_empty']['native'] = h5py.SoftLink('/payload')
with h5py.File(sys.argv[1]) as file:
    assert file['g']['nested_empty']['native'][:].tolist() == [29, 34]
"#,
    );
}

#[test]
fn moving_links_between_dense_groups_preserves_native_group_identity() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("move.h5");
    if !prepare(&path) {
        return;
    }
    let mut file = MutableFile::open_rw(&path).unwrap();
    file.move_group_link("/g", "old", "/other", "moved")
        .unwrap();
    file.move_group_link("/other", "moved", "/other_alias", "longer_after_alias")
        .unwrap();
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'M'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop(file);

    h5py(
        &path,
        r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as file:
    for name in ('g', 'other'):
        group = file[name]
        assert group.id == file[name + '_alias'].id == file[file.attrs[name + '_ref']].id
        assert h5py.h5o.get_info(group.id).rc == 2 and group.attrs['mark'] == 41
        assert group['neighbor0'][:].tolist() == [29, 34]
    assert 'old' not in file['g_alias'] and 'moved' not in file['other']
    assert file['other']['longer_after_alias'].id == file['payload'].id
    assert h5py.h5o.get_info(file['payload'].id).rc == 2
    del file['other_alias']['longer_after_alias']
    assert h5py.h5o.get_info(file['payload'].id).rc == 1
"#,
    );
}
