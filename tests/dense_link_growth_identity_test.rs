use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::MutableFile;

fn h5py(path: &Path, width: u8, script: &str) -> bool {
    let Ok(result) = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .arg(width.to_string())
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
fn growing_dense_rename_preserves_native_group_identity() {
    let directory = tempfile::tempdir().unwrap();
    for width in [4, 8] {
        let path = directory.path().join(format!("dense-rename-{width}.h5"));
        if !h5py(
            &path,
            width,
            r#"
import os
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_userblock(512)
fcpl.set_sizes(int(sys.argv[2]), 8)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
with h5py.File(h5py.h5f.create(os.fsencode(sys.argv[1]), h5py.h5f.ACC_TRUNC,
                             fcpl=fcpl, fapl=fapl)) as file:
    group = file.create_group('g', track_order=False)
    file['alias'] = group
    file['payload'] = [29, 34]
    file['root_old'] = h5py.SoftLink('/payload')
    group['old'] = h5py.SoftLink('/payload')
    group['hard'] = file['payload']
    for i in range(8):
        file[f'root_neighbor{i}'] = h5py.SoftLink('/payload')
        group[f'neighbor{i}'] = h5py.SoftLink('/payload')
    group.attrs['marker'] = 41
    file.attrs['saved'] = group.ref
    file.attrs['root_saved'] = file['/'].ref
    for obj in (file['/'], group):
        assert h5py.h5o.get_info(obj.id).meta_size.obj.heap_size > 0
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'G' * 512)
"#,
        ) {
            return;
        }

        let mut file = MutableFile::open_rw(&path).unwrap();
        let root_addr = file.group("/").unwrap().addr();
        let group_addr = file.group("/g").unwrap().addr();
        file.rename_group_link("/g", "old", "new_name_that_needs_more_space")
            .unwrap();
        assert_eq!(file.group("/g").unwrap().addr(), group_addr);
        assert_eq!(file.group("/alias").unwrap().addr(), group_addr);
        file.rename_group_link("/", "root_old", "longer_root_link_name")
            .unwrap();
        assert_eq!(file.group("/").unwrap().addr(), root_addr);
        assert_eq!(&fs::read(&path).unwrap()[..512], &[b'G'; 512]);
        // libhdf5 refuses to open a file this process holds write-locked.
        drop(file);

        h5py(
            &path,
            width,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as file:
    assert file['/'].id == file[file.attrs['root_saved']].id
    assert 'root_old' not in file
    assert file['longer_root_link_name'][:].tolist() == [29, 34]
    group = file['g']
    assert group.id == file['alias'].id == file[file.attrs['saved']].id
    assert h5py.h5o.get_info(group.id).rc == 2
    assert group.attrs['marker'] == 41
    assert len(group) == 10 and 'old' not in group
    assert group['new_name_that_needs_more_space'][:].tolist() == [29, 34]
    assert group['hard'].id == file['payload'].id
    assert h5py.h5o.get_info(file['payload'].id).rc == 2
    file['alias']['native_after'] = h5py.SoftLink('/payload')
    file['native_after_root'] = h5py.SoftLink('/payload')
with h5py.File(sys.argv[1]) as file:
    assert file['g']['native_after'][:].tolist() == [29, 34]
    assert file['native_after_root'][:].tolist() == [29, 34]
"#,
        );
    }
}
