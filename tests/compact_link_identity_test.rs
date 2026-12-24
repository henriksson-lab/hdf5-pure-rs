use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{Error, MutableFile};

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
fn compact_link_mutations_preserve_native_identity_and_refcounts() {
    let directory = tempfile::tempdir().unwrap();
    for width in [4, 8] {
        let path = directory.path().join(format!("identity-{width}.h5"));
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
    parent = file.create_group('first', track_order=False)
    parent['item'] = [20, 22]
    parent['marker'] = h5py.SoftLink('/solo')
    file['second'] = parent
    file.attrs['saved'] = parent.ref
    file['solo'] = [19]
    file['shared'] = [17]
    file['existing'] = file['shared']
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'M' * 512)
"#,
        ) {
            return;
        }

        let mut file = MutableFile::open_rw(&path).unwrap();
        let solo_addr = file.dataset("solo").unwrap().addr();
        let shared_addr = file.dataset("shared").unwrap().addr();
        let parent_addr = file.group("first").unwrap().addr();
        let before = fs::read(&path).unwrap();
        assert!(matches!(
            file.create_root_hard_link("existing", shared_addr),
            Err(Error::InvalidFormat(_))
        ));
        assert!(matches!(
            file.create_compact_same_group_hard_link("/", "existing", "shared", shared_addr),
            Err(Error::InvalidFormat(_))
        ));
        assert_eq!(fs::read(&path).unwrap(), before);

        let grown = format!("longer_{}", "z".repeat(140));
        file.rename_group_link("/first", "item", &grown).unwrap();
        assert_eq!(file.group("first").unwrap().addr(), parent_addr);
        assert_eq!(file.group("second").unwrap().addr(), parent_addr);
        // libhdf5 refuses to open a file this process holds write-locked.
        drop(file);
        h5py(
            &path,
            width,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1]) as file:
    grown = 'longer_' + 'z' * 140
    parents = (file['first'], file['second'], file[file.attrs['saved']])
    assert len({h5py.h5o.get_info(group.id).addr for group in parents}) == 1
    for group in parents:
        assert h5py.h5o.get_info(group.id).rc == 2
        assert sorted(group) == [grown, 'marker']
        assert group[grown][:].tolist() == [20, 22]
"#,
        );
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.rename_group_link("/second", &grown, "ok").unwrap();
        file.create_root_hard_link("extra", solo_addr).unwrap();
        file.create_root_hard_link("extra_two", solo_addr).unwrap();
        assert_eq!(file.dataset("extra").unwrap().addr(), solo_addr);
        assert_eq!(file.dataset("extra_two").unwrap().addr(), solo_addr);
        file.unlink_group_link("/", "extra").unwrap();
        assert_eq!(&fs::read(&path).unwrap()[..512], &[b'M'; 512]);
        // libhdf5 refuses to open a file this process holds write-locked.
        drop(file);
        h5py(
            &path,
            width,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as file:
    assert 'extra' not in file
    assert file['solo'].id == file['extra_two'].id
    assert h5py.h5o.get_info(file['solo'].id).rc == 2
    assert h5py.h5o.get_info(file['shared'].id).rc == 2
    for group in (file['first'], file['second'], file[file.attrs['saved']]):
        assert sorted(group) == ['marker', 'ok']
        assert group['ok'][:].tolist() == [20, 22]
        assert group['marker'][:].tolist() == [19]
    del file['extra_two']
    assert h5py.h5o.get_info(file['solo'].id).rc == 1
    assert file['solo'][:].tolist() == [19]
"#,
        );
    }
}
