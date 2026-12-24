use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::MutableFile;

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
fn compact_link_character_sets_match_native_across_name_widths() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("links.h5");
    if !h5py(
        &path,
        r#"
import os
import shutil
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

directory = os.path.dirname(sys.argv[1])
with h5py.File(os.path.join(directory, 'neighbor.h5'), 'w') as file:
    file['data'] = [31]
with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110'), userblock_size=512) as file:
    group = file.create_group('g')
    file['g_alias'] = group
    file.attrs['saved'] = group.ref
    file['payload'] = [29, 34]
    group['a' * 255] = file['payload']
    group['h' * 256] = file['payload']
    group['ac'] = h5py.SoftLink('/payload')
    group['é'] = h5py.ExternalLink('neighbor.h5', '/data')

    utf8 = h5py.h5p.create(h5py.h5p.LINK_CREATE)
    utf8.set_char_encoding(h5py.h5t.CSET_UTF8)
    group.id.links.create_soft(b'tagged', b'/payload', lcpl=utf8)

    assert group.id.links.get_info(b'ac').cset == h5py.h5t.CSET_ASCII
    assert group.id.links.get_info('é'.encode()).cset == h5py.h5t.CSET_UTF8
    assert group.id.links.get_info(b'tagged').cset == h5py.h5t.CSET_UTF8
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'C' * 512)
shutil.copyfile(sys.argv[1], os.path.join(directory, 'native.h5'))
"#,
    ) {
        return;
    }

    let mut file = MutableFile::open_rw(&path).unwrap();
    let group_addr = file.group("/g").unwrap().addr();
    let before = fs::read(&path).unwrap();
    file.rename_group_link("/g", "tagged", "tagged").unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
    file.rename_group_link("/g", &"a".repeat(255), &"b".repeat(256))
        .unwrap();
    file.rename_group_link("/g", &"h".repeat(256), "short")
        .unwrap();
    file.rename_group_link("/g", "ac", "å").unwrap();
    file.rename_group_link("/g", "é", "ab").unwrap();
    for name in ["c".repeat(255), "d".repeat(256), "é".repeat(128)] {
        file.create_compact_group_link("/g", &name).unwrap();
    }
    assert_eq!(file.group("/g").unwrap().addr(), group_addr);
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'C'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop(file);

    h5py(
        &path,
        r#"
import os
import sys
import h5py

control = os.path.join(os.path.dirname(sys.argv[1]), 'native.h5')
renames = [('a' * 255, 'b' * 256), ('h' * 256, 'short'), ('ac', 'å'), ('é', 'ab')]
groups = ['c' * 255, 'd' * 256, 'é' * 128]
with h5py.File(control, 'r+') as file:
    group = file['g']
    for old, new in renames:
        lcpl = h5py.h5p.create(h5py.h5p.LINK_CREATE)
        lcpl.set_char_encoding(h5py.h5t.CSET_ASCII if new.isascii() else h5py.h5t.CSET_UTF8)
        group.id.links.move(old.encode(), group.id, new.encode(), lcpl=lcpl)
    for name in groups:
        group.create_group(name)

def snapshot(path):
    with h5py.File(path) as file:
        group = file['g']
        assert group.id == file['g_alias'].id == file[file.attrs['saved']].id
        assert h5py.h5o.get_info(group.id).rc == 2
        assert h5py.h5o.get_info(file['payload'].id).rc == 3
        assert sorted(group) == sorted([dst for _, dst in renames] + groups + ['tagged'])
        for name in groups:
            assert len(group[name]) == 0
        assert group['b' * 256][:].tolist() == group['short'][:].tolist() == [29, 34]
        assert group['å'][:].tolist() == group['tagged'][:].tolist() == [29, 34]
        assert group['ab'][:].tolist() == [31]
        assert group.get('å', getlink=True).path == '/payload'
        external = group.get('ab', getlink=True)
        assert (external.filename, external.path) == ('neighbor.h5', '/data')
        return [(name, group.id.links.get_info(name.encode()).cset) for name in sorted(group)]

assert snapshot(sys.argv[1]) == snapshot(control)
"#,
    );
}
