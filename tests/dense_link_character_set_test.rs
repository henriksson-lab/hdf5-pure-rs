use std::fs;
use std::process::Command;

use hdf5_pure_rust::format::checksum::checksum_lookup3;
use hdf5_pure_rust::File;

#[test]
fn dense_rename_updates_character_sets_when_storage_supports_it() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dense-names.h5");
    let ascii_name = "key035917";
    let utf8_name = "éx011020";
    assert_eq!(
        checksum_lookup3(ascii_name.as_bytes(), 0),
        checksum_lookup3(utf8_name.as_bytes(), 0)
    );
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

with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110'), userblock_size=512) as file:
    file['payload'] = [29, 34]
    parent = file.create_group('aliases')
    for kind in ('compact_fallback', 'ascii', 'indexed_ascii', 'indexed_utf8'):
        index = kind.startswith('indexed')
        to_ascii = kind.endswith('ascii')
        group = file.create_group(kind, track_order=index)
        old = 'éz000001' if to_ascii else 'oldtarget'
        other = 'éx011020' if to_ascii else 'key035917'
        group[old] = h5py.SoftLink('/payload')
        group[other] = file['payload']
        for i in range(8):
            group[f'neighbor{i}'] = h5py.SoftLink('/payload')
        assert h5py.h5o.get_info(group.id).meta_size.obj.heap_size > 0
        assert group.id.links.get_info(old.encode()).cset == int(to_ascii)
        parent[kind] = h5py.SoftLink('/' + kind)
        file.attrs[kind] = group.ref
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'C' * 512)
shutil.copyfile(sys.argv[1], os.path.join(os.path.dirname(sys.argv[1]), 'native.h5'))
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
    let group = file.group("/aliases").unwrap();
    for (kind, old, new) in [
        ("compact_fallback", "oldtarget", utf8_name),
        ("ascii", "éz000001", ascii_name),
        ("indexed_ascii", "éz000001", ascii_name),
        ("indexed_utf8", "oldtarget", utf8_name),
    ] {
        let before = file.group(&format!("/{kind}")).unwrap().addr();
        group
            .relink(&format!("./{kind}/{old}"), &format!("./{kind}//{new}"))
            .unwrap();
        assert_eq!(file.group(&format!("/{kind}")).unwrap().addr(), before);
    }
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'C'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop((group, file));

    let result = Command::new("python3")
        .args([
            "-c",
            r#"
import os
import sys
import h5py

control = os.path.join(os.path.dirname(sys.argv[1]), 'native.h5')
cases = [
    ('compact_fallback', 'oldtarget', 'éx011020', 'key035917'),
    ('ascii', 'éz000001', 'key035917', 'éx011020'),
    ('indexed_ascii', 'éz000001', 'key035917', 'éx011020'),
    ('indexed_utf8', 'oldtarget', 'éx011020', 'key035917'),
]
with h5py.File(control, 'r+') as file:
    parent = file['aliases']
    for kind, old, new, other in cases:
        lcpl = h5py.h5p.create(h5py.h5p.LINK_CREATE)
        lcpl.set_char_encoding(h5py.h5t.CSET_ASCII if new.isascii() else h5py.h5t.CSET_UTF8)
        parent.id.links.move(f'./{kind}/{old}'.encode(), parent.id,
                             f'./{kind}//{new}'.encode(), lcpl=lcpl)

with h5py.File(sys.argv[1]) as file, h5py.File(control) as native:
    for kind, old, new, other in cases:
        group = file[kind]
        assert group.id == file['aliases'][kind].id == file[file.attrs[kind]].id
        assert old not in group and len(group) == 10
        assert group[new][:].tolist() == [29, 34]
        assert group[other].id == file['payload'].id
        assert group.get(new, getlink=True).path == '/payload'
        info = group.id.links.get_info(new.encode())
        native_group = native[kind]
        expected = native_group.id.links.get_info(new.encode()).cset
        if kind == 'indexed_utf8':
            assert (info.cset, expected) == (0, 1)
        else:
            assert info.cset == expected
        if kind.startswith('indexed'):
            assert info.corder_valid and info.corder == 0
    assert h5py.h5o.get_info(file['payload'].id).rc == 5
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
