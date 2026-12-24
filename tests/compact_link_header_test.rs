use std::fs;
use std::io::BufReader;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::link::LinkMessage;
use hdf5_pure_rust::format::object_header::{ObjectHeader, MSG_LINK};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;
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
fn mutates_compact_links_with_trailing_gap_and_continuation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("compact-links.h5");
    if !h5py(
        &path,
        r#"
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110'), userblock_size=512) as file:
    group = file.create_group('group', track_order=False)
    file['target'] = [39, 40]
    for name in ('aaa', 'b' * 29, 'center'):
        group[name] = h5py.SoftLink('/target')
    continued = file.create_group('continued', track_order=False)
    file['blocked'] = [17]
    for i in range(6):
        continued[f'cont{i}' + 'z' * 24] = h5py.SoftLink('/target')
    addr = h5py.h5o.get_info(group.id).addr
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'S' * 512)
    raw.seek(512 + addr)
    prefix = raw.read(6)
    assert prefix[:5] == b'OHDR\x02'
    flags = prefix[5]
    raw.read(16 if flags & 0x20 else 0)
    raw.read(4 if flags & 0x10 else 0)
    chunk = raw.read(int.from_bytes(raw.read(1 << (flags & 3)), 'little'))
    pos = 0
    header_len = 6 if flags & 0x04 else 4
    while pos + header_len <= len(chunk):
        assert chunk[pos] != 0
        pos += header_len + int.from_bytes(chunk[pos + 1:pos + 3], 'little')
    assert 0 < len(chunk) - pos < header_len
"#,
    ) {
        return;
    }

    let mut file = MutableFile::open_rw(&path).unwrap();
    let cont_name = |number| format!("cont{number}{}", "z".repeat(24));
    let continued = file.group("continued").unwrap();
    let mut reader = HdfReader::new(BufReader::new(fs::File::open(&path).unwrap()));
    let superblock = Superblock::read(&mut reader).unwrap();
    let header = ObjectHeader::read_at(&mut reader, continued.addr()).unwrap();
    let wanted = cont_name(2);
    assert!(header.messages.iter().any(|message| {
        message.chunk_index > 0
            && message.msg_type == MSG_LINK
            && LinkMessage::decode(&message.data, superblock.sizeof_addr)
                .is_ok_and(|link| link.name == wanted)
    }));

    let before = fs::read(&path).unwrap();
    assert!(matches!(
        file.rename_group_link("continued", &cont_name(0), &cont_name(5)),
        Err(Error::InvalidFormat(_))
    ));
    assert_eq!(fs::read(&path).unwrap(), before);
    file.rename_group_link(
        "continued",
        &cont_name(3),
        &format!("next3{}", "z".repeat(24)),
    )
    .unwrap();
    file.unlink_group_link("continued", &wanted).unwrap();
    file.unlink_group_link("group", "aaa").unwrap();
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'S'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop((continued, file));

    h5py(
        &path,
        r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as file:
    group = file['group']
    assert sorted(group) == ['b' * 29, 'center']
    continued = file['continued']
    names = [name + 'z' * 24 for name in ('cont0', 'cont1', 'cont4', 'cont5', 'next3')]
    assert sorted(continued) == names
    for grp in (group, continued):
        for name in grp:
            assert grp.get(name, getlink=True).path == '/target'
            assert grp[name][:].tolist() == [39, 40]
    assert file['blocked'][:].tolist() == [17]
    group['after'] = h5py.SoftLink('/blocked')
    assert group['after'][:].tolist() == [17]
"#,
    );
}
