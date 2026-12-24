use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::checksum::checksum_metadata;
use hdf5_pure_rust::format::object_header::{
    HDR_ATTR_STORE_PHASE_CHANGE, HDR_CHUNK0_SIZE_MASK, HDR_STORE_TIMES,
};
use hdf5_pure_rust::{Error, File, MutableFile, WritableFile};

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
fn path_hard_links_validate_sources_and_preserve_object_identity() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("paths.h5");
    if !h5py(
        &path,
        r#"
import os
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

with h5py.File(os.path.join(os.path.dirname(sys.argv[1]), 'neighbor.h5'), 'w') as f:
    f['payload'] = [37]
with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110'), userblock_size=512) as f:
    f['target'] = [20, 22]
    f['other'] = [19]
    f['soft'] = h5py.SoftLink('/target')
    f['external'] = h5py.ExternalLink('neighbor.h5', '/payload')
    f['local_external'] = h5py.ExternalLink('paths.h5', '/target')
    dest = f.create_group('dest')
    f['dest_alias'] = dest
    f.attrs['saved'] = f['target'].ref
    f.attrs['saved_other'] = f['other'].ref
with open(sys.argv[1], 'r+b') as raw:
    raw.write(b'R' * 512)
"#,
    ) {
        return;
    }

    let mut file = MutableFile::open_rw(&path).unwrap();
    let target = file.dataset("target").unwrap().addr();
    let other = file.dataset("other").unwrap().addr();
    let dest = file.group("dest").unwrap().addr();
    let before = fs::read(&path).unwrap();
    for (source, address) in [("/missing", target), ("/target", other)] {
        assert!(matches!(
            file.create_compact_hard_link_to_target_path("/dest", "alias", source, address),
            Err(Error::InvalidFormat(_))
        ));
    }
    assert!(matches!(
        file.create_compact_same_group_hard_link("/", "other_alias", "other", target),
        Err(Error::InvalidFormat(_))
    ));
    assert!(matches!(
        file.create_compact_hard_link_to_target_path("/dest", "outside", "/external", target),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(fs::read(&path).unwrap(), before);

    file.create_compact_hard_link_to_target_path("/dest", "alias", "/target", target)
        .unwrap();
    file.create_compact_same_group_hard_link("/", "other_alias", "other", other)
        .unwrap();
    assert_eq!(file.dataset("target").unwrap().addr(), target);
    assert_eq!(file.dataset("other").unwrap().addr(), other);
    assert_eq!(file.group("dest").unwrap().addr(), dest);
    drop(file);

    let file = File::open_rw(&path).unwrap();
    let dest_group = file.group("dest").unwrap();
    let before = fs::read(&path).unwrap();
    assert!(matches!(
        dest_group.link_hard("/external", "outside"),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(fs::read(&path).unwrap(), before);
    dest_group.link_hard("soft", "soft_alias").unwrap();
    dest_group
        .link_hard("/local_external", "local_alias")
        .unwrap();
    assert_eq!(&fs::read(&path).unwrap()[..512], &[b'R'; 512]);
    // libhdf5 refuses to open a file this process holds write-locked.
    drop((dest_group, file));
    h5py(
        &path,
        r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as f:
    dest = f['dest']
    assert dest.id == f['dest_alias'].id
    assert h5py.h5o.get_info(dest.id).rc == 2
    assert sorted(dest) == ['alias', 'local_alias', 'soft_alias']
    assert all(f['target'].id == dest[name].id for name in dest)
    assert f['target'].id == f[f.attrs['saved']].id
    assert f['other'].id == f[f.attrs['saved_other']].id == f['other_alias'].id
    assert h5py.h5o.get_info(f['target'].id).rc == 4
    assert h5py.h5o.get_info(f['other'].id).rc == 2
    assert f['target'][:].tolist() == [20, 22]
    assert f['other'][:].tolist() == [19]
    for name in dest:
        assert isinstance(dest.get(name, getlink=True), h5py.HardLink)
    del dest['alias']
    assert h5py.h5o.get_info(f['target'].id).rc == 3
    assert f['dest_alias']['soft_alias'][:].tolist() == [20, 22]
"#,
    );
}

#[test]
fn path_hard_link_refuses_to_relocate_legacy_group_with_aliases() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("small-headers.h5");
    {
        let mut writer = WritableFile::create(&path).unwrap();
        writer
            .new_dataset_builder("target")
            .write::<i32>(&[19])
            .unwrap();
        let mut parent = writer.create_group("parent").unwrap();
        parent.create_group("small").unwrap();
        writer.close().unwrap();
    }

    // Older writers emitted no messages in an empty group's initial header.
    let file = File::open(&path).unwrap();
    let address = usize::try_from(file.group("parent/small").unwrap().addr()).unwrap();
    drop(file);
    let mut image = fs::read(&path).unwrap();
    assert_eq!(&image[address..address + 5], b"OHDR\x02");
    let flags = image[address + 5];
    let size = address
        + 6
        + if flags & HDR_STORE_TIMES != 0 { 16 } else { 0 }
        + if flags & HDR_ATTR_STORE_PHASE_CHANGE != 0 {
            4
        } else {
            0
        };
    let end = size + (1 << (flags & HDR_CHUNK0_SIZE_MASK));
    image[size..end].fill(0);
    let checksum = checksum_metadata(&image[address..end]);
    image[end..end + 4].copy_from_slice(&checksum.to_le_bytes());
    fs::write(&path, image).unwrap();

    let file = File::open_rw(&path).unwrap();
    let parent = file.group("parent").unwrap();
    parent.link_hard("small", "small_alias").unwrap();
    let group = file.group("parent/small").unwrap();
    let old_addr = group.addr();
    let before = fs::read(&path).unwrap();
    assert!(matches!(
        group.link_hard("/target", "child_link"),
        Err(Error::Unsupported(message)) if message.contains("shared destination group")
    ));
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(file.group("parent/small_alias").unwrap().addr(), old_addr);
    assert!(group.is_empty().unwrap());
}
