use std::fs;
use std::io::BufReader;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::object_header::{ObjectHeader, MSG_ATTRIBUTE};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;
use hdf5_pure_rust::{Error, MutableFile};

fn h5py(path: &Path, latest: bool, script: &str) -> bool {
    let Ok(result) = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .arg(u8::from(latest).to_string())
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
fn mutates_legacy_and_continued_compact_attributes() {
    let dir = tempfile::tempdir().unwrap();
    for latest in [false, true] {
        let path = dir.path().join(format!("compact_{latest}.h5"));
        if !h5py(
            &path,
            latest,
            r#"
import sys
try:
    import h5py
    import numpy as np
except ImportError:
    sys.exit(77)

latest = bool(int(sys.argv[2]))
low = 'v110' if latest else 'earliest'
with h5py.File(sys.argv[1], 'w', libver=(low, 'v110'), userblock_size=512) as f:
    dtype = h5py.h5t.STD_I32LE.copy()
    dtype.commit(f.id, b'named_type')
    data = f.create_dataset('data', data=[0, 1, 2])
    group = f.create_group('group')
    f['alpha_ds'] = np.arange(100)
    f.attrs['alpha'] = np.array([1, 2], dtype='<i4')
    f.attrs['other'] = np.int32(17)
    owner = f if latest else data
    attr = h5py.h5a.create(owner.id, b'second', dtype, h5py.h5s.create_simple((3,)))
    attr.write(np.array([11, 12, 99], dtype='<i4'))
    assert h5py.h5o.get_info(dtype).rc == 2
    data.attrs['spare'] = np.int32(81)
    group.attrs['categ'] = np.int32(12)
    group.attrs['flags'] = np.int32(4)
with open(sys.argv[1], 'r+b') as f:
    f.write(bytes([0x56]) * 512)
"#,
        ) {
            return;
        }
        let expected_version = if latest { 2 } else { 1 };
        let mut reader = HdfReader::new(BufReader::new(fs::File::open(&path).unwrap()));
        let superblock = Superblock::read(&mut reader).unwrap();
        let header = ObjectHeader::read_at(&mut reader, superblock.root_addr).unwrap();
        assert_eq!(header.version, expected_version);
        let root_attributes: Vec<_> = header
            .messages
            .iter()
            .filter(|message| message.msg_type == MSG_ATTRIBUTE)
            .collect();
        assert_eq!(root_attributes.len(), if latest { 3 } else { 2 });
        assert!(root_attributes
            .iter()
            .all(|message| message.chunk_index > 0));

        let before = fs::read(&path).unwrap();
        let mut file = MutableFile::open_rw(&path).unwrap();
        assert!(matches!(
            file.rename_root_attr("alpha", "other"),
            Err(Error::InvalidFormat(_))
        ));
        assert!(matches!(
            file.rename_root_attr("alpha", "too_long"),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(fs::read(&path).unwrap(), before);
        file.rename_root_attr("alpha", "renam").unwrap();
        file.rename_group_attr("group", "categ", "class").unwrap();
        file.delete_group_attr("group", "flags").unwrap();
        if latest {
            file.delete_root_attr("second").unwrap();
        } else {
            file.delete_dataset_attr("data", "second").unwrap();
        }
        assert_eq!(&fs::read(&path).unwrap()[..512], &[0x56; 512]);
        // libhdf5 refuses to open a file this process holds write-locked.
        drop(file);
        h5py(
            &path,
            latest,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'r+') as f:
    assert sorted(f.attrs) == ['other', 'renam']
    assert f.attrs['renam'].tolist() == [1, 2]
    assert f.attrs['other'] == 17
    assert f['data'][:].tolist() == [0, 1, 2]
    assert list(f['data'].attrs) == ['spare']
    assert f['data'].attrs['spare'] == 81
    assert list(f['group'].attrs) == ['class']
    assert f['group'].attrs['class'] == 12
    assert h5py.h5o.get_info(f['named_type'].id).rc == 1
"#,
        );
    }
}
