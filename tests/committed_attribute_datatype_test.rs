use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{Attribute, Error, File, MutableFile};

fn h5py_ok(path: &Path, latest: bool, address_width: u8, script: &str) -> bool {
    let Ok(result) = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .arg(u8::from(latest).to_string())
        .arg(address_width.to_string())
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

fn check_attr(attribute: &Attribute) {
    assert_eq!(attribute.shape(), [3]);
    assert_eq!(attribute.read::<i32>().unwrap(), [11, 12, 99]);
    let mut raw = vec![0; attribute.msg.data.len()];
    attribute.read_raw_into(&mut raw).unwrap();
    assert_eq!(&raw[..12], &[11, 0, 0, 0, 12, 0, 0, 0, 99, 0, 0, 0]);
}

#[test]
fn committed_datatype_attributes_read_and_rename_in_native_files() {
    let dir = tempfile::tempdir().unwrap();
    for (latest, width) in [(false, 8), (true, 8), (true, 4)] {
        let path = dir
            .path()
            .join(format!("committed_attr_{latest}_{width}.h5"));
        if !h5py_ok(
            &path,
            latest,
            width,
            r#"
import os
import sys
try:
    import h5py
    import numpy as np
except ImportError:
    sys.exit(77)

latest, width = map(int, sys.argv[2:])
fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_sizes(width, 8)
fcpl.set_userblock(512)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
if latest:
    fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
else:
    fapl.set_libver_bounds(h5py.h5f.LIBVER_EARLIEST, h5py.h5f.LIBVER_V18)
with h5py.File(h5py.h5f.create(os.fsencode(sys.argv[1]), h5py.h5f.ACC_TRUNC,
                              fcpl=fcpl, fapl=fapl)) as f:
    dtype = h5py.h5t.STD_I32LE.copy()
    dtype.commit(f.id, b'i32_type')
    ds = f.create_dataset('data', data=np.arange(3, dtype='<i4'), track_order=True)
    assert h5py.h5o.get_info(ds.id).hdr.version == 2
    assert h5py.h5o.get_info(dtype).hdr.version == (2 if latest else 1)
    if latest:
        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        gcpl.set_attr_phase_change(0, 0)
        group = h5py.Group(h5py.h5g.create(f.id, b'group', gcpl=gcpl))
    else:
        group = f.create_group('group')
    for obj in (f, ds, group):
        attr = h5py.h5a.create(obj.id, b'numbers', dtype, h5py.h5s.create_simple((3,)))
        attr.write(np.array([11, 12, 99], dtype='<i4'))
        assert attr.get_type().committed()
        obj.attrs['ordinary'] = np.int32(17)
    if latest:
        assert h5py.h5o.get_info(group.id).meta_size.attr.heap_size > 0
    assert h5py.h5o.get_info(dtype).rc == 4
"#,
        ) {
            return;
        }
        let userblock = [0x55; 512];
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .write_all(&userblock)
            .unwrap();

        {
            let file = File::open(&path).unwrap();
            assert!(file.attr_exists("numbers").unwrap());
            let attr = file.attr("numbers").unwrap();
            assert_eq!(attr.msg.version, if latest { 3 } else { 2 });
            check_attr(&attr);
            assert_eq!(file.attrs().unwrap().len(), 2);
            file.visit_attrs(|attr| {
                if attr.name() == "numbers" {
                    check_attr(attr);
                }
                Ok(())
            })
            .unwrap();
            let dataset = file.dataset("data").unwrap();
            assert!(dataset.attr_exists("numbers").unwrap());
            check_attr(&dataset.attr("numbers").unwrap());
            assert_eq!(dataset.attrs().unwrap().len(), 2);
            let group = file.group("group").unwrap();
            assert!(group.attr_exists("numbers").unwrap());
            check_attr(&group.attr("numbers").unwrap());
            let mut visits = 0;
            group
                .visit_attrs(|attr| {
                    if attr.name() == "numbers" {
                        check_attr(attr);
                        visits += 1;
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(visits, 1);
        }

        if latest {
            let mut file = MutableFile::open_rw(&path).unwrap();
            file.rename_dataset_attr("data", "numbers", "changed")
                .unwrap();
            file.rename_group_attr("/group", "numbers", "changed")
                .unwrap();
        }

        h5py_ok(
            &path,
            latest,
            width,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1]) as f:
    name = 'changed' if int(sys.argv[2]) else 'numbers'
    assert h5py.h5o.get_info(f['i32_type'].id).rc == 4
    for obj, key in [(f, 'numbers'), (f['data'], name), (f['group'], name)]:
        assert obj.attrs[key].tolist() == [11, 12, 99]
        assert obj.attrs.get_id(key).get_type().committed()
        assert obj.attrs['ordinary'] == 17
"#,
        );

        let mut file = MutableFile::open_rw(&path).unwrap();
        file.delete_dataset_attr("data", if latest { "changed" } else { "numbers" })
            .unwrap();
        assert_eq!(&fs::read(&path).unwrap()[..userblock.len()], &userblock);
        // libhdf5 refuses to open a file this process holds write-locked.
        drop(file);
        h5py_ok(
            &path,
            latest,
            width,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1]) as f:
    assert h5py.h5o.get_info(f['i32_type'].id).rc == 3
    assert list(f['data'].attrs) == ['ordinary']
    assert f['data'].attrs['ordinary'] == 17
    assert f['data'][:].tolist() == [0, 1, 2]
    assert f.attrs['numbers'].tolist() == [11, 12, 99]
    assert f['group'].attrs['changed' if int(sys.argv[2]) else 'numbers'].tolist() == [11, 12, 99]
"#,
        );
        if latest {
            let mut file = MutableFile::open_rw(&path).unwrap();
            file.delete_group_attr("/group", "changed").unwrap();
            assert_eq!(&fs::read(&path).unwrap()[..userblock.len()], &userblock);
            drop(file);
            h5py_ok(
                &path,
                latest,
                width,
                r#"
import sys
import h5py

with h5py.File(sys.argv[1]) as f:
    assert h5py.h5o.get_info(f['i32_type'].id).rc == 2
    assert list(f['group'].attrs) == ['ordinary']
    assert f['group'].attrs['ordinary'] == 17
    assert f.attrs['numbers'].tolist() == [11, 12, 99]
    assert f.attrs.get_id('numbers').get_type().committed()
"#,
            );
        }
    }
}

#[test]
fn committed_datatype_attribute_deletion_preserves_last_unlinked_reference() {
    let dir = tempfile::tempdir().unwrap();
    for latest in [false, true] {
        let path = dir.path().join(format!("unlinked_type_{latest}.h5"));
        if !h5py_ok(
            &path,
            latest,
            8,
            r#"
import sys
try:
    import h5py
    import numpy as np
except ImportError:
    sys.exit(77)

low = 'v110' if int(sys.argv[2]) else 'earliest'
with h5py.File(sys.argv[1], 'w', libver=(low, 'v110')) as f:
    dtype = h5py.h5t.STD_I32LE.copy()
    dtype.commit(f.id, b'i32_type')
    ds = f.create_dataset('data', data=[0, 1, 2], track_order=True)
    for name in (b'spares', b'numbers'):
        attr = h5py.h5a.create(ds.id, name, dtype, h5py.h5s.create_simple((3,)))
        attr.write(np.array([11, 12, 99], dtype='<i4'))
    del f['i32_type']
    assert h5py.h5o.get_info(dtype).rc == 2
"#,
        ) {
            return;
        }
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.delete_dataset_attr("data", "spares").unwrap();
        // libhdf5 refuses to open a file this process holds write-locked.
        drop(file);
        h5py_ok(
            &path,
            latest,
            8,
            r#"
import sys
import h5py

with h5py.File(sys.argv[1]) as f:
    data = f['data']
    assert list(data.attrs) == ['numbers']
    assert data.attrs['numbers'].tolist() == [11, 12, 99]
    assert h5py.h5o.get_info(data.attrs.get_id('numbers').get_type()).rc == 1
"#,
        );
        let mut file = MutableFile::open_rw(&path).unwrap();
        let before = fs::read(&path).unwrap();
        assert!(matches!(
            file.delete_dataset_attr("data", "numbers"),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(fs::read(&path).unwrap(), before);
        check_attr(&file.dataset("data").unwrap().attr("numbers").unwrap());
    }
}
