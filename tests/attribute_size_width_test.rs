use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{Attribute, File, MutableFile};

fn run_h5py(path: &Path, width: u8, latest: bool, script: &str) -> bool {
    let Ok(result) = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .arg(width.to_string())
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

fn assert_values(attribute: &Attribute) {
    assert_eq!(attribute.shape(), [2, 3]);
    assert_eq!(attribute.msg.data_size().unwrap(), 12);
    assert_eq!(attribute.read::<i16>().unwrap(), [1, -2, 3, 4, 5, -6]);
}

#[test]
fn shaped_attributes_use_native_file_length_width() {
    let dir = tempfile::tempdir().unwrap();
    for (width, latest) in [(2, false), (4, false), (2, true), (4, true)] {
        let path = dir.path().join(format!("attrs_{width}_{latest}.h5"));
        if !run_h5py(
            &path,
            width,
            latest,
            r#"
import os
import sys
try:
    import h5py
    import numpy as np
except ImportError:
    sys.exit(77)

width, latest = map(int, sys.argv[2:])
fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
fcpl.set_sizes(8, width)
fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
if latest:
    bounds = (h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
else:
    bounds = (h5py.h5f.LIBVER_EARLIEST, h5py.h5f.LIBVER_V18)
fapl.set_libver_bounds(*bounds)
values = np.array([[1, -2, 3], [4, 5, -6]], dtype='<i2')
with h5py.File(h5py.h5f.create(os.fsencode(sys.argv[1]), h5py.h5f.ACC_TRUNC,
                              fcpl=fcpl, fapl=fapl)) as f:
    f.attrs['values'] = values
    ds = f.create_dataset('data', data=np.arange(4, dtype='<i2'))
    ds.attrs['values'] = values
    if latest and width == 4:
        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        gcpl.set_attr_phase_change(0, 0)
        group = h5py.Group(h5py.h5g.create(f.id, b'group', gcpl=gcpl))
    else:
        group = f.create_group('group')
    group.attrs['values'] = values
    group.attrs['other'] = values
    if latest and width == 4:
        assert h5py.h5o.get_info(group.id).meta_size.attr.heap_size > 0
"#,
        ) {
            return;
        }

        {
            let file = File::open(&path).unwrap();
            let root_attr = file.attr("values").unwrap();
            assert_values(&root_attr);
            assert_eq!(root_attr.msg.version, if latest { 3 } else { 1 });
            file.visit_attrs(|attr| {
                assert_values(attr);
                Ok(())
            })
            .unwrap();
            let dataset = file.dataset("data").unwrap();
            assert_values(&dataset.attr("values").unwrap());
            assert_values(&dataset.attrs().unwrap()[0]);
            let group = file.group("group").unwrap();
            assert_values(&group.attr("values").unwrap());
            assert_eq!(group.attrs().unwrap().len(), 2);
            group
                .visit_attrs(|attr| {
                    assert_values(attr);
                    Ok(())
                })
                .unwrap();
        }
        if latest {
            let mut file = MutableFile::open_rw(&path).unwrap();
            file.rename_root_attr("values", "renamd").unwrap();
            file.rename_group_attr("/group", "values", "renamd")
                .unwrap();
        }
        run_h5py(
            &path,
            width,
            latest,
            r#"
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1]) as f:
    name = 'renamd' if int(sys.argv[3]) else 'values'
    assert f.id.get_create_plist().get_sizes() == (8, int(sys.argv[2]))
    expected = [[1, -2, 3], [4, 5, -6]]
    for obj, key in [(f, name), (f['group'], name), (f['data'], 'values')]:
        np.testing.assert_array_equal(obj.attrs[key], expected)
    np.testing.assert_array_equal(f['group'].attrs['other'], expected)
"#,
        );
    }
}
