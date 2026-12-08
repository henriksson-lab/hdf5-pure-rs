use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::engine::writer::{DatasetSpec, DtypeSpec};
use hdf5_pure_rust::{File, MutableFile};

fn run_h5py(path: &Path, script: &str) {
    let result = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn rebuild_compact_group_ancestors_at_nonzero_base() {
    if !Command::new("python3")
        .args(["-c", "import h5py"])
        .output()
        .is_ok_and(|result| result.status.success())
    {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("group_rebuild_userblock.h5");
    run_h5py(
        &path,
        r#"
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110'), userblock_size=512,
               track_order=False) as f:
    f.create_group('root_old', track_order=False)
    gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
    gcpl.set_obj_track_times(True)
    gcpl.set_attr_phase_change(13, 11)
    parent = h5py.Group(h5py.h5g.create(f.id, b'parent', gcpl=gcpl))
    child = h5py.Group(h5py.h5g.create(parent.id, b'child', gcpl=gcpl))
    child.create_dataset('old_values', data=np.array([17, 18], dtype='<i4'))
"#,
    );

    let userblock = [0x74; 512];
    let mut image = fs::read(&path).unwrap();
    image[..userblock.len()].copy_from_slice(&userblock);
    fs::write(&path, image).unwrap();

    let timestamps = |file: &File| {
        ["/", "/parent", "/parent/child"].map(|group| {
            let info = file.group(group).unwrap().native_info().unwrap();
            [info.atime, info.mtime, info.ctime, info.btime]
        })
    };
    let original_timestamps = timestamps(&File::open(&path).unwrap());
    assert!(original_timestamps.iter().flatten().all(Option::is_some));

    let values = [6, 2, -4, 9];
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.create_root_group_link("root_new").unwrap();
        file.create_compact_group_link("/parent/child", "nested_new")
            .unwrap();
        let bytes: Vec<_> = values.into_iter().flat_map(i32::to_le_bytes).collect();
        file.create_compact_contiguous_dataset(
            "/parent/child",
            &DatasetSpec {
                name: "new_values",
                shape: &[4],
                max_shape: None,
                dtype: DtypeSpec::I32,
                data: &bytes,
            },
            None,
        )
        .unwrap();
    }

    let file = File::open(&path).unwrap();
    assert_eq!(file.userblock(), userblock.len() as u64);
    assert_eq!(file.eoa(), fs::metadata(&path).unwrap().len());
    assert_eq!(&fs::read(&path).unwrap()[..userblock.len()], &userblock);
    assert_eq!(timestamps(&file), original_timestamps);
    file.group("/root_old").unwrap();
    file.group("/root_new").unwrap();
    file.group("/parent/child/nested_new").unwrap();
    assert_eq!(
        file.dataset("/parent/child/old_values")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [17, 18]
    );
    assert_eq!(
        file.dataset("/parent/child/new_values")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        values
    );

    run_h5py(
        &path,
        r#"
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], 'r') as f:
    assert f.userblock_size == 512
    assert set(f) == {'parent', 'root_new', 'root_old'}
    child = f['parent/child']
    for group in (f['parent'], child):
        gcpl = group.id.get_create_plist()
        assert gcpl.get_attr_phase_change() == (13, 11)
        assert gcpl.get_obj_track_times()
    assert set(child) == {'nested_new', 'new_values', 'old_values'}
    np.testing.assert_array_equal(child['old_values'][:], [17, 18])
    np.testing.assert_array_equal(child['new_values'][:], [6, 2, -4, 9])
"#,
    );
}
