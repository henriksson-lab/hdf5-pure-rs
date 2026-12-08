use std::fs;
use std::io::BufWriter;
use std::process::Command;

use hdf5_pure_rust::engine::writer::{AttrSpec, DatasetSpec, DtypeSpec, HdfFileWriter};
use hdf5_pure_rust::{File, MutableFile};

#[test]
fn fresh_group_aliases_keep_canonical_addresses_and_refcounts() {
    let directory = tempfile::tempdir().unwrap();
    for width in [4, 8] {
        let path = directory.path().join(format!("aliases-{width}.h5"));
        let sink = BufWriter::new(fs::File::create(&path).unwrap());
        let mut writer = HdfFileWriter::new(sink);
        writer.set_file_size_widths(width, 8).unwrap();
        writer.begin().unwrap();
        let root_addr = writer.create_root_group().unwrap();
        let target_addr = writer.create_group("/", "target").unwrap();
        let empty_addr = writer.create_group("/", "empty").unwrap();
        writer.create_group("/", "outer").unwrap();
        writer.create_group("/outer", "deep").unwrap();
        let data_addr = writer
            .create_dataset(
                "/target",
                &DatasetSpec {
                    name: "data",
                    shape: &[2],
                    max_shape: None,
                    dtype: DtypeSpec::U8,
                    data: &[29, 34],
                },
            )
            .unwrap();
        writer
            .add_group_attr(
                "/target",
                &AttrSpec {
                    name: "mark",
                    shape: &[],
                    dtype: DtypeSpec::U8,
                    data: &[41],
                },
            )
            .unwrap();
        if width == 4 {
            for index in 0..8 {
                writer
                    .create_soft_link("/target", &format!("neighbor{index}"), "/target/data")
                    .unwrap();
                writer
                    .add_group_attr(
                        "/target",
                        &AttrSpec {
                            name: &format!("attr{index}"),
                            shape: &[],
                            dtype: DtypeSpec::U8,
                            data: &[index],
                        },
                    )
                    .unwrap();
            }
        }
        writer
            .create_hard_link("/", "root_alias", "/target")
            .unwrap();
        writer
            .create_hard_link("/outer/deep", "group_alias", "/root_alias")
            .unwrap();
        writer
            .create_hard_link("/outer/deep", "empty_alias", "/empty")
            .unwrap();
        writer
            .create_hard_link("/", "data_alias", "/target/data")
            .unwrap();
        writer
            .create_hard_link("/outer/deep", "data_alias", "/data_alias")
            .unwrap();
        writer.finalize().unwrap();
        drop(writer);

        let file = File::open(&path).unwrap();
        assert_eq!(file.root_group().unwrap().addr(), root_addr);
        for name in ["target", "root_alias", "outer/deep/group_alias"] {
            let group = file.group(name).unwrap();
            assert_eq!(group.addr(), target_addr);
            assert_eq!(group.dataset("data").unwrap().addr(), data_addr);
            assert_eq!(group.attr("mark").unwrap().read_scalar::<u8>().unwrap(), 41);
        }
        assert_eq!(
            file.group("outer/deep/empty_alias").unwrap().addr(),
            empty_addr
        );
        assert_eq!(
            file.dataset("outer/deep/data_alias").unwrap().addr(),
            data_addr
        );
        drop(file);

        if width == 4 {
            let mut file = MutableFile::open_rw(&path).unwrap();
            file.rename_group_link("/outer/deep/group_alias", "neighbor0", "neighborZ")
                .unwrap();
            file.rename_group_attr("/root_alias", "attr0", "attrZ")
                .unwrap();
        }

        let Ok(result) = Command::new("python3")
            .args([
                "-c",
                r#"
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

root_addr, target_addr, empty_addr, data_addr, width = map(int, sys.argv[2:])
with h5py.File(sys.argv[1], 'r+') as file:
    assert h5py.h5o.get_info(file['/'].id).addr == root_addr
    for name in ('target', 'root_alias', 'outer/deep/group_alias'):
        group = file[name]
        info = h5py.h5o.get_info(group.id)
        assert (info.addr, info.rc) == (target_addr, 3)
        assert group.attrs['mark'] == 41
        if width == 4:
            assert len(group) == 9 and 'neighbor0' not in group
            assert group['neighborZ'][:].tolist() == [29, 34]
            assert group.attrs['attrZ'] == 0 and 'attr0' not in group.attrs
            assert info.meta_size.obj.heap_size > 0 and info.meta_size.attr.heap_size > 0
        else:
            assert list(group) == ['data']
    for name in ('empty', 'outer/deep/empty_alias'):
        group = file[name]
        info = h5py.h5o.get_info(group.id)
        assert (info.addr, info.rc) == (empty_addr, 2)
        assert len(group) == 0
    for name in ('target/data', 'data_alias', 'outer/deep/data_alias'):
        dataset = file[name]
        assert h5py.h5o.get_info(dataset.id).addr == data_addr
        assert dataset[:].tolist() == [29, 34]
    file['outer/deep/group_alias'].attrs['native_edit'] = 42
    del file['outer/deep/group_alias']
with h5py.File(sys.argv[1]) as file:
    assert file['target'].attrs['native_edit'] == file['root_alias'].attrs['native_edit'] == 42
    assert h5py.h5o.get_info(file['target'].id).rc == 2
    assert file['target/data'][:].tolist() == [29, 34]
"#,
            ])
            .arg(&path)
            .args(
                [
                    root_addr,
                    target_addr,
                    empty_addr,
                    data_addr,
                    u64::from(width),
                ]
                .map(|addr| addr.to_string()),
            )
            .output()
        else {
            continue;
        };
        if result.status.code() != Some(77) {
            assert!(
                result.status.success(),
                "address width {width}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }
}
