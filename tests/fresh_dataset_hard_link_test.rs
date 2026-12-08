use std::fs;
use std::io::{BufReader, BufWriter};
use std::process::Command;

use hdf5_pure_rust::engine::writer::{AttrSpec, DatasetSpec, DtypeSpec, HdfFileWriter};
use hdf5_pure_rust::format::object_header::{ObjectHeader, MSG_OBJ_REF_COUNT};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;

#[test]
fn fresh_dataset_alias_counts_survive_native_unlink() {
    let directory = tempfile::tempdir().unwrap();
    for width in [4, 8] {
        let path = directory.path().join(format!("dataset-aliases-{width}.h5"));
        let sink = BufWriter::new(fs::File::create(&path).unwrap());
        let mut writer = HdfFileWriter::new(sink);
        writer.set_file_size_widths(width, 8).unwrap();
        writer.begin().unwrap();
        writer.create_root_group().unwrap();
        writer.create_group("/", "group").unwrap();

        let short = writer
            .create_dataset(
                "/",
                &DatasetSpec {
                    name: "short",
                    shape: &[3],
                    max_shape: None,
                    dtype: DtypeSpec::U8,
                    data: &[11, 12, 13],
                },
            )
            .unwrap();
        let payload = vec![37; 48_000];
        let attrs = ["first", "second", "third"].map(|name| AttrSpec {
            name,
            shape: &[48_000],
            dtype: DtypeSpec::U8,
            data: &payload,
        });
        let continued = writer
            .create_dataset_with_attrs(
                "/",
                &DatasetSpec {
                    name: "continued",
                    shape: &[3],
                    max_shape: None,
                    dtype: DtypeSpec::U8,
                    data: &[21, 22, 23],
                },
                &attrs,
            )
            .unwrap();
        let single = writer
            .create_dataset(
                "/",
                &DatasetSpec {
                    name: "single",
                    shape: &[1],
                    max_shape: None,
                    dtype: DtypeSpec::U8,
                    data: &[19],
                },
            )
            .unwrap();
        writer
            .create_hard_link("/", "short_alias", "/short")
            .unwrap();
        writer
            .create_hard_link("/group", "short_alias", "/short_alias")
            .unwrap();
        writer
            .create_hard_link("/", "continued_alias", "/continued")
            .unwrap();
        writer
            .create_hard_link("/group", "continued_alias", "/continued_alias")
            .unwrap();
        writer.finalize().unwrap();
        drop(writer);

        let mut reader = HdfReader::new(BufReader::new(fs::File::open(&path).unwrap()));
        Superblock::read(&mut reader).unwrap();
        for (addr, expected_chunk) in [(short, 0), (continued, 1)] {
            let header = ObjectHeader::read_at(&mut reader, addr).unwrap();
            assert_eq!(header.refcount, 3);
            assert!(header.messages.iter().any(|message| {
                message.msg_type == MSG_OBJ_REF_COUNT && message.chunk_index == expected_chunk
            }));
        }
        let header = ObjectHeader::read_at(&mut reader, single).unwrap();
        assert_eq!(header.refcount, 1);
        assert!(!header
            .messages
            .iter()
            .any(|message| message.msg_type == MSG_OBJ_REF_COUNT));

        let Ok(result) = Command::new("python3")
            .args([
                "-c",
                r#"
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

short, continued, single = map(int, sys.argv[2:])
with h5py.File(sys.argv[1], 'r+') as file:
    for name, addr, values in [('short', short, [11,12,13]), ('continued', continued, [21,22,23])]:
        dataset = file[name]
        assert dataset.id == file[name + '_alias'].id == file['group'][name + '_alias'].id
        info = h5py.h5o.get_info(dataset.id)
        assert (info.addr, info.rc) == (addr, 3)
        assert dataset[:].tolist() == values
        del file['group'][name + '_alias']
    info = h5py.h5o.get_info(file['single'].id)
    assert (info.addr, info.rc) == (single, 1)
with h5py.File(sys.argv[1]) as file:
    for name, values in [('short', [11,12,13]), ('continued', [21,22,23])]:
        dataset = file[name]
        assert dataset.id == file[name + '_alias'].id
        assert name + '_alias' not in file['group']
        assert h5py.h5o.get_info(dataset.id).rc == 2
        assert dataset[:].tolist() == values
    for name in ('first', 'second', 'third'):
        values = file['continued'].attrs[name]
        assert len(values) == 48000 and (values == 37).all()
"#,
            ])
            .arg(&path)
            .args([short, continued, single].map(|addr| addr.to_string()))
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
