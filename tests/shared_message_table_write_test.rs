use std::fs;
use std::io::BufReader;
use std::process::Command;

use hdf5_pure_rust::engine::writer::{
    DatasetSpec, DtypeSpec, HdfFileWriter, SharedMessageIndexConfig,
};
use hdf5_pure_rust::format::object_header::{ObjectHeader, MSG_ATTRIBUTE, MSG_DATATYPE};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;
use hdf5_pure_rust::File;

#[test]
fn native_hdf5_reopens_and_populates_rust_shared_message_tables() {
    let dir = tempfile::tempdir().unwrap();
    let indexes = [
        SharedMessageIndexConfig {
            message_type_flags: (1 << 1) | (1 << 3),
            minimum_message_size: 1,
        },
        SharedMessageIndexConfig {
            message_type_flags: 1 << 12,
            minimum_message_size: 1,
        },
    ];
    for (width, phase, expected_phase) in [
        (8, (50, 40), (50, 40)),
        (4, (0, 1), (0, 0)),
        (2, (0, 0), (0, 0)),
    ] {
        let path = dir.path().join(format!("shared_table_{width}.h5"));
        let mut writer = HdfFileWriter::new(fs::File::create(&path).unwrap());
        writer.set_file_size_widths(width, width).unwrap();
        writer.set_shared_message_info(&indexes, phase).unwrap();
        writer.begin().unwrap();
        writer.create_root_group().unwrap();
        writer
            .create_dataset(
                "/",
                &DatasetSpec {
                    name: "original",
                    shape: &[3],
                    max_shape: None,
                    dtype: DtypeSpec::U8,
                    data: &[1, 2, 3],
                },
            )
            .unwrap();
        writer.finalize().unwrap();
        drop(writer);

        let image = fs::read(&path).unwrap();
        let table = image.windows(4).position(|bytes| bytes == b"SMTB").unwrap();
        let index_len = 14 + 2 * usize::from(width);
        for i in 0..indexes.len() {
            let start = table + 4 + i * index_len;
            let record = &image[start..start + index_len];
            assert_eq!(record[1], u8::from(expected_phase.0 == 0));
            assert_eq!(&record[12..14], &[0, 0]);
            assert!(record[14..].iter().all(|&byte| byte == 0xff));
        }
        let file = File::open(&path).unwrap();
        let creation = file.create_plist();
        assert_eq!(creation.shared_mesg_nindexes(), 2);
        assert_eq!(creation.shared_mesg_phase_change(), expected_phase);
        drop(file);

        let Ok(result) = Command::new("python3")
            .args([
                "-c",
                r#"
import ctypes
import sys
try:
    import h5py
    import numpy as np
    library = ctypes.CDLL(h5py.h5p.__file__)
    read_indexes = library.H5Pget_shared_mesg_nindexes
    read_index = library.H5Pget_shared_mesg_index
    read_phase = library.H5Pget_shared_mesg_phase_change
except (ImportError, OSError, AttributeError):
    sys.exit(77)

uint = ctypes.c_uint
uint_out = ctypes.POINTER(uint)
read_indexes.argtypes, read_indexes.restype = [ctypes.c_int64, uint_out], ctypes.c_int
read_index.argtypes, read_index.restype = [ctypes.c_int64, uint, uint_out, uint_out], ctypes.c_int
read_phase.argtypes, read_phase.restype = [ctypes.c_int64, uint_out, uint_out], ctypes.c_int
width, max_list, min_btree = map(int, sys.argv[2:])
values = np.array([4, 5, 6], dtype='<i4')
with h5py.File(sys.argv[1], 'r' if width == 2 else 'r+') as f:
    fcpl = f.id.get_create_plist()
    assert fcpl.get_sizes() == (width, width)
    count = uint()
    assert read_indexes(fcpl.id, ctypes.byref(count)) == 0 and count.value == 2
    for index, expected in enumerate([(1 << 1) | (1 << 3), 1 << 12]):
        flags, minimum = uint(), uint()
        assert read_index(fcpl.id, index, ctypes.byref(flags), ctypes.byref(minimum)) == 0
        assert (flags.value, minimum.value) == (expected, 1)
    left, right = uint(), uint()
    assert read_phase(fcpl.id, ctypes.byref(left), ctypes.byref(right)) == 0
    assert (left.value, right.value) == (max_list, min_btree)
    assert f['original'][:].tolist() == [1, 2, 3]
    if width == 2:
        # libhdf5 1.14.5 can open an empty two-byte SOHM table but cannot
        # reopen the fractal heap it writes after populating the table.
        sys.exit(0)
    f['original'].attrs['labels'] = values
    for name in ('first', 'repeat'):
        dataset = f.create_dataset(name, data=values, track_order=True)
        dataset.attrs['labels'] = values
with h5py.File(sys.argv[1]) as f:
    for name in ('first', 'repeat'):
        assert f[name][:].tolist() == [4, 5, 6]
    for name in ('original', 'first', 'repeat'):
        assert f[name].attrs['labels'].tolist() == [4, 5, 6]
"#,
            ])
            .arg(&path)
            .arg(width.to_string())
            .arg(expected_phase.0.to_string())
            .arg(expected_phase.1.to_string())
            .output()
        else {
            continue;
        };
        if result.status.code() == Some(77) {
            continue;
        }
        assert!(
            result.status.success(),
            "width {width}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        if width == 2 {
            continue;
        }
        let file = File::open(&path).unwrap();
        for name in ["original", "first", "repeat"] {
            let dataset = file.dataset(name).unwrap();
            let attr = dataset.attr("labels").unwrap();
            assert_eq!(attr.read::<i32>().unwrap(), [4, 5, 6]);
        }
        let repeated = file.dataset("repeat").unwrap();
        let mut reader = HdfReader::new(BufReader::new(fs::File::open(&path).unwrap()));
        Superblock::read(&mut reader).unwrap();
        let header = ObjectHeader::read_at(&mut reader, repeated.addr()).unwrap();
        for msg_type in [MSG_DATATYPE, MSG_ATTRIBUTE] {
            let message = header
                .messages
                .iter()
                .find(|msg| msg.msg_type == msg_type)
                .unwrap();
            assert_ne!(message.flags & 0x02, 0);
            assert_eq!(&message.data[..2], &[3, 1]);
        }
    }
}
