use std::io::BufReader;
use std::process::Command;

use hdf5_pure_rust::format::object_header::{
    ObjectHeader, MSG_DATASPACE, MSG_DATATYPE, MSG_FILL_VALUE, MSG_FILTER_PIPELINE,
};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;
use hdf5_pure_rust::File;

#[test]
fn datasets_resolve_native_shared_metadata_from_each_index() {
    let dir = tempfile::tempdir().unwrap();
    let generated = Command::new("python3")
        .args([
            "-c",
            r#"
import ctypes, pathlib, sys
import h5py

lib = ctypes.CDLL(h5py.h5p.__file__)
for name, arguments in [
    ('H5Pset_shared_mesg_nindexes', [ctypes.c_int64, ctypes.c_uint]),
    ('H5Pset_shared_mesg_index', [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]),
    ('H5Pset_shared_mesg_phase_change', [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint]),
]:
    method = getattr(lib, name)
    method.argtypes, method.restype = arguments, ctypes.c_int

directory = pathlib.Path(sys.argv[1])
for width, kind in [(8, 'list'), (4, 'btree')]:
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, width)
    fcpl.set_userblock(512)
    assert lib.H5Pset_shared_mesg_nindexes(fcpl.id, 2) == 0
    assert lib.H5Pset_shared_mesg_index(fcpl.id, 0, (1 << 1) | (1 << 3), 1) == 0
    assert lib.H5Pset_shared_mesg_index(fcpl.id, 1, (1 << 5) | (1 << 11), 1) == 0
    if kind == 'btree':
        assert lib.H5Pset_shared_mesg_phase_change(fcpl.id, 0, 0) == 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    path = directory / (kind + '.h5')
    with h5py.File(h5py.h5f.create(bytes(path), fcpl=fcpl, fapl=fapl)) as f:
        for name in ['first', 'second', 'third']:
            data = f.create_dataset(
                name, shape=(9,), maxshape=(12,), chunks=(4,), dtype='>i2',
                fillvalue=17, compression='gzip', shuffle=True, fletcher32=True,
            )
            data[:4] = [1, 2, 3, 4]
    with h5py.File(path) as f:
        for name in ['first', 'second', 'third']:
            assert f[name][:].tolist() == [1, 2, 3, 4, 17, 17, 17, 17, 17]
"#,
        ])
        .arg(dir.path())
        .output()
        .expect("generate native shared-message files");
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );

    for kind in ["list", "btree"] {
        let path = dir.path().join(format!("{kind}.h5"));
        let file = File::open(&path).unwrap();
        let creation = file.create_plist();
        assert_eq!(creation.shared_mesg_nindexes(), 2);
        for (index, flags) in [(0, (1 << 1) | (1 << 3)), (1, (1 << 5) | (1 << 11))] {
            let config = creation.shared_mesg_index(index).unwrap();
            assert_eq!(config.message_type_flags, flags);
            assert_eq!(config.minimum_message_size, 1);
        }
        if kind == "btree" {
            assert_eq!(creation.shared_mesg_phase_change(), (0, 0));
        }
        let first = file.dataset("first").unwrap();
        assert_eq!(
            first.read::<i16>().unwrap(),
            [1, 2, 3, 4, 17, 17, 17, 17, 17]
        );

        let third = file.dataset("third").unwrap();
        let mut reader = HdfReader::new(BufReader::new(std::fs::File::open(&path).unwrap()));
        Superblock::read(&mut reader).unwrap();
        let header = ObjectHeader::read_at(&mut reader, third.addr()).unwrap();
        for message_type in [
            MSG_DATASPACE,
            MSG_DATATYPE,
            MSG_FILL_VALUE,
            MSG_FILTER_PIPELINE,
        ] {
            let message = header
                .messages
                .iter()
                .find(|message| message.msg_type == message_type)
                .unwrap();
            assert_ne!(message.flags & 0x02, 0);
            assert_eq!(message.data.get(..2), Some(&[3, 1][..]));
        }

        let info = third.info().unwrap();
        assert_eq!(info.dataspace.dims, [9]);
        assert_eq!(info.dataspace.max_dims.as_deref(), Some(&[12][..]));
        assert_eq!(
            third.read_slice::<i32, _>(2..8).unwrap(),
            [3, 4, 17, 17, 17, 17]
        );
        let mut selected = [-1i16; 3];
        third.read_slice_into(7..9, &mut selected[..2]).unwrap();
        assert_eq!(selected, [17, 17, -1]);
        assert_eq!(
            third.read_raw().unwrap(),
            [1i16, 2, 3, 4, 17, 17, 17, 17, 17]
                .into_iter()
                .flat_map(i16::to_be_bytes)
                .collect::<Vec<_>>(),
        );
    }
}
