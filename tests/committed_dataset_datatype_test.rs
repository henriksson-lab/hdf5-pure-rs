use hdf5_pure_rust::format::messages::datatype::{ByteOrder, DatatypeClass};
use hdf5_pure_rust::format::object_header::{ObjectHeader, MSG_DATATYPE};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;
use hdf5_pure_rust::File;
use std::io::BufReader;
use std::process::Command;

#[test]
fn committed_dataset_datatypes_resolve_in_the_source_file() {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new("python3")
        .args([
            "-c",
            r#"import os
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
cases = [("old", 8, 8, False, 0), ("old_narrow", 2, 2, False, 512),
         ("new", 8, 8, True, 0), ("new_narrow", 4, 4, True, 512)]
for name, address_size, length_size, modern, userblock in cases:
    path = root / f"{name}.h5"
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(address_size, length_size)
    if userblock:
        fcpl.set_userblock(userblock)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    if modern:
        fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    fid = h5py.h5f.create(os.fsencode(path), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    with h5py.File(fid) as f:
        be = h5py.h5t.STD_I32BE.copy()
        be.commit(f.id, b"CodeType")
        d = h5py.Dataset(h5py.h5d.create(f.id, b"codes", be, h5py.h5s.create_simple((3,))))
        d[:] = [11, 12, 99]
        f.create_dataset("inline", data=np.array([11, 12, 99], dtype=">i4"))

        h = h5py.h5t.STD_I32BE.copy()
        h.commit(f.id, b"TransientName")
        anon = h5py.Dataset(h5py.h5d.create(f.id, b"unlinked", h, h5py.h5s.create_simple((3,))))
        anon[:] = [11, 12, 99]
        del f["TransientName"]
    with h5py.File(path) as f:
        assert "TransientName" not in f
        for dataset in ("codes", "inline", "unlinked"):
            assert f[dataset].id.get_type().committed() == (dataset != "inline")
            assert f[dataset][:].tolist() == [11, 12, 99]
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py committed dataset fixture failed: {stderr}");
    }

    let raw: Vec<u8> = [11_i32, 12, 99]
        .into_iter()
        .flat_map(i32::to_be_bytes)
        .collect();
    for (name, header_version, userblock) in [
        ("old", 1, 0),
        ("old_narrow", 1, 512),
        ("new", 2, 0),
        ("new_narrow", 2, 512),
    ] {
        let path = dir.path().join(format!("{name}.h5"));
        let file = File::open(&path).unwrap();
        assert_eq!(file.userblock(), userblock);
        let mut reader = HdfReader::new(BufReader::new(std::fs::File::open(path).unwrap()));
        Superblock::read(&mut reader).unwrap();

        for dataset in ["codes", "inline", "unlinked"] {
            let d = file.dataset(dataset).unwrap();
            let info = d.info().unwrap();
            assert_eq!(info.datatype.class, DatatypeClass::FixedPoint);
            assert_eq!(info.datatype.byte_order(), Some(ByteOrder::BigEndian));
            assert_eq!(d.read::<i32>().unwrap(), [11, 12, 99]);
            assert_eq!(d.read_slice::<i32, _>(1..3).unwrap(), [12, 99]);
            assert_eq!(d.read_cell::<i32>(&[2]).unwrap(), 99);
            assert_eq!(d.read_raw().unwrap(), raw);
            let mut out = [0; 12];
            d.read_raw_into(&mut out).unwrap();
            assert_eq!(out.as_slice(), raw.as_slice());

            let header = ObjectHeader::read_at(&mut reader, d.addr()).unwrap();
            assert_eq!(header.version, header_version);
            let message = header
                .messages
                .iter()
                .find(|message| message.msg_type == MSG_DATATYPE)
                .unwrap();
            assert_eq!(message.flags & 0x02 != 0, dataset != "inline");
            if dataset != "inline" {
                assert_eq!(&message.data[..2], &[2, 2]);
            }
        }
    }
}
