use std::fs;
use std::io::BufReader;
use std::process::Command;

use hdf5_pure_rust::format::object_header::{ObjectHeader, MSG_ATTRIBUTE};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;
use hdf5_pure_rust::{Attribute, Error, File, MutableFile};

fn check_values(attr: &Attribute) {
    let expected = match attr.name() {
        "labels" => [11, 12, 99],
        "second" => [-10, 5, 6],
        "unique" => [3, 5, 7],
        name => panic!("unexpected attribute {name}"),
    };
    assert_eq!(attr.shape(), [3]);
    assert_eq!(attr.read::<i32>().unwrap(), expected);
    let mut raw = vec![0; attr.msg.data.len()];
    attr.read_raw_into(&mut raw).unwrap();
    assert_eq!(
        raw,
        expected
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
fn attributes_use_native_shared_message_heap_for_all_read_paths() {
    let dir = tempfile::tempdir().unwrap();
    let Ok(result) = Command::new("python3")
        .args([
            "-c",
            r#"
import ctypes
import pathlib
import sys

try:
    import h5py
    import numpy as np
    lib = ctypes.CDLL(h5py.h5p.__file__)
    for name, signature in [
        ('H5Pset_shared_mesg_nindexes', [ctypes.c_int64, ctypes.c_uint]),
        ('H5Pset_shared_mesg_index', [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]),
        ('H5Pset_shared_mesg_phase_change', [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint]),
    ]:
        function = getattr(lib, name)
        function.argtypes, function.restype = signature, ctypes.c_int
except (ImportError, OSError, AttributeError):
    sys.exit(77)

root = pathlib.Path(sys.argv[1])
for kind, width, mask in [('attr', 8, 1 << 12), ('embedded', 8, (1 << 1) | (1 << 3)),
                          ('combined', 4, (1 << 1) | (1 << 3) | (1 << 12))]:
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, width)
    assert lib.H5Pset_shared_mesg_nindexes(fcpl.id, 1) == 0
    assert lib.H5Pset_shared_mesg_index(fcpl.id, 0, mask, 1) == 0
    if kind == 'combined':
        assert lib.H5Pset_shared_mesg_phase_change(fcpl.id, 0, 0) == 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
    gcpl.set_attr_phase_change(0, 0)
    gcpl.set_attr_creation_order(h5py.h5p.CRT_ORDER_TRACKED)
    path = root / (kind + '.h5')

    def populate(obj):
        obj.attrs['labels'] = np.array([11, 12, 99], dtype='<i4')
        obj.attrs['second'] = np.array([-10, 5, 6], dtype='<i4')

    with h5py.File(h5py.h5f.create(bytes(path), fcpl=fcpl, fapl=fapl)) as f:
        populate(f)
        for name in ('first', 'repeat'):
            populate(f.create_dataset(name, data=np.arange(3, dtype='<i4'), track_order=True))
        f['first'].attrs['unique'] = np.array([3, 5, 7], dtype='<i4')
        group = h5py.Group(h5py.h5g.create(f.id, b'dense', gcpl=gcpl))
        populate(group)
        assert h5py.h5o.get_info(group.id).meta_size.attr.heap_size > 0
    with h5py.File(path) as f:
        assert f['first'].attrs['unique'].tolist() == [3, 5, 7]
        for obj in (f, f['first'], f['repeat'], f['dense']):
            assert obj.attrs['labels'].tolist() == [11, 12, 99]
            assert obj.attrs['second'].tolist() == [-10, 5, 6]
"#,
        ])
        .arg(dir.path())
        .output()
    else {
        return;
    };
    if result.status.code() == Some(77) {
        return;
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    for kind in ["attr", "embedded", "combined"] {
        let path = dir.path().join(format!("{kind}.h5"));
        let file = File::open(&path).unwrap();
        let mut names = file.attr_names().unwrap();
        names.sort();
        assert_eq!(names, ["labels", "second"], "{kind}");
        check_values(&file.attr("labels").unwrap());
        file.visit_attrs(|attr| {
            assert!(file.attr_exists(attr.name())?);
            check_values(attr);
            Ok(())
        })
        .unwrap();
        for name in ["first", "repeat"] {
            let dataset = file.dataset(name).unwrap();
            let attrs = dataset.attrs_by_creation_order().unwrap();
            assert_eq!(attrs.len(), if name == "first" { 3 } else { 2 });
            assert_eq!(attrs[0].name(), "labels");
            assert_eq!(attrs[1].name(), "second");
            for attr in &attrs {
                check_values(attr);
            }
            let mut visits = 0;
            dataset
                .visit_attr_names(|name| {
                    check_values(&dataset.attr(name)?);
                    visits += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(visits, attrs.len());
        }

        let dense = file.group("dense").unwrap();
        check_values(&dense.attr("labels").unwrap());
        let attrs = dense.attrs_by_creation_order().unwrap();
        assert_eq!(attrs.len(), 2);
        assert_eq!(attrs[0].name(), "labels");
        assert_eq!(attrs[1].name(), "second");
        let mut visits = 0;
        dense
            .visit_attrs(|attr| {
                assert!(dense.attr_exists(attr.name())?);
                check_values(attr);
                visits += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(visits, 2);

        let dataset = file.dataset("repeat").unwrap();
        let mut reader = HdfReader::new(BufReader::new(fs::File::open(&path).unwrap()));
        Superblock::read(&mut reader).unwrap();
        let raw_header = ObjectHeader::read_at(&mut reader, dataset.addr()).unwrap();
        let attr = raw_header
            .messages
            .iter()
            .find(|msg| msg.msg_type == MSG_ATTRIBUTE)
            .unwrap();
        if kind == "embedded" {
            assert_eq!(attr.flags & 0x02, 0);
            assert_eq!(attr.data[1] & 0x03, 0x03);
        } else {
            assert_ne!(attr.flags & 0x02, 0);
            assert_eq!(&attr.data[..2], &[3, 1]);
        }
        // Open datasets keep the file open (read-only); libhdf5 refuses a
        // read-write open of a file that is open read-only.
        drop((dataset, dense, attrs, file));
        let before = fs::read(&path).unwrap();
        let mut mutable = MutableFile::open_rw(&path).unwrap();
        let rename = mutable.rename_dataset_attr("repeat", "labels", "renamd");
        assert!(matches!(rename, Err(Error::Unsupported(_))), "{rename:?}");
        let delete = mutable.delete_group_attr("/dense", "labels");
        assert!(matches!(delete, Err(Error::Unsupported(_))), "{delete:?}");
        assert_eq!(fs::read(&path).unwrap(), before);
    }
}
