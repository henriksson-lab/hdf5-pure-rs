use std::process::Command;

use hdf5_pure_rust::File;

#[test]
fn vds_converts_string_width_and_padding_like_hdf5() {
    let dir = tempfile::tempdir().unwrap();
    let generated = Command::new("python3")
        .args([
            "-c",
            r#"
import pathlib, sys
import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

root = pathlib.Path(sys.argv[1])
source = root / 'source.h5'
virtual = root / 'virtual.h5'

def dtype(size, padding):
    string = h5t.C_S1.copy()
    string.set_size(size)
    string.set_strpad(padding)
    return string

with h5py.File(source, 'w', libver='latest') as f:
    f['narrow'] = np.array([b'fox', b'a', b'ab'], dtype='S3')
    spaced = dtype(5, h5t.STR_SPACEPAD)
    data = h5d.create(f.id, b'spaced', spaced, h5s.create_simple((3,)))
    raw = np.array([b'ab   ', b'a b  ', b'foxes'], dtype='S5')
    data.write(h5s.ALL, h5s.ALL, raw, mtype=spaced)

with h5py.File(virtual, 'w', libver='latest') as f:
    for name, dataset, width, padding in [
        ('padded', 'narrow', 5, h5t.STR_SPACEPAD),
        ('terminated', 'spaced', 3, h5t.STR_NULLTERM),
        ('same_width', 'spaced', 5, h5t.STR_NULLPAD),
    ]:
        properties = h5p.create(h5p.DATASET_CREATE)
        space = h5s.create_simple((3,))
        properties.set_virtual(space, bytes(source), dataset.encode(), h5s.create_simple((3,)))
        h5d.create(f.id, name.encode(), dtype(width, padding), space, dcpl=properties)

with h5py.File(virtual, 'r') as f:
    for name, width, expected in [
        ('padded', 5, b'fox  a    ab   '),
        ('terminated', 3, b'ab\x00a \x00fo\x00'),
        ('same_width', 5, b'ab\x00\x00\x00a b\x00\x00foxes'),
    ]:
        sample = np.empty(3, dtype=f'S{width}')
        data = f[name].id
        data.read(h5s.ALL, h5s.ALL, sample, mtype=data.get_type())
        assert sample.tobytes() == expected, (name, sample.tobytes())
"#,
        ])
        .arg(dir.path())
        .output()
        .expect("run h5py fixed-string conversion reference");
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );

    let file = File::open(dir.path().join("virtual.h5")).unwrap();
    let padded = file.dataset("padded").unwrap();
    assert_eq!(padded.read_raw().unwrap(), b"fox  a    ab   ");
    assert_eq!(padded.read_strings().unwrap(), ["fox", "a", "ab"]);
    assert_eq!(
        file.dataset("terminated").unwrap().read_raw().unwrap(),
        b"ab\x00a \x00fo\x00"
    );
    assert_eq!(
        file.dataset("same_width").unwrap().read_raw().unwrap(),
        b"ab\x00\x00\x00a b\x00\x00foxes"
    );
}
