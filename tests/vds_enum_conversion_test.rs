use hdf5_pure_rust::{File, Selection, SliceInfo};

#[test]
fn vds_converts_enum_members_by_name_using_full_stored_values() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import ctypes
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
source, target = root / 'source.h5', root / 'target.h5'
bounds = ('v110', 'v110')
t, s, d = h5py.h5t, h5py.h5s, h5py.h5d
codes = {'BLUE': 22, 'GREEN': 513, 'RED': -7}
encoded = h5py.enum_dtype(codes, basetype='>i2')
values = [-7, 513, 22, -7]
identity = [-7, 0x1234, 22, 513]

base = t.STD_U64BE.copy()
base.set_size(10)
base.set_precision(80)
wide_enum = t.enum_create(base)
insert = ctypes.CDLL(t.__file__).H5Tenum_insert
insert.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_void_p]
insert.restype = ctypes.c_int
# Three members share their low 64 bits and differ in the stored upper bits.
wide_values = [bytes.fromhex(value) for value in [
    '00010000000000001234', '00020000000000001234', '00000000000000001234']]
for name, value in zip([b'BLUE', b'GREEN', b'RED'], wide_values):
    assert insert(wide_enum.id, name, ctypes.create_string_buffer(value)) == 0

with h5py.File(source, 'w', libver=bounds) as f:
    f.create_dataset('data', data=np.array(values, dtype=encoded), dtype=encoded)
    same = f.create_dataset('identity', shape=(4,), dtype=encoded)
    same.id.write(s.ALL, s.ALL, np.array(identity, dtype=encoded), mtype=same.id.get_type())
    wide = d.create(f.id, b'wide', wide_enum, s.create_simple((3,)))
    wide.write(s.ALL, s.ALL, np.frombuffer(b''.join(wide_values), dtype='V10').copy(), mtype=wide_enum)

cases = [
    ('changed', 'data', h5py.enum_dtype({'BLUE': 65536, 'GREEN': 4, 'RED': 1000}, basetype='<u4'),
     [1000, 4, 65536, 1000]),
    ('swapped_codes', 'data', h5py.enum_dtype({'BLUE': 513, 'GREEN': -7, 'RED': 22}, basetype='<i2'),
     [22, -7, 513, 22]),
    ('same_codes_le', 'data', h5py.enum_dtype(codes, basetype='<i4'), values),
    ('same_codes_be', 'data', h5py.enum_dtype(codes, basetype='>i4'), values),
    ('identity', 'identity', encoded, identity),
    ('wide', 'wide', h5py.enum_dtype({'BLUE': 2, 'GREEN': 5, 'RED': 9}, basetype='<u2'),
     [2, 5, 9]),
]
with h5py.File(target, 'w', libver=bounds) as f:
    for name, dataset, dtype, expected in cases:
        shape = (len(expected),)
        layout = h5py.VirtualLayout(shape=shape, dtype=dtype)
        layout[:] = h5py.VirtualSource(source, dataset, shape=shape)
        f.create_virtual_dataset(name, layout)

with h5py.File(target, 'r') as f:
    for name, _, dtype, expected in cases:
        dataset = f[name]
        result = np.zeros(dataset.shape, dtype=dtype)
        # A plain numeric memory type can bypass the destination's enum labels.
        dataset.id.read(s.ALL, s.ALL, result, mtype=dataset.id.get_type())
        assert result.tolist() == expected, (name, result.tolist())
        (root / f'{name}.raw').write_bytes(result.tobytes())
"#,
        ])
        .arg(root.path())
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("native VDS enum fixture failed: {stderr}");
    }

    let file = File::open(root.path().join("target.h5")).unwrap();
    for (name, expected) in [
        ("changed", &[1000, 4, 65536, 1000][..]),
        ("swapped_codes", &[22, -7, 513, 22]),
        ("same_codes_le", &[-7, 513, 22, -7]),
        ("same_codes_be", &[-7, 513, 22, -7]),
        ("identity", &[-7, 0x1234, 22, 513]),
        ("wide", &[2, 5, 9]),
    ] {
        let dataset = file.dataset(name).unwrap();
        let native_raw = std::fs::read(root.path().join(format!("{name}.raw"))).unwrap();
        assert_eq!(dataset.read_raw().unwrap(), native_raw, "{name}");
        let mut raw = vec![0x7d; native_raw.len()];
        dataset.read_raw_into(&mut raw).unwrap();
        assert_eq!(raw, native_raw, "{name}");
        assert_eq!(dataset.read::<i32>().unwrap(), expected, "{name}");
        let selection = Selection::Slice(vec![SliceInfo::with_step(1, expected.len() as u64, 2)]);
        assert_eq!(
            dataset.read_slice::<i32, _>(selection).unwrap(),
            expected[1..].iter().step_by(2).copied().collect::<Vec<_>>(),
            "{name}"
        );
    }
}
