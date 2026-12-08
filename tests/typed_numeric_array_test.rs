use hdf5_pure_rust::{Error, File, H5Type};

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Ints([[i16; 2]; 2]);

unsafe impl H5Type for Ints {
    fn type_size() -> usize {
        std::mem::size_of::<Self>()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Floats([f32; 2]);

unsafe impl H5Type for Floats {
    fn type_size() -> usize {
        std::mem::size_of::<Self>()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct ValidatedInts(Ints);

unsafe impl H5Type for ValidatedInts {
    fn type_size() -> usize {
        std::mem::size_of::<Self>()
    }

    fn requires_validation() -> bool {
        true
    }

    fn validate_bytes(bytes: &[u8]) -> hdf5_pure_rust::Result<()> {
        Ints::validate_bytes(bytes)?;
        if bytes[..2] == 20i16.to_ne_bytes() {
            return Err(Error::InvalidFormat("unexpected first array value".into()));
        }
        Ok(())
    }
}

#[test]
fn typed_numeric_arrays_use_native_base_representation() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("arrays.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys

import h5py
import numpy as np

path = sys.argv[1]
t, s, d = h5py.h5t, h5py.h5s, h5py.h5d
dtype = np.dtype([("id", "<i4"), ("integers", ("<i2", (2, 2))), ("floats", ("<f4", (2,)))])
data = np.zeros(2, dtype=dtype)
data["id"] = [10, 20]
data["integers"] = [[[7, -11], [121, -131]], [[20, -19], [301, -401]]]
data["floats"] = [[1.5, -2.25], [0.125, -6.5]]

packed = t.STD_I16BE.copy()
packed.set_precision(10)
packed.set_offset(3)
custom = t.IEEE_F32BE.copy()
custom.set_ebias(126)
int_disk, int_mem = t.array_create(packed, (2, 2)), t.array_create(t.STD_I16LE, (2, 2))
float_disk = t.array_create(t.IEEE_F32BE, (2,))
float_mem = t.array_create(t.IEEE_F32LE, (2,))
nested_disk = t.array_create(t.array_create(packed, (2,)), (2,))
nested_mem = t.array_create(t.array_create(t.STD_I16LE, (2,)), (2,))
compound = t.create(t.COMPOUND, dtype.itemsize)
compound.insert(b"id", dtype.fields["id"][1], t.STD_I32LE)
compound.insert(b"integers", dtype.fields["integers"][1], int_disk)
compound.insert(b"floats", dtype.fields["floats"][1], t.array_create(custom, (2,)))

def create(f, name, disk, mem, shape, contents):
    ds = d.create(f.id, name, disk, s.create_simple(shape))
    ds.write(s.ALL, s.ALL, contents.copy(), mtype=mem)

with h5py.File(path, "w", libver=("v110", "v110")) as f:
    create(f, b"compound", compound, t.py_create(dtype), (2,), data)
    create(f, b"whole", int_disk, int_mem, (2,), data["integers"])
    create(f, b"scalar", int_disk, int_mem, (), data["integers"][0])
    create(f, b"nested", nested_disk, nested_mem, (2,), data["integers"])
    create(f, b"standard_floats", float_disk, float_mem, (2,), data["floats"])

with h5py.File(path, "r") as f:
    for name, mem, expected in [
        ("compound", t.py_create(dtype), data), ("whole", int_mem, data["integers"]),
        ("nested", nested_mem, data["integers"]), ("scalar", int_mem, data["integers"][0]),
        ("standard_floats", float_mem, data["floats"]),
    ]:
        observed = np.zeros_like(expected)
        f[name].id.read(s.ALL, s.ALL, observed, mtype=mem)
        np.testing.assert_array_equal(observed, expected)
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("native numeric array fixture failed: {stderr}");
    }

    let ints = [
        Ints([[7, -11], [121, -131]]),
        Ints([[20, -19], [301, -401]]),
    ];
    let floats = [Floats([1.5, -2.25]), Floats([0.125, -6.5])];
    let file = File::open(path).unwrap();
    let compound = file.dataset("compound").unwrap();
    assert_eq!(compound.read_field::<Ints>("integers").unwrap(), ints);
    assert_eq!(compound.read_field::<Floats>("floats").unwrap(), floats);
    assert_eq!(compound.read_field::<i32>("id").unwrap(), [10, 20]);
    let raw = compound.read_field_raw("integers").unwrap();
    assert_eq!(raw[0][..2], 56i16.to_be_bytes());
    assert_eq!(
        compound.read_field::<u64>("integers").unwrap(),
        raw.iter()
            .map(|bytes| u64::from_ne_bytes(bytes.as_slice().try_into().unwrap()))
            .collect::<Vec<_>>()
    );

    let whole = file.dataset("whole").unwrap();
    assert_eq!(whole.read::<Ints>().unwrap(), ints);
    assert_eq!(whole.read_slice::<Ints, _>(1..2).unwrap(), [ints[1]]);
    let combined_raw = whole.read_raw().unwrap();
    assert_eq!(combined_raw, raw.concat());
    assert_eq!(
        whole.read::<u64>().unwrap(),
        combined_raw
            .chunks_exact(8)
            .map(|bytes| u64::from_ne_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("nested").unwrap().read::<Ints>().unwrap(),
        ints
    );
    assert_eq!(
        file.dataset("standard_floats")
            .unwrap()
            .read::<Floats>()
            .unwrap(),
        floats
    );
    let scalar = file.dataset("scalar").unwrap();
    assert_eq!(scalar.read_scalar::<Ints>().unwrap(), ints[0]);
    let mut into = ints[1];
    scalar.read_scalar_into(&mut into).unwrap();
    assert_eq!(into, ints[0]);

    let original = [ValidatedInts(Ints([[99; 2]; 2])); 2];
    let mut out = original;
    assert!(
        matches!(whole.read_into(&mut out), Err(Error::InvalidFormat(message))
        if message == "unexpected first array value")
    );
    assert_eq!(out, original);
    assert!(whole.read_slice_into(0..2, &mut out).is_err());
    assert_eq!(out, original);
    assert!(compound.read_field_into("integers", &mut out).is_err());
    assert_eq!(out, original);
}
