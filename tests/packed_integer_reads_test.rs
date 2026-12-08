use std::process::Command;

use hdf5_pure_rust::{File, HyperslabDim, Selection};

#[test]
fn read_reference_packed_integers_through_scalar_and_selection_apis() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("packed_integer_reads.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys
import h5py
import numpy as np

packed = h5py.h5t.STD_I16BE.copy()
packed.set_precision(10)
packed.set_offset(3)
packed.set_pad(h5py.h5t.PAD_ONE, h5py.h5t.PAD_ONE)
scalar = h5py.h5s.create(h5py.h5s.SCALAR)

with h5py.File(sys.argv[1], 'w', libver=('earliest', 'v108')) as f:
    attr = h5py.h5a.create(f.id, b'packed_scalar', packed, scalar)
    attr.write(np.array(-7, dtype=np.int16), mtype=h5py.h5t.NATIVE_INT16)
    as_float = np.zeros((), dtype=np.float64)
    attr.read(as_float, mtype=h5py.h5t.NATIVE_DOUBLE)
    assert as_float == -7.0
    f.attrs.create('big_endian_float', -12.5, dtype='>f8')

    boolean = h5py.h5t.enum_create(packed)
    boolean.enum_insert(b'FALSE', 0)
    boolean.enum_insert(b'TRUE', 1)
    for name, value in [(b'packed_false', False), (b'packed_true', True)]:
        attr = h5py.h5a.create(f.id, name, boolean, scalar)
        attr.write(np.array(value, dtype=np.bool_))

    attr = h5py.h5a.create(f.id, b'packed_array', packed, h5py.h5s.create_simple((3,)))
    attr.write(np.array([-16, 0, 19], dtype=np.int16), mtype=h5py.h5t.NATIVE_INT16)
    scalar_dataset = h5py.Dataset(h5py.h5d.create(f.id, b'scalar', packed, scalar))
    scalar_dataset[()] = -127
    contiguous = h5py.Dataset(h5py.h5d.create(f.id, b'contiguous', packed,
                                              h5py.h5s.create_simple((5,))))
    contiguous[:] = np.array([-20, -2, 0, 17, 100], dtype=np.int16)

    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((2, 3))
    dcpl.set_deflate(3)
    chunked = h5py.Dataset(h5py.h5d.create(f.id, b'chunked', packed,
                                          h5py.h5s.create_simple((3, 4)), dcpl=dcpl))
    chunked[:] = np.arange(-6, 6, dtype=np.int16).reshape(3, 4)

with h5py.File(sys.argv[1]) as f:
    assert f.attrs['packed_scalar'] == -7
    assert f.attrs['big_endian_float'] == -12.5
    assert f.attrs['packed_array'].tolist() == [-16, 0, 19]
    assert not f.attrs['packed_false'] and f.attrs['packed_true']
    assert f['scalar'][()] == -127
    assert f['contiguous'][1:4].tolist() == [-2, 0, 17]
    assert f['chunked'][1:, 1:].ravel().tolist() == [-1, 0, 1, 3, 4, 5]
"#,
        )
        .arg(&path)
        .output();
    let Ok(output) = output else {
        return;
    };
    assert!(
        output.status.success(),
        "could not produce reference packed integers: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    let attr = file.attr("packed_scalar").unwrap();
    assert_eq!(attr.raw_data().len(), 8);
    assert_eq!(attr.read_scalar::<i16>().unwrap(), -7);
    assert_eq!(attr.read_scalar_i64(), Some(-7));
    assert_eq!(attr.read_scalar_f64(), Some(-7.0));
    assert_eq!(
        file.attr("big_endian_float").unwrap().read_scalar_f64(),
        Some(-12.5)
    );
    let mut attr_values = [0i16; 3];
    let packed_array = file.attr("packed_array").unwrap();
    packed_array.read_into(&mut attr_values).unwrap();
    assert_eq!(attr_values, [-16, 0, 19]);
    assert_eq!(packed_array.read::<i16>().unwrap(), attr_values);
    let packed_false = file.attr("packed_false").unwrap();
    assert_ne!(packed_false.dtype().enum_valueof("FALSE").unwrap(), Some(0));
    assert!(!packed_false.read_scalar_bool().unwrap());
    assert!(file
        .attr("packed_true")
        .unwrap()
        .read_scalar_bool()
        .unwrap());

    let scalar = file.dataset("scalar").unwrap();
    assert_eq!(scalar.read_scalar::<i16>().unwrap(), -127);
    let mut scalar_value = 0i64;
    scalar.read_scalar_into(&mut scalar_value).unwrap();
    assert_eq!(scalar_value, -127);

    let contiguous = file.dataset("contiguous").unwrap();
    assert_eq!(contiguous.read_slice::<i16, _>(1..4).unwrap(), [-2, 0, 17]);
    let mut range = [0i32; 3];
    contiguous.read_slice_into(1..4, &mut range).unwrap();
    assert_eq!(range, [-2, 0, 17]);

    let chunked = file.dataset("chunked").unwrap();
    let selection = Selection::Hyperslab(vec![
        HyperslabDim {
            start: 1,
            stride: 1,
            count: 2,
            block: 1,
        },
        HyperslabDim {
            start: 1,
            stride: 1,
            count: 3,
            block: 1,
        },
    ]);
    let expected = [-1, 0, 1, 3, 4, 5];
    assert_eq!(
        chunked.read_slice::<i16, _>(selection.clone()).unwrap(),
        expected
    );
    let mut slab = [0i16; 6];
    chunked.read_slice_into(selection, &mut slab).unwrap();
    assert_eq!(slab, expected);
}
