use std::process::Command;

use hdf5_pure_rust::{File, H5Value};

#[test]
fn read_reference_space_padded_strings_without_losing_content() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_string_padding.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys
import h5py
import numpy as np

def string(width, padding):
    dtype = h5py.h5t.C_S1.copy()
    dtype.set_size(width)
    dtype.set_cset(h5py.h5t.CSET_UTF8)
    dtype.set_strpad(padding)
    return dtype

def nested(string_dtype):
    width = string_dtype.get_size()
    inner = h5py.h5t.create(h5py.h5t.COMPOUND, width)
    inner.insert(b'value', 0, string_dtype)
    outer = h5py.h5t.create(h5py.h5t.COMPOUND, width)
    outer.insert(b'wrapped', 0, inner)
    return outer

stored = string(8, h5py.h5t.STR_SPACEPAD)
memory = string(10, h5py.h5t.STR_SPACEPAD)
raw = np.array([b'a\t      ', b'b\xc2\xa0     ', b'ab\x00cd   ', b'        ',
                b'a\0  \0   ', 'é猫'.encode() + b'\0  ', 'é猫猫'.encode()], dtype='S8')
space = h5py.h5s.create_simple(raw.shape)
expected = [b'a\t', b'b\xc2\xa0', b'ab\x00cd', b'', b'a\0  \0',
            'é猫'.encode() + b'\0', 'é猫猫'.encode()]
expected_memory = b''.join(value.ljust(10, b' ') for value in expected)

with h5py.File(sys.argv[1], 'w', libver=('earliest', 'v108')) as f:
    dataset = h5py.h5d.create(f.id, b'fixed', stored, space)
    dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, raw, mtype=stored)
    attr = h5py.h5a.create(f.id, b'text', stored, space)
    attr.write(raw, mtype=stored)
    decoded = np.zeros(raw.shape, dtype='S10')
    dataset.read(h5py.h5s.ALL, h5py.h5s.ALL, decoded, mtype=memory)
    assert decoded.tobytes() == expected_memory
    decoded.fill(b'')
    attr.read(decoded, mtype=memory)
    assert decoded.tobytes() == expected_memory

    odd_stored = string(7, h5py.h5t.STR_SPACEPAD)
    odd_memory = string(7, h5py.h5t.STR_NULLPAD)
    odd = h5py.h5a.create(f.id, b'odd_width', odd_stored, h5py.h5s.create(h5py.h5s.SCALAR))
    odd.write(np.array(b'odd\t   ', dtype='S7'), mtype=odd_stored)
    decoded_odd = np.zeros((), dtype='S7')
    odd.read(decoded_odd, mtype=odd_memory)
    assert decoded_odd.tolist() == b'odd\t'

    compound_stored = nested(stored)
    compound_memory = nested(memory)
    compound = h5py.h5d.create(f.id, b'compound', compound_stored, space)
    compound_values = np.zeros(raw.shape, dtype=[('wrapped', [('value', 'S8')])])
    compound_values['wrapped']['value'] = raw
    compound.write(h5py.h5s.ALL, h5py.h5s.ALL, compound_values, mtype=compound_stored)
    decoded = np.zeros(raw.shape, dtype=[('wrapped', [('value', 'S10')])])
    compound.read(h5py.h5s.ALL, h5py.h5s.ALL, decoded, mtype=compound_memory)
    assert decoded['wrapped']['value'].tobytes() == expected_memory
"#,
        )
        .arg(&path)
        .output();
    let Ok(output) = output else {
        return;
    };
    assert!(
        output.status.success(),
        "could not produce reference fixed-length strings: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let f = File::open(&path).unwrap();
    let expected = ["a\t", "b\u{a0}", "ab\0cd", "", "a\0  \0", "é猫\0", "é猫猫"];
    let dataset = f.dataset("fixed").unwrap();
    assert_eq!(dataset.read_strings().unwrap(), expected);
    assert_eq!(dataset.read_string().unwrap(), expected[0]);
    let raw = dataset.read_raw().unwrap();
    assert_eq!(&raw[32..40], b"a\0  \0   ");
    assert_eq!(&raw[40..48], "é猫\0  ".as_bytes());
    let attr = f.attr("text").unwrap();
    assert_eq!(attr.read_strings().unwrap(), expected);
    assert_eq!(attr.read_string_cow().unwrap(), expected[0]);
    let odd = f.attr("odd_width").unwrap();
    // Exactly nelem * size; the v1 message's 8-byte padding is dropped.
    assert_eq!(odd.raw_data().len(), 7);
    assert_eq!(odd.read_string_cow().unwrap(), "odd\t");
    assert_eq!(odd.read_strings().unwrap(), ["odd\t"]);

    let values = f
        .dataset("compound")
        .unwrap()
        .read_field_values("wrapped")
        .unwrap();
    assert_eq!(
        values,
        expected.map(|value| {
            H5Value::Compound(vec![(
                "value".to_owned(),
                H5Value::String(value.to_owned()),
            )])
        })
    );
}
