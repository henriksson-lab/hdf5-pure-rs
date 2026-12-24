//! Engine object-header codecs (`engine::object_api`) checked against
//! libhdf5's H5O decoders (audit 4, finding 11). Message bodies marked
//! "libhdf5" were written by libhdf5 / h5py.

use hdf5_pure_rust::engine::object_api::*;
use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

const INT32: [u8; 12] = [0x10, 8, 0, 0, 4, 0, 0, 0, 0, 0, 32, 0];

#[test]
fn dtype_decoder_accepts_new_style_references() {
    // libhdf5 H5Tencode(H5T_STD_REF): rtype H5R_OBJECT2, encode version 1.
    let m = H5O__dtype_decode_helper(&[0x47, 0x12, 0, 0, 0x40, 0, 0, 0]).unwrap();
    assert_eq!(m.size, 64);
    // Encode version 2 doesn't match H5R_ENCODE_VERSION.
    assert!(H5O__dtype_decode_helper(&[0x47, 0x22, 0, 0, 0x40, 0, 0, 0]).is_err());
    // H5R_MAXTYPE and above.
    assert!(H5O__dtype_decode_helper(&[0x47, 0x15, 0, 0, 0x40, 0, 0, 0]).is_err());
}

#[test]
fn dtype_decoder_rejects_what_h5tdecode_rejects() {
    let cases: &[(&str, Vec<u8>)] = &[
        (
            "compound with no member bytes",
            vec![0x36, 3, 0, 0, 8, 0, 0, 0],
        ),
        (
            "member outside the compound",
            [&[0x36, 1, 0, 0, 2, 0, 0, 0, b'a', 0, 0][..], &INT32[..]].concat(),
        ),
        (
            "duplicate member names",
            [
                &[0x36, 2, 0, 0, 8, 0, 0, 0, b'a', 0, 0][..],
                &INT32[..],
                &[b'a', 0, 4][..],
                &INT32[..],
            ]
            .concat(),
        ),
        ("enum without base", vec![0x38, 2, 0, 0, 4, 0, 0, 0]),
        ("vlen without base", vec![0x19, 0, 0, 0, 16, 0, 0, 0]),
        (
            "exponent/mantissa overlap",
            vec![
                0x11, 0x20, 31, 0, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 31, 127, 0, 0, 0,
            ],
        ),
        (
            "sign inside exponent",
            vec![
                0x11, 0x20, 25, 0, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0,
            ],
        ),
    ];
    for (name, bytes) in cases {
        assert!(H5O__dtype_decode_helper(bytes).is_err(), "{name} accepted");
    }
    // A good float and a good compound still decode.
    H5O__dtype_decode_helper(&[
        0x11, 0x20, 31, 0, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0,
    ])
    .unwrap();
    H5O__dtype_decode_helper(&[&[0x36, 1, 0, 0, 4, 0, 0, 0, b'a', 0, 0][..], &INT32[..]].concat())
        .unwrap();
}

#[test]
fn dtype_decoder_ignores_trailing_padding() {
    let mut bytes = INT32.to_vec();
    bytes.extend_from_slice(&[0; 4]);
    let m = H5O__dtype_decode_helper(&bytes).unwrap();
    assert_eq!(m.properties.len(), 4);
    assert_eq!(H5O__dtype_size(&m).unwrap(), 12);
}

#[test]
fn dtype_decoder_limits_nesting_depth() {
    for depth in [10usize, 1000, 20000] {
        let mut vlen = INT32.to_vec();
        let mut compound = INT32.to_vec();
        for _ in 0..depth {
            vlen = [&[0x39, 0, 0, 0, 16, 0, 0, 0][..], &vlen[..]].concat();
            compound = [&[0x36, 1, 0, 0, 4, 0, 0, 0, b'a', 0, 0][..], &compound[..]].concat();
        }
        let ok = depth <= 64;
        assert_eq!(H5O__dtype_decode_helper(&vlen).is_ok(), ok, "vlen {depth}");
        assert_eq!(
            H5O__dtype_decode_helper(&compound).is_ok(),
            ok,
            "compound {depth}"
        );
    }
}

#[test]
fn refcount_message_has_a_version_byte() {
    // libhdf5 H5Orefcount.c: version 0 + u32.
    assert_eq!(H5O__refcount_decode(&[0, 3, 0, 0, 0]).unwrap(), 3);
    assert!(H5O__refcount_decode(&[7, 1, 0, 0, 0]).is_err());
    let mut out = Vec::new();
    H5O__refcount_encode_into(3, &mut out);
    assert_eq!(out, [0, 3, 0, 0, 0]);
    assert_eq!(H5O__refcount_size(3), 5);
}

#[test]
fn v4_layout_encoder_keeps_chunk_index_parameters() {
    // libhdf5 1.14.5 (h5py, libver=latest).
    for h in [
        "04020002010504030affffffffffffffff",
        "0402000201050404200404100affffffffffffffff",
        "040200030102020405000800006428ffffffffffffffff",
    ] {
        let original = hex(h);
        let mut layout = H5O__layout_decode(&original).unwrap();
        layout.raw.clear();
        assert_eq!(H5O__layout_encode(&layout).unwrap(), original, "{h}");
    }
    // Without parameters the encoder uses libhdf5's defaults.
    let mut layout = H5O__layout_decode(&hex("04020002010504030affffffffffffffff")).unwrap();
    layout.raw.clear();
    layout.chunk_index_params = None;
    let encoded = H5O__layout_encode(&layout).unwrap();
    assert_eq!(encoded, hex("04020002010504030affffffffffffffff"));
    assert_eq!(
        ChunkIndexCreateParams::libhdf5_default(ChunkIndexType::BTreeV2),
        Some(ChunkIndexCreateParams::BTreeV2 {
            node_size: 2048,
            split_percent: 100,
            merge_percent: 40,
        })
    );
}

#[test]
fn attribute_decoder_honours_the_shared_datatype_flag() {
    // h5py/libhdf5 1.14.5 attributes with a committed datatype (flags 0x01).
    for h in [
        "020104000a0008006161710002022003000000000000010000000000000007000000",
        "030104000a00040000616171000202c3000000000000000200000007000000",
    ] {
        let bytes = hex(h);
        assert!(matches!(
            H5O__attr_decode_with_size(&bytes, 8),
            Err(hdf5_pure_rust::Error::Unsupported(_))
        ));
        let attr = H5O__attr_decode_with_resolver(&bytes, 8, |msg_type, _| {
            assert_eq!(msg_type, 3);
            Ok(INT32.to_vec())
        })
        .unwrap();
        assert_eq!(attr.message.name, "aaq");
    }
}

#[test]
fn filter_pipeline_accepts_libhdf5s_client_data_counts() {
    // v2 pipeline, one filter (id 32000 needs a name), 1100 client values.
    let mut bytes = vec![2u8, 1];
    bytes.extend_from_slice(&32000u16.to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes()); // name length
    bytes.extend_from_slice(&0u16.to_le_bytes()); // flags
    bytes.extend_from_slice(&1100u16.to_le_bytes());
    bytes.extend_from_slice(b"abc\0");
    for value in 0..1100u32 {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let pipeline = H5O__pline_decode(&bytes).unwrap();
    assert_eq!(pipeline.filters[0].client_data.len(), 1100);
}
