//! Writer and filter behaviour checked against libhdf5. The scale-offset
//! fixtures were written by libhdf5 2.4.0; the expected values are what its
//! h5dump prints (libhdf5 1.14.5 cannot read these full-precision chunks).

use hdf5_pure_rust::engine::writer::{CompoundFieldSpec, DtypeSpec};
use hdf5_pure_rust::{File, WritableFile};

#[test]
fn full_precision_scaleoffset_reads_eight_byte_big_endian_values() {
    let file = File::open("tests/data/hdf5_ref/audit3_scaleoffset_be.h5").unwrap();
    let values = file
        .dataset("so_i64be_full")
        .unwrap()
        .read::<i64>()
        .unwrap();
    let expected: Vec<i64> = (0..25)
        .map(|i| {
            if i % 2 == 0 {
                i64::MIN + 256 + i
            } else {
                i64::MAX - 256 - (i - 1)
            }
        })
        .collect();
    assert_eq!(values, expected);

    let file = File::open("tests/data/hdf5_ref/audit3_scaleoffset_be2.h5").unwrap();
    let values = file
        .dataset("so_f64be_full")
        .unwrap()
        .read::<f64>()
        .unwrap();
    for (i, value) in values.into_iter().enumerate() {
        let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
        let expected = sign * (i as f64 + 1.0) * 4e298;
        assert!(
            ((value - expected) / expected).abs() < 1e-14,
            "{i}: {value} != {expected}"
        );
    }
}

#[test]
fn opaque_members_inside_compounds_and_arrays_are_written() {
    let dir = tempfile::tempdir().unwrap();
    for tag in ["tg", "t", "tag4567", "tag45678", "tagtagtag"] {
        let path = dir.path().join("opaque.h5");
        let compound = DtypeSpec::Compound {
            size: 12,
            fields: vec![
                CompoundFieldSpec {
                    name: "abc".into(),
                    offset: 0,
                    dtype: DtypeSpec::Opaque {
                        size: 4,
                        tag: tag.into(),
                    },
                },
                CompoundFieldSpec {
                    name: "after".into(),
                    offset: 4,
                    dtype: DtypeSpec::I64,
                },
            ],
        };
        let array = DtypeSpec::Array {
            dims: vec![2],
            base: Box::new(DtypeSpec::Opaque {
                size: 3,
                tag: tag.into(),
            }),
        };
        {
            let mut file = WritableFile::create(&path).unwrap();
            file.new_dataset_builder("c")
                .write_raw_with_dtype(compound, &[1u8; 12])
                .unwrap();
            file.new_dataset_builder("a")
                .write_raw_with_dtype(array, &[2u8; 6])
                .unwrap();
            file.close().unwrap();
        }
        let file = File::open(&path).unwrap();
        assert_eq!(file.dataset("c").unwrap().read_raw().unwrap(), [1u8; 12]);
        assert_eq!(file.dataset("a").unwrap().read_raw().unwrap(), [2u8; 6]);
    }
}

#[test]
fn a_large_maximum_extent_does_not_cost_memory_per_possible_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bigmax.h5");
    let values: Vec<f32> = (0..1000).map(|i| i as f32).collect();
    {
        let mut file = WritableFile::create(&path).unwrap();
        file.new_dataset_builder("d")
            .shape(&[1000])
            .chunk(&[100])
            .max_shape(&[100_000_000])
            .write(&values)
            .unwrap();
        // A fixed array too large to exist is an error, not a hang or abort.
        assert!(file
            .new_dataset_builder("huge")
            .shape(&[4])
            .chunk(&[1])
            .max_shape(&[u64::MAX / 2])
            .write(&[1u8, 2, 3, 4])
            .is_err());
        file.close().unwrap();
    }
    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("d").unwrap().read::<f32>().unwrap(), values);
}
