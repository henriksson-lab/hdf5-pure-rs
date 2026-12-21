//! Regression tests for defects found in the post-sync audit (UB, panics,
//! hangs and wrong results reachable from files or the public API).

use hdf5_pure_rust::WritableFile;

/// An external link that points back at itself must fail with an error, not
/// recurse until the stack overflows.
#[test]
fn external_link_cycle_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.h5");
    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.link_external("loop", "loop.h5", "/loop").unwrap();
        wf.close().unwrap();
    }
    let file = hdf5_pure_rust::File::open(&path).unwrap();
    let Err(err) = file.dataset("/loop") else {
        panic!("cyclic external link should fail");
    };
    assert!(
        err.to_string().contains("limit exceeded"),
        "unexpected error: {err}"
    );
}

use hdf5_pure_rust::engine::writer::DtypeSpec;
use hdf5_pure_rust::{DeriveH5Type, File, Selection, SliceInfo};

/// A rank-0 point selection with a huge count passed the length check and
/// then reserved memory for every point.
#[test]
fn point_selection_deserialize_rejects_rank_zero_count() {
    let mut bytes = vec![2u8];
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&(1u64 << 40).to_le_bytes());
    assert!(Selection::select_deserialize(&bytes).is_err());
}

/// Projection onto a dimension the selection's points lack is an error, not
/// an index-out-of-bounds panic.
#[test]
fn selection_projection_with_short_points_is_an_error() {
    assert!(Selection::Slice(vec![SliceInfo::new(0, 2)])
        .project(&[2, 3], &[1])
        .is_err());
    assert!(Selection::Points(vec![vec![1]])
        .select_num_elem_non_unlim(&[2, 3], &[2, 3])
        .is_err());
}

#[test]
fn zero_length_fixed_strings_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut wf = WritableFile::create(dir.path().join("s.h5")).unwrap();
    assert!(wf.add_fixed_ascii_attr("a", "", 0).is_err());
    assert!(wf
        .new_dataset_builder("d")
        .write_fixed_ascii_strings(&[""], 0)
        .is_err());
}

#[derive(DeriveH5Type, Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
enum GreenBlue {
    Green = 0,
    Blue = 1,
}

#[test]
fn typed_reads_do_not_reinterpret_or_misconvert() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("conv.h5");
    let big: i64 = (1i64 << 60) + (1i64 << 36) + 1;
    {
        let mut w = WritableFile::create(&path).unwrap();
        w.new_dataset_builder("i").write::<i64>(&[big]).unwrap();
        w.new_dataset_builder("s")
            .write_fixed_ascii_strings(&["abcdefgh"], 8)
            .unwrap();
        w.new_dataset_builder("a")
            .write_raw_with_dtype(
                DtypeSpec::Array {
                    dims: vec![2],
                    base: Box::new(DtypeSpec::F32),
                },
                &[0, 0, 128, 63, 0, 0, 0, 64],
            )
            .unwrap();
        w.new_dataset_builder("o")
            .write_raw_with_dtype(
                DtypeSpec::Opaque {
                    size: 8,
                    tag: "t".into(),
                },
                &[1, 2, 3, 4, 5, 6, 7, 8],
            )
            .unwrap();
        w.new_dataset_builder("e")
            .write_raw_with_dtype(
                DtypeSpec::Enum {
                    base: Box::new(DtypeSpec::U8),
                    members: vec![("RED".into(), 0), ("GREEN".into(), 1)],
                },
                &[0, 1],
            )
            .unwrap();
        w.close().unwrap();
    }
    let f = File::open(&path).unwrap();

    // Single rounding, as a native i64 -> f32 cast.
    let got = f.dataset("/i").unwrap().read::<f32>().unwrap();
    assert_eq!(got[0].to_bits(), (big as f32).to_bits());

    // No same-size byte reinterpretation of non-numeric classes.
    assert!(f.dataset("/s").unwrap().read::<u64>().is_err());
    assert!(f.dataset("/s").unwrap().read::<f64>().is_err());
    assert!(f.dataset("/a").unwrap().read::<f64>().is_err());
    assert!(f.dataset("/o").unwrap().read::<i64>().is_err());

    // RED has no counterpart in the Rust enum; it must not become Green.
    assert!(f.dataset("/e").unwrap().read::<GreenBlue>().is_err());
}

/// Invalid creation options must not truncate an existing file.
#[test]
fn invalid_create_options_leave_existing_file_intact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keep.h5");
    std::fs::write(&path, b"precious").unwrap();
    let result = WritableFile::create_with_options(
        &path,
        0,
        99, // invalid superblock version
        8,
        8,
        hdf5_pure_rust::FileSpaceStrategy::Aggregate,
        false,
        1,
        4096,
    );
    assert!(result.is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"precious");
}

/// Big-endian f64 data narrowed to f32 must round like a native cast
/// (ties to even, subnormal carry, overflow to infinity), so the result does
/// not depend on the file's byte order. Skipped without h5py.
#[test]
fn big_endian_f64_narrows_like_native_cast() {
    let values: [f64; 4] = [
        1.0 + 2f64.powi(-24),              // exact tie between two f32s
        2f64.powi(-126) - 2f64.powi(-150), // rounds up into the normals
        1e39,                              // beyond f32::MAX
        -(1.0 + 3.0 * 2f64.powi(-24)),     // tie, rounds to even (up)
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("be.h5");
    let script = format!(
        "import sys\ntry:\n    import h5py, numpy as np\nexcept ImportError:\n    sys.exit(77)\n\
         with h5py.File(sys.argv[1], 'w') as f:\n    \
         f.create_dataset('be', data=np.array({values:?}, dtype='>f8'))\n    \
         f.create_dataset('le', data=np.array({values:?}, dtype='<f8'))\n"
    );
    let status = std::process::Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(&path)
        .status();
    match status {
        Ok(status) if status.success() => {}
        _ => {
            eprintln!("skipping: python3/h5py unavailable");
            return;
        }
    }
    let f = File::open(&path).unwrap();
    let be = f.dataset("/be").unwrap().read::<f32>().unwrap();
    let le = f.dataset("/le").unwrap().read::<f32>().unwrap();
    let expected: Vec<u32> = values.iter().map(|&v| (v as f32).to_bits()).collect();
    assert_eq!(be.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected);
    assert_eq!(le.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected);
}
