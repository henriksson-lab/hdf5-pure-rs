use std::process::Command;

use hdf5_pure_rust::engine::writer::DtypeSpec;
use hdf5_pure_rust::format::messages::datatype::DatatypeMessage;
use hdf5_pure_rust::hl::plist::file_create::FileSpaceStrategy;
use hdf5_pure_rust::{MutableFile, WritableFile};

#[test]
fn typed_vlen_strings_use_the_files_address_width_in_every_layout() {
    let default = DtypeSpec::VarLenUtf8String;
    assert_eq!(default.size(), 16);
    assert_eq!(
        DatatypeMessage::decode(&default.encode().unwrap())
            .unwrap()
            .size,
        16
    );

    let dir = tempfile::tempdir().unwrap();
    for (address_width, size_width) in [(2, 2), (4, 4), (4, 8)] {
        let path = dir
            .path()
            .join(format!("vlen_a{address_width}_s{size_width}.h5"));
        let descriptor_size = u32::from(address_width) + 8;
        {
            let mut file = WritableFile::create_with_options(
                &path,
                0,
                2,
                address_width,
                size_width,
                FileSpaceStrategy::Aggregate,
                false,
                1,
                4096,
            )
            .unwrap();
            file.new_dataset_builder("contiguous")
                .shape(&[2])
                .vlen_utf8_fill_value("missing")
                .write_vlen_utf8_strings(&["", "猫"])
                .unwrap();
            file.new_dataset_builder("chunked")
                .shape(&[2])
                .max_shape(&[8])
                .chunk(&[4])
                .vlen_utf8_fill_value("missing")
                .write_vlen_utf8_strings(&["", "猫"])
                .unwrap();
            file.new_dataset_builder("filtered")
                .shape(&[2])
                .max_shape(&[8])
                .chunk(&[4])
                .deflate(3)
                .vlen_utf8_fill_value("missing")
                .write_vlen_utf8_strings(&["", "猫"])
                .unwrap();
            let file = file.close().unwrap();
            for name in ["contiguous", "chunked", "filtered"] {
                let dataset = file.dataset(name).unwrap();
                assert_eq!(dataset.read_strings().unwrap(), ["", "猫"]);
                let info = dataset.info().unwrap();
                assert_eq!(info.datatype.size, descriptor_size);
                assert_eq!(
                    info.fill_value.unwrap().value.unwrap().len(),
                    descriptor_size as usize
                );
            }
        }
        {
            let mut file = MutableFile::open_rw(&path).unwrap();
            for name in ["chunked", "filtered"] {
                file.resize_dataset(name, &[4]).unwrap();
                assert_eq!(
                    file.dataset(name).unwrap().read_strings().unwrap(),
                    ["", "猫", "missing", "missing"]
                );
            }
        }
        let Ok(result) = Command::new("python3")
            .args([
                "-c",
                r#"
import sys
import zlib
try:
    import h5py
except ImportError:
    sys.exit(77)

address_width, size_width = map(int, sys.argv[2:])
with h5py.File(sys.argv[1]) as f:
    assert f.id.get_create_plist().get_sizes() == (address_width, size_width)
    assert f['contiguous'].asstr()[:].tolist() == ['', '猫']
    assert f['contiguous'].fillvalue == b'missing'
    for name in ('chunked', 'filtered'):
        dataset = f[name]
        assert dataset.asstr()[:].tolist() == ['', '猫', 'missing', 'missing']
        assert dataset.fillvalue == b'missing'
        mask, raw = dataset.id.read_direct_chunk((0,))
        assert mask == 0
        if name == 'filtered':
            raw = zlib.decompress(raw)
        assert len(raw) == 4 * (address_width + 8)
"#,
            ])
            .arg(&path)
            .arg(address_width.to_string())
            .arg(size_width.to_string())
            .output()
        else {
            continue;
        };
        if result.status.code() != Some(77) {
            assert!(
                result.status.success(),
                "address width {address_width}, length width {size_width}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }
}
