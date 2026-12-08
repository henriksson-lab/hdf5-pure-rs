use std::process::Command;

use hdf5_pure_rust::engine::writer::{AttrSpec, DatasetSpec, DtypeSpec, HdfFileWriter};
use hdf5_pure_rust::File;

#[test]
fn configured_length_width_applies_to_dataset_and_attribute_dimensions() {
    let dir = tempfile::tempdir().unwrap();
    for (address_width, length_width) in [(4, 2), (4, 4), (8, 4)] {
        let path = dir
            .path()
            .join(format!("width_{address_width}_{length_width}.h5"));
        let values = [1, 2, 3, 4, 5, 6];
        let labels = [7, 8, 9, 10];
        {
            let mut writer = HdfFileWriter::new(std::fs::File::create(&path).unwrap());
            writer
                .set_file_size_widths(address_width, length_width)
                .unwrap();
            writer.begin().unwrap();
            writer.create_root_group().unwrap();
            writer
                .create_dataset(
                    "/",
                    &DatasetSpec {
                        name: "grid",
                        shape: &[2, 3],
                        max_shape: None,
                        dtype: DtypeSpec::U8,
                        data: &values,
                    },
                )
                .unwrap();
            writer
                .create_compact_dataset(
                    "/",
                    &DatasetSpec {
                        name: "compact",
                        shape: &[2, 3],
                        max_shape: None,
                        dtype: DtypeSpec::U8,
                        data: &values,
                    },
                )
                .unwrap();
            writer
                .add_root_attr(&AttrSpec {
                    name: "labels",
                    shape: &[2, 2],
                    dtype: DtypeSpec::U8,
                    data: &labels,
                })
                .unwrap();
            writer.finalize().unwrap();
        }

        let reference = Command::new("python3")
            .args([
                "-c",
                r#"
import sys, h5py
with h5py.File(sys.argv[1]) as f:
    assert f.id.get_create_plist().get_sizes() == tuple(map(int, sys.argv[2:4]))
    for name in ['grid', 'compact']:
        assert f[name].shape == (2, 3)
        assert f[name][:].tolist() == [[1, 2, 3], [4, 5, 6]]
    assert f.attrs['labels'].tolist() == [[7, 8], [9, 10]]
"#,
            ])
            .arg(&path)
            .arg(address_width.to_string())
            .arg(length_width.to_string())
            .output()
            .expect("run h5py writer verification");
        assert!(
            reference.status.success(),
            "native verification failed for ({address_width}, {length_width}): {}",
            String::from_utf8_lossy(&reference.stderr)
        );

        let file = File::open(&path).unwrap();
        for name in ["grid", "compact"] {
            let dataset = file.dataset(name).unwrap();
            assert_eq!(dataset.shape().unwrap(), [2, 3]);
            assert_eq!(dataset.read::<u8>().unwrap(), values);
        }
        let attr = file.attr("labels").unwrap();
        assert_eq!(attr.shape(), [2, 2]);
        let mut actual_labels = [0; 4];
        attr.read_into(&mut actual_labels).unwrap();
        assert_eq!(actual_labels, labels);
    }
}
