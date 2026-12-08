#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use hdf5_pure_rust::{Error, File};

const CHILD_EXPECTED: &str = "HDF5_RUST_EXTERNAL_LINK_TEST_EXPECTED";
const EXT_PREFIX: &str = "HDF5_EXT_PREFIX";
const SOURCE: &str = "../alias/master.h5";

fn assert_ok(output: Output) {
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn external_link_search_child() {
    let Ok(relative) = std::env::var(CHILD_EXPECTED) else {
        return;
    };
    let file = File::open(SOURCE).unwrap();
    for (name, value) in [
        ("relative", relative.parse().unwrap()),
        ("moved", 66),
        ("absolute", 77),
        ("cwd", 99),
        ("resolved", 106),
        ("cwd_before_resolved", 111),
    ] {
        assert_eq!(
            file.dataset(name).unwrap().read::<i32>().unwrap(),
            [value],
            "{name}"
        );
    }
    assert!(matches!(file.dataset("missing"), Err(Error::Io(_))));
}

#[test]
fn external_link_search_matches_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let Ok(setup) = Command::new("python3")
        .args([
            "-c",
            r#"
import sys
from pathlib import Path

try:
    import h5py
except ImportError:
    sys.exit(77)

root = Path.cwd()
for place in ('anchor', 'alias', 'cwd', 'prefix1', 'prefix2', 'direct', 'empty'):
    (root / place).mkdir()
for place, rel, value in [
    ('anchor', 'layer/data.h5', 11), ('alias', 'layer/data.h5', 22),
    ('prefix1', 'layer/data.h5', 33), ('prefix2', 'layer/data.h5', 44),
    ('cwd', 'layer/data.h5', 55), ('anchor', 'moved.h5', 66),
    ('direct', 'entity.h5', 77), ('prefix1', 'entity.h5', 88),
    ('cwd', 'only_cwd.h5', 99), ('anchor', 'only_resolved.h5', 106),
    ('anchor', 'cwd_first.h5', 110), ('cwd', 'cwd_first.h5', 111),
]:
    path = root / place / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('data', data=[value], dtype='<i4')
source = root / 'anchor' / 'master.h5'
with h5py.File(source, 'w') as f:
    for name, path in [
        ('relative', 'layer/data.h5'),
        ('moved', str(root / 'departed' / 'moved.h5')),
        ('absolute', str(root / 'direct' / 'entity.h5')),
        ('cwd', 'only_cwd.h5'),
        ('resolved', 'only_resolved.h5'),
        ('cwd_before_resolved', 'cwd_first.h5'),
        ('missing', 'missing.h5'),
    ]:
        f[name] = h5py.ExternalLink(path, '/data')
(root / 'alias' / 'master.h5').symlink_to(source)
"#,
        ])
        .current_dir(dir.path())
        .output()
    else {
        return;
    };
    if setup.status.code() == Some(77) {
        return;
    }
    assert_ok(setup);

    let cwd = dir.path().join("cwd");
    for (prefixes, relative) in [
        (None, 22),
        (Some(["../empty", "../prefix1", "../prefix2"]), 33),
        (Some(["../empty", "../prefix2", "../prefix1"]), 44),
    ] {
        let mut reference = Command::new("python3");
        reference
            .args([
                "-c",
                r#"
import sys
import h5py

with h5py.File(sys.argv[1]) as f:
    for name, value in [
        ('relative', int(sys.argv[2])), ('moved', 66), ('absolute', 77),
        ('cwd', 99), ('resolved', 106), ('cwd_before_resolved', 111),
    ]:
        assert f[name][:].tolist() == [value], name
    assert f.get('missing') is None
"#,
                SOURCE,
            ])
            .arg(relative.to_string())
            .current_dir(&cwd);

        let mut rust = Command::new(std::env::current_exe().unwrap());
        rust.args(["--exact", "external_link_search_child", "--nocapture"])
            .current_dir(&cwd)
            .env(CHILD_EXPECTED, relative.to_string());

        for command in [&mut reference, &mut rust] {
            if let Some(prefixes) = prefixes {
                command.env(EXT_PREFIX, std::env::join_paths(prefixes).unwrap());
            } else {
                command.env_remove(EXT_PREFIX);
            }
            assert_ok(command.output().unwrap());
        }
    }
}

const CHAIN_ROOT: &str = "HDF5_RUST_EXTERNAL_LINK_CHAIN_ROOT";
const CHAIN_EXPECTED: &str = "HDF5_RUST_EXTERNAL_LINK_CHAIN_EXPECTED";

#[test]
fn external_link_chain_child() {
    let Some(root) = std::env::var_os(CHAIN_ROOT).map(PathBuf::from) else {
        return;
    };
    let main = "entry/main.h5";
    let alias = "alias/main.h5";
    let file = File::open(main).unwrap();
    let symlink = File::open(alias).unwrap();
    std::env::set_current_dir(root.join("decoy")).unwrap();

    let expected = std::env::var(CHAIN_EXPECTED)
        .unwrap()
        .parse::<i32>()
        .unwrap();
    assert_eq!(file.path().as_deref(), Some(Path::new(main)));
    assert_eq!(symlink.path().as_deref(), Some(Path::new(alias)));
    assert_eq!(
        file.dataset("chain").unwrap().read::<i32>().unwrap(),
        [expected]
    );
    assert_eq!(
        symlink.dataset("resolved").unwrap().read::<i32>().unwrap(),
        [37]
    );
    assert_eq!(
        symlink.dataset("cwd_first").unwrap().read::<i32>().unwrap(),
        [71]
    );
}

#[test]
fn external_link_chain_uses_open_time_file_origins() {
    let root = tempfile::tempdir().unwrap();
    let Ok(setup) = Command::new("python3")
        .args([
            "-c",
            r#"import sys
from pathlib import Path

try:
    import h5py
except ImportError:
    sys.exit(77)

root = Path.cwd()
def write_data(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=[value], dtype="<i4")

for base, value in [("opened/entry", 17), ("decoy/entry", 97), ("prefix", 117)]:
    middle = root / base / "layer" / "middle.h5"
    write_data(middle.parent / "payload" / "end.h5", value)
    with h5py.File(middle, "w") as f:
        f["gate"] = h5py.ExternalLink("payload/end.h5", "/data")
with h5py.File(root / "opened" / "entry" / "main.h5", "w") as f:
    f["chain"] = h5py.ExternalLink("layer/middle.h5", "/gate")

actual = root / "opened" / "actual"
write_data(actual / "resolved.h5", 37)
write_data(actual / "priority.h5", 81)
write_data(root / "decoy" / "priority.h5", 71)
with h5py.File(actual / "main.h5", "w") as f:
    f["resolved"] = h5py.ExternalLink("resolved.h5", "/data")
    f["cwd_first"] = h5py.ExternalLink("priority.h5", "/data")
alias = root / "opened" / "alias" / "main.h5"
alias.parent.mkdir()
alias.symlink_to("../actual/main.h5")
"#,
        ])
        .current_dir(root.path())
        .output()
    else {
        return;
    };
    if setup.status.code() == Some(77) {
        return;
    }
    assert_ok(setup);

    for (prefix, expected) in [(None, 17), (Some(root.path().join("prefix")), 117)] {
        let mut native = Command::new("python3");
        native
            .args([
                "-c",
                r#"import os
import sys
from pathlib import Path
import h5py

with h5py.File("entry/main.h5") as file, h5py.File("alias/main.h5") as alias:
    os.chdir(Path(sys.argv[1]) / "decoy")
    assert file["chain"][:].tolist() == [int(sys.argv[2])]
    assert alias["resolved"][:].tolist() == [37]
    assert alias["cwd_first"][:].tolist() == [71]
"#,
            ])
            .arg(root.path())
            .arg(expected.to_string());

        let mut rust = Command::new(std::env::current_exe().unwrap());
        rust.args(["--exact", "external_link_chain_child"])
            .env(CHAIN_ROOT, root.path())
            .env(CHAIN_EXPECTED, expected.to_string());

        for command in [&mut native, &mut rust] {
            command.current_dir(root.path().join("opened"));
            if let Some(prefix) = &prefix {
                command.env(EXT_PREFIX, prefix);
            } else {
                command.env_remove(EXT_PREFIX);
            }
            assert_ok(command.output().unwrap());
        }
    }
}
