//! Plugin signature verification (upstream 86bdc78365), built with the
//! `plugin-signatures` feature. Plugins are signed with the openssl CLI in
//! the h5sign format; the test is skipped when openssl is not installed.
#![cfg(feature = "plugin-signatures")]

use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::engine::plugin_signature::{
    H5PLSigAlgo, H5PLSigFooter, H5PL__cleanup_signature_resources, H5PL__verify_signature_appended,
    H5PL_sig_encode_footer, H5PL_REVOKED_SIGS_FILENAME, H5PL_SIG_FORMAT_VERSION_CURRENT,
};
use sha2::{Digest, Sha256};

fn openssl(args: &[&str]) -> bool {
    Command::new("openssl")
        .args(args)
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

/// Sign `binary` like h5sign: append the signature and the footer.
fn sign(dir: &Path, name: &str, binary: &[u8], key: &Path, algo: H5PLSigAlgo) -> Vec<u8> {
    let input = dir.join(format!("{name}.bin"));
    let sig = dir.join(format!("{name}.sig"));
    std::fs::write(&input, binary).unwrap();
    let digest = match algo {
        H5PLSigAlgo::Sha256 | H5PLSigAlgo::Sha256Pss => "-sha256",
        H5PLSigAlgo::Sha384 | H5PLSigAlgo::Sha384Pss => "-sha384",
        _ => "-sha512",
    };
    let mut args = vec!["dgst", digest, "-sign", key.to_str().unwrap()];
    if algo.is_pss() {
        args.extend([
            "-sigopt",
            "rsa_padding_mode:pss",
            "-sigopt",
            "rsa_pss_saltlen:digest",
        ]);
    }
    args.extend(["-out", sig.to_str().unwrap(), input.to_str().unwrap()]);
    assert!(openssl(&args), "openssl dgst failed");
    let signature = std::fs::read(&sig).unwrap();
    let mut out = binary.to_vec();
    out.extend_from_slice(&signature);
    out.extend_from_slice(&H5PL_sig_encode_footer(&H5PLSigFooter {
        signature_length: signature.len() as u32,
        algorithm_id: algo,
        format_version: H5PL_SIG_FORMAT_VERSION_CURRENT,
    }));
    let path = dir.join(name);
    std::fs::write(&path, &out).unwrap();
    out
}

#[test]
fn signed_plugins_are_verified_against_the_keystore() {
    let dir = tempfile::tempdir().unwrap();
    let keys = dir.path().join("keys");
    std::fs::create_dir(&keys).unwrap();
    let private = dir.path().join("private.pem");
    let other = dir.path().join("other.pem");
    if !openssl(&["genrsa", "-out", private.to_str().unwrap(), "2048"]) {
        return;
    }
    assert!(openssl(&[
        "genrsa",
        "-out",
        other.to_str().unwrap(),
        "2048"
    ]));
    assert!(openssl(&[
        "rsa",
        "-in",
        private.to_str().unwrap(),
        "-pubout",
        "-out",
        keys.join("trusted.pem").to_str().unwrap(),
    ]));
    std::fs::write(keys.join("notes.pem"), "not a key").unwrap();
    std::env::set_var("HDF5_PLUGIN_KEYSTORE", &keys);
    H5PL__cleanup_signature_resources();

    let binary = b"\x7fELF fake plugin body".repeat(1000);
    let d = dir.path();
    for (name, algo) in [
        ("pkcs512", H5PLSigAlgo::Sha512),
        ("pkcs256", H5PLSigAlgo::Sha256),
        ("pss384", H5PLSigAlgo::Sha384Pss),
        ("pss512", H5PLSigAlgo::Sha512Pss),
    ] {
        sign(d, name, &binary, &private, algo);
        H5PL__verify_signature_appended(&d.join(name))
            .unwrap_or_else(|err| panic!("{name}: {err}"));
    }

    // Tampered binary.
    let mut tampered = std::fs::read(d.join("pkcs512")).unwrap();
    tampered[10] ^= 1;
    std::fs::write(d.join("tampered"), tampered).unwrap();
    let err = H5PL__verify_signature_appended(&d.join("tampered")).unwrap_err();
    assert!(
        err.to_string().contains("no key in keystore matched"),
        "{err}"
    );

    // Signed by a key that is not in the keystore.
    sign(d, "untrusted", &binary, &other, H5PLSigAlgo::Sha512);
    let err = H5PL__verify_signature_appended(&d.join("untrusted")).unwrap_err();
    assert!(
        err.to_string().contains("no key in keystore matched"),
        "{err}"
    );

    // Unsigned file.
    std::fs::write(d.join("unsigned"), &binary).unwrap();
    let err = H5PL__verify_signature_appended(&d.join("unsigned")).unwrap_err();
    assert!(
        err.to_string().contains("not a signed HDF5 plugin"),
        "{err}"
    );

    // Revoked signature: the keystore is reloaded after cleanup.
    let signed = std::fs::read(d.join("pss512")).unwrap();
    let footer = &signed[signed.len() - 14..];
    let sig_len = u32::from_le_bytes(footer[1..5].try_into().unwrap()) as usize;
    let signature = &signed[signed.len() - 14 - sig_len..signed.len() - 14];
    let hash = Sha256::digest(signature)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    std::fs::write(
        keys.join(H5PL_REVOKED_SIGS_FILENAME),
        format!("# revoked\n{hash}\n"),
    )
    .unwrap();
    H5PL__verify_signature_appended(&d.join("pss512")).unwrap();
    H5PL__cleanup_signature_resources();
    let err = H5PL__verify_signature_appended(&d.join("pss512")).unwrap_err();
    assert!(err.to_string().contains("revoked"), "{err}");
    H5PL__verify_signature_appended(&d.join("pkcs512")).unwrap();

    // An empty keystore rejects everything.
    let empty = dir.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    std::env::set_var("HDF5_PLUGIN_KEYSTORE", &empty);
    H5PL__cleanup_signature_resources();
    let err = H5PL__verify_signature_appended(&d.join("pkcs512")).unwrap_err();
    assert!(err.to_string().contains("no valid public keys"), "{err}");
    H5PL__cleanup_signature_resources();
}
