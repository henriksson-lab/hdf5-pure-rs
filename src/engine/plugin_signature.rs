//! Digital signature verification for plugins (`H5PLsig.c`, upstream
//! 86bdc78365), available with the `plugin-signatures` cargo feature.
//!
//! A signed plugin file is the plugin binary followed by an RSA signature
//! over it and a 14-byte footer:
//!
//! ```text
//! [ binary ][ signature ][ algo_id:1 | sig_len:4 LE | magic:8 | format_ver:1 ]
//! ```
//!
//! Trusted public keys are the `.pem` files of a keystore directory, taken
//! from the `HDF5_PLUGIN_KEYSTORE` environment variable or, failing that, from
//! the directory named by `HDF5_PLUGIN_KEYSTORE_DIR` when the crate was built.
//! Building with `HDF5_LOCK_PLUGIN_KEYSTORE` set ignores the environment
//! variable. A `revoked_signatures.txt` file in the keystore lists SHA-256
//! hashes of signatures that are rejected whatever key made them.
//!
//! libhdf5 uses OpenSSL; this port uses the pure-Rust `rsa` and `sha2`
//! crates. Keys must be RSA keys in a `PUBLIC KEY` (SubjectPublicKeyInfo) PEM
//! block; the `HDF5_DEBUG=pl` trace output is not ported.
#![allow(non_snake_case)]

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rsa::pkcs8::DecodePublicKey;
use rsa::{Pkcs1v15Sign, Pss, RsaPublicKey};
use sha2::{Digest, Sha256, Sha384, Sha512};

use crate::error::{Error, Result};

/// `H5PL_SIG_MAGIC`: identifies HDF5 signed plugins.
pub const H5PL_SIG_MAGIC: [u8; 8] = [0x89, b'H', b'P', b'S', b'\r', b'\n', 0x1A, b'\n'];
/// `H5PL_SIG_FORMAT_VERSION_CURRENT`.
pub const H5PL_SIG_FORMAT_VERSION_CURRENT: u8 = 1;
/// `H5PL_SIG_FOOTER_SIZE`.
pub const H5PL_SIG_FOOTER_SIZE: usize = 14;
/// `H5PL_MAX_SIGNATURE_SIZE`: room for 8192-bit RSA keys.
pub const H5PL_MAX_SIGNATURE_SIZE: u32 = 1024;
/// `H5PL_MAX_PLUGIN_SIZE`: 1 GiB.
pub const H5PL_MAX_PLUGIN_SIZE: u64 = 1024 * 1024 * 1024;
/// `H5PL_REVOKED_SIGS_FILENAME`.
pub const H5PL_REVOKED_SIGS_FILENAME: &str = "revoked_signatures.txt";
/// `H5PL_SIGNATURE_HASH_SIZE`: revocation entries are SHA-256 hashes.
const H5PL_SIGNATURE_HASH_SIZE: usize = 32;
/// `H5PL_SIGNATURE_HASH_HEX_LEN`.
const H5PL_SIGNATURE_HASH_HEX_LEN: usize = 64;
/// `H5PL_VERIFY_CHUNK_SIZE`: the binary is hashed 1 MiB at a time.
const H5PL_VERIFY_CHUNK_SIZE: usize = 1024 * 1024;
/// Longest line `H5PL__load_revoked_signatures` accepts (`char line[256]`).
const H5PL_REVOKED_LINE_MAX: usize = 255;

/// `H5PL_sig_algo_t`: on-disk hash algorithm identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H5PLSigAlgo {
    Sha256,
    Sha384,
    Sha512,
    Sha256Pss,
    Sha384Pss,
    Sha512Pss,
    /// Reserved for a future release.
    Sha3_256,
    /// Reserved for a future release.
    Blake3,
    Unknown(u8),
}

impl H5PLSigAlgo {
    pub fn from_id(id: u8) -> Self {
        match id {
            0x01 => Self::Sha256,
            0x02 => Self::Sha384,
            0x03 => Self::Sha512,
            0x11 => Self::Sha256Pss,
            0x12 => Self::Sha384Pss,
            0x13 => Self::Sha512Pss,
            0x20 => Self::Sha3_256,
            0x30 => Self::Blake3,
            other => Self::Unknown(other),
        }
    }

    pub fn id(self) -> u8 {
        match self {
            Self::Sha256 => 0x01,
            Self::Sha384 => 0x02,
            Self::Sha512 => 0x03,
            Self::Sha256Pss => 0x11,
            Self::Sha384Pss => 0x12,
            Self::Sha512Pss => 0x13,
            Self::Sha3_256 => 0x20,
            Self::Blake3 => 0x30,
            Self::Unknown(other) => other,
        }
    }

    /// `H5PL_SIG_ALGO_IS_PSS`.
    pub fn is_pss(self) -> bool {
        matches!(self, Self::Sha256Pss | Self::Sha384Pss | Self::Sha512Pss)
    }
}

/// `H5PL_sig_footer_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H5PLSigFooter {
    pub signature_length: u32,
    pub algorithm_id: H5PLSigAlgo,
    pub format_version: u8,
}

/// `H5PL_sig_encode_footer`.
pub fn H5PL_sig_encode_footer(footer: &H5PLSigFooter) -> [u8; H5PL_SIG_FOOTER_SIZE] {
    let mut buf = [0u8; H5PL_SIG_FOOTER_SIZE];
    buf[0] = footer.algorithm_id.id();
    buf[1..5].copy_from_slice(&footer.signature_length.to_le_bytes());
    buf[5..13].copy_from_slice(&H5PL_SIG_MAGIC);
    buf[13] = footer.format_version;
    buf
}

/// `H5PL_sig_decode_footer`: the magic is checked before any other field is
/// interpreted. Returns `None` for a bad magic or unsupported version.
pub fn H5PL_sig_decode_footer(buf: &[u8]) -> Option<H5PLSigFooter> {
    if buf.len() < H5PL_SIG_FOOTER_SIZE || buf[5..13] != H5PL_SIG_MAGIC {
        return None;
    }
    let footer = H5PLSigFooter {
        algorithm_id: H5PLSigAlgo::from_id(buf[0]),
        signature_length: u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]),
        format_version: buf[13],
    };
    if footer.format_version < 1 || footer.format_version > H5PL_SIG_FORMAT_VERSION_CURRENT {
        return None;
    }
    Some(footer)
}

/// The digest an algorithm identifier selects (`EVP_MD` in libhdf5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum H5PLHashAlgorithm {
    Sha256,
    Sha384,
    Sha512,
}

/// `H5PL__get_hash_algorithm`.
fn H5PL__get_hash_algorithm(algorithm_id: H5PLSigAlgo) -> Option<H5PLHashAlgorithm> {
    match algorithm_id {
        H5PLSigAlgo::Sha256 | H5PLSigAlgo::Sha256Pss => Some(H5PLHashAlgorithm::Sha256),
        H5PLSigAlgo::Sha384 | H5PLSigAlgo::Sha384Pss => Some(H5PLHashAlgorithm::Sha384),
        H5PLSigAlgo::Sha512 | H5PLSigAlgo::Sha512Pss => Some(H5PLHashAlgorithm::Sha512),
        H5PLSigAlgo::Sha3_256 | H5PLSigAlgo::Blake3 | H5PLSigAlgo::Unknown(_) => None,
    }
}

/// `H5PL_keystore_entry_t`.
struct H5PLKeystoreEntry {
    key: RsaPublicKey,
    #[allow(dead_code)]
    source: PathBuf,
}

/// The keystore and revocation list (`H5PL_keystore_g`,
/// `H5PL_revoked_sigs_g`); `None` until first use.
struct H5PLKeystore {
    keys: Vec<H5PLKeystoreEntry>,
    revoked: Vec<[u8; H5PL_SIGNATURE_HASH_SIZE]>,
}

static H5PL_KEYSTORE: Mutex<Option<H5PLKeystore>> = Mutex::new(None);

fn plugin_error(message: impl Into<String>) -> Error {
    Error::InvalidFormat(message.into())
}

/// `H5PL__read_file_data`.
fn H5PL__read_file_data(file: &mut File, offset: u64, buf: &mut [u8], path: &Path) -> Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(buf).map_err(|err| {
        plugin_error(format!(
            "cannot read {} bytes at offset {offset} from plugin file {}: {err}",
            buf.len(),
            path.display()
        ))
    })
}

/// `H5PL__create_public_RSA_from_file`: `None` for a file that is not an RSA
/// public key; such files are skipped, not errors.
fn H5PL__create_public_RSA_from_file(file_path: &Path) -> Option<RsaPublicKey> {
    let pem = fs::read_to_string(file_path).ok()?;
    RsaPublicKey::from_public_key_pem(&pem).ok()
}

/// `H5PL__process_key_file`.
fn H5PL__process_key_file(keystore: &mut H5PLKeystore, file_path: &Path) {
    if let Some(key) = H5PL__create_public_RSA_from_file(file_path) {
        H5PL__add_key_to_keystore(keystore, key, file_path);
    }
}

/// `H5PL__add_key_to_keystore`: add a key, remembering the file it came from.
fn H5PL__add_key_to_keystore(keystore: &mut H5PLKeystore, key: RsaPublicKey, source: &Path) {
    keystore.keys.push(H5PLKeystoreEntry {
        key,
        source: source.to_path_buf(),
    });
}

/// `H5PL__compare_signature_hashes`: order of the sorted revocation list.
fn H5PL__compare_signature_hashes(
    a: &[u8; H5PL_SIGNATURE_HASH_SIZE],
    b: &[u8; H5PL_SIGNATURE_HASH_SIZE],
) -> std::cmp::Ordering {
    a.cmp(b)
}

/// `H5PL__load_keys_from_directory`: load every `.pem` file of the directory.
/// Files whose canonical path leaves the directory and symbolic links are
/// skipped. A directory that cannot be opened is an error.
fn H5PL__load_keys_from_directory(keystore: &mut H5PLKeystore, dir_path: &Path) -> Result<()> {
    let entries = fs::read_dir(dir_path).map_err(|err| {
        plugin_error(format!(
            "cannot open keystore directory: {}: {err}",
            dir_path.display()
        ))
    })?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.len() < 5 || !name.ends_with(".pem") || name.contains('/') {
            continue;
        }
        let file_path = dir_path.join(name);
        let (Ok(canonical_dir), Ok(canonical_file)) =
            (fs::canonicalize(dir_path), fs::canonicalize(&file_path))
        else {
            continue;
        };
        if !canonical_file.starts_with(&canonical_dir) {
            continue;
        }
        match fs::symlink_metadata(&file_path) {
            Ok(meta) if !meta.file_type().is_symlink() => {}
            _ => continue,
        }
        H5PL__process_key_file(keystore, &file_path);
    }
    Ok(())
}

/// `H5PL__parse_hex_hash`.
fn H5PL__parse_hex_hash(hex: &str) -> Option<[u8; H5PL_SIGNATURE_HASH_SIZE]> {
    let mut hash = [0u8; H5PL_SIGNATURE_HASH_SIZE];
    for (index, byte) in hash.iter_mut().enumerate() {
        *byte = u8::from_str_radix(hex.get(index * 2..index * 2 + 2)?, 16).ok()?;
    }
    Some(hash)
}

/// `H5PL__load_revoked_signatures`: one SHA-256 hash (64 hex characters) per
/// line; `#` comments, blank lines and malformed lines are skipped. A missing
/// file means nothing is revoked.
fn H5PL__load_revoked_signatures(keystore: &mut H5PLKeystore, keystore_dir: &Path) {
    let Ok(text) = fs::read(keystore_dir.join(H5PL_REVOKED_SIGS_FILENAME)) else {
        return;
    };
    for line in text.split(|&byte| byte == b'\n') {
        if line.len() > H5PL_REVOKED_LINE_MAX {
            continue;
        }
        let Ok(line) = std::str::from_utf8(line) else {
            continue;
        };
        let trimmed = line
            .trim_start_matches([' ', '\t'])
            .trim_end_matches(['\r', ' ', '\t']);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.len() != H5PL_SIGNATURE_HASH_HEX_LEN {
            continue;
        }
        if let Some(hash) = H5PL__parse_hex_hash(trimmed) {
            keystore.revoked.push(hash);
        }
    }
    keystore
        .revoked
        .sort_unstable_by(H5PL__compare_signature_hashes);
}

/// The build-time keystore directory (`H5PL_KEYSTORE_DIR`).
fn H5PL_keystore_dir() -> Option<&'static str> {
    option_env!("HDF5_PLUGIN_KEYSTORE_DIR")
}

/// `H5PL__init_keystore`: load keys from `HDF5_PLUGIN_KEYSTORE`, or from the
/// build-time directory when the variable is unset or locked out.
fn H5PL__init_keystore() -> Result<H5PLKeystore> {
    let mut keystore = H5PLKeystore {
        keys: Vec::new(),
        revoked: Vec::new(),
    };
    let mut keys_loaded = false;
    if option_env!("HDF5_LOCK_PLUGIN_KEYSTORE").is_none() {
        if let Some(env_keystore) = std::env::var_os("HDF5_PLUGIN_KEYSTORE") {
            let dir = PathBuf::from(env_keystore);
            H5PL__load_keys_from_directory(&mut keystore, &dir).map_err(|err| {
                plugin_error(format!(
                    "failed to load keys from HDF5_PLUGIN_KEYSTORE: {}: {err}",
                    dir.display()
                ))
            })?;
            keys_loaded = true;
            H5PL__load_revoked_signatures(&mut keystore, &dir);
        }
    }
    if !keys_loaded {
        if let Some(dir) = H5PL_keystore_dir().map(Path::new) {
            if dir.is_dir() && H5PL__load_keys_from_directory(&mut keystore, dir).is_ok() {
                H5PL__load_revoked_signatures(&mut keystore, dir);
            }
        }
    }
    Ok(keystore)
}

/// `H5PL__is_signature_revoked`: whether the SHA-256 hash of the signature is
/// in the revocation list.
fn H5PL__is_signature_revoked(keystore: &H5PLKeystore, signature: &[u8]) -> bool {
    let hash: [u8; H5PL_SIGNATURE_HASH_SIZE] = Sha256::digest(signature).into();
    keystore
        .revoked
        .binary_search_by(|entry| H5PL__compare_signature_hashes(entry, &hash))
        .is_ok()
}

fn hash_file_with<D: Digest>(file: &mut File, binary_size: u64, path: &Path) -> Result<Vec<u8>> {
    let mut digest = D::new();
    let mut chunk = vec![0u8; H5PL_VERIFY_CHUNK_SIZE];
    let mut bytes_read = 0u64;
    while bytes_read < binary_size {
        let len = usize::try_from((binary_size - bytes_read).min(H5PL_VERIFY_CHUNK_SIZE as u64))
            .map_err(|_| plugin_error("plugin hash chunk size overflows usize"))?;
        H5PL__read_file_data(file, bytes_read, &mut chunk[..len], path)?;
        digest.update(&chunk[..len]);
        bytes_read += len as u64;
    }
    Ok(digest.finalize().to_vec())
}

/// `H5PL__hash_file_binary`: digest of the first `binary_size` bytes.
fn H5PL__hash_file_binary(
    file: &mut File,
    binary_size: u64,
    hash_algorithm: H5PLHashAlgorithm,
    path: &Path,
) -> Result<Vec<u8>> {
    match hash_algorithm {
        H5PLHashAlgorithm::Sha256 => hash_file_with::<Sha256>(file, binary_size, path),
        H5PLHashAlgorithm::Sha384 => hash_file_with::<Sha384>(file, binary_size, path),
        H5PLHashAlgorithm::Sha512 => hash_file_with::<Sha512>(file, binary_size, path),
    }
}

/// `H5PL__read_and_validate_footer`: returns the footer and the size of the
/// plugin binary in front of the signature.
fn H5PL__read_and_validate_footer(
    file: &mut File,
    file_size: u64,
    path: &Path,
) -> Result<(H5PLSigFooter, u64)> {
    if file_size < H5PL_SIG_FOOTER_SIZE as u64 {
        return Err(plugin_error("file too small to contain signature footer"));
    }
    let mut footer_buf = [0u8; H5PL_SIG_FOOTER_SIZE];
    H5PL__read_file_data(
        file,
        file_size - H5PL_SIG_FOOTER_SIZE as u64,
        &mut footer_buf,
        path,
    )?;
    let footer = H5PL_sig_decode_footer(&footer_buf).ok_or_else(|| {
        plugin_error("not a signed HDF5 plugin (bad magic or unsupported format version)")
    })?;
    if H5PL__get_hash_algorithm(footer.algorithm_id).is_none() {
        return Err(plugin_error(format!(
            "unsupported or unknown hash algorithm ID 0x{:02X} in plugin signature",
            footer.algorithm_id.id()
        )));
    }
    if footer.signature_length == 0 || footer.signature_length > H5PL_MAX_SIGNATURE_SIZE {
        return Err(plugin_error(format!(
            "invalid signature length {} bytes (valid range: 1-{H5PL_MAX_SIGNATURE_SIZE} bytes)",
            footer.signature_length
        )));
    }
    let sig_and_footer_size = u64::from(footer.signature_length) + H5PL_SIG_FOOTER_SIZE as u64;
    if file_size < sig_and_footer_size {
        return Err(plugin_error(
            "file too small to contain claimed signature and footer",
        ));
    }
    let binary_size = file_size - sig_and_footer_size;
    if binary_size > H5PL_MAX_PLUGIN_SIZE {
        return Err(plugin_error(format!(
            "plugin binary size {binary_size} exceeds maximum allowed size ({H5PL_MAX_PLUGIN_SIZE} bytes) - file too large to verify"
        )));
    }
    Ok((footer, binary_size))
}

/// `H5PL__verify_with_all_keys`: hash the binary once, then accept the
/// signature if any keystore key verifies it. PSS signatures use a salt as
/// long as the digest (`RSA_PSS_SALTLEN_DIGEST`).
fn H5PL__verify_with_all_keys(
    keystore: &H5PLKeystore,
    file: &mut File,
    binary_size: u64,
    signature: &[u8],
    footer: &H5PLSigFooter,
    path: &Path,
) -> Result<()> {
    let hash_algorithm = H5PL__get_hash_algorithm(footer.algorithm_id).ok_or_else(|| {
        plugin_error(format!(
            "cannot get hash algorithm for ID 0x{:02X}",
            footer.algorithm_id.id()
        ))
    })?;
    let digest = H5PL__hash_file_binary(file, binary_size, hash_algorithm, path)?;
    let pss = footer.algorithm_id.is_pss();
    let verified = keystore.keys.iter().any(|entry| {
        let result = match (hash_algorithm, pss) {
            (H5PLHashAlgorithm::Sha256, false) => {
                entry
                    .key
                    .verify(Pkcs1v15Sign::new::<Sha256>(), &digest, signature)
            }
            (H5PLHashAlgorithm::Sha384, false) => {
                entry
                    .key
                    .verify(Pkcs1v15Sign::new::<Sha384>(), &digest, signature)
            }
            (H5PLHashAlgorithm::Sha512, false) => {
                entry
                    .key
                    .verify(Pkcs1v15Sign::new::<Sha512>(), &digest, signature)
            }
            (H5PLHashAlgorithm::Sha256, true) => {
                entry.key.verify(Pss::new::<Sha256>(), &digest, signature)
            }
            (H5PLHashAlgorithm::Sha384, true) => {
                entry.key.verify(Pss::new::<Sha384>(), &digest, signature)
            }
            (H5PLHashAlgorithm::Sha512, true) => {
                entry.key.verify(Pss::new::<Sha512>(), &digest, signature)
            }
        };
        result.is_ok()
    });
    if !verified {
        return Err(plugin_error(
            "plugin signature verification failed: no key in keystore matched",
        ));
    }
    Ok(())
}

/// `H5PL__verify_signature_appended`: verify a plugin file's appended
/// signature against the keystore, which is loaded on first use.
pub fn H5PL__verify_signature_appended(plugin_path: &Path) -> Result<()> {
    let mut file = File::open(plugin_path)
        .map_err(|err| plugin_error(format!("cannot open plugin file: {err}")))?;
    let file_size = file
        .metadata()
        .map_err(|err| plugin_error(format!("cannot get file size: {err}")))?
        .len();
    let (footer, binary_size) = H5PL__read_and_validate_footer(&mut file, file_size, plugin_path)
        .map_err(|err| {
        plugin_error(format!("cannot read or validate signature footer: {err}"))
    })?;
    let signature_len = usize::try_from(footer.signature_length)
        .map_err(|_| plugin_error("signature length overflows usize"))?;
    let mut signature = vec![0u8; signature_len];
    H5PL__read_file_data(&mut file, binary_size, &mut signature, plugin_path)?;

    let mut guard = H5PL_KEYSTORE
        .lock()
        .map_err(|_| plugin_error("plugin keystore lock poisoned"))?;
    if guard.is_none() {
        *guard = Some(
            H5PL__init_keystore()
                .map_err(|err| plugin_error(format!("cannot initialize keystore: {err}")))?,
        );
    }
    let keystore = guard
        .as_ref()
        .ok_or_else(|| plugin_error("plugin keystore was not initialized"))?;

    if H5PL__is_signature_revoked(keystore, &signature) {
        return Err(plugin_error(format!(
            "plugin signature has been revoked: {}",
            plugin_path.display()
        )));
    }
    if keystore.keys.is_empty() {
        return Err(plugin_error(
            "no valid public keys found for plugin signature verification\n\n\
             Configure keys via:\n  - Environment: export HDF5_PLUGIN_KEYSTORE=/path/to/keys\n  \
             - Build: HDF5_PLUGIN_KEYSTORE_DIR=/path/to/keys cargo build\n\n\
             Verify:\n  - Directory exists and is readable\n  - Directory contains .pem files\n  \
             - .pem files are valid RSA public keys",
        ));
    }
    H5PL__verify_with_all_keys(
        keystore,
        &mut file,
        binary_size,
        &signature,
        &footer,
        plugin_path,
    )
    .map_err(|err| plugin_error(format!("signature verification failed: {err}")))
}

/// `H5PL__cleanup_signature_resources`: drop the keystore and revocation
/// list; the next verification loads them again.
pub fn H5PL__cleanup_signature_resources() {
    H5PL__free_keystore();
}

/// `H5PL__free_keystore`: release all keys and revocation entries.
fn H5PL__free_keystore() {
    if let Ok(mut guard) = H5PL_KEYSTORE.lock() {
        *guard = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footer_round_trips_and_rejects_bad_magic_or_version() {
        let footer = H5PLSigFooter {
            signature_length: 512,
            algorithm_id: H5PLSigAlgo::Sha512Pss,
            format_version: 1,
        };
        let encoded = H5PL_sig_encode_footer(&footer);
        assert_eq!(encoded[0], 0x13);
        assert_eq!(&encoded[1..5], &512u32.to_le_bytes());
        assert_eq!(H5PL_sig_decode_footer(&encoded), Some(footer));

        let mut bad_magic = encoded;
        bad_magic[6] ^= 1;
        assert_eq!(H5PL_sig_decode_footer(&bad_magic), None);
        let mut bad_version = encoded;
        bad_version[13] = 2;
        assert_eq!(H5PL_sig_decode_footer(&bad_version), None);
        assert_eq!(H5PL_sig_decode_footer(&encoded[..13]), None);
    }

    #[test]
    fn reserved_algorithms_have_no_hash() {
        assert_eq!(H5PL__get_hash_algorithm(H5PLSigAlgo::from_id(0x20)), None);
        assert_eq!(H5PL__get_hash_algorithm(H5PLSigAlgo::from_id(0x30)), None);
        assert_eq!(H5PL__get_hash_algorithm(H5PLSigAlgo::from_id(0x7f)), None);
        assert_eq!(
            H5PL__get_hash_algorithm(H5PLSigAlgo::from_id(0x02)),
            Some(H5PLHashAlgorithm::Sha384)
        );
    }

    #[test]
    fn revoked_list_parsing_skips_comments_and_bad_lines() {
        let dir = tempfile::tempdir().unwrap();
        let good = "ab".repeat(32);
        let text = format!(
            "# comment\n\n  {good}  \r\n{}\nzz{}\n{}\n",
            "cd".repeat(31),
            "00".repeat(31),
            "x".repeat(300)
        );
        fs::write(dir.path().join(H5PL_REVOKED_SIGS_FILENAME), text).unwrap();
        let mut keystore = H5PLKeystore {
            keys: Vec::new(),
            revoked: Vec::new(),
        };
        H5PL__load_revoked_signatures(&mut keystore, dir.path());
        assert_eq!(keystore.revoked, vec![[0xab; 32]]);
    }
}
