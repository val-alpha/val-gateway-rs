use aes_gcm::aead::Aead;
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use anyhow::{bail, Context, Result};
use rand::RngCore;

const NONCE_LEN: usize = 12;

/// Encrypts plaintext with AES-256-GCM and returns hex(nonce || ciphertext).
#[allow(dead_code)] // used by admin key registration in a later phase; exercised in tests
pub fn encrypt(master_key: &[u8; 32], plaintext: &[u8]) -> Result<String> {
    let cipher = Aes256Gcm::new(master_key.into());
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::thread_rng().fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ciphertext = cipher
        .encrypt(nonce, plaintext)
        .map_err(|_| anyhow::anyhow!("encryption failed"))?;
    let mut out = Vec::with_capacity(NONCE_LEN + ciphertext.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(hex::encode(out))
}

/// Decrypts hex(nonce || ciphertext) produced by [`encrypt`].
pub fn decrypt(master_key: &[u8; 32], encoded: &str) -> Result<Vec<u8>> {
    let data = hex::decode(encoded.trim()).context("stored value is not valid hex")?;
    if data.len() < NONCE_LEN + 16 {
        bail!("stored value is too short to be a valid encrypted payload");
    }
    let (nonce_bytes, ciphertext) = data.split_at(NONCE_LEN);
    let cipher = Aes256Gcm::new(master_key.into());
    let plaintext = cipher
        .decrypt(Nonce::from_slice(nonce_bytes), ciphertext)
        .map_err(|_| anyhow::anyhow!("decryption failed: wrong key or corrupted data"))?;
    Ok(plaintext)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> [u8; 32] {
        let mut k = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut k);
        k
    }

    #[test]
    fn roundtrips() {
        let master = key();
        let secret = b"sk-provider-key-1234567890";
        let encrypted = encrypt(&master, secret).unwrap();
        assert_ne!(encrypted.as_bytes(), secret);
        let decrypted = decrypt(&master, &encrypted).unwrap();
        assert_eq!(decrypted, secret);
    }

    #[test]
    fn different_nonce_each_time() {
        let master = key();
        let secret = b"same-secret";
        let a = encrypt(&master, secret).unwrap();
        let b = encrypt(&master, secret).unwrap();
        assert_ne!(a, b);
        assert_eq!(decrypt(&master, &a).unwrap(), secret);
        assert_eq!(decrypt(&master, &b).unwrap(), secret);
    }

    #[test]
    fn wrong_key_fails() {
        let master = key();
        let other = key();
        let encrypted = encrypt(&master, b"secret").unwrap();
        assert!(decrypt(&other, &encrypted).is_err());
    }

    #[test]
    fn tampered_ciphertext_fails() {
        let master = key();
        let mut encrypted = encrypt(&master, b"secret").unwrap();
        let last = encrypted.pop().expect("non-empty");
        encrypted.push(if last == '0' { '1' } else { '0' });
        assert!(decrypt(&master, &encrypted).is_err());
    }
}
