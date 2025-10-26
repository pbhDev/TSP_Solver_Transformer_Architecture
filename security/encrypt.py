import os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend

def encrypt_model(file_path, key, config, salt=None):
    """
    Encrypt a saved PyTorch model using AES-GCM, add an encryption marker,
    and delete the original unencrypted file.

    Args:
        file_path (str): Path to the model file to encrypt.
        key (bytes): Encryption key (must be 32 bytes for AES-256).
        salt (bytes, optional): Salt for key derivation (16 bytes). Defaults to random.

    Returns:
        (bytes, bytes): Encrypted data and nonce.
    """
    if salt is None:
        salt = os.urandom(16)  # Generate random salt

    # Derive a key using PBKDF2
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=100000,
        backend=default_backend(),
    )
    derived_key = kdf.derive(key)

    # Read the model data
    with open(file_path, "rb") as f:
        model_data = f.read()

    # Encrypt using AES-GCM
    nonce = os.urandom(12)  # Random nonce
    cipher = Cipher(algorithms.AES(derived_key), modes.GCM(nonce), backend=default_backend())
    encryptor = cipher.encryptor()
    encrypted_data = encryptor.update(model_data) + encryptor.finalize()

    # Add an encryption marker and save the encrypted file
    encrypted_file_path = file_path # + ".enc"
    with open(encrypted_file_path, "wb") as f:
        f.write(b"ENCRYPTED" + salt + nonce + encryptor.tag + encrypted_data)
        config.model_path = encrypted_file_path

    return salt, nonce
