import torch
import io  
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend
from security.encrypt import encrypt_model
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend


def decrypt_model(encrypted_file_path, key, config):
    """
    Decrypt an encrypted PyTorch model using AES-GCM, validate encryption marker,
    and return it in a format compatible with torch.load.

    Args:
        encrypted_file_path (str): Path to the model file.
        key (str): Encryption key (must be 32 bytes for AES-256 as a string).
        config (object): Configuration object with necessary parameters.

    Returns:
        dict: Decrypted model state_dict.
    """
    device = config.device
  
        
    key = key.encode("utf-8")
    try:
        with open(encrypted_file_path, "rb") as f:
            encrypted_data = f.read()

        # Check for the encryption marker
        if not encrypted_data.startswith(b"ENCRYPTED"):
            print("The model file is not encrypted. Returning as is.")
            
            return True

        # Remove the encryption marker
        encrypted_data = encrypted_data[len(b"ENCRYPTED"):]

        # Extract salt, nonce, tag, and ciphertext
        salt = encrypted_data[:16]
        nonce = encrypted_data[16:28]
        tag = encrypted_data[28:44]
        ciphertext = encrypted_data[44:]
    
        # Derive the key
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
            backend=default_backend(),
        )
        derived_key = kdf.derive(key)
    
        # Decrypt using AES-GCM
        cipher = Cipher(algorithms.AES(derived_key), modes.GCM(nonce, tag), backend=default_backend())
        decryptor = cipher.decryptor()
        decrypted_data = decryptor.update(ciphertext) + decryptor.finalize()

        # overwrite the existing file
        with open(encrypted_file_path, "wb") as f:
            f.write(decrypted_data)


        return True

    except Exception as e:
        print(f"Decryption failed: {str(e)}")
        return None
