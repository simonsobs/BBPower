import argparse
import getpass
import os
import secrets

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

# Seed file layout: MAGIC + salt + nonce + encrypted seed (with 16-byte tag).
# Any change to the layout or to the scrypt settings needs a new MAGIC, since
# existing seed files could otherwise no longer be opened.
MAGIC = b"BLINDSEED1\n"
SALT_BYTES = 16
NONCE_BYTES = 12
SEED_BYTES = 32
SCRYPT_SETTINGS = {'n': 2**17, 'r': 8, 'p': 1}  # 128 MB per attempt
MIN_PASSPHRASE = 12


def _get_cipher(passphrase, salt):
    """
    Returns the AES-256-GCM cipher whose key is derived from a passphrase.
    """
    kdf = Scrypt(salt=salt, length=32, **SCRYPT_SETTINGS)
    return AESGCM(kdf.derive(passphrase.encode('utf-8')))


def encrypt_seed(seed, passphrase):
    """
    Encrypts a seed with a passphrase. Returns the contents of a seed file.
    """
    salt = secrets.token_bytes(SALT_BYTES)
    nonce = secrets.token_bytes(NONCE_BYTES)
    cipher = _get_cipher(passphrase, salt)
    return MAGIC + salt + nonce + cipher.encrypt(nonce, seed, MAGIC)


class BBBlinding(object):
    """
    Blinding stage
    This stage manages the encrypted random seeds used to blind the analysis.
    Each seed belongs to one person, who is the only one to know its
    passphrase. Seeds are never printed, nor written to disk unencrypted.
    """
    def __init__(self, args):
        """
        Initialize from the command line arguments.

        Parameters
        ----------
        args : argparse.Namespace
            Command line arguments.
        """
        self.mode = args.mode
        self.seed_file = args.seed_file

    def ask_new_passphrase(self):
        """
        Prompt twice for a new passphrase, without displaying it.
        """
        passphrase = getpass.getpass(f"New passphrase for {self.seed_file}: ")
        if len(passphrase) < MIN_PASSPHRASE:
            raise ValueError("The passphrase must have at least "
                             f"{MIN_PASSPHRASE} characters")
        if getpass.getpass("Repeat passphrase: ") != passphrase:
            raise ValueError("The passphrases do not match")
        return passphrase

    def create(self):
        """
        Generate a random seed and store it, encrypted, in a new file that
        only its owner can read. Existing files are never overwritten.
        """
        if os.path.lexists(self.seed_file):
            raise FileExistsError(f"{self.seed_file} already exists")
        passphrase = self.ask_new_passphrase()
        contents = encrypt_seed(secrets.token_bytes(SEED_BYTES), passphrase)

        fd = os.open(self.seed_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(contents)
        print(f"Encrypted seed written to {self.seed_file}. "
              "It cannot be recovered if you lose the passphrase.")

    def run(self):
        """
        Execute the selected mode.
        """
        if self.mode == 'create':
            self.create()
        else:
            raise ValueError("Unknown mode")


def main(args):
    """
    Execute the BBBlinding stage with arguments args:
        * mode: string.
          What to do. 'create' generates one new encrypted seed.
        * seed_file: string.
          Path to the encrypted seed file.
    """
    blinding = BBBlinding(args)
    blinding.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="BBPower blinding")
    parser.add_argument(
        "--mode", type=str, required=True, choices=['create'],
        help="'create' generates one new encrypted seed"
    )
    parser.add_argument(
        "--seed_file", type=str, required=True,
        help="Path to the encrypted seed file"
    )

    args = parser.parse_args()
    main(args)
