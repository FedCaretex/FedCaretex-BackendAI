"""
===================================================================================
MODUL IDENTITAS & TANDA TANGAN KRIPTOGRAFIS Ed25519 (flsys/identity.py)
===================================================================================
Modul ini mengimplementasikan kriptografi kunci publik asimetris kurva eliptik Ed25519
(Edwards-curve Digital Signature Algorithm).

MEKANISME IDENTITAS PSEUDONIM & VERIFIKASI INTEGRITAS:
1. Setiap gawai klien memiliki pasangan kunci (Public Key & Private Key) Ed25519.
2. Identitas Klien (client_id): Dihasilkan dari hash SHA-256 atas Public Key klien (32 byte).
   Ini bertindak sebagai pseudonim yang aman tanpa membocorkan identitas pribadi pasien.
3. Pesan yang Ditandatangani:
     Message = round_id (uint64 big-endian) || hash_hex (32 byte SHA-256 payload)
4. Tanda Tangan Digital (Digital Signature):
     Signature = Sign_PrivateKey(Message)
5. Verifikasi di Gateway Server:
     Gateway memvalidasi tanda tangan tersebut menggunakan Public Key klien terdaftar.
     Jika valid, server yakin bahwa:
       - Update benar-benar berasal dari klien resmi yang terdaftar.
       - Payload update belum pernah diubah di tengah jalan oleh penyerang (Man-in-the-Middle).
       - Update ditujukan tepat untuk ronde yang sedang berjalan (mencegah Replay Attack).
===================================================================================
"""

from __future__ import annotations

import hashlib
import struct

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def _msg(round_id: int, hash_hex: str) -> bytes:
    """
    Menyusun payload pesan kanonik yang ditandatangani:
      8 byte round_id (uint64 big-endian '>Q') + 32 byte biner hash payload model.
    """
    return struct.pack(">Q", round_id) + bytes.fromhex(hash_hex)


class ClientIdentity:
    """
    Representasi identitas kriptografis klien lokal (smartphone).
    Di perangkat Android riil, kunci privat (_sk) disimpan aman di Android Keystore / iOS Keychain.
    """
    def __init__(self, seed: bytes | None = None):
        if seed is not None:
            # Bangkitkan kunci deterministik dari seed (berguna untuk simulasi & unit testing)
            self._sk = Ed25519PrivateKey.from_private_bytes(hashlib.sha256(seed).digest())
        else:
            # Bangkitkan pasangan kunci acak baru yang aman
            self._sk = Ed25519PrivateKey.generate()
            
        # Ekstrak 32 byte Raw Public Key
        self.public_key: bytes = self._sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        # Client ID adalah hash SHA-256 dari Public Key (panjang 32 byte)
        self.client_id: bytes = hashlib.sha256(self.public_key).digest()

    def sign(self, round_id: int, hash_hex: str) -> bytes:
        """
        Menandatangani komitmen (round_id || hash_hex) menggunakan kunci privat klien.
        Mengembalikan tanda tangan digital berukuran 64 byte.
        """
        return self._sk.sign(_msg(round_id, hash_hex))


def verify_signature(public_key: bytes, round_id: int, hash_hex: str, sig: bytes) -> bool:
    """
    Memverifikasi keabsahan tanda tangan digital Ed25519 di sisi server.
    Mengembalikan True jika tanda tangan sah, atau False jika palsu/rusak.
    """
    try:
        # Rekonstruksi objek public key dari 32 byte data mentah dan verifikasi signature
        Ed25519PublicKey.from_public_bytes(public_key).verify(sig, _msg(round_id, hash_hex))
        return True
    except (InvalidSignature, ValueError):
        # Tanda tangan tidak cocok atau format kunci tidak valid
        return False
