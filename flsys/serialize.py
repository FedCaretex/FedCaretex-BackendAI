"""
===================================================================================
MODUL SERIALISASI KANONIK BINER & HASHING SHA-256 (flsys/serialize.py)
===================================================================================
Modul ini mendefinisikan protokol biner kanonik bernama 'FLM1' untuk serialisasi model.
Format ini dirancang deterministik agar representasi byte dan hash kriptografis SHA-256
identik byte-per-byte antara Backend Python dan Aplikasi Mobile Flutter (Dart).

STRUKTUR FORMAT BINER FLM1:
  - Header Magic (4 byte ASCII)      : b"FLM1" (0x46, 0x4C, 0x4D, 0x31)
  - Jumlah Parameter n (4 byte uint32): format little-endian ('<I')
  - Data Parameter (n * 4 byte float32): n bilangan float32 little-endian ('<f4')
  
TOTAL UKURAN PAYLOAD MODEL FLM1:
  Ukuran = 4 byte (Header) + 4 byte (Count) + 1.057 * 4 byte = 4.236 Byte (~4,13 KB).
  Sangat hemat kuota internet dan efisien untuk komunikasi jaringan seluler.
===================================================================================
"""

from __future__ import annotations

import hashlib
import struct
import numpy as np

# Header pengenal berkas biner Federated Learning Model versi 1
MAGIC = b"FLM1"


def to_canonical_bytes(flat: np.ndarray) -> bytes:
    """
    Mengubah array 1D parameter model (bobot dan bias) menjadi representasi byte biner kanonik FLM1.
    
    Langkah:
    1. Pastikan memori array kontigu berformat float32 little-endian ('<f4').
    2. Tempelkan magic header b"FLM1".
    3. Sisipkan panjang elemen n sebagai uint32 little-endian ('<I').
    4. Gabungkan raw bytes dari data parameter.
    """
    # Pastikan data array tersusun kontigu dalam memori dengan format little-endian float32
    a = np.ascontiguousarray(flat, dtype="<f4")
    # Susun: Magic (4B) + Panjang Array (4B) + Raw Byte Data (n*4B)
    return MAGIC + struct.pack("<I", a.size) + a.tobytes()


def from_canonical_bytes(b: bytes) -> np.ndarray:
    """
    Membaca (deserialize) buffer byte biner FLM1 kembali menjadi array NumPy 1D float32.
    Melakukan validasi ketat terhadap integritas header dan ukuran panjang byte.
    """
    # 1. Validasi header minimal dan kecocokan magic string "FLM1"
    if len(b) < 8 or b[:4] != MAGIC:
        raise ValueError("Header payload biner tidak valid: harus diawali magic 'FLM1'")
        
    # 2. Ekstrak jumlah elemen parameter n
    (n,) = struct.unpack("<I", b[4:8])
    
    # 3. Validasi panjang buffer (harus tepat 8 byte header + 4 byte per parameter)
    if len(b) != 8 + 4 * n:
        raise ValueError(
            f"Panjang payload ({len(b)} byte) tidak cocok dengan klaim header (harus {8 + 4 * n} byte)"
        )
        
    # 4. Rekonstruksi array NumPy dari sisa byte payload
    return np.frombuffer(b[8:], dtype="<f4").astype(np.float32)


def sha256_hex(b: bytes) -> str:
    """
    Menghitung digest hash kriptografis SHA-256 dari byte data dan mengembalikan string heksadesimal 64 karakter.
    Digunakan sebagai bukti integritas (commitment) yang dicatat ke blockchain.
    """
    return hashlib.sha256(b).hexdigest()


def hash_params(flat: np.ndarray) -> str:
    """
    Menghitung hash SHA-256 langsung dari vektor parameter flat model.
    Alur: Parameter Array -> Canonical Bytes (FLM1) -> SHA-256 Hex Digest.
    """
    return sha256_hex(to_canonical_bytes(flat))
