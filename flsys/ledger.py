"""
===================================================================================
MODUL ABSTRAKSI AUDIT TRAIL BLOCKCHAIN (flsys/ledger.py)
===================================================================================
Modul ini menyediakan lapisan abstraksi pencatatan jejak audit (audit trail) untuk
menjamin integritas model Federated Learning tanpa membocorkan privasi pasien.

DUA IMPLEMENTASI YANG TERSEDIA:
1. SimulatedLedger:
   Implementasi hash-chain in-memory (setiap blok memuat prev_hash blok sebelumnya).
   Sangat cepat, cocok untuk eksperimen lokal simulasi (E1 s.d. E5) dan unit testing.
   
2. EvmLedger:
   Terhubung langsung ke Smart Contract Solidity ('AuditTrail.sol') via Web3.py.
   Mendukung jaringan Ethereum/Optimism L2 (Mainnet, Sepolia Testnet, Anvil/Hardhat).

ATURAN KONSENSUS YANG DITEGAKKAN:
- Zero-Data On-Chain: Hanya hash SHA-256 dan nomor versi yang dicatat, bukan data medis/bobot.
- Non-Duplikasi: Satu klien hanya bisa mencatat satu kali pada ronde yang sama.
- Validasi Hash: Hash nol (0x000...) ditolak.
- Stempel Waktu Objektif: Timestamp diambil dari waktu penambangan blok (block.timestamp).
===================================================================================
"""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LedgerResult:
    """Struktur data hasil eksekusi transaksi ke ledger/blockchain."""
    ok: bool                      # Status keberhasilan transaksi (True jika sukses, False jika gagal)
    latency_s: float = 0.0        # Waktu yang dibutuhkan untuk mencatat transaksi (detik)
    gas: int | None = None        # Jumlah gas Ethereum yang dihabiskan transaksi (None jika simulasi)
    reason: str = ""              # Alasan kegagalan jika transaksi ditolak/revert
    tx_hash: str | None = None    # Hash transaksi heksadesimal blockchain (0x...)


class Ledger(ABC):
    """Kelas dasar abstrak (Interface) untuk pencatatan jejak audit."""
    kind: str = "abstract"

    @abstractmethod
    def submit_model_update(
        self, round_id: int, client_id: bytes, model_version: int, hash_hex: str
    ) -> LedgerResult:
        """Mencatat komitmen hash pembaruan model dari klien tertentu pada ronde round_id."""
        ...

    @abstractmethod
    def submit_global_model(
        self, round_id: int, model_version: int, hash_hex: str
    ) -> LedgerResult:
        """Mencatat hash resmi model global hasil agregasi server pada ronde round_id."""
        ...

    @abstractmethod
    def verify_integrity(self, round_id: int, client_id: bytes, hash_hex: str) -> bool:
        """Memverifikasi apakah hash update klien cocok dengan yang tercatat di ledger."""
        ...

    @abstractmethod
    def verify_global(self, round_id: int, hash_hex: str) -> bool:
        """Memverifikasi apakah hash model global cocok dengan yang tercatat di ledger."""
        ...

    @abstractmethod
    def get_audit_trail(self, round_id: int) -> list[dict]:
        """Mengambil seluruh riwayat catatan hash klien yang berpartisipasi pada ronde round_id."""
        ...


class SimulatedLedger(Ledger):
    """
    Implementasi Blockchain Simulasi (Hash-Chain In-Memory).
    Setiap blok memuat prev_hash dari blok sebelumnya, sehingga manipulasi blok lama
    akan otomatis merusak integritas seluruh rantai (tamper-evident).
    """
    kind = "simulated-hashchain"

    def __init__(self):
        self._updates: dict[tuple[int, bytes], dict] = {}
        self._order: dict[int, list[bytes]] = {}
        self._globals: dict[int, dict] = {}
        self.chain: list[dict] = []
        self.paused: bool = False
        self.revoked_clients: set[bytes] = set()

    def pause(self) -> LedgerResult:
        self.paused = True
        return LedgerResult(True)

    def unpause(self) -> LedgerResult:
        self.paused = False
        return LedgerResult(True)

    def revoke_client(self, client_id: bytes) -> LedgerResult:
        self.revoked_clients.add(client_id)
        return LedgerResult(True)

    def verify_chain(self) -> bool:
        return self.chain_is_valid()

    def submit_round_batch(
        self,
        round_id: int,
        model_version: int,
        updates_root_hex: str,
        global_hash_hex: str,
        client_count: int,
    ) -> LedgerResult:
        t0 = time.perf_counter()
        if self.paused:
            return LedgerResult(False, 0, None, "ContractPaused")
        if set(updates_root_hex) == {"0"} or set(global_hash_hex) == {"0"}:
            return LedgerResult(False, 0, None, "ZeroHash")
        if round_id in self._globals:
            return LedgerResult(False, 0, None, "AlreadyRecorded")
        rec = {
            "hash": global_hash_hex,
            "updates_root": updates_root_hex,
            "client_count": client_count,
            "model_version": model_version,
            "timestamp": int(time.time()),
        }
        self._globals[round_id] = rec
        self._append({"type": "batch", "round": round_id, **rec})
        return LedgerResult(True, time.perf_counter() - t0)

    def _append(self, payload: dict):
        """Menambahkan blok baru ke rantai dengan mengikat hash blok sebelumnya."""
        prev = self.chain[-1]["block_hash"] if self.chain else "0" * 64
        body = json.dumps(payload, sort_keys=True)
        self.chain.append(
            {
                "payload": payload,
                "prev": prev,
                "block_hash": hashlib.sha256((prev + body).encode()).hexdigest(),
            }
        )

    def chain_is_valid(self) -> bool:
        """Memverifikasi keutuhan rantai blok dari blok awal sampai akhir."""
        prev = "0" * 64
        for blk in self.chain:
            body = json.dumps(blk["payload"], sort_keys=True)
            if (
                blk["prev"] != prev
                or blk["block_hash"] != hashlib.sha256((prev + body).encode()).hexdigest()
            ):
                return False
            prev = blk["block_hash"]
        return True

    def submit_model_update(self, round_id, client_id, model_version, hash_hex):
        t0 = time.perf_counter()
        if self.paused:
            return LedgerResult(False, 0, None, "ContractPaused")
        if client_id in self.revoked_clients:
            return LedgerResult(False, 0, None, "ClientIsRevoked")
        if set(hash_hex) == {"0"}:
            return LedgerResult(False, 0, None, "ZeroHash")
        if (round_id, client_id) in self._updates:
            return LedgerResult(False, 0, None, "AlreadyRecorded")
            
        rec = {"hash": hash_hex, "model_version": model_version, "timestamp": int(time.time())}
        self._updates[(round_id, client_id)] = rec
        self._order.setdefault(round_id, []).append(client_id)
        self._append({"type": "update", "round": round_id, "client": client_id.hex(), **rec})
        return LedgerResult(True, time.perf_counter() - t0)

    def submit_global_model(self, round_id, model_version, hash_hex):
        t0 = time.perf_counter()
        if self.paused:
            return LedgerResult(False, 0, None, "ContractPaused")
        if set(hash_hex) == {"0"}:
            return LedgerResult(False, 0, None, "ZeroHash")
        if round_id in self._globals:
            return LedgerResult(False, 0, None, "AlreadyRecorded")
            
        rec = {"hash": hash_hex, "model_version": model_version, "timestamp": int(time.time())}
        self._globals[round_id] = rec
        self._append({"type": "global", "round": round_id, **rec})
        return LedgerResult(True, time.perf_counter() - t0)

    def verify_integrity(self, round_id, client_id, hash_hex):
        r = self._updates.get((round_id, client_id))
        return r is not None and r["hash"] == hash_hex

    def verify_global(self, round_id, hash_hex):
        g = self._globals.get(round_id)
        return g is not None and g["hash"] == hash_hex

    def get_audit_trail(self, round_id):
        return [
            {"client_id": c.hex(), **self._updates[(round_id, c)]}
            for c in self._order.get(round_id, [])
        ]


class EvmLedger(Ledger):
    """
    Implementasi Jejak Audit Nyata pada Smart Contract EVM via web3.py.
    Dapat terhubung ke Testnet Sepolia, Optimism Rollup (L2), atau local RPC node.
    """
    kind = "evm"

    NETWORK_NAMES = {
        10: "optimism-mainnet",
        11155420: "optimism-sepolia",
        11155111: "ethereum-sepolia",
        31337: "hardhat-local",
        1337: "local-devnet",
    }

    EXPLORER_URLS = {
        10: "https://optimistic.etherscan.io",
        11155420: "https://sepolia-optimism.etherscan.io",
        11155111: "https://sepolia.etherscan.io",
    }

    def __init__(
        self,
        rpc_url: str | None = None,
        artifact: str | Path = Path(__file__).resolve().parents[1]
        / "chain"
        / "build"
        / "AuditTrail.json",
        contract_address: str | None = None,
        private_key: str | None = None,
        optimized: bool = False,
    ):
        from web3 import Web3

        self.optimized = optimized
        self._gas_cache: dict[str, int] = {}
        self._private_key = private_key.strip() if private_key and private_key.strip() else None
        if rpc_url is None:
            # Gunakan EthereumTesterProvider in-process (py-evm) jika RPC URL tidak diberikan
            from web3 import EthereumTesterProvider

            self.w3 = Web3(EthereumTesterProvider())
            self.chain_id = int(self.w3.eth.chain_id)
            self.network = "py-evm-inprocess"
            self.kind = "evm-inprocess(py-evm)"
        else:
            # Terhubung ke provider HTTP RPC eksternal (misal: Infura / Alchemy / node lokal)
            self.w3 = Web3(Web3.HTTPProvider(rpc_url))
            self.chain_id = int(self.w3.eth.chain_id)
            self.network = self.NETWORK_NAMES.get(self.chain_id, f"evm-chain-{self.chain_id}")
            self.kind = f"evm-{self.network}({rpc_url})"

        art = json.loads(Path(artifact).read_text())
        DEFAULT_DEV_KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"

        # Tentukan alamat gateway penandatangan transaksi
        if self._private_key:
            acct = self.w3.eth.account.from_key(self._private_key)
            self.gateway = acct.address
        elif self.w3.eth.accounts and len(self.w3.eth.accounts) > 0:
            self.gateway = self.w3.eth.accounts[0]
        else:
            self._private_key = DEFAULT_DEV_KEY
            acct = self.w3.eth.account.from_key(self._private_key)
            self.gateway = acct.address

        # Muat kontrak yang sudah ada atau deploy kontrak baru
        if contract_address and contract_address.strip():
            self.contract_address = self.w3.to_checksum_address(contract_address.strip())
            self.deploy_gas = 0
            self.c = self.w3.eth.contract(address=self.contract_address, abi=art["abi"])
        else:
            factory = self.w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
            rc = self._transact_or_sign(factory.constructor(self.gateway))
            self.deploy_gas = rc.gasUsed
            self.contract_address = rc.contractAddress
            self.c = self.w3.eth.contract(address=rc.contractAddress, abi=art["abi"])

    def _transact_or_sign(self, fn, fn_key: str | None = None):
        """Membangun, menandatangani secara lokal, dan mengirimkan transaksi Ethereum ke blockchain."""
        if self._private_key:
            nonce = self.w3.eth.get_transaction_count(self.gateway, "pending")
            tx_params = {
                "from": self.gateway,
                "nonce": nonce,
                "chainId": self.chain_id,
            }
            balance = self.w3.eth.get_balance(self.gateway)
            gas_price = self.w3.eth.gas_price

            if self.optimized and fn_key and fn_key in self._gas_cache:
                gas_limit = self._gas_cache[fn_key]
            else:
                try:
                    gas_est = self.w3.eth.estimate_gas({**tx_params, **fn._encode_transaction_data()})
                    gas_limit = int(gas_est * 1.25)
                    if self.optimized and fn_key:
                        self._gas_cache[fn_key] = gas_limit
                except Exception:
                    gas_limit = 1_500_000

            if balance > 0 and gas_limit * gas_price > balance:
                gas_price = max(1, balance // gas_limit)

            tx_params["gasPrice"] = gas_price
            tx_params["gas"] = gas_limit

            built = fn.build_transaction(tx_params)
            signed = self.w3.eth.account.sign_transaction(built, private_key=self._private_key)
            raw_tx = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction")
            tx_hash = self.w3.eth.send_raw_transaction(raw_tx)
        else:
            tx_params = {"from": self.gateway}
            if self.optimized and fn_key:
                if fn_key not in self._gas_cache:
                    est = fn.estimate_gas({"from": self.gateway})
                    self._gas_cache[fn_key] = int(est * 1.25)
                tx_params["gas"] = self._gas_cache[fn_key]
            tx_hash = fn.transact(tx_params)
            
        return self.w3.eth.wait_for_transaction_receipt(tx_hash)

    def chain_info(self) -> dict:
        """Mengembalikan informasi metadata koneksi jaringan blockchain aktif."""
        explorer = self.EXPLORER_URLS.get(self.chain_id)
        return {
            "kind": self.kind,
            "network": self.network,
            "chain_id": self.chain_id,
            "contract_address": self.contract_address,
            "gateway": self.gateway,
            "deploy_gas": self.deploy_gas,
            "explorer_url": f"{explorer}/address/{self.contract_address}" if explorer else None,
        }

    @staticmethod
    def _b32(hex_str: str) -> bytes:
        return bytes.fromhex(hex_str)

    def _send(self, fn, fn_key: str | None = None) -> LedgerResult:
        """Helper untuk mengeksekusi method kontrak dan mencatat waktu latensi serta gas yang dipakai."""
        t0 = time.perf_counter()
        try:
            rc = self._transact_or_sign(fn, fn_key=fn_key)
            tx_hex = rc.transactionHash.hex() if hasattr(rc, "transactionHash") else None
            if tx_hex and not tx_hex.startswith("0x"):
                tx_hex = "0x" + tx_hex
            if rc.status != 1:
                return LedgerResult(
                    False, time.perf_counter() - t0, rc.gasUsed, "reverted", tx_hash=tx_hex
                )
            return LedgerResult(True, time.perf_counter() - t0, rc.gasUsed, tx_hash=tx_hex)
        except Exception as e:
            return LedgerResult(
                False, time.perf_counter() - t0, None, type(e).__name__ + ": " + str(e)[:120]
            )

    def submit_model_update(self, round_id, client_id, model_version, hash_hex):
        return self._send(
            self.c.functions.submitModelUpdate(
                round_id, client_id, model_version, self._b32(hash_hex)
            ),
            fn_key="submitModelUpdate",
        )

    def submit_global_model(self, round_id, model_version, hash_hex):
        return self._send(
            self.c.functions.submitGlobalModel(round_id, model_version, self._b32(hash_hex)),
            fn_key="submitGlobalModel",
        )

    def pause(self) -> LedgerResult:
        return self._send(self.c.functions.pause(), fn_key="pause")

    def unpause(self) -> LedgerResult:
        return self._send(self.c.functions.unpause(), fn_key="unpause")

    def revoke_client(self, client_id: bytes) -> LedgerResult:
        return self._send(self.c.functions.revokeClient(client_id), fn_key="revokeClient")

    def submit_round_batch(
        self,
        round_id: int,
        model_version: int,
        updates_root_hex: str,
        global_hash_hex: str,
        client_count: int,
    ) -> LedgerResult:
        return self._send(
            self.c.functions.submitRoundBatch(
                round_id,
                model_version,
                self._b32(updates_root_hex),
                self._b32(global_hash_hex),
                client_count,
            ),
            fn_key="submitRoundBatch",
        )

    def verify_chain(self) -> bool:
        return bool(self.c.functions.verifyChain().call())

    def get_chain_length(self) -> int:
        return int(self.c.functions.getChainLength().call())

    def verify_integrity(self, round_id, client_id, hash_hex):
        return bool(
            self.c.functions.verifyIntegrity(round_id, client_id, self._b32(hash_hex)).call()
        )

    def verify_global(self, round_id, hash_hex):
        return bool(self.c.functions.verifyGlobal(round_id, self._b32(hash_hex)).call())

    def get_audit_trail(self, round_id):
        ids, hashes, vers, ts = self.c.functions.getAuditTrail(round_id).call()
        return [
            {"client_id": i.hex(), "hash": h.hex(), "model_version": v, "timestamp": t}
            for i, h, v, t in zip(ids, hashes, vers, ts)
        ]
