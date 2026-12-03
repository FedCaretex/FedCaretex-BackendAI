// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// ===================================================================================
/// KONTRAK PINTAR AUDIT TRAIL BLOCKCHAIN FEDERATED LEARNING (AuditTrail.sol)
/// ===================================================================================
/// @title AuditTrail
/// @notice Lapisan integritas terdesentralisasi untuk Federated Learning FedCaretex:
///         HANYA menyimpan komitmen hash kriptografis SHA-256 (bytes32) dan metadata
///         berukuran tetap. Sama sekali TIDAK MENYIMPAN data rekam medis pasien dan
///         TIDAK MENYIMPAN bobot model on-chain (Zero Data Privacy Leakage).
///
/// @dev Hak akses menulis dibatasi hanya untuk alamat `gateway` (server koordinator FL
///      yang telah memverifikasi tanda tangan digital Ed25519 klien secara off-chain).
///      Stempel waktu (timestamp) selalu diambil langsung dari waktu konsensus blok
///      (block.timestamp) sehingga tidak dapat dimanipulasi oleh gateway maupun klien.
/// ===================================================================================
contract AuditTrail {
    
    /// @dev Struktur data untuk mencatat pembaruan model dari satu klien pada suatu ronde
    struct UpdateRecord {
        bytes32 hash;         // Hash SHA-256 dari parameter pembaruan lokal (FLM1 bytes)
        uint32 modelVersion;  // Nomor versi model lokal saat itu
        uint64 timestamp;     // Waktu pencatatan resmi di blockchain (block.timestamp)
        bool exists;          // Penanda eksistensi untuk mencegah duplikasi catatan
    }

    /// @dev Struktur data untuk mencatat model global resmi hasil agregasi suatu ronde
    struct GlobalRecord {
        bytes32 hash;         // Hash SHA-256 dari parameter model global terkini
        uint32 modelVersion;  // Nomor versi model global baru
        uint64 timestamp;     // Waktu penerbitan model global di blockchain
        bool exists;          // Penanda eksistensi catatan
    }

    /// @notice Alamat akun Ethereum resmi milik gateway server FL
    address public immutable gateway;

    /// @dev Pemetaan: roundId => clientId (pseudonim SHA-256 public key) => UpdateRecord
    mapping(uint256 => mapping(bytes32 => UpdateRecord)) private updates;
    
    /// @dev Daftar urutan clientId yang berpartisipasi pada setiap roundId
    mapping(uint256 => bytes32[]) private roundClients;
    
    /// @dev Pemetaan: roundId => GlobalRecord model global hasil agregasi
    mapping(uint256 => GlobalRecord) private globals;

    /// @notice Event yang dipancarkan saat update klien berhasil dicatat on-chain
    event ModelUpdateSubmitted(
        uint256 indexed roundId,
        bytes32 indexed clientId,
        uint32 modelVersion,
        bytes32 hash,
        uint64 timestamp
    );

    /// @notice Event yang dipancarkan saat model global baru hasil agregasi dicatat on-chain
    event GlobalModelSubmitted(
        uint256 indexed roundId,
        uint32 modelVersion,
        bytes32 hash,
        uint64 timestamp
    );

    /// @dev Definisi custom errors untuk menghemat biaya gas EVM
    error NotGateway();       // Terjadi jika pengirim transaksi bukan gateway resmi
    error AlreadyRecorded();  // Terjadi jika klien/ronde yang sama mencoba mencatat ulang
    error ZeroHash();         // Terjadi jika hash bernilai kosong 0x000...

    /// @dev Modifier pembatas hak akses khusus gateway
    modifier onlyGateway() {
        if (msg.sender != gateway) revert NotGateway();
        _;
    }

    /// @notice Inisialisasi kontrak pintar dengan menetapkan alamat gateway server resmi
    constructor(address _gateway) {
        gateway = _gateway;
    }

    /// @notice Mencatat hash update model lokal dari satu klien pada ronde tertentu.
    /// @param roundId Nomor ronde federasi berjalan
    /// @param clientId Pseudonim 32-byte (hash SHA-256 dari Ed25519 public key klien)
    /// @param modelVersion Nomor versi model yang digunakan klien
    /// @param hash Nilai hash SHA-256 dari payload parameter biner FLM1
    function submitModelUpdate(
        uint256 roundId,
        bytes32 clientId,
        uint32 modelVersion,
        bytes32 hash
    ) external onlyGateway whenNotPaused {
        if (revokedClients[clientId]) revert ClientIsRevoked();
        if (hash == bytes32(0)) revert ZeroHash();
        if (updates[roundId][clientId].exists) revert AlreadyRecorded();
        
        uint64 ts = uint64(block.timestamp);
        updates[roundId][clientId] = UpdateRecord(hash, modelVersion, ts, true);
        roundClients[roundId].push(clientId);
        
        emit ModelUpdateSubmitted(roundId, clientId, modelVersion, hash, ts);
    }

    /// @notice Mencatat hash model global resmi setelah server menyelesaikan agregasi ronde.
    /// @param roundId Nomor ronde federasi yang baru selesai
    /// @param modelVersion Nomor versi model global baru yang diterbitkan
    /// @param hash Nilai hash SHA-256 dari parameter model global baru
    function submitGlobalModel(
        uint256 roundId,
        uint32 modelVersion,
        bytes32 hash
    ) external onlyGateway whenNotPaused {
        if (hash == bytes32(0)) revert ZeroHash();
        if (globals[roundId].exists) revert AlreadyRecorded();
        
        uint64 ts = uint64(block.timestamp);
        globals[roundId] = GlobalRecord(hash, modelVersion, ts, true);
        
        emit GlobalModelSubmitted(roundId, modelVersion, hash, ts);
    }

    /// @notice Memverifikasi apakah hash update klien cocok dengan komitmen yang tercatat di blockchain.
    /// @dev Fungsi view (bebas biaya gas, dapat dipanggil oleh publik / auditor independen).
    function verifyIntegrity(
        uint256 roundId,
        bytes32 clientId,
        bytes32 hash
    ) external view returns (bool) {
        UpdateRecord storage r = updates[roundId][clientId];
        return r.exists && r.hash == hash;
    }

    /// @notice Memverifikasi apakah hash model global yang diunduh pengguna sah dan cocok dengan blockchain.
    /// @dev Fungsi view bebas biaya gas untuk verifikasi on-device di smartphone.
    function verifyGlobal(uint256 roundId, bytes32 hash) external view returns (bool) {
        GlobalRecord storage g = globals[roundId];
        return g.exists && g.hash == hash;
    }

    /// @notice Mengambil seluruh jejak audit catatan update klien pada ronde tertentu untuk kebutuhan audit pasca-hoc.
    function getAuditTrail(uint256 roundId)
        external
        view
        returns (
            bytes32[] memory clientIds,
            bytes32[] memory hashes,
            uint32[] memory modelVersions,
            uint64[] memory timestamps
        )
    {
        bytes32[] storage ids = roundClients[roundId];
        uint256 n = ids.length;
        clientIds = new bytes32[](n);
        hashes = new bytes32[](n);
        modelVersions = new uint32[](n);
        timestamps = new uint64[](n);
        
        for (uint256 i = 0; i < n; i++) {
            UpdateRecord storage r = updates[roundId][ids[i]];
            clientIds[i] = ids[i];
            hashes[i] = r.hash;
            modelVersions[i] = r.modelVersion;
            timestamps[i] = r.timestamp;
        }
    }

    /// @notice Mengambil rekaman model global pada suatu ronde tertentu.
    function getGlobalModel(uint256 roundId)
        external
        view
        returns (bytes32 hash, uint32 modelVersion, uint64 timestamp, bool exists)
    {
        GlobalRecord storage g = globals[roundId];
        return (g.hash, g.modelVersion, g.timestamp, g.exists);
    }

    bool public paused;
    mapping(bytes32 => bool) public revokedClients;

    struct ChainBlock {
        uint256 roundId;
        bytes32 contentHash;
        bytes32 previousHash;
        uint64 timestamp;
    }
    ChainBlock[] public auditChain;

    event Paused(uint64 timestamp);
    event Unpaused(uint64 timestamp);
    event ClientRevoked(bytes32 indexed clientId, uint64 timestamp);
    event RoundBatchCommitted(
        uint256 indexed roundId,
        uint32 modelVersion,
        bytes32 updatesRoot,
        bytes32 globalHash,
        uint16 clientCount,
        uint64 timestamp
    );
    error ContractPaused();
    error ClientIsRevoked();
    modifier whenNotPaused() {
        if (paused) revert ContractPaused();
        _;
    }
    function pause() external onlyGateway {
        paused = true;
        emit Paused(uint64(block.timestamp));
    }
    function unpause() external onlyGateway {
        paused = false;
        emit Unpaused(uint64(block.timestamp));
    }
    function revokeClient(bytes32 clientId) external onlyGateway {
        revokedClients[clientId] = true;
        emit ClientRevoked(clientId, uint64(block.timestamp));
    }
    /// @notice Mode O(1) per ronde (adaptasi FLBL2): 1 transaksi merangkum seluruh klien + model global
    function submitRoundBatch(
        uint256 roundId,
        uint32 modelVersion,
        bytes32 updatesRoot,   // SHA-256 gabungan hash seluruh update klien pada ronde ini
        bytes32 globalHash,
        uint16 clientCount
    ) external onlyGateway whenNotPaused {
        if (updatesRoot == bytes32(0) || globalHash == bytes32(0)) revert ZeroHash();
        if (globals[roundId].exists) revert AlreadyRecorded();
        uint64 ts = uint64(block.timestamp);
        globals[roundId] = GlobalRecord(globalHash, modelVersion, ts, true);
        bytes32 prev = auditChain.length == 0
            ? bytes32(0)
            : auditChain[auditChain.length - 1].contentHash;
        bytes32 content = keccak256(abi.encodePacked(roundId, updatesRoot, globalHash, prev));
        auditChain.push(ChainBlock(roundId, content, prev, ts));
        emit RoundBatchCommitted(roundId, modelVersion, updatesRoot, globalHash, clientCount, ts);
    }
    /// @notice Jumlah blok pada rantai audit batch.
    function getChainLength() external view returns (uint256) {
        return auditChain.length;
    }

    /// @notice Verifikasi keutuhan rantai hash langsung on-chain (seperti FLBL2.verifyChain)
    function verifyChain() external view returns (bool) {
        for (uint256 i = 1; i < auditChain.length; i++) {
            if (auditChain[i].previousHash != auditChain[i - 1].contentHash) {
                return false;
            }
        }
        return true;
    }
}