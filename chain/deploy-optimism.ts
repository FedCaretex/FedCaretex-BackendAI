/**
 * Skrip TypeScript untuk men-deploy kontrak AuditTrail.sol ke jaringan Optimism Layer-2
 * (Optimism Sepolia Testnet, Optimism Mainnet, atau Local Optimism/Hardhat Devnet).
 *
 * Cara pakai:
 *   npx ts-node deploy-optimism.ts --network optimism-sepolia
 *   npx ts-node deploy-optimism.ts --network local
 */
import * as fs from "fs";
import * as path from "path";
import { compileAuditTrail } from "./compile";

export interface OptimismNetworkConfig {
  name: string;
  chainId: number;
  rpcUrl: string;
  explorerUrl?: string;
}

export const OPTIMISM_NETWORKS: Record<string, OptimismNetworkConfig> = {
  "optimism-sepolia": {
    name: "Optimism Sepolia (Layer-2 Testnet)",
    chainId: 11155420,
    rpcUrl: process.env.LEDGER_RPC_URL || "https://sepolia.optimism.io",
    explorerUrl: "https://sepolia-optimism.etherscan.io",
  },
  "optimism-mainnet": {
    name: "Optimism Mainnet (Layer-2)",
    chainId: 10,
    rpcUrl: process.env.LEDGER_RPC_URL || "https://mainnet.optimism.io",
    explorerUrl: "https://optimistic.etherscan.io",
  },
  local: {
    name: "Local Hardhat / Optimism Devnet",
    chainId: 31337,
    rpcUrl: process.env.LEDGER_RPC_URL || "http://127.0.0.1:8545",
  },
};

export interface DeploymentMetadata {
  network: string;
  chainId: number;
  rpcUrl: string;
  contractAddress: string;
  gatewayAddress: string;
  deployTxHash: string;
  deployGasUsed: number;
  explorerUrl?: string;
  deployedAt: string;
}

async function rpcCall(rpcUrl: string, method: string, params: unknown[] = []): Promise<any> {
  const res = await fetch(rpcUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
  });
  const json: any = await res.json();
  if (json.error) {
    throw new Error(`RPC Error (${method}): ${json.error.message}`);
  }
  return json.result;
}

function encodeAddressParam(addr: string): string {
  return addr.toLowerCase().replace(/^0x/, "").padStart(64, "0");
}

async function main() {
  const args = process.argv.slice(2);
  const netIdx = args.indexOf("--network");
  const netKey = netIdx >= 0 && args[netIdx + 1] ? args[netIdx + 1] : "local";
  const netCfg = OPTIMISM_NETWORKS[netKey] || OPTIMISM_NETWORKS.local;

  console.log("==========================================================");
  console.log(`FedCaretex Blockchain Deployer (TypeScript + Optimism L2)`);
  console.log(`Target Network : ${netCfg.name}`);
  console.log(`Chain ID       : ${netCfg.chainId}`);
  console.log(`RPC Endpoint   : ${netCfg.rpcUrl}`);
  console.log("==========================================================");

  const artifact = compileAuditTrail();

  const chainIdHex: string = await rpcCall(netCfg.rpcUrl, "eth_chainId");
  const actualChainId = parseInt(chainIdHex, 16);
  const accounts: string[] = await rpcCall(netCfg.rpcUrl, "eth_accounts");

  if (!accounts || accounts.length === 0) {
    console.log(
      "Catatan: Untuk public RPC Optimism Sepolia tanpa unlocked account, gunakan LEDGER_PRIVATE_KEY di .env atau jalankan via Hardhat (--network optimismSepolia)."
    );
    return;
  }

  const gateway = accounts[0];
  const deployData = artifact.bytecode + encodeAddressParam(gateway);

  const txHash: string = await rpcCall(netCfg.rpcUrl, "eth_sendTransaction", [
    {
      from: gateway,
      data: deployData,
      gas: "0x2DC6C0", // 3,000,000 gas limit
    },
  ]);

  let receipt: any = null;
  for (let i = 0; i < 30; i++) {
    receipt = await rpcCall(netCfg.rpcUrl, "eth_getTransactionReceipt", [txHash]);
    if (receipt) break;
    await new Promise((r) => setTimeout(r, 500));
  }

  if (!receipt || !receipt.contractAddress) {
    throw new Error("Gagal mendapatkan receipt deployment kontrak AuditTrail.sol");
  }

  const gasUsed = parseInt(receipt.gasUsed, 16);
  const meta: DeploymentMetadata = {
    network: netKey,
    chainId: actualChainId,
    rpcUrl: netCfg.rpcUrl,
    contractAddress: receipt.contractAddress,
    gatewayAddress: gateway,
    deployTxHash: txHash,
    deployGasUsed: gasUsed,
    explorerUrl: netCfg.explorerUrl
      ? `${netCfg.explorerUrl}/address/${receipt.contractAddress}`
      : undefined,
    deployedAt: new Date().toISOString(),
  };

  const outPath = path.join(__dirname, "build", "deployment.json");
  fs.writeFileSync(outPath, JSON.stringify(meta, null, 2));

  console.log(`Contract Address : ${meta.contractAddress}`);
  console.log(`Gateway Address  : ${meta.gatewayAddress}`);
  console.log(`Deploy Gas Used  : ${meta.deployGasUsed.toLocaleString()} gas`);
  console.log(`Transaction Hash : ${meta.deployTxHash}`);
  if (meta.explorerUrl) {
    console.log(`Explorer URL     : ${meta.explorerUrl}`);
  }
  console.log(`Saved metadata   : ${outPath}`);
}

if (require.main === module) {
  main().catch((err) => {
    console.error("Deployment failed:", err.message);
    process.exit(1);
  });
}
