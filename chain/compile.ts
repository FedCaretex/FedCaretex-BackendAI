// Kompilasi AuditTrail.sol memakai TypeScript + solc (EVM target: Paris / Optimism Bedrock compatible)
// Output: build/AuditTrail.json { abi, bytecode }
import * as fs from "fs";
import * as path from "path";
// eslint-disable-next-line @typescript-eslint/no-var-requires
const solc = require("solc");

interface SolcError {
  severity: "error" | "warning" | "info";
  formattedMessage: string;
}

interface SolcOutput {
  errors?: SolcError[];
  contracts: {
    [fileName: string]: {
      [contractName: string]: {
        abi: unknown[];
        evm: {
          bytecode: {
            object: string;
          };
        };
      };
    };
  };
}

export function compileAuditTrail(): { abi: unknown[]; bytecode: string } {
  const contractPath = path.join(__dirname, "contracts", "AuditTrail.sol");
  const src = fs.readFileSync(contractPath, "utf8");

  const input = {
    language: "Solidity",
    sources: { "AuditTrail.sol": { content: src } },
    settings: {
      optimizer: { enabled: true, runs: 200 },
      evmVersion: "paris", // Kompatibel penuh dengan Optimism Bedrock (OP Stack) & Ethereum L1
      outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } },
    },
  };

  const out: SolcOutput = JSON.parse(solc.compile(JSON.stringify(input)));
  const errs = (out.errors || []).filter((e) => e.severity === "error");
  (out.errors || []).forEach((e) => console.error(e.formattedMessage));
  if (errs.length > 0) {
    process.exit(1);
  }

  const c = out.contracts["AuditTrail.sol"]["AuditTrail"];
  const artifact = {
    abi: c.abi,
    bytecode: "0x" + c.evm.bytecode.object,
  };

  const buildDir = path.join(__dirname, "build");
  fs.mkdirSync(buildDir, { recursive: true });
  fs.writeFileSync(
    path.join(buildDir, "AuditTrail.json"),
    JSON.stringify(artifact, null, 2)
  );
  console.log(
    `[TypeScript Compiler] OK: build/AuditTrail.json (${c.evm.bytecode.object.length / 2} bytes, Optimism Bedrock ready)`
  );
  return artifact;
}

if (require.main === module) {
  compileAuditTrail();
}
