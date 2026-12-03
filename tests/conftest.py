import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Isolasi: database SQLite sementara + PBKDF2 cepat + data sintetis untuk pengujian cepat
os.environ["DATASET_CSV"] = ""
os.environ["ADMIN_TOKEN"] = ""
os.environ["AGGREGATOR"] = "fedavg"
os.environ["MAX_EXAMPLES_PER_CLIENT"] = "0"
os.environ["LEDGER"] = "simulated"
os.environ["LEDGER_RPC_URL"] = ""
os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp(prefix='fedcaretex-test-')}/t.db")
os.environ.setdefault("PBKDF2_ITERATIONS", "1000")
os.environ.setdefault("RATE_LIMIT_PER_MIN", "0")
os.environ.setdefault("APP_ENV", "dev")
