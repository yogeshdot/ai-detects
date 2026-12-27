"""Central configuration for the Unified AI Banking Risk & Policy Co-Pilot."""

from __future__ import annotations

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SQL_SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
POLICY_CORPUS_DIR = DATA_DIR / "policy_corpus"
TABLEAU_DIR = DATA_DIR / "tableau"
DB_PATH = DATA_DIR / "banking_risk.db"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
TRACKING_DIR = ARTIFACTS_DIR / "tracking"
MLFLOW_DIR = TRACKING_DIR / "mlruns"
WANDB_DIR = TRACKING_DIR / "wandb"
LOCAL_RUNS_DIR = TRACKING_DIR / "runs"

DOCS_DIR = PROJECT_ROOT / "docs"

# Reproducibility & dataset sizes
RANDOM_SEED = 42
N_TRANSACTIONS = 20_000
N_CUSTOMERS = 2_500
N_LOAN_APPLICATIONS = 5_000

# Train/test split ratios (zero leakage)
FRAUD_TEST_RATIO = 0.20   # chronological: latest 20% of timestamps held out
CREDIT_TEST_RATIO = 0.20  # stratified by applicant_id (1 row per applicant)

# Alert bands & decision thresholds (advisory only — never auto-block/auto-reject)
FRAUD_LOW_THRESHOLD = 0.30
FRAUD_HIGH_THRESHOLD = 0.70

CREDIT_DEFAULT_THRESHOLD = 0.35
CREDIT_HIGH_RISK_THRESHOLD = 0.60

# Grounded RAG refusal threshold
RAG_MIN_CONFIDENCE = 0.24
RAG_TOP_K = 4

# Governance notices (attached to every API response, UI tab, and report)
GOVERNANCE_NOTICE = (
    "ADVISORY ONLY — PROTOTYPE SIMULATION: This output is generated from synthetic data "
    "to support human-in-the-loop analyst review. It does not automatically block payments, "
    "reject loans, or represent a regulatory/compliance determination. Final decisions "
    "require qualified human review."
)

# Synthetic cohort labels strictly reserved for post-hoc fairness auditing
AUDIT_GROUP_COLUMN = "synthetic_group"
SYNTHETIC_AUDIT_GROUPS = ["Group_A", "Group_B", "Group_C", "Group_D"]

# Allowed categorical domains
FRAUD_CHANNELS = ["online", "pos", "atm", "wire", "mobile"]
FRAUD_MERCHANT_CATEGORIES = [
    "grocery",
    "retail",
    "travel",
    "crypto",
    "electronics",
    "dining",
    "utility",
    "gaming",
]


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        POLICY_CORPUS_DIR,
        TABLEAU_DIR,
        ARTIFACTS_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        TRACKING_DIR,
        MLFLOW_DIR,
        WANDB_DIR,
        LOCAL_RUNS_DIR,
        DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
