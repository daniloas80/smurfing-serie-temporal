"""Caminhos centrais do projeto."""
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
DATA_LINKS_DIR = PROJ_DIR / "data_links"

TRANS_CSV = DATA_LINKS_DIR / "HI-Small_Trans.csv"
PATTERNS_TXT = DATA_LINKS_DIR / "HI-Small_Patterns.txt"

RELATORIOS_DIR = PROJ_DIR / "relatorios"
FIGURAS_DIR = RELATORIOS_DIR / "figuras"
PROCESSED_DIR = PROJ_DIR / "data_processed"

for d in (RELATORIOS_DIR, FIGURAS_DIR, PROCESSED_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Colunas brutas do HI-Small_Trans.csv
RAW_COLUMNS = [
    "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
    "Amount Received", "Receiving Currency", "Amount Paid",
    "Payment Currency", "Payment Format", "Is Laundering",
]

RAW_DTYPES = {
    "From Bank": "category",
    "Account": "string",
    "To Bank": "category",
    "Account.1": "string",
    "Amount Received": "float32",
    "Receiving Currency": "category",
    "Amount Paid": "float32",
    "Payment Currency": "category",
    "Payment Format": "category",
    "Is Laundering": "int8",
}
