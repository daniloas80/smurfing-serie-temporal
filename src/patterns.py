"""
Parser do HI-Small_Patterns.txt (AMLworld).

O arquivo descreve 370 tentativas de lavagem em 8 tipologias, no formato:

    BEGIN LAUNDERING ATTEMPT - <TIPOLOGIA>[: <detalhe>]
    <timestamp>,<from bank>,<from account>,<to bank>,<to account>,
        <amount received>,<receiving currency>,<amount paid>,
        <payment currency>,<payment format>,<is laundering>
    ...
    END LAUNDERING ATTEMPT - <TIPOLOGIA>

Gera dois DataFrames:
- attempts: 1 linha por tentativa (id, tipologia, nº transações, contas
  únicas, timestamp inicial/final, duração em horas).
- attempt_transactions: 1 linha por transação pertencente a uma tentativa,
  já com o attempt_id e a tipologia anexados (join direto com o CSV bruto
  pela chave (Timestamp, From Account, To Account, Amount Paid)).

Uso:
    python -m src.patterns
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from . import config

BEGIN_RE = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z_-]+)")
END_RE = re.compile(r"^END LAUNDERING ATTEMPT")

TRANS_COLUMNS = [
    "Timestamp", "From Bank", "From Account", "To Bank", "To Account",
    "Amount Received", "Receiving Currency", "Amount Paid",
    "Payment Currency", "Payment Format", "Is Laundering",
]


@dataclass
class _Attempt:
    attempt_id: int
    typology: str
    rows: list = field(default_factory=list)


def parse_patterns(path=config.PATTERNS_TXT) -> tuple[pd.DataFrame, pd.DataFrame]:
    attempts: list[_Attempt] = []
    current: _Attempt | None = None
    next_id = 0

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            m = BEGIN_RE.match(line)
            if m:
                current = _Attempt(attempt_id=next_id, typology=m.group(1))
                next_id += 1
                attempts.append(current)
                continue
            if END_RE.match(line):
                current = None
                continue
            if current is not None:
                parts = line.split(",")
                if len(parts) == len(TRANS_COLUMNS):
                    current.rows.append(parts)

    tx_records = []
    attempt_summaries = []
    for att in attempts:
        if not att.rows:
            continue
        df = pd.DataFrame(att.rows, columns=TRANS_COLUMNS)
        df["attempt_id"] = att.attempt_id
        df["typology"] = att.typology
        tx_records.append(df)

        ts = pd.to_datetime(df["Timestamp"])
        accounts = set(df["From Account"]) | set(df["To Account"])
        attempt_summaries.append({
            "attempt_id": att.attempt_id,
            "typology": att.typology,
            "n_transactions": len(df),
            "n_accounts": len(accounts),
            "start": ts.min(),
            "end": ts.max(),
            "duration_h": (ts.max() - ts.min()).total_seconds() / 3600,
        })

    attempt_transactions = pd.concat(tx_records, ignore_index=True)
    attempts_df = pd.DataFrame(attempt_summaries)

    for col in ("Amount Received", "Amount Paid"):
        attempt_transactions[col] = attempt_transactions[col].astype("float32")
    attempt_transactions["Is Laundering"] = attempt_transactions["Is Laundering"].astype("int8")

    return attempts_df, attempt_transactions


def main():
    attempts_df, tx_df = parse_patterns()
    attempts_df.to_csv(config.PROCESSED_DIR / "patterns_attempts.csv", index=False)
    tx_df.to_csv(config.PROCESSED_DIR / "patterns_transactions.csv", index=False)

    print(f"Tentativas totais: {len(attempts_df)}")
    print(attempts_df["typology"].value_counts())
    print()
    print(f"Transações rotuladas por tipologia (soma de n_transactions):")
    print(attempts_df.groupby("typology")["n_transactions"].sum())
    print()

    fan_out = attempts_df[attempts_df["typology"] == "FAN-OUT"]
    print(f"FAN-OUT: {len(fan_out)} tentativas, {fan_out['n_transactions'].sum()} transações")
    print(fan_out["duration_h"].describe())
    print(f"Mediana duração FAN-OUT: {fan_out['duration_h'].median():.1f} h")
    print(f"Última transação de FAN-OUT em: {fan_out['end'].max()}")

    fan_in = attempts_df[attempts_df["typology"] == "FAN-IN"]
    print(f"\nFAN-IN: {len(fan_in)} tentativas, {fan_in['n_transactions'].sum()} transações")

    print(f"\nSalvo em {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
