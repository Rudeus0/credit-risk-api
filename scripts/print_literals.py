"""Prints the Literal type aliases for app/schemas.py, generated from the data.

Run from the project root:  python -m scripts.print_literals
"""

import pandas as pd

from src.schema import CATEGORICAL_COLS
from src.train import DATA_PATH

df = pd.read_csv(DATA_PATH)
for col in CATEGORICAL_COLS:
    values = sorted(df[col].dropna().unique())
    print(f"{col.title().replace('_', '')} = Literal{values!r}")
print()
print(
    df[
        [
            "duration",
            "credit_amount",
            "installment_commitment",
            "residence_since",
            "age",
            "existing_credits",
            "num_dependents",
        ]
    ]
    .describe()
    .loc[["min", "max"]]
)
