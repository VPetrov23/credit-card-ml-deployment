from pathlib import Path
import json
import great_expectations as gx
import pandas as pd
from pandas.api.types import is_numeric_dtype


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/raw/UCI_Credit_Card.csv"
REPORT_PATH = ROOT / "reports/data_validation.json"

TARGET = "default.payment.next.month"

FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

EXPECTED_COLUMNS = FEATURES + [TARGET]


def validate_dataframe(df):
    df = df.drop(columns=["ID"], errors="ignore")

    if list(df.columns) != EXPECTED_COLUMNS:
        print("ERROR: Unexpected columns or column order")
        return False

    for column in EXPECTED_COLUMNS:
        if not is_numeric_dtype(df[column]):
            print(f"ERROR: {column} must be numeric")
            return False

    context = gx.get_context(mode="ephemeral")

    data_source = context.data_sources.add_pandas(
        name="credit_card_source"
    )

    data_asset = data_source.add_dataframe_asset(
        name="credit_card_dataset"
    )

    batch_definition = (
        data_asset.add_batch_definition_whole_dataframe(
            "credit_card_batch"
        )
    )

    batch = batch_definition.get_batch(
        batch_parameters={"dataframe": df}
    )


    expectations = [
        gx.expectations.ExpectColumnValuesToNotBeNull(
            column=column
        )
        for column in EXPECTED_COLUMNS
    ] + [
        gx.expectations.ExpectColumnValuesToBeInSet(
            column=TARGET,
            value_set=[0, 1]
        ),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="LIMIT_BAL",
            min_value=0,
            max_value=1000000
        ),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="AGE",
            min_value=18,
            max_value=100
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="SEX",
            value_set=[1, 2]
        ),
    ]

    results = []

    for expectation in expectations:
        result = batch.validate(expectation)
        results.append(result.success)

    passed = sum(results)
    total = len(results)

    print(f"Passed: {passed}/{total}")
    print(f"Failed: {total - passed}")

    return all(results)


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Running Great Expectations checks...")

    if not validate_dataframe(df):
        raise SystemExit("Data validation FAILED!")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "validation_passed": True,
        "checks_passed": 28,
        "checks_failed": 0,
        "dataset_rows": len(df),
        "dataset_columns": len(df.columns)
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Validation report saved:", REPORT_PATH)
    print("Data validation PASSED!")


if __name__ == "__main__":
    main()
