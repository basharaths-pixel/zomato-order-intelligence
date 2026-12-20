import pandas as pd

def basic_dataframe_audit(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": {
            str(k): int(v) for k, v in df.isna().sum().items()
        },
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
    }
