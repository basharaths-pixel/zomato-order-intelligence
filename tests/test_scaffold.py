from src.data.cleaning import remove_exact_duplicates
import pandas as pd

def test_remove_exact_duplicates():
    df = pd.DataFrame({"order_id": [1, 1, 2], "value": [10, 10, 20]})
    result = remove_exact_duplicates(df)
    assert len(result) == 2
