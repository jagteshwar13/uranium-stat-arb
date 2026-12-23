import pandas as pd
import pytest
from uranium_arb.data import load_barchart_csv

def test_loader_strips_footer_and_sorts(tmp_path):
    csv = tmp_path / "sample.csv"
    csv.write_text(
        "Time,Open,High,Low,Last,Change,%Chg,Volume\n"
        "01/03/2020,10,11,9,10.5,0.5,+5%,1000\n"
        "01/02/2020,9.5,10,9,10.0,0.0,0%,500\n"
        "Downloaded from Barchart.com as of 12-11-2024\n"
    )
    out = load_barchart_csv(csv)
    assert list(out.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert out["close"].tolist() == [10.0, 10.5]

def test_loader_fails_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_barchart_csv(tmp_path / "nope.csv")
