import pandas as pd
from score_leads import export_scored_leads
def test_opt_in_export_escapes_text_and_preserves_numeric_values(tmp_path):
    data=pd.DataFrame({'id':['@SUM(1)',' -formula','plain'],'amount':[-2,3,4]})
    out=tmp_path/'out.csv';export_scored_leads(data,out,escape_formulas=True)
    result=pd.read_csv(out)
    assert result['id'].tolist()==["'@SUM(1)","' -formula",'plain']
    assert result['amount'].tolist()==[-2,3,4] and data['id'].iloc[0]=='@SUM(1)'
def test_default_export_preserves_original_text(tmp_path):
    data=pd.DataFrame({'id':['=2+2']});out=tmp_path/'out.csv';export_scored_leads(data,out)
    assert pd.read_csv(out)['id'].iloc[0]=='=2+2'


def test_formula_like_column_headers_are_escaped():
    import csv
    import io

    from score_leads import escape_csv_formulas

    source = pd.DataFrame({"=1+1": [2], " @SUM(1)": ["+text"], "plain": [-4]})
    escaped = escape_csv_formulas(source)
    rows = list(csv.reader(io.StringIO(escaped.to_csv(index=False))))
    assert rows == [["'=1+1", "' @SUM(1)", "plain"], ["2", "'+text", "-4"]]
    assert source.columns.tolist() == ["=1+1", " @SUM(1)", "plain"]
    assert source.iloc[0, 1] == "+text"


def test_escaped_header_collision_is_rejected():
    import pytest
    from score_leads import escape_csv_formulas

    source = pd.DataFrame([[1, 2]], columns=["=1", "'=1"])
    with pytest.raises(ValueError, match="duplicate column names"):
        escape_csv_formulas(source)
