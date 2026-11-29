from pathlib import Path

from scripts.build_research_report import build_report, csv_table, read_key_value_summary


def test_read_key_value_summary(tmp_path: Path):
    summary = tmp_path / "summary.txt"
    summary.write_text("sharpe_ratio: 1.25\nannualized_return: 0.12\n")
    assert read_key_value_summary(summary) == {
        "sharpe_ratio": "1.25",
        "annualized_return": "0.12",
    }


def test_csv_table_escapes_pipes_and_renders_rows(tmp_path: Path):
    path = tmp_path / "sample.csv"
    path.write_text("date,value\n2024-01-01,a|b\n")
    table = csv_table(path)
    assert "| date | value |" in table
    assert r"a\|b" in table


def test_build_report_handles_missing_outputs(tmp_path: Path):
    report = build_report(tmp_path)
    content = report.read_text()
    assert report.exists()
    assert "No output found" in content
    assert "Interpretation cautions" in content
