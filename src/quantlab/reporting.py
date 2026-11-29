"""Research-report assembly utilities."""

from pathlib import Path

import pandas as pd


def read_key_value_summary(path: Path) -> dict[str, str]:
    """Read a simple key: value summary file."""
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.split(":", maxsplit=1)
            values[key.strip()] = value.strip()
    return values


def csv_table(path: Path, *, index_col: int | None = 0) -> str | None:
    """Render a CSV as a Markdown table, preserving its first/index column."""
    if not path.exists():
        return None
    frame = pd.read_csv(path, index_col=index_col)
    if frame.empty:
        return "No observations were available."
    if index_col is not None:
        index_name = frame.index.name or "index"
        frame.insert(0, index_name, frame.index.astype(str))
    frame = frame.tail(12) if "macro_features" in path.name else frame.head(30)
    frame = frame.astype(str).apply(
        lambda column: column.str.replace("|", r"\|", regex=False)
    )
    headers = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def build_report(output_dir: Path) -> Path:
    """Build a Markdown summary from whichever research outputs are available."""
    sections = [
        "# Macro & Quantitative Research Summary",
        "",
        "This report is generated from the latest local pipeline outputs. "
        "It is descriptive and does not constitute investment advice.",
        "",
    ]

    summaries = [
        ("SPY time-series momentum", "spy_momentum_summary.txt"),
        ("SPY buy-and-hold benchmark", "spy_buy_hold_summary.txt"),
        ("Equal-weight cross-asset benchmark", "equal_weight_portfolio_summary.txt"),
        ("Cross-asset momentum portfolio", "cross_asset_momentum_summary.txt"),
        (
            "Volatility-targeted cross-asset momentum",
            "volatility_targeted_momentum_summary.txt",
        ),
    ]
    for heading, filename in summaries:
        values = read_key_value_summary(output_dir / filename)
        sections.extend([f"## {heading}", ""])
        if values:
            sections.extend(
                f"- **{key.replace('_', ' ').title()}:** {value}"
                for key, value in values.items()
            )
        else:
            sections.append("Run the market research pipeline to generate this section.")
        sections.append("")

    tables = [
        ("Momentum performance by market regime", "spy_momentum_by_regime.csv"),
        ("Regime transition probabilities", "spy_regime_transition_probabilities.csv"),
        ("Latest macro feature observations", "macro_features_native_frequency.csv"),
        ("Healthcare SEC annual facts", "healthcare_sec_annual_facts.csv"),
        ("SPY momentum chronological holdout", "spy_momentum_holdout.csv"),
        ("Cross-asset momentum chronological holdout", "cross_asset_momentum_holdout.csv"),
        (
            "Volatility-targeted momentum chronological holdout",
            "volatility_targeted_momentum_holdout.csv",
        ),
        ("Monthly macro and asset correlations", "monthly_macro_asset_correlations.csv"),
        ("Monthly macro factor regression coefficients", "monthly_macro_factor_regressions.csv"),
        ("Cross-asset PCA loadings", "asset_pca_loadings.csv"),
        ("Cross-asset PCA explained variance", "asset_pca_explained_variance.csv"),
    ]
    for heading, filename in tables:
        sections.extend([f"## {heading}", ""])
        table = csv_table(output_dir / filename)
        sections.extend(
            [table or "No output found. Run the corresponding data pipeline first.", ""]
        )

    sections.extend(
        [
            "## Interpretation cautions",
            "",
            "- Historical performance is not a forecast of future performance.",
            "- Check sample sizes, data gaps, transaction costs, and parameter sensitivity.",
            "- Macro observation dates are not publication timestamps; do not use this panel "
            "for point-in-time backtests without release calendars and vintage data.",
            "- SEC values are reported facts; tags, units, accounting policies, and filing dates "
            "must be reviewed before comparing companies.",
            "",
        ]
    )

    report_path = output_dir / "research_summary.md"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path
