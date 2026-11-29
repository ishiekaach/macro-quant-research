import pandas as pd

from quantlab.visualization import plot_factor_coefficients, plot_regime_timeline


def test_plot_regime_timeline_writes_image(tmp_path):
    index = pd.date_range("2024-01-01", periods=4)
    prices = pd.Series([100.0, 101.0, 99.0, 102.0], index=index)
    regimes = pd.Series(["calm", "calm", "stress", "stress"], index=index)
    output = tmp_path / "regimes.png"

    plot_regime_timeline(prices, regimes, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_factor_coefficients_writes_image(tmp_path):
    coefficients = pd.Series({"rates": 0.2, "usd": -0.1})
    output = tmp_path / "factors.png"

    plot_factor_coefficients(coefficients, output)

    assert output.exists()
    assert output.stat().st_size > 0
