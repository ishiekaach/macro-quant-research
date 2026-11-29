import pandas as pd
import pytest

from quantlab.evaluation import chronological_performance


def test_chronological_performance_splits_without_shuffling():
    index = pd.date_range("2020-01-01", periods=10)
    returns = pd.Series([0.01] * 10, index=index)
    result = chronological_performance(returns, train_fraction=0.6)

    assert result.loc["in_sample", "observations"] == 6
    assert result.loc["out_of_sample", "observations"] == 4
    assert result.loc["in_sample", "end_date"] == "2020-01-06"
    assert result.loc["out_of_sample", "start_date"] == "2020-01-07"


def test_chronological_performance_rejects_too_small_samples():
    returns = pd.Series([0.01, 0.02], index=pd.date_range("2020-01-01", periods=2))
    with pytest.raises(ValueError, match="two observations"):
        chronological_performance(returns)


def test_chronological_performance_validates_fraction():
    returns = pd.Series([0.01] * 10, index=pd.date_range("2020-01-01", periods=10))
    with pytest.raises(ValueError, match="train_fraction"):
        chronological_performance(returns, train_fraction=1.0)
