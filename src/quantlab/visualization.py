"""Reusable research plots."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curve(equity: pd.Series, output_path: str | Path) -> None:
    """Save a strategy equity curve."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    equity.plot(ax=ax, title="Strategy equity curve")
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_correlation_matrix(correlation: pd.DataFrame, output_path: str | Path) -> None:
    """Save a labeled correlation heatmap."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(correlation, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=45)
    ax.set_yticks(range(len(correlation.index)), correlation.index)
    ax.set_title("Return correlation matrix")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regime_timeline(
    prices: pd.Series,
    regimes: pd.Series,
    output_path: str | Path,
) -> None:
    """Save a price chart with observations grouped by detected market regime."""
    data = pd.concat(
        [prices.rename("price"), regimes.rename("regime")],
        axis=1,
        join="inner",
    ).dropna()
    if data.empty:
        raise ValueError("Prices and regime labels have no overlapping observations.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    for regime, group in data.groupby("regime", sort=True):
        ax.scatter(group.index, group["price"], label=str(regime), s=8)
    ax.set_title("Market price by detected regime")
    ax.set_ylabel("Adjusted price")
    ax.set_xlabel("Date")
    ax.legend(title="Regime")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_factor_coefficients(
    coefficients: pd.Series,
    output_path: str | Path,
    *,
    title: str = "Macro factor regression coefficients",
) -> None:
    """Save a horizontal bar chart of estimated factor coefficients."""
    if coefficients.empty:
        raise ValueError("At least one factor coefficient is required.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, max(4, len(coefficients) * 0.45)))
    coefficients.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("OLS coefficient")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca_variance(
    explained_variance_ratio: pd.Series,
    output_path: str | Path,
) -> None:
    """Save a scree chart of principal-component explained variance."""
    if explained_variance_ratio.empty:
        raise ValueError("At least one explained-variance ratio is required.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    explained_variance_ratio.plot(kind="bar", ax=ax)
    ax.set_title("Cross-asset PCA explained variance")
    ax.set_ylabel("Share of total variance")
    ax.set_xlabel("Principal component")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
