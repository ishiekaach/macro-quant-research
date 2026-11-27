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
