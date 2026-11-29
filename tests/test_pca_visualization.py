import pandas as pd

from quantlab.visualization import plot_pca_variance


def test_plot_pca_variance_writes_image(tmp_path):
    variance = pd.Series({"PC1": 0.6, "PC2": 0.25, "PC3": 0.15})
    output = tmp_path / "pca.png"

    plot_pca_variance(variance, output)

    assert output.exists()
    assert output.stat().st_size > 0
