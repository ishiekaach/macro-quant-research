"""Build a consolidated Markdown research report from generated outputs."""

import argparse
from pathlib import Path

from quantlab.reporting import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports/generated")
    args = parser.parse_args()
    report = build_report(Path(args.output_dir))
    print(f"Research report written to {report}")


if __name__ == "__main__":
    main()
