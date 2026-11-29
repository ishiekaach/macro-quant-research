"""Run the complete local research pipeline in sequence."""

import argparse
import subprocess
import sys
from pathlib import Path


def run(command: list[str], *, root: Path) -> None:
    """Execute one project script and stop on failure."""
    print(f"\n>>> {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=root, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--as-of-date",
        help="Optional historical FRED/ALFRED vintage date, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--healthcare-input",
        help="Optional local healthcare unicorn CSV/XLSX for SEC enrichment.",
    )
    parser.add_argument(
        "--sec-mapping",
        default="data/reference/sec_cik_mapping.csv",
        help="Verified company-to-CIK mapping CSV.",
    )
    parser.add_argument(
        "--skip-macro",
        action="store_true",
        help="Skip FRED downloads and macro/asset analysis.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    python = sys.executable

    run([python, "scripts/run_market_research.py"], root=root)

    if not args.skip_macro:
        macro_command = [python, "scripts/run_macro_research.py"]
        if args.as_of_date:
            macro_command.extend(["--as-of-date", args.as_of_date])
        run(macro_command, root=root)
        run([python, "scripts/run_macro_market_analysis.py"], root=root)

    if args.healthcare_input:
        run(
            [
                python,
                "scripts/enrich_healthcare_sec.py",
                "--input",
                args.healthcare_input,
                "--mapping",
                args.sec_mapping,
            ],
            root=root,
        )

    run([python, "scripts/build_research_report.py"], root=root)


if __name__ == "__main__":
    main()
