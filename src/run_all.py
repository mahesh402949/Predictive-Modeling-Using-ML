"""Entry point: train regression + classification pipelines and print a recap."""

from __future__ import annotations

import json
from pathlib import Path

from classification_cancer import run as run_classification
from regression_housing import run as run_regression
from utils import OUTPUT_DIR, print_section


def main() -> None:
    reg = run_regression()
    clf = run_classification()

    recap = {
        "regression": reg,
        "classification": clf,
        "artifacts": sorted(p.name for p in OUTPUT_DIR.glob("*") if p.is_file()),
    }
    (OUTPUT_DIR / "full_summary.json").write_text(json.dumps(recap, indent=2))

    print_section("DONE — Artifacts written to outputs/")
    for p in sorted(OUTPUT_DIR.rglob("*")):
        if p.is_file():
            print(f"  • {p.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
