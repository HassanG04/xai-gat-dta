"""Compare existing final-evaluation JSON files without filling missing results."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.comparison import write_comparison

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path("results"))
parser.add_argument("--output-dir", type=Path, default=Path("reports/model_comparison"))
parser.add_argument("--datasets", nargs="+", choices=["davis", "kiba"],
                    default=["davis", "kiba"])
parser.add_argument("--models", nargs="+", choices=["graphdta-gat", "gatv2"],
                    default=["graphdta-gat", "gatv2"])
args = parser.parse_args()
report = write_comparison(args.root, args.output_dir, args.datasets, args.models)
print(f"Available evaluations: {len(report['rows'])}; missing/invalid: {len(report['missing'])}")
print(f"CSV: {report['csv']}\nChart: {report['chart']}\nMissing report: {report['missing_report']}")
