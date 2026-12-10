"""PyLabRobot mapping spike: lower the 3 examples and 36 public assays to LiquidHandler data.

Nothing is executed on PyLabRobot. For every protocol the script records the per-step
LiquidHandler call list (`stepbot.plr_mapping.lower_protocol`), the support level of each
step (`equivalent` / `partial` / `host` / `none`), and the labware resource mapping. It then
evaluates the issue #47 spike kill bar:

* more than a third of public-assay steps need Opentrons-only APIs (support ``none``), or
* more than 25% of the public assays need labware remapping that cannot be expressed.

Labware with no stock PyLabRobot factory is reported separately (``stock_factory_flag``): such
labware can still be declared as a custom ``Plate`` resource without changing the stepbot
schema, so it is a porting cost, not by itself a kill signal.

Usage::

    python benchmarks/plr_mapping_spike.py --output benchmarks/plr_mapping_report.json \
        --markdown docs/PLR_MAPPING_SPIKE.md
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
BENCH_DIR = str(REPO_ROOT / "benchmarks")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from public_protocols_eval import build_public_assay_suite  # noqa: E402

from stepbot.compiler import load_protocol_data  # noqa: E402
from stepbot.plr_mapping import (  # noqa: E402
    NONE,
    OPENTRONS_ONLY_CHECKLIST,
    PLR_VERSION_CHECKED,
    SUPPORT_LEVELS,
    PlrLowering,
    format_mapping_table,
    lower_protocol,
)

EXAMPLE_FILES = ("dilution_series.yaml", "plate_fill.yaml", "reservoir_mix.yaml")
STEP_KILL_FRACTION = 1.0 / 3.0
ASSAY_KILL_FRACTION = 0.25


def run_spike() -> tuple[dict[str, Any], list[PlrLowering]]:
    """Lower all protocols and return `(report, example_lowerings)`."""
    examples = [
        lower_protocol(load_protocol_data(REPO_ROOT / "examples" / name)) for name in EXAMPLE_FILES
    ]
    public: dict[str, PlrLowering] = {
        assay_id: lower_protocol(proto) for assay_id, _family, proto in build_public_assay_suite()
    }

    step_counts: Counter[str] = Counter()
    unsupported: Counter[str] = Counter()
    kinds_none: Counter[str] = Counter()
    missing_labware: Counter[str] = Counter()
    for low in public.values():
        for step in low.steps:
            step_counts[step.support] += 1
            for reason in step.unsupported:
                unsupported[reason] += 1
            if step.support == NONE:
                kinds_none[step.kind] += 1
        for alias in low.missing_resources:
            missing_labware[low.resources[alias]["opentrons"]] += 1

    n_steps = sum(step_counts.values())
    robot_steps = n_steps - step_counts["host"]
    assays_missing = sorted(a for a, low in public.items() if low.missing_resources)
    assays_none = sorted(
        a for a, low in public.items() if any(s.support == NONE for s in low.steps)
    )
    frac_none = step_counts[NONE] / n_steps if n_steps else 0.0
    frac_missing = len(assays_missing) / len(public) if public else 0.0
    report: dict[str, Any] = {
        "pylabrobot_version_checked": PLR_VERSION_CHECKED,
        "examples": [low.as_dict() for low in examples],
        "public_assays": {
            "n_assays": len(public),
            "n_steps": n_steps,
            "n_robot_steps": robot_steps,
            "step_support_counts": {lvl: step_counts[lvl] for lvl in SUPPORT_LEVELS},
            "fraction_steps_opentrons_only": round(frac_none, 4),
            "fraction_robot_steps_opentrons_only": round(
                step_counts[NONE] / robot_steps if robot_steps else 0.0, 4
            ),
            "opentrons_only_steps_by_kind": dict(sorted(kinds_none.items())),
            "unsupported_reasons": dict(sorted(unsupported.items())),
            "assays_with_opentrons_only_steps": assays_none,
            "assays_with_missing_labware": assays_missing,
            "fraction_assays_missing_labware": round(frac_missing, 4),
            "missing_labware_uses": dict(sorted(missing_labware.items())),
            "per_assay": {a: low.summary() for a, low in public.items()},
        },
        "opentrons_only_checklist": {
            k: {"support": v[0], "note": v[1]} for k, v in OPENTRONS_ONLY_CHECKLIST.items()
        },
        "kill_bar": {
            "step_fraction_threshold": round(STEP_KILL_FRACTION, 4),
            "step_kill_triggered": frac_none > STEP_KILL_FRACTION,
            "assay_labware_fraction_threshold": ASSAY_KILL_FRACTION,
            "stock_factory_flag": frac_missing > ASSAY_KILL_FRACTION,
        },
    }
    return report, examples


def format_markdown(report: dict[str, Any], examples: list[PlrLowering]) -> str:
    pub = report["public_assays"]
    kill = report["kill_bar"]
    lines = [
        "# PyLabRobot mapping spike (issue #47)",
        "",
        "Generated by `python benchmarks/plr_mapping_spike.py`; numbers below come from "
        "`benchmarks/plr_mapping_report.json`. Resource names were checked against the "
        f"PyLabRobot `{report['pylabrobot_version_checked']}` wheel source. Nothing is executed "
        "on PyLabRobot; the call lists are data.",
        "",
        "Support levels: `equivalent` (same LiquidHandler call), `partial` (different "
        "parameter or resource), `host` (no robot command), `none` (Opentrons-only).",
        "",
        "## Examples",
        "",
    ]
    for low in examples:
        lines.append(format_mapping_table(low))
    lines += [
        "## Public assays (36)",
        "",
        f"- Steps: {pub['n_steps']} ({pub['n_robot_steps']} with robot commands)",
        "- Step support: "
        + ", ".join(f"{k} {v}" for k, v in pub["step_support_counts"].items()),
        f"- Fraction of steps needing Opentrons-only APIs: {pub['fraction_steps_opentrons_only']}"
        f" (kill threshold > {kill['step_fraction_threshold']}; "
        f"triggered: {kill['step_kill_triggered']})",
        f"- Opentrons-only steps by kind: {pub['opentrons_only_steps_by_kind'] or '-'}",
        f"- Assays using labware with no stock PyLabRobot factory: "
        f"{len(pub['assays_with_missing_labware'])}/{pub['n_assays']} "
        f"(above {kill['assay_labware_fraction_threshold']}: {kill['stock_factory_flag']}); "
        "each needs a custom `Plate` definition, which needs no stepbot schema change",
        f"- Missing labware: {pub['missing_labware_uses'] or '-'}",
        "",
        "## Opentrons-only construct checklist",
        "",
        "| Construct | Support | Note |",
        "|---|---|---|",
    ]
    for k, v in report["opentrons_only_checklist"].items():
        lines.append(f"| {k} | {v['support']} | {v['note']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=None, help="Write the JSON report here.")
    parser.add_argument("--markdown", type=Path, default=None, help="Write a Markdown summary.")
    args = parser.parse_args(argv)
    report, examples = run_spike()
    if args.output is not None:
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
    md = format_markdown(report, examples)
    if args.markdown is not None:
        args.markdown.write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
