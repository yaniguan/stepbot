"""Tests for the PyLabRobot mapping spike (`stepbot.plr_mapping`, issue #47)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

from stepbot import check_protocol_source, compile_protocol, load_protocol_data
from stepbot.catalog import LABWARE_CATALOG
from stepbot.checker import reduce_mock_log_actions
from stepbot.plr_mapping import (
    EQUIVALENT,
    NONE,
    PARTIAL,
    PLR_RESOURCE_MAP,
    format_mapping_table,
    lower_protocol,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

EXAMPLES = ("dilution_series.yaml", "plate_fill.yaml", "reservoir_mix.yaml")


def test_every_catalog_labware_has_a_mapping_entry() -> None:
    assert set(LABWARE_CATALOG) <= set(PLR_RESOURCE_MAP)


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_lower_with_full_step_coverage(name: str) -> None:
    proto = load_protocol_data(ROOT / "examples" / name)
    low = lower_protocol(proto)
    assert len(low.steps) == len(proto["steps"])
    trace = reduce_mock_log_actions(check_protocol_source(compile_protocol(proto), use_mock=True).lines)
    # Per-step slices concatenate back to the whole canonical trace.
    assert [a for s in low.steps for a in s.actions] == trace
    assert len(low.calls) == len(trace)
    assert not low.missing_resources
    assert all(s.support != NONE for s in low.steps)
    table = format_mapping_table(low)
    assert table.count("\n| ") >= len(proto["steps"])


def test_plate_fill_calls_are_well_formed() -> None:
    low = lower_protocol(load_protocol_data(ROOT / "examples" / "plate_fill.yaml"))
    first = low.steps[1].calls[:3]
    assert [c.method for c in first] == ["pick_up_tips", "aspirate", "dispense"]
    assert first[0].resources == ("tips:A1",)
    assert first[1].resources == ("reservoir:A1",) and first[1].vols == (170.0,)
    assert first[2].resources == ("plate:A1",) and first[2].support == EQUIVALENT
    # distribute disposal volume -> blow out into trash is only partially supported.
    assert low.steps[1].support == PARTIAL
    assert low.steps[1].plr_methods[-1] == "discard_tips"


def test_dual_pipette_mount_follows_tip_rack() -> None:
    low = lower_protocol(load_protocol_data(ROOT / "examples" / "reservoir_mix.yaml"))
    assert {c.mount for c in low.steps[1].calls} == {"left"}
    assert {c.mount for c in low.steps[3].calls} == {"right"}


def test_eight_channel_expands_column() -> None:
    from public_protocols_eval import build_public_assay_suite

    proto = next(p for a, _f, p in build_public_assay_suite() if a == "elisa_03_8ch_4col")
    low = lower_protocol(proto)
    disp = next(c for c in low.calls if c.method == "dispense" and c.resources[0].startswith("plate"))
    assert disp.use_channels == tuple(range(8))
    assert [r.split(":")[1][0] for r in disp.resources] == list("ABCDEFGH")
    asp = next(c for c in low.calls if c.method == "aspirate")
    assert len(set(asp.resources)) == 1  # 8 channels share one reservoir trough


def test_touch_tip_is_flagged_opentrons_only() -> None:
    from public_protocols_eval import build_public_assay_suite

    flagged = []
    for aid, _fam, proto in build_public_assay_suite():
        low = lower_protocol(proto)
        flagged += [s for s in low.steps if s.support == NONE]
    assert flagged
    assert all(any("touch_tip" in u for u in s.unsupported) for s in flagged)


def test_spike_report_kill_bar() -> None:
    import plr_mapping_spike as spike

    report, examples = spike.run_spike()
    pub = report["public_assays"]
    assert pub["n_assays"] == 36 and len(examples) == 3
    assert sum(pub["step_support_counts"].values()) == pub["n_steps"]
    assert report["kill_bar"]["step_kill_triggered"] == (
        pub["fraction_steps_opentrons_only"] > 1 / 3
    )
    assert "Opentrons-only construct checklist" in spike.format_markdown(report, examples)


def test_factories_build_with_every_opentrons_well_name() -> None:
    """Optional: runs only when pylabrobot (0.2.2 checked) is installed; no downloads."""
    pytest.importorskip("pylabrobot.resources")
    import importlib

    for name, entry in PLR_RESOURCE_MAP.items():
        if entry.status not in ("factory", "approximate"):
            continue
        factory = getattr(importlib.import_module(entry.module), entry.factory or "")
        resource = factory(name=f"r_{name}")
        assert resource.num_items == len(LABWARE_CATALOG[name].wells), name
        for well in LABWARE_CATALOG[name].wells:
            resource.get_item(well)
