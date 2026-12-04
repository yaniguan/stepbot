"""Unit tests for the liquid-handling robot execution runlog pipeline (`stepbot.log_pipeline`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from stepbot.log_pipeline import (
    NL_PER_UL,
    RobotRunlogPipeline,
    RunlogLicenseError,
    RunlogProvenance,
    RunlogSchemaError,
    assign_run_split,
    detect_runlog_schema,
    ul_to_nl,
    verify_runlog_provenance,
    verify_zero_run_leakage,
)
from stepbot.log_pipeline import main as log_pipeline_main

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "runlogs"


def _load_fixture(name: str) -> dict[str, Any]:
    data = json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_schema_auto_detection_all_three_families() -> None:
    http_run = _load_fixture("opentrons_http_v3_run.json")
    sim_tree = _load_fixture("opentrons_simulate_tree.json")
    ps_log = _load_fixture("plateshuttle_workcell_log.json")

    assert detect_runlog_schema(http_run) == "opentrons_http_v3"
    assert detect_runlog_schema(sim_tree) == "opentrons_simulate_tree"
    assert detect_runlog_schema(ps_log) == "plateshuttle_workcell"

    with pytest.raises(RunlogSchemaError):
        detect_runlog_schema({"foo": "bar"})


def test_provenance_and_license_gate_blocks_unasserted_and_opentrons_protocols() -> None:
    # Rejects UNASSERTED
    with pytest.raises(RunlogLicenseError, match="UNASSERTED"):
        verify_runlog_provenance(
            {"source_repo": "some/scraper", "spdx_license": "UNASSERTED"}
        )

    # Explicitly blocks Opentrons/Protocols even if mislabeled with Apache-2.0
    with pytest.raises(RunlogLicenseError, match="Opentrons/Protocols"):
        verify_runlog_provenance(
            {
                "source_repo": "Opentrons/Protocols",
                "spdx_license": "Apache-2.0",
                "source_url": "https://raw.githubusercontent.com/Opentrons/Protocols/develop/protoBuilds/00222e/protocol.json",
            }
        )

    # Blocks non-commercial licenses by default
    with pytest.raises(RunlogLicenseError, match="Non-commercial"):
        verify_runlog_provenance(
            {"source_repo": "example/nc-corpus", "spdx_license": "CC-BY-NC-4.0"}
        )

    # Accepts Apache-2.0 Opentrons/opentrons, MIT PlateShuttle, and USER-OWNED robot logs
    ot_prov = verify_runlog_provenance(
        {"source_repo": "Opentrons/opentrons", "spdx_license": "Apache-2.0"}
    )
    assert ot_prov.spdx_license == "Apache-2.0"

    ps_prov = verify_runlog_provenance(
        {
            "source_repo": "bioinfo-tsukuba/PlateShuttle",
            "spdx_license": "MIT",
            "doi": "10.5281/zenodo.15357369",
        }
    )
    assert ps_prov.doi == "10.5281/zenodo.15357369"

    user_prov = verify_runlog_provenance(
        {"source_repo": "lab_ot2_serial_04", "spdx_license": "USER-OWNED"}
    )
    assert user_prov.spdx_license == "USER-OWNED"


def test_opentrons_http_v3_nanoliter_deck_tip_and_timing_reconstruction() -> None:
    pipeline = RobotRunlogPipeline(stall_threshold_ms=5_000.0)
    http_run = _load_fixture("opentrons_http_v3_run.json")
    result = pipeline.process_run(http_run)

    assert result.run_id == "ot_http_v3_elisa_wash_001"
    assert result.schema_family == "opentrons_http_v3"
    assert not result.has_anomalies
    assert len(result.steps) == 14

    # Step 7 (index 6): pickUpTip from slot 3 tiprack_300:A1
    pick_step = result.steps[6]
    assert pick_step.command_type == "pickUpTip"
    assert not pick_step.has_tip_before
    assert pick_step.has_tip
    assert pick_step.tip_origin == "3:tiprack_300:A1"
    assert pick_step.reuse_count == 0
    assert pick_step.duration_ms == pytest.approx(1250.0)
    assert pick_step.dispatch_latency_ms == pytest.approx(50.0)

    # Step 8 (index 7): aspirate 120.5 uL (= 120_500 nL) from 2:reagent_res:A1 (init 5_000_000 nL)
    asp_step = result.steps[7]
    assert asp_step.command_type == "aspirate"
    assert asp_step.volume_before_nl == 5_000_000
    assert asp_step.delta_nl == -120_500
    assert asp_step.volume_after_nl == 4_879_500
    assert asp_step.max_volume_nl == 15_000_000
    assert asp_step.duration_ms == pytest.approx(1500.0)
    assert asp_step.dispatch_latency_ms == pytest.approx(50.0)

    # Step 9 (index 8): dispense 120.5 uL into 1:assay_plate:A1 (resolved via module hs_mod_1 on slot 1)
    disp_step = result.steps[8]
    assert disp_step.command_type == "dispense"
    assert disp_step.well_key == "1:assay_plate:A1"
    assert disp_step.volume_before_nl == 0
    assert disp_step.delta_nl == 120_500
    assert disp_step.volume_after_nl == 120_500
    assert disp_step.max_volume_nl == 360_000

    # Step 14 (index 13): waitForDuration 30s (30_000 ms) must NOT trigger 5_000 ms stall threshold
    wait_step = result.steps[13]
    assert wait_step.command_type == "waitForDuration"
    assert wait_step.duration_ms == pytest.approx(30_000.0)
    assert "stalled_hardware_command" not in wait_step.anomalies

    # Drop tip left pipette clean at end
    assert not result.final_tip_states["pip_left"].has_tip
    assert result.final_well_volumes_nl["1:assay_plate:A1"] == 120_500
    assert result.final_well_volumes_nl["2:reagent_res:A1"] == 4_879_500


def test_opentrons_simulate_tree_air_gap_and_composite_dedup() -> None:
    pipeline = RobotRunlogPipeline()
    sim_tree = _load_fixture("opentrons_simulate_tree.json")
    result = pipeline.process_run(sim_tree)

    assert result.schema_family == "opentrons_simulate_tree"
    assert not result.has_anomalies
    # Composite 'Transferring' parent and 'Air gap' sub-aspirate child are deduplicated:
    # pickUpTip -> aspirate (15 uL) -> airGap (2 uL) -> dispense (17 uL total = 15 uL liquid) -> dropTip -> waitForDuration
    cmd_types = [s.command_type for s in result.steps]
    assert cmd_types == [
        "pickUpTip",
        "aspirate",
        "airGap",
        "dispense",
        "dropTip",
        "waitForDuration",
    ]
    disp = result.steps[3]
    assert disp.delta_nl == 15 * NL_PER_UL
    assert disp.volume_after_nl == 15_000
    assert disp.max_volume_nl == 100_000
    assert result.steps[5].duration_ms == pytest.approx(75_000.0)


def test_plateshuttle_workcell_log_reconstruction() -> None:
    pipeline = RobotRunlogPipeline()
    ps_log = _load_fixture("plateshuttle_workcell_log.json")
    result = pipeline.process_run(ps_log)

    assert result.schema_family == "plateshuttle_workcell"
    assert not result.has_anomalies
    assert len(result.steps) == 3
    assert result.steps[0].duration_ms == pytest.approx(4250.0)
    # Op 2 starts at 04.500Z after Op 1 started at 00.000Z + 4.25s = 04.250Z -> 250 ms dispatch latency
    assert result.steps[1].dispatch_latency_ms == pytest.approx(250.0)
    assert result.steps[1].volume_before_nl == 100_000
    assert result.steps[1].delta_nl == 50_000
    assert result.steps[1].volume_after_nl == 150_000
    assert result.final_well_volumes_nl["plate_elisa_01"] == 150_000


def test_anomaly_detector_flags_all_six_fault_modes_and_wash_recovery() -> None:
    pipeline = RobotRunlogPipeline(stall_threshold_ms=10_000.0)
    prov = RunlogProvenance(source_repo="user_ot2", spdx_license="USER-OWNED")

    faulty_payload = {
        "run_id": "fault_suite_run_01",
        "data": [
            {
                "id": "c1",
                "commandType": "loadLabware",
                "status": "succeeded",
                "params": {
                    "labwareId": "plate",
                    "loadName": "nest_96_wellplate_100ul_pcr_full_skirt",
                    "location": {"slotName": "1"},
                },
            },
            {
                "id": "c2",
                "commandType": "loadLabware",
                "status": "succeeded",
                "params": {
                    "labwareId": "wash_station",
                    "loadName": "nest_12_reservoir_15ml",
                    "location": {"slotName": "4"},
                },
            },
            {
                "id": "c3",
                "commandType": "loadLabware",
                "status": "succeeded",
                "params": {
                    "labwareId": "tips",
                    "loadName": "opentrons_96_tiprack_300ul",
                    "location": {"slotName": "3"},
                },
            },
            {
                "id": "c4",
                "commandType": "loadLiquid",
                "status": "succeeded",
                "params": {
                    "labwareId": "plate",
                    "volumeByWell": {"A1": 30.0, "A2": 80.0},
                },
            },
            {
                "id": "c5",
                "commandType": "loadLiquid",
                "status": "succeeded",
                "params": {
                    "labwareId": "wash_station",
                    "volumeByWell": {"A1": 5000.0},
                },
            },
            # 1. Aspirate without picking up tip -> tip_missing_aspirate + well_underflow (50 > 30 uL)
            {
                "id": "c6",
                "commandType": "aspirate",
                "status": "succeeded",
                "params": {
                    "pipetteId": "p1",
                    "labwareId": "plate",
                    "wellName": "A1",
                    "volume": 50.0,
                },
            },
            # 2. Dispense without tip -> tip_missing_dispense + well_overflow (80 + 50 = 130 > 100 uL)
            {
                "id": "c7",
                "commandType": "dispense",
                "status": "succeeded",
                "params": {
                    "pipetteId": "p1",
                    "labwareId": "plate",
                    "wellName": "A2",
                    "volume": 50.0,
                },
            },
            # Pick up tip properly
            {
                "id": "c8",
                "commandType": "pickUpTip",
                "status": "succeeded",
                "params": {"pipetteId": "p1", "labwareId": "tips", "wellName": "A1"},
            },
            # Touch well A2 (130 uL)
            {
                "id": "c9",
                "commandType": "aspirate",
                "status": "succeeded",
                "params": {
                    "pipetteId": "p1",
                    "labwareId": "plate",
                    "wellName": "A2",
                    "volume": 10.0,
                },
            },
            # 3. Aspirate from distinct well B1 without wash/drop -> cross_contamination_tip_reuse + well_underflow
            {
                "id": "c10",
                "commandType": "aspirate",
                "status": "succeeded",
                "params": {
                    "pipetteId": "p1",
                    "labwareId": "plate",
                    "wellName": "B1",
                    "volume": 5.0,
                },
            },
            # Rinse at wash_station -> clears contamination
            {
                "id": "c11",
                "commandType": "mix",
                "status": "succeeded",
                "params": {
                    "pipetteId": "p1",
                    "labwareId": "wash_station",
                    "wellName": "A1",
                    "volume": 50.0,
                    "repetitions": 2,
                },
            },
            # Post-wash aspirate from A2 should NOT trigger cross_contamination_tip_reuse
            {
                "id": "c12",
                "commandType": "aspirate",
                "status": "succeeded",
                "params": {
                    "pipetteId": "p1",
                    "labwareId": "plate",
                    "wellName": "A2",
                    "volume": 10.0,
                },
            },
            # 4 & 5. Stalled + failed hardware command (25s > 10s threshold + status="failed")
            {
                "id": "c13",
                "commandType": "thermocycler/setTargetBlockTemperature",
                "status": "failed",
                "startedAt": "2026-04-10T10:00:00.000Z",
                "completedAt": "2026-04-10T10:00:25.000Z",
                "params": {"moduleId": "tc_1", "celsius": 95.0},
                "error": {"errorType": "ThermocyclerTimeoutError", "detail": "Block heater stalled"},
            },
        ],
    }

    run = pipeline.process_run(faulty_payload, provenance=prov)
    assert "tip_missing_aspirate" in run.steps[5].anomalies
    assert "well_underflow" in run.steps[5].anomalies
    assert run.steps[5].volume_after_nl == -20_000

    assert "tip_missing_dispense" in run.steps[6].anomalies
    assert "well_overflow" in run.steps[6].anomalies
    assert run.steps[6].volume_after_nl == 130_000

    assert "cross_contamination_tip_reuse" in run.steps[9].anomalies
    assert run.steps[9].reuse_count == 1

    # Step c12 (index 11) after wash_station rinse is clean
    assert "cross_contamination_tip_reuse" not in run.steps[11].anomalies
    assert run.steps[11].reuse_count == 1

    # Step c13 (index 12) flags both command_failed and stalled_hardware_command
    assert "command_failed" in run.steps[12].anomalies
    assert "stalled_hardware_command" in run.steps[12].anomalies
    assert run.steps[12].error_detail == "Block heater stalled"


def test_group_split_exporter_prevents_run_leakage_and_cli_roundtrip(tmp_path: Path) -> None:
    pipeline = RobotRunlogPipeline()
    base_fixture = _load_fixture("opentrons_http_v3_run.json")
    runs = []
    for idx in range(30):
        cloned = dict(base_fixture)
        cloned["run_id"] = f"physical_run_{idx:03d}"
        runs.append(pipeline.process_run(cloned))

    out_jsonl = tmp_path / "trajectories.jsonl"
    summary = pipeline.export_jsonl(runs, out_jsonl)

    assert summary["total_runs"] == 30
    assert summary["exported_steps"] == 30 * 14
    assert sum(summary["runs_per_split"].values()) == 30
    # Verify non-trivial split coverage across 30 runs
    assert summary["runs_per_split"]["train"] > 0
    assert (summary["runs_per_split"]["val"] + summary["runs_per_split"]["test"]) > 0

    exported_records = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    verify_zero_run_leakage(exported_records)

    # Every step of the same run_id shares the exact same split
    by_run: dict[str, set[str]] = {}
    for rec in exported_records:
        by_run.setdefault(rec["run_id"], set()).add(rec["split"])
        assert rec["split"] == assign_run_split(rec["run_id"])
    assert all(len(s) == 1 for s in by_run.values())

    # Injecting artificial step-level leakage raises ValueError
    corrupted = [dict(r) for r in exported_records[:2]]
    corrupted[0]["run_id"] = "same_run"
    corrupted[0]["split"] = "train"
    corrupted[1]["run_id"] = "same_run"
    corrupted[1]["split"] = "test"
    with pytest.raises(ValueError, match="leakage"):
        verify_zero_run_leakage(corrupted)

    # Test CLI entrypoint `python -m stepbot.log_pipeline`
    cli_out = tmp_path / "cli_out.jsonl"
    cli_summary = tmp_path / "cli_out.summary.json"
    rc = log_pipeline_main(
        [
            "--input",
            str(FIXTURES_DIR),
            "--output",
            str(cli_out),
            "--summary-json",
            str(cli_summary),
        ]
    )
    assert rc == 0
    assert cli_out.is_file()
    summary_data = json.loads(cli_summary.read_text(encoding="utf-8"))
    assert summary_data["total_runs"] == 3
    assert ul_to_nl(12.345) == 12_345


def test_fetch_execution_logs_offline_manifest(tmp_path: Path) -> None:
    script_path = REPO_ROOT / "scripts" / "fetch_execution_logs.py"
    ps_csv = tmp_path / "sample_plateshuttle.csv"
    ps_csv.write_text(
        "timestamp,device,operation,source_slot,dest_slot,plate_id,duration_s,status\n"
        "2026-05-01T12:00:00Z,Shuttle-1,move_plate,slot_A,slot_B,plate_99,3.5,succeeded\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "exec_logs_cache"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data-dir",
            str(out_dir),
            "--offline",
            "--plateshuttle-archive",
            str(ps_csv),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    manifest_file = out_dir / "manifest.json"
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["export"]["total_runs"] >= 4
    assert len(manifest["export"]["sha256"]) == 64
