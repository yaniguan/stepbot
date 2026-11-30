"""End-to-end physical OT-2 HTTP v2 pre-flight gate & DryRunAuditTransport tests."""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import re
from typing import Any

import pytest

from stepbot import (
    MIN_SAFE_LABWARE_Z_OFFSET_MM,
    DryRunAuditTransport,
    McpSecurityViolation,
    OpentronsHttpRunAdapter,
    StepbotMcpExecutor,
    compile_protocol,
    compile_with_mcp_envelope,
    parse_and_validate,
    validate_labware_offsets,
)
from stepbot.robot_http import normalize_hardware_pipette_model

CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")

OT2_ASSAY_DICT: dict[str, Any] = {
    "metadata": {"name": "OT-2 Hardware Pre-Flight Assay", "apiLevel": "2.16"},
    "deck": {
        "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
        "res": {"labware": "nest_12_reservoir_15ml", "slot": 2},
        "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 4},
    },
    "pipettes": {
        "left": {"model": "p300_single_gen2", "tip_racks": ["tips"]},
    },
    "liquids": {
        "buffer": {"wells": "res:A1", "volume": 5000.0},
    },
    "steps": [
        {"distribute": {"src": "res:A1", "dst": "plate:A1-A4", "volume": 75.0, "new_tip": "once"}},
    ],
}


def test_labware_offset_sanity_bounds_reject_z_crash_and_non_finite() -> None:
    assert MIN_SAFE_LABWARE_Z_OFFSET_MM == -5.0

    # Safe boundary z == -5.0 mm and nominal small offsets pass
    valid = validate_labware_offsets(
        [
            {
                "definitionUri": "opentrons/corning_96_wellplate_360ul_flat/1",
                "location": {"slotName": "1"},
                "vector": {"x": 0.25, "y": -0.40, "z": -5.0},
            }
        ]
    )
    assert len(valid) == 1
    assert valid[0]["vector"]["z"] == -5.0

    # z < -5.0 mm risks crashing nozzle through well bottom into aluminum deck
    for unsafe_z in (-5.01, -6.5, -12.0):
        with pytest.raises(McpSecurityViolation) as exc_info:
            validate_labware_offsets(
                [
                    {
                        "definitionUri": "opentrons/corning_96_wellplate_360ul_flat/1",
                        "location": {"slotName": "1"},
                        "vector": {"x": 0.0, "y": 0.0, "z": unsafe_z},
                    }
                ]
            )
        assert exc_info.value.rule == "mcp_unsafe_labware_offset"
        assert "nozzle" in exc_info.value.reason

    # Excessive positive z, excessive lateral x/y, NaN, Inf, and bool rejected
    bad_vectors: list[dict[str, Any]] = [
        {"x": 0.0, "y": 0.0, "z": 25.0},
        {"x": 18.0, "y": 0.0, "z": 0.0},
        {"x": 0.0, "y": -16.0, "z": 0.0},
        {"x": float("nan"), "y": 0.0, "z": 0.0},
        {"x": 0.0, "y": float("inf"), "z": 0.0},
        {"x": 0.0, "y": 0.0, "z": True},
    ]
    for vec in bad_vectors:
        with pytest.raises(McpSecurityViolation) as exc_bad:
            validate_labware_offsets(
                [
                    {
                        "definitionUri": "opentrons/nest_12_reservoir_15ml/1",
                        "location": {"slotName": "2"},
                        "vector": vec,
                    }
                ]
            )
        assert exc_bad.value.rule == "mcp_unsafe_labware_offset"


def test_hardware_pipette_model_normalization() -> None:
    assert normalize_hardware_pipette_model(None, "p300_single_v2.1") == "p300_single_gen2"
    assert normalize_hardware_pipette_model(None, "p20_multi_v2.0") == "p20_multi_gen2"
    assert normalize_hardware_pipette_model(None, "p1000_single_v2.2") == "p1000_single_gen2"
    assert normalize_hardware_pipette_model("flex_8channel_50", None) == "flex_8channel_50"
    assert normalize_hardware_pipette_model("unknown_pipette_v99", None) is None


def test_dryrun_audit_transport_end_to_end_play_pause_estop_and_sha256_chain() -> None:
    spec = parse_and_validate(OT2_ASSAY_DICT)
    py_code = compile_protocol(OT2_ASSAY_DICT)
    expected_sha = hashlib.sha256(py_code.encode("utf-8")).hexdigest()

    safe_offsets = [
        {
            "definitionUri": "opentrons/corning_96_wellplate_360ul_flat/1",
            "location": {"slotName": "1"},
            "vector": {"x": 0.10, "y": -0.15, "z": 0.20},
        }
    ]

    with DryRunAuditTransport.from_protocol_spec(
        spec, polls_before_terminal=3
    ) as dry_run:
        adapter = dry_run.make_adapter(
            protocol_spec=spec,
            strict_calibration=True,
            labware_offsets=safe_offsets,
        )

        # 1. Strict hardware pre-flight check
        report = adapter.verify_hardware_preflight()
        assert report.ok is True
        assert report.deck_calibration_status == "OK"
        assert report.attached_pipettes == {"left": "p300_single_gen2"}
        assert "left:opentrons_96_tiprack_300ul" in report.verified_tip_lengths_mm
        assert report.validated_labware_offsets == 1

        # 2. Upload protocol & create run; verify exact byte SHA-256 on server
        proto_id, run_id = adapter.upload_and_create_run(
            py_code, expected_sha256=expected_sha
        )
        assert dry_run.uploaded_protocol_sha256(proto_id) == expected_sha
        assert adapter.get_run_state(run_id)["status"] == "idle"

        # 3. Exercise play -> pause -> play (resume) -> emergency_stop (E-STOP)
        adapter.play_run(run_id)
        assert adapter.get_run_state(run_id)["status"] == "running"

        adapter.pause_run(run_id)
        assert adapter.get_run_state(run_id)["status"] == "paused"

        adapter.play_run(run_id)
        assert adapter.get_run_state(run_id)["status"] == "running"

        adapter.emergency_stop(run_id)
        stopped_state = adapter.get_run_state(run_id)
        assert stopped_state["status"] == "stopped"
        assert stopped_state["actions"] == ["play", "pause", "play", "stop"]

        # 4. Verify cryptographic SHA-256 frame chain integrity
        audit = dry_run.export_audit_log()
        assert audit["chain_valid"] is True
        assert audit["frame_count"] == len(dry_run.audit_frames)
        assert all(f["opentrons_version"] == "3" for f in audit["frames"])
        recorded_actions = [
            f["action_type"] for f in audit["frames"] if f["action_type"] is not None
        ]
        assert recorded_actions == ["play", "pause", "play", "stop"]

        # Tampering with any frame breaks chain verification
        with dry_run._lock:
            dry_run._frames[2] = replace(dry_run._frames[2], path="/tampered")
        assert dry_run.verify_audit_chain() is False


def test_preflight_blocks_uncalibrated_deck_wrong_pipette_bad_tiplength_and_model_mismatch() -> None:
    spec = parse_and_validate(OT2_ASSAY_DICT)

    # 1. Uncalibrated OT-2 deck ('BAD_CALIBRATION')
    with DryRunAuditTransport.from_protocol_spec(
        spec, deck_calibration_status="BAD_CALIBRATION"
    ) as dry_uncal:
        adapter = dry_uncal.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_cal:
            adapter.verify_hardware_preflight()
        assert exc_cal.value.rule == "mcp_deck_uncalibrated"

    # 2. Singular/inverted z-axis in deck calibration matrix
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_mat:
        dry_mat.deck_matrix[2][2] = -1.0
        adapter = dry_mat.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_mat:
            adapter.verify_hardware_preflight()
        assert exc_mat.value.rule == "mcp_deck_uncalibrated"

    # 3. Wrong pipette model mounted on 'left' (p20 attached vs p300 required)
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_pip:
        dry_pip.instruments[0]["instrumentName"] = "p20_single_gen2"
        dry_pip.instruments[0]["instrumentModel"] = "p20_single_v2.0"
        adapter = dry_pip.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_pip:
            adapter.verify_hardware_preflight()
        assert exc_pip.value.rule == "mcp_pipette_mismatch"

    # 4. Missing pipette on required mount ('right' attached instead of 'left')
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_mount:
        dry_mount.instruments[0]["mount"] = "right"
        adapter = dry_mount.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_mnt:
            adapter.verify_hardware_preflight()
        assert exc_mnt.value.rule == "mcp_pipette_mismatch"

    # 5. Unsafe pipette calibration z-offset (< -5.0 mm)
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_poff:
        dry_poff.instruments[0]["data"]["calibratedOffset"]["offset"]["z"] = -6.2
        adapter = dry_poff.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_poff:
            adapter.verify_hardware_preflight()
        assert exc_poff.value.rule == "mcp_unsafe_calibration_offset"

    # 6. Bad / out-of-range tip-length calibration
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_tip:
        dry_tip.tip_lengths[0]["tipLength"] = 5.0  # < 15.0 mm physical floor
        adapter = dry_tip.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_tip:
            adapter.verify_hardware_preflight()
        assert exc_tip.value.rule == "mcp_unsafe_tip_length"

    # 7. Marked-bad tip-length calibration
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_tip_bad:
        dry_tip_bad.tip_lengths[0]["status"] = {"markedBad": True}
        adapter = dry_tip_bad.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_tbad:
            adapter.verify_hardware_preflight()
        assert exc_tbad.value.rule == "mcp_unsafe_tip_length"

    # 8. Robot family mismatch (OT-2 protocol sent to OT-3 Flex server)
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_flex:
        dry_flex.robot_model = "OT-3 Standard"
        adapter = dry_flex.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_mod:
            adapter.verify_hardware_preflight()
        assert exc_mod.value.rule == "mcp_hardware_model_mismatch"

    # 9. Degraded /health status
    with DryRunAuditTransport.from_protocol_spec(spec) as dry_deg:
        dry_deg.health_status = "degraded"
        adapter = dry_deg.make_adapter(protocol_spec=spec)
        with pytest.raises(McpSecurityViolation) as exc_deg:
            adapter.verify_hardware_preflight()
        assert exc_deg.value.rule == "mcp_hardware_unhealthy"


def test_mcp_executor_with_strict_preflight_commits_only_when_calibrated() -> None:
    secret = "ot2-hil-strict-preflight-secret"
    spec = parse_and_validate(OT2_ASSAY_DICT)
    bundle = compile_with_mcp_envelope(
        OT2_ASSAY_DICT, deck_epoch=1, secret_key=secret, nonce="ot2-pf-1"
    )

    # Uncalibrated deck blocks BEFORE consuming nonce or advancing deck_epoch!
    with DryRunAuditTransport.from_protocol_spec(
        spec, deck_calibration_status="UNCALIBRATED"
    ) as bad_transport:
        bad_adapter = bad_transport.make_adapter(protocol_spec=spec, strict_calibration=True)
        executor = StepbotMcpExecutor(
            secret_key=secret,
            current_deck_epoch=1,
            use_mock=True,
            hardware_adapter=bad_adapter,
        )
        with pytest.raises(McpSecurityViolation) as exc_block:
            executor.dispatch(bundle.python_code, bundle.envelope)
        assert exc_block.value.rule == "mcp_deck_uncalibrated"
        assert executor.current_deck_epoch == 1
        assert "ot2-pf-1" not in executor.consumed_nonces
        assert executor.deck_tainted is False

    # Calibrated OT-2 passes pre-flight, uploads, executes play -> succeeded, and advances epoch
    with DryRunAuditTransport.from_protocol_spec(spec) as ok_transport:
        ok_adapter = ok_transport.make_adapter(protocol_spec=spec, strict_calibration=True)
        executor = StepbotMcpExecutor(
            secret_key=secret,
            current_deck_epoch=1,
            use_mock=True,
            hardware_adapter=ok_adapter,
        )
        receipt = executor.dispatch(bundle.python_code, bundle.envelope)
        assert receipt["ok"] is True
        assert receipt["run_status"] == "succeeded"
        assert executor.current_deck_epoch == 2
        assert "ot2-pf-1" in executor.consumed_nonces
        assert ok_transport.verify_audit_chain() is True


def test_missing_opentrons_version_header_rejected_by_dryrun_server() -> None:
    import urllib.error
    import urllib.request

    with DryRunAuditTransport() as dry_run:
        req = urllib.request.Request(f"{dry_run.base_url}/health", method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises(urllib.error.HTTPError) as http_err:
            opener.open(req, timeout=5.0)
        assert http_err.value.code == 400
        assert dry_run.verify_audit_chain() is True


def test_pure_english_across_r06_modules() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for rel in (
        "src/stepbot/batch_verifier.py",
        "src/stepbot/robot_http.py",
        "tests/test_hw_preflight.py",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        assert CJK_RE.search(text) is None, f"Unexpected CJK character in {rel}"
