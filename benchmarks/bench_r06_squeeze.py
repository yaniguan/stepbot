"""Round 06 (`R06`) 10,000-protocol fuzz parity, throughput, and OT-2 pre-flight benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any
import warnings

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from public_protocols_eval import build_public_assay_suite  # noqa: E402
from stepbot import (  # noqa: E402
    BatchDeckVerifier,
    DryRunAuditTransport,
    McpSecurityViolation,
    ValidationError,
    check_protocol_source,
    compile_protocol,
    parse_and_validate,
    validate_labware_offsets,
)
from stepbot.batch_verifier import ERROR_CODE_NAMES, HAS_TORCH  # noqa: E402
from test_sim_differential import _generate_random_protocol  # noqa: E402

# Measured pre-R06 baseline on origin/main (commit ffd1347) over 2,000 seeded protocols
ORIGIN_MAIN_BASELINE = {
    "commit": "ffd1347",
    "parse_and_validate_proto_per_s": 2688.7,
    "compile_protocol_proto_per_s": 2687.7,
    "checker_mock_ast_proto_per_s": 589.3,
    "end_to_end_compile_plus_check_proto_per_s": 480.5,
}


def generate_10k_fuzz_corpus(n_protocols: int = 10_000, seed: int = 202606) -> list[dict[str, Any]]:
    """Build deterministic corpus combining 36 public assays + valid & fault-injected protocols."""
    rng = random.Random(seed)
    corpus: list[dict[str, Any]] = []

    for _, _, pub_proto in build_public_assay_suite():
        if len(corpus) < n_protocols:
            corpus.append(pub_proto)

    idx = 0
    while len(corpus) < n_protocols:
        proto = _generate_random_protocol(rng, idx)
        bucket = idx % 20
        if bucket == 1:
            # NaN / Inf numeric injection
            body = next(iter(proto["steps"][0].values()))
            if isinstance(body, dict):
                body["volume"] = float("nan") if (idx // 20) % 2 == 0 else float("inf")
        elif bucket == 2:
            # Source well underflow
            first_liq = next(iter(proto["liquids"].values()))
            first_liq["volume"] = 1.5
        elif bucket == 3:
            # Destination well capacity overfill
            proto["steps"].append(
                {
                    "transfer": {
                        "src": "res:A1",
                        "dst": "plate:A1",
                        "volume": 2400.0,
                        "multi_aspirate": True,
                    }
                }
            )
        elif bucket == 4:
            # Wet-tip cross-contamination (never-tip across distinct reagents)
            proto["steps"].append(
                {
                    "transfer": {
                        "src": "res:A1",
                        "dst": "plate:A7",
                        "volume": 25.0,
                        "new_tip": "never",
                    }
                }
            )
            proto["steps"].append(
                {
                    "transfer": {
                        "src": "res:A2",
                        "dst": "plate:A8",
                        "volume": 25.0,
                        "new_tip": "never",
                    }
                }
            )
        elif bucket == 5:
            # Tip-rack exhaustion scaled to pipette capacity (4 strokes x 30 wells = 120 > 96 tips)
            proto["pipettes"]["left"]["tip_racks"] = ["tips1"]
            pip_m = proto["pipettes"]["left"]["model"]
            base_cap = 20.0 if "20" in pip_m else (50.0 if "50" in pip_m else (1000.0 if "1000" in pip_m else 300.0))
            if "multi" in pip_m or "8channel" in pip_m:
                # 8-channel: 4 cols * 4 outer strokes = 16 column pickups = 128 tips > 96
                proto["steps"].append(
                    {
                        "transfer": {
                            "src": "res:A1",
                            "dst": ["plate:A1", "plate:A2", "plate:A3", "plate:A4"],
                            "volume": round(base_cap * 3.5, 1),
                            "multi_aspirate": True,
                            "new_tip": "always",
                        }
                    }
                )
            else:
                proto["steps"].append(
                    {
                        "transfer": {
                            "src": "res:A1",
                            "dst": [f"plate:{r}{c}" for r in "ABCDEF" for c in range(1, 6)],
                            "volume": round(base_cap * 3.5, 1),
                            "multi_aspirate": True,
                            "new_tip": "always",
                        }
                    }
                )
        elif bucket == 6:
            # Distribute disposal headroom overflow or stroke < min_volume
            if (idx // 20) % 2 == 0:
                proto["steps"].append(
                    {
                        "distribute": {
                            "src": "res:A1",
                            "dst": ["plate:A1", "plate:A2"],
                            "volume": 295.0,
                            "disposal_volume": 25.0,
                        }
                    }
                )
            else:
                proto["steps"].append(
                    {
                        "transfer": {
                            "src": "res:A1",
                            "dst": "plate:A1",
                            "volume": 0.1,
                        }
                    }
                )
        elif bucket == 7:
            # Mix volume exceeds resident well liquid
            proto["steps"].append(
                {
                    "mix": {
                        "wells": "plate:A11",
                        "volume": 50.0,
                        "reps": 3,
                    }
                }
            )
        corpus.append(proto)
        idx += 1

    return corpus


def run_hw_preflight_audit() -> dict[str, Any]:
    """Verify physical OT-2 pre-flight gate & DryRunAuditTransport SHA-256 frame chain."""
    sample_proto = build_public_assay_suite()[0][2]
    spec = parse_and_validate(sample_proto)
    py_code = compile_protocol(sample_proto)
    expected_sha = hashlib.sha256(py_code.encode("utf-8")).hexdigest()

    z_crash_blocked = False
    try:
        validate_labware_offsets(
            [
                {
                    "definitionUri": "opentrons/corning_96_wellplate_360ul_flat/1",
                    "location": {"slotName": "1"},
                    "vector": {"x": 0.0, "y": 0.0, "z": -5.25},
                }
            ]
        )
    except McpSecurityViolation as exc:
        z_crash_blocked = exc.rule == "mcp_unsafe_labware_offset"

    with DryRunAuditTransport.from_protocol_spec(spec, polls_before_terminal=2) as transport:
        adapter = transport.make_adapter(
            protocol_spec=spec,
            strict_calibration=True,
            labware_offsets=[
                {
                    "definitionUri": "opentrons/corning_96_wellplate_360ul_flat/1",
                    "location": {"slotName": "1"},
                    "vector": {"x": 0.1, "y": -0.1, "z": 0.15},
                }
            ],
        )
        pf_report = adapter.verify_hardware_preflight()
        proto_id, run_id = adapter.upload_and_create_run(py_code, expected_sha256=expected_sha)
        adapter.play_run(run_id)
        adapter.pause_run(run_id)
        adapter.play_run(run_id)
        adapter.emergency_stop(run_id)
        final_state = adapter.get_run_state(run_id)
        audit_log = transport.export_audit_log()

    return {
        "preflight_ok": pf_report.ok,
        "z_crash_below_neg5mm_blocked": z_crash_blocked,
        "final_estop_status": final_state["status"],
        "actions_recorded": final_state["actions"],
        "audit_frame_count": audit_log["frame_count"],
        "audit_chain_valid": audit_log["chain_valid"],
        "audit_chain_sha256": audit_log["chain_sha256"],
    }


def run_benchmark(
    n_protocols: int = 10_000,
    seed: int = 202606,
    kernel_repeats: int = 5,
) -> dict[str, Any]:
    warnings.simplefilter("ignore", UserWarning)
    corpus = generate_10k_fuzz_corpus(n_protocols=n_protocols, seed=seed)

    # Warmup scalar paths
    for p in corpus[:40]:
        try:
            c = compile_protocol(p)
            check_protocol_source(c, use_mock=True)
        except ValidationError:
            pass

    # 1. Scalar parse_and_validate
    t0 = time.perf_counter()
    for p in corpus:
        try:
            parse_and_validate(p)
        except ValidationError:
            pass
    t_parse = time.perf_counter() - t0

    # 2. Scalar compile_protocol + check_protocol_source(use_mock=True)
    scalar_verdicts: list[bool] = []
    compiled_scripts: list[str] = []
    t_comp_start = time.perf_counter()
    compiled_map: list[str | None] = []
    for p in corpus:
        try:
            code = compile_protocol(p)
            compiled_map.append(code)
            compiled_scripts.append(code)
        except ValidationError:
            compiled_map.append(None)
    t_compile = time.perf_counter() - t_comp_start

    t_chk_start = time.perf_counter()
    for maybe_code in compiled_map:
        if maybe_code is None:
            scalar_verdicts.append(False)
        else:
            res = check_protocol_source(maybe_code, use_mock=True)
            scalar_verdicts.append(bool(res.ok))
    t_check = time.perf_counter() - t_chk_start

    n_valid = sum(1 for v in scalar_verdicts if v)
    n_invalid = n_protocols - n_valid

    # 3. Vectorized BatchDeckVerifier across NumPy & PyTorch (CPU + CUDA if available)
    configs: list[tuple[str, str, str, str]] = [
        ("numpy_cpu_int64_nl", "numpy", "cpu", "int64_nl"),
        ("numpy_cpu_float64_ul", "numpy", "cpu", "float64_ul"),
    ]
    cuda_available = False
    cuda_device_name: str | None = None
    if HAS_TORCH:
        import torch

        configs.append(("torch_cpu_int64_nl", "torch", "cpu", "int64_nl"))
        configs.append(("torch_cpu_float64_ul", "torch", "cpu", "float64_ul"))
        if torch.cuda.is_available():
            cuda_available = True
            cuda_device_name = str(torch.cuda.get_device_name(0))
            configs.append(("torch_cuda_int64_nl", "torch", "cuda", "int64_nl"))
            configs.append(("torch_cuda_float64_ul", "torch", "cuda", "float64_ul"))

    batch_metrics: dict[str, Any] = {}
    error_breakdown: dict[str, int] = {}

    for label, backend, device, vol_mode in configs:
        verifier = BatchDeckVerifier(
            backend=backend,
            device=device,
            volume_mode=vol_mode,
            chunk_size=1024,
        )
        # Warmup
        warm_prog = verifier.encode_bucketed(corpus[:256], bucket_size=128)
        verifier.verify_bucketed(warm_prog)
        if device == "cuda" and HAS_TORCH:
            import torch

            torch.cuda.synchronize()

        t_e2e_0 = time.perf_counter()
        bucketed_prog = verifier.encode_bucketed(corpus, bucket_size=1024)
        res_full = verifier.verify_bucketed(bucketed_prog, verdicts_only=False)
        if device == "cuda" and HAS_TORCH:
            import torch

            torch.cuda.synchronize()
        t_e2e = time.perf_counter() - t_e2e_0

        # Pre-warm device cache once before measuring pure tensor kernel throughput
        verifier.verify_bucketed(bucketed_prog, verdicts_only=True)
        if device == "cuda" and HAS_TORCH:
            import torch

            torch.cuda.synchronize()

        t_kern_0 = time.perf_counter()
        for _ in range(kernel_repeats):
            res_kern = verifier.verify_bucketed(bucketed_prog, verdicts_only=True)
        if device == "cuda" and HAS_TORCH:
            import torch

            torch.cuda.synchronize()
        t_kern = (time.perf_counter() - t_kern_0) / kernel_repeats

        verdicts = res_full.ok.tolist()
        assert res_kern.ok.tolist() == verdicts
        matches = sum(1 for a, b in zip(scalar_verdicts, verdicts) if a == b)
        parity_pct = round(matches / n_protocols * 100.0, 4)
        if matches != n_protocols:
            first_diff = [
                i for i, (a, b) in enumerate(zip(scalar_verdicts, verdicts)) if a != b
            ][:10]
            raise RuntimeError(
                f"Parity failure on {label}: {matches}/{n_protocols}, first diffs={first_diff}"
            )

        if not error_breakdown:
            for code_id, code_name in ERROR_CODE_NAMES.items():
                cnt = int((res_full.error_codes == code_id).sum())
                if cnt > 0:
                    error_breakdown[code_name] = cnt

        e2e_pps = round(n_protocols / t_e2e, 1)
        kern_pps = round(n_protocols / t_kern, 1)
        batch_metrics[label] = {
            "backend": backend,
            "device": device,
            "volume_mode": vol_mode,
            "parity_matched": matches,
            "parity_total": n_protocols,
            "parity_pct": parity_pct,
            "end_to_end_elapsed_s": round(t_e2e, 4),
            "end_to_end_proto_per_s": e2e_pps,
            "end_to_end_speedup_vs_origin_main_e2e": round(
                e2e_pps / ORIGIN_MAIN_BASELINE["end_to_end_compile_plus_check_proto_per_s"], 2
            ),
            "tensor_kernel_elapsed_s": round(t_kern, 4),
            "tensor_kernel_proto_per_s": kern_pps,
            "tensor_kernel_speedup_vs_origin_main_checker": round(
                kern_pps / ORIGIN_MAIN_BASELINE["checker_mock_ast_proto_per_s"], 2
            ),
        }

    scalar_parse_pps = round(n_protocols / t_parse, 1)
    scalar_compile_pps = round(n_protocols / t_compile, 1)
    scalar_check_pps = round(len(compiled_scripts) / max(t_check, 1e-9), 1)
    scalar_e2e_pps = round(n_protocols / (t_compile + t_check), 1)

    hw_audit = run_hw_preflight_audit()

    return {
        "round": "R06",
        "repository": "stepbot",
        "branch": "perf/r06-vectorized-planner-and-hw-preflight",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_available": cuda_available,
            "cuda_device_name": cuda_device_name,
        },
        "corpus": {
            "n_protocols": n_protocols,
            "seed": seed,
            "accepted_protocols": n_valid,
            "rejected_protocols": n_invalid,
            "error_category_counts": error_breakdown,
        },
        "origin_main_baseline": ORIGIN_MAIN_BASELINE,
        "optimized_scalar": {
            "parse_and_validate_proto_per_s": scalar_parse_pps,
            "parse_and_validate_speedup": round(
                scalar_parse_pps / ORIGIN_MAIN_BASELINE["parse_and_validate_proto_per_s"], 2
            ),
            "compile_protocol_proto_per_s": scalar_compile_pps,
            "compile_protocol_speedup": round(
                scalar_compile_pps / ORIGIN_MAIN_BASELINE["compile_protocol_proto_per_s"], 2
            ),
            "checker_mock_proto_per_s": scalar_check_pps,
            "checker_mock_speedup": round(
                scalar_check_pps / ORIGIN_MAIN_BASELINE["checker_mock_ast_proto_per_s"], 2
            ),
            "end_to_end_compile_plus_check_proto_per_s": scalar_e2e_pps,
            "end_to_end_speedup": round(
                scalar_e2e_pps
                / ORIGIN_MAIN_BASELINE["end_to_end_compile_plus_check_proto_per_s"],
                2,
            ),
        },
        "batch_deck_verifier": batch_metrics,
        "hardware_preflight_audit": hw_audit,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run R06 10,000-protocol stepbot benchmark.")
    parser.add_argument("--n-protocols", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=202606)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "r06_squeeze_report.json",
    )
    args = parser.parse_args()
    report = run_benchmark(n_protocols=args.n_protocols, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
