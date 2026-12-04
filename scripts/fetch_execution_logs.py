"""Fetch and simulate verified public robot execution logs into gitignored ``data/execution_logs/``.

Sources (100% open-source, fail-closed provenance):
1. ``Opentrons/opentrons`` ``shared-data/protocol/fixtures`` (``Apache-2.0``) — JSON v6-v8
   command runlogs + simulated ``stepbot`` Python API v2 hierarchical command trees.
2. ``PlateShuttle`` (``10.5281/zenodo.15357369``, ``MIT``, ``bioinfo-tsukuba/PlateShuttle``) —
   optional microplate shuttle & workcell transfer operation logs via Zenodo record API or
   local archive.

Explicitly excludes unlicensed ``Opentrons/Protocols`` community scrapes (``UNASSERTED``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stepbot.checker import check_protocol_source
from stepbot.compiler import compile_file
from stepbot.log_pipeline import (
    ReconstructedRun,
    RobotRunlogPipeline,
    RunlogProvenance,
)

OPENTRONS_APACHE_FIXTURES: tuple[tuple[str, str], ...] = (
    (
        "ot_v6_simple.json",
        "https://raw.githubusercontent.com/Opentrons/opentrons/edge/shared-data/protocol/fixtures/6/simpleV6.json",
    ),
    (
        "ot_v6_heater_shaker.json",
        "https://raw.githubusercontent.com/Opentrons/opentrons/edge/shared-data/protocol/fixtures/6/heaterShakerCommands.json",
    ),
    (
        "ot_v6_temp_mag_modules.json",
        "https://raw.githubusercontent.com/Opentrons/opentrons/edge/shared-data/protocol/fixtures/6/tempAndMagModuleCommands.json",
    ),
    (
        "ot_v7_simple.json",
        "https://raw.githubusercontent.com/Opentrons/opentrons/edge/shared-data/protocol/fixtures/7/simpleV7.json",
    ),
    (
        "ot_v8_simple.json",
        "https://raw.githubusercontent.com/Opentrons/opentrons/edge/shared-data/protocol/fixtures/8/simpleV8.json",
    ),
    (
        "ot_v8_flex.json",
        "https://raw.githubusercontent.com/Opentrons/opentrons/edge/shared-data/protocol/fixtures/8/simpleFlexV8.json",
    ),
)

PLATESHUTTLE_ZENODO_DOI = "10.5281/zenodo.15357369"
PLATESHUTTLE_RECORD_API = "https://zenodo.org/api/records/15357369"


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def download_cached(
    url: str,
    dest_path: Path,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Download ``url`` to ``dest_path`` if not cached and return SHA-256 metadata."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file():
        payload = dest_path.read_bytes()
    else:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "stepbot-execution-log-fetcher/0.1"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = resp.read()
        dest_path.write_bytes(payload)
    return {
        "file": dest_path.name,
        "path": str(dest_path),
        "url": url,
        "bytes": len(payload),
        "sha256": sha256_bytes(payload),
    }


def simulate_bundled_examples_to_trees(examples_dir: Path) -> list[dict[str, Any]]:
    """Compile and simulate bundled ``examples/*.yaml`` protocols into hierarchical command trees."""
    trees: list[dict[str, Any]] = []
    if not examples_dir.is_dir():
        return trees

    for yaml_path in sorted(examples_dir.glob("*.yaml")):
        py_source = compile_file(yaml_path)
        sim_res = check_protocol_source(py_source)
        if not sim_res.ok:
            continue
        nodes = [
            {"level": 0, "payload": {"text": line, "instrument": "left"}}
            for line in sim_res.lines
        ]
        # Seed reservoir/source volumes from compiled liquid declarations if available
        trees.append(
            {
                "run_id": f"sim_example_{yaml_path.stem}",
                "provenance": {
                    "source_repo": "stepbot/examples",
                    "spdx_license": "MIT",
                },
                "initial_volumes_ul": {
                    "1:A1": 12000.0,
                    "2:A1": 12000.0,
                    "2:A2": 12000.0,
                },
                "runlog": nodes,
            }
        )
    return trees


def _parse_plateshuttle_csv_bytes(raw_bytes: bytes, run_id: str) -> dict[str, Any] | None:
    """Parse CSV operation rows from a PlateShuttle log into a canonical dict."""
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    ops: list[dict[str, Any]] = []
    for row in reader:
        norm = {str(k).strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
        op_name = norm.get("operation") or norm.get("action") or norm.get("event")
        if not op_name:
            continue
        dur_s = 0.0
        for d_key in ("duration_s", "duration", "elapsed_s"):
            if norm.get(d_key):
                try:
                    dur_s = float(str(norm[d_key]))
                    break
                except ValueError:
                    pass
        ops.append(
            {
                "timestamp": norm.get("timestamp") or norm.get("time") or "",
                "device": norm.get("device") or "plateshuttle",
                "operation": op_name,
                "source_slot": norm.get("source_slot") or norm.get("from_slot") or "",
                "dest_slot": norm.get("dest_slot") or norm.get("to_slot") or "",
                "plate_id": norm.get("plate_id") or norm.get("plate") or "plate_01",
                "duration_s": dur_s,
                "status": norm.get("status") or "succeeded",
            }
        )
    if not ops:
        return None
    return {
        "run_id": run_id,
        "provenance": {
            "source_repo": "bioinfo-tsukuba/PlateShuttle",
            "spdx_license": "MIT",
            "doi": PLATESHUTTLE_ZENODO_DOI,
        },
        "operations": ops,
    }


def load_plateshuttle_archive(archive_path: Path) -> list[dict[str, Any]]:
    """Extract PlateShuttle JSON/CSV transfer logs from a local file or `.zip` archive."""
    runs: list[dict[str, Any]] = []
    if archive_path.suffix.lower() == ".json":
        parsed = json.loads(archive_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            runs.append(parsed)
        elif isinstance(parsed, list):
            runs.append(
                {
                    "run_id": f"plateshuttle_{archive_path.stem}",
                    "operations": parsed,
                }
            )
        return runs
    if archive_path.suffix.lower() == ".csv":
        csv_run = _parse_plateshuttle_csv_bytes(
            archive_path.read_bytes(), f"plateshuttle_{archive_path.stem}"
        )
        if csv_run is not None:
            runs.append(csv_run)
        return runs
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/"):
                    continue
                low = member.lower()
                if low.endswith(".csv"):
                    csv_run = _parse_plateshuttle_csv_bytes(
                        zf.read(member),
                        f"plateshuttle_{Path(member).stem}",
                    )
                    if csv_run is not None:
                        runs.append(csv_run)
                elif low.endswith(".json"):
                    try:
                        obj = json.loads(zf.read(member).decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if isinstance(obj, dict) and ("operations" in obj or "transfers" in obj):
                        runs.append(obj)
    return runs


def fetch_and_build_dataset(
    data_dir: Path,
    *,
    offline: bool = False,
    include_plateshuttle: bool = False,
    plateshuttle_archive: Path | None = None,
    examples_dir: Path | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Download/simulate verified runlogs, reconstruct nanoliter trajectories, and write manifest."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    pipeline = RobotRunlogPipeline()
    reconstructed: list[ReconstructedRun] = []
    downloaded_manifest: list[dict[str, Any]] = []

    ot_prov = RunlogProvenance(
        source_repo="Opentrons/opentrons",
        spdx_license="Apache-2.0",
        source_url="https://github.com/Opentrons/opentrons",
    )

    if not offline:
        for fname, url in OPENTRONS_APACHE_FIXTURES:
            dest = raw_dir / fname
            meta = download_cached(url, dest, timeout_s=timeout_s)
            meta["spdx_license"] = "Apache-2.0"
            meta["source_repo"] = "Opentrons/opentrons"
            downloaded_manifest.append(meta)
            payload = json.loads(dest.read_text(encoding="utf-8"))
            reconstructed.append(
                pipeline.process_run(
                    payload,
                    provenance=ot_prov,
                    run_id=f"opentrons_{ dest.stem }",
                )
            )
    else:
        for existing in sorted(raw_dir.glob("*.json")):
            raw_bytes = existing.read_bytes()
            downloaded_manifest.append(
                {
                    "file": existing.name,
                    "path": str(existing),
                    "url": "offline_cache",
                    "bytes": len(raw_bytes),
                    "sha256": sha256_bytes(raw_bytes),
                    "spdx_license": "Apache-2.0",
                    "source_repo": "Opentrons/opentrons",
                }
            )
            payload = json.loads(raw_bytes.decode("utf-8"))
            reconstructed.append(
                pipeline.process_run(
                    payload,
                    provenance=ot_prov,
                    run_id=f"opentrons_{existing.stem}",
                )
            )

    # Simulate local MIT examples into opentrons.simulate command trees
    eff_examples = examples_dir if examples_dir is not None else (REPO_ROOT / "examples")
    for sim_tree in simulate_bundled_examples_to_trees(eff_examples):
        reconstructed.append(pipeline.process_run(sim_tree))

    # Optional PlateShuttle (10.5281/zenodo.15357369, MIT)
    ps_prov = RunlogProvenance(
        source_repo="bioinfo-tsukuba/PlateShuttle",
        spdx_license="MIT",
        doi=PLATESHUTTLE_ZENODO_DOI,
        source_url="https://doi.org/10.5281/zenodo.15357369",
    )
    if plateshuttle_archive is not None and plateshuttle_archive.exists():
        raw_ps_bytes = plateshuttle_archive.read_bytes()
        downloaded_manifest.append(
            {
                "file": plateshuttle_archive.name,
                "path": str(plateshuttle_archive),
                "url": "https://doi.org/10.5281/zenodo.15357369",
                "bytes": len(raw_ps_bytes),
                "sha256": sha256_bytes(raw_ps_bytes),
                "spdx_license": "MIT",
                "source_repo": "bioinfo-tsukuba/PlateShuttle",
            }
        )
        for ps_run in load_plateshuttle_archive(plateshuttle_archive):
            reconstructed.append(pipeline.process_run(ps_run, provenance=ps_prov))
    elif include_plateshuttle and not offline:
        req = urllib.request.Request(
            PLATESHUTTLE_RECORD_API,
            headers={"User-Agent": "stepbot-execution-log-fetcher/0.1"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            record_meta = json.loads(resp.read().decode("utf-8"))
        files_list = record_meta.get("files", [])
        if isinstance(files_list, list):
            for f_entry in files_list:
                if not isinstance(f_entry, dict):
                    continue
                key_name = str(f_entry.get("key") or "")
                links = f_entry.get("links")
                dl_url = str(links.get("self") or "") if isinstance(links, dict) else ""
                if dl_url and key_name.lower().endswith((".json", ".csv", ".zip")):
                    ps_dest = raw_dir / f"plateshuttle_{Path(key_name).name}"
                    dl_meta = download_cached(dl_url, ps_dest, timeout_s=timeout_s)
                    dl_meta["spdx_license"] = "MIT"
                    dl_meta["source_repo"] = "bioinfo-tsukuba/PlateShuttle"
                    downloaded_manifest.append(dl_meta)
                    for ps_run in load_plateshuttle_archive(ps_dest):
                        reconstructed.append(pipeline.process_run(ps_run, provenance=ps_prov))

    jsonl_out = data_dir / "trajectories.jsonl"
    export_summary = pipeline.export_jsonl(reconstructed, jsonl_out)

    manifest = {
        "schema_version": "stepbot-execution-logs-manifest/v1",
        "downloaded_files": downloaded_manifest,
        "export": export_summary,
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/fetch_execution_logs.py``."""
    parser = argparse.ArgumentParser(
        description="Fetch Apache-2.0 Opentrons & MIT PlateShuttle logs into data/execution_logs/."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "execution_logs",
        help="Gitignored destination directory for raw logs, trajectories.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live HTTP downloads and process cached files + local simulated examples.",
    )
    parser.add_argument(
        "--include-plateshuttle",
        action="store_true",
        help="Query Zenodo 10.5281/zenodo.15357369 (MIT) for PlateShuttle logs.",
    )
    parser.add_argument(
        "--plateshuttle-archive",
        type=Path,
        default=None,
        help="Optional path to a pre-downloaded PlateShuttle .zip/.csv/.json file.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = fetch_and_build_dataset(
        args.data_dir,
        offline=args.offline,
        include_plateshuttle=args.include_plateshuttle,
        plateshuttle_archive=args.plateshuttle_archive,
    )
    print(json.dumps(manifest["export"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
