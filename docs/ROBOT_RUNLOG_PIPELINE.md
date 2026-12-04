# Liquid-Handling Robot Execution Runlog Pipeline (`stepbot.log_pipeline`)

`stepbot.log_pipeline` (Pipeline 2) ingests physical and simulated liquid-handling and workcell execution logs, reconstructs exact integer-nanoliter (`1 uL = 1000 nL`) deck and tip lifecycles, detects execution faults, and exports run-disjoint `.jsonl` trajectories.

## Supported Execution-Log Schemas

1. **Opentrons HTTP v3 `/runs/{id}/commands` & JSON v6–v8 Runlogs (`opentrons_http_v3`)**
   - Supports setup and execution commands (`loadModule`, `loadLabware`, `loadPipette`, `loadLiquid`, `pickUpTip`, `aspirate`, `aspirateInPlace`, `airGap`, `dispense`, `dispenseInPlace`, `mix`, `blowOut`/`blowout`, `touchTip`, `dropTip`/`dropTipInPlace`, `waitForDuration`/`delay`, `thermocycler/*`, `heaterShaker/*`).
   - Extracts command lifecycle timestamps (`createdAt`, `startedAt`, `completedAt`) to compute empirical `duration_ms` and inter-command `dispatch_latency_ms`.

2. **`opentrons.simulate` Hierarchical Command Trees (`opentrons_simulate_tree`)**
   - Traverses `level` + `payload.text` (+ nested `logs`) execution trees from `Opentrons/opentrons` (`Apache-2.0`) protocol simulations.
   - Deduplicates composite parent headers (`Transferring`, `Distributing`, `Mixing`) and sub-aspirate `Air gap` children so leaf physical strokes are accounted once without double-counting.

3. **`PlateShuttle` Workcell Operation Logs (`plateshuttle_workcell`)**
   - Supports microplate shuttle and workcell station logs from `bioinfo-tsukuba/PlateShuttle` (`10.5281/zenodo.15357369`, `MIT`) with `timestamp`, `device`, `operation`, `source_slot`, `dest_slot`, `plate_id`, `duration_s`, and `status`.

## Four-Stage Pipeline Architecture (`RobotRunlogPipeline`)

```mermaid
flowchart LR
    A["Raw Runlog JSON / CSV"] --> B["1. Schema Detector & License Gate"]
    B --> C["2. Nanoliter Deck & Tip Reconstructor"]
    C --> D["3. Execution Anomaly & Fault Detector"]
    D --> E["4. Run-ID Group-Split JSONL Exporter"]
```

### Stage 1: Schema Auto-Detection & Provenance/License Gate
- `detect_runlog_schema` classifies inputs into `opentrons_http_v3`, `opentrons_simulate_tree`, or `plateshuttle_workcell`.
- `verify_runlog_provenance` enforces a fail-closed SPDX check:
  - Accepts `Apache-2.0` (`Opentrons/opentrons`), `MIT` (`PlateShuttle`), `BSD-*`, `CC0-1.0`, `CC-BY-4.0`, and `USER-OWNED` physical robot logs.
  - Rejects `UNASSERTED`, `NOASSERTION`, non-commercial (`-NC`) licenses, and explicitly blocks unlicensed `Opentrons/Protocols` (`protocols.opentrons.com` / `protoBuilds`) scrapes.

### Stage 2: Nanoliter Deck-State & Tip-Lifecycle Reconstructor
- Tracks integer nanoliters (`volume_before_nl`, `delta_nl`, `volume_after_nl`, `max_volume_nl`) across deck wells and modules, eliminating floating-point accumulation drift.
- Tracks per-pipette tip lifecycles (`has_tip`, `tip_origin`, `reuse_count`, `held_volume_nl`, air-gap expulsion, and liquid-contact history).

### Stage 3: Execution Anomaly & Fault Detector
Flags step-level fault codes in `anomalies`:
- `command_failed`: failed, aborted, stopped, or errored hardware commands.
- `tip_missing_aspirate` / `tip_missing_dispense`: liquid handling attempted without a mounted tip.
- `cross_contamination_tip_reuse`: tip contacts multiple distinct liquid sources or pre-filled wells without dropping the tip or rinsing at a wash station.
- `well_underflow` / `well_overflow`: well volume drops `< 0 nL` or exceeds `max_volume_nl`.
- `stalled_hardware_command`: non-wait command exceeds `stall_threshold_ms` (planned `waitForDuration`/`delay` intervals are exempted up to `planned_wait_ms + stall_threshold_ms`).

### Stage 4: Canonical Trajectory & Group-Split Exporter
- Deterministic SHA-256 hashing over `run_id` assigns all steps of a physical or simulated run to a single split (`train`, `val`, or `test`).
- `verify_zero_run_leakage` enforces zero `run_id` overlap across splits prior to writing `.jsonl`.

## CLI Usage

```bash
# Reconstruct trajectories from a directory or single runlog JSON
python -m stepbot.log_pipeline \
  --input tests/fixtures/runlogs \
  --output data/execution_logs/fixture_trajectories.jsonl

# Fetch Apache-2.0 Opentrons fixtures + simulate local examples with SHA-256 manifest
python scripts/fetch_execution_logs.py --data-dir data/execution_logs
```
