"""Tests for stepbot ProtocolDAG compiler, LLM bench-note intake, rules, and formal verifier."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

import pytest

from stepbot.compiler import compile_protocol
from stepbot.llm_protocol_intake import (
    BenchNoteCompilationError,
    NonStandardBenchNoteCompiler,
    OfflineSemanticClauseParser,
    VagueBenchNoteError,
    build_default_llm_client,
    parse_duration_shorthand_s,
    parse_temperature_shorthand_c,
    parse_volume_shorthand_ul,
)
from stepbot.models import ValidationError
from stepbot.protocol_dag import (
    SCHEMA_VERSION,
    DependencyEdge,
    FormalProtocolDAGVerifier,
    ProtocolDAG,
    ProtocolStepNode,
    build_protocol_dag,
    verify_protocol_dag,
)
from stepbot.protocol_dag import main as dag_cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_parallel_mastermix_and_columns_produce_genuinely_parallel_dag() -> None:
    """Two independent mastermix/column branches share a buffer reservoir but form parallel layers."""
    proto: dict[str, Any] = {
        "metadata": {"name": "Parallel Mastermixes", "apiLevel": "2.16"},
        "deck": {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "reservoir": {"labware": "nest_12_reservoir_15ml", "slot": 2},
            "tubes": {
                "labware": "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap",
                "slot": 4,
            },
            "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
        },
        "pipettes": {
            "left": {"model": "p300_single_gen2", "tip_racks": ["tips"]},
        },
        "liquids": {
            "buffer": {"wells": "reservoir:A1", "volume": 5000.0},
            "enzyme_a": {"wells": "tubes:A1", "volume": 500.0},
            "enzyme_b": {"wells": "tubes:B1", "volume": 500.0},
        },
        "steps": [
            # Branch A on plate:A1
            {
                "transfer": {
                    "src": "reservoir:A1",
                    "dst": "plate:A1",
                    "volume": 80.0,
                    "new_tip": "always",
                }
            },
            {
                "transfer": {
                    "src": "tubes:A1",
                    "dst": "plate:A1",
                    "volume": 20.0,
                    "new_tip": "always",
                }
            },
            {"mix": {"wells": "plate:A1", "volume": 50.0, "reps": 3, "new_tip": "once"}},
            # Branch B on plate:B1 (independent of plate:A1!)
            {
                "transfer": {
                    "src": "reservoir:A1",
                    "dst": "plate:B1",
                    "volume": 80.0,
                    "new_tip": "always",
                }
            },
            {
                "transfer": {
                    "src": "tubes:B1",
                    "dst": "plate:B1",
                    "volume": 20.0,
                    "new_tip": "always",
                }
            },
            {"mix": {"wells": "plate:B1", "volume": 50.0, "reps": 3, "new_tip": "once"}},
        ],
    }

    dag = build_protocol_dag(proto)
    assert dag.schema_version == SCHEMA_VERSION
    assert len(dag.nodes) == 6
    # Transitive reduction keeps 0->1->2 and 3->4->5 (4 edges total, no transitive 0->2 or 3->5)
    edge_pairs = {(e.src, e.dst) for e in dag.edges}
    assert edge_pairs == {(0, 1), (1, 2), (3, 4), (4, 5)}
    assert dag.depth_layers == ((0, 3), (1, 4), (2, 5))
    assert dag.parallelism_speedup == pytest.approx(2.0, rel=1e-3)

    report = verify_protocol_dag(dag)
    assert report.ok is True
    assert report.confluent is True
    assert report.linearizations_checked >= 2
    assert report.final_volumes_nl["plate:A1"] == 100_000
    assert report.final_volumes_nl["plate:B1"] == 100_000
    assert report.final_volumes_nl["reservoir:A1"] == 4_840_000
    assert report.final_species["plate:A1"] == ("buffer", "enzyme_a")
    assert report.final_species["plate:B1"] == ("buffer", "enzyme_b")

    # Round-trip JSON serialization & SHA-256 stability
    reloaded = ProtocolDAG.from_dict(dag.to_dict())
    assert reloaded.dag_sha256 == dag.dag_sha256
    assert "flowchart TD" in dag.to_mermaid()


def test_war_and_raw_well_hazards_and_bundled_examples() -> None:
    """Verify WAR (dispense after aspirate) and RAW (aspirate after dispense) plus bundled YAML examples."""
    proto: dict[str, Any] = {
        "metadata": {"name": "WAR and RAW Test", "apiLevel": "2.16"},
        "deck": {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "reservoir": {"labware": "nest_12_reservoir_15ml", "slot": 2},
            "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
        },
        "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
        "liquids": {
            "stock": {"wells": "plate:A1", "volume": 100.0},
            "diluent": {"wells": "reservoir:A1", "volume": 1000.0},
        },
        "steps": [
            # Step 0: aspirate from plate:A1 -> plate:A2
            {
                "transfer": {
                    "src": "plate:A1",
                    "dst": "plate:A2",
                    "volume": 50.0,
                    "new_tip": "always",
                }
            },
            # Step 1: dispense diluent into plate:A1 (WAR relative to Step 0 reading plate:A1!)
            {
                "transfer": {
                    "src": "reservoir:A1",
                    "dst": "plate:A1",
                    "volume": 50.0,
                    "new_tip": "always",
                }
            },
            # Step 2: aspirate from plate:A2 -> plate:A3 (RAW relative to Step 0 writing plate:A2!)
            {
                "transfer": {
                    "src": "plate:A2",
                    "dst": "plate:A3",
                    "volume": 25.0,
                    "new_tip": "always",
                }
            },
        ],
    }
    dag = build_protocol_dag(proto)
    by_pair = {(e.src, e.dst): e.hazard for e in dag.edges}
    assert by_pair[(0, 1)] == "WAR"
    assert by_pair[(0, 2)] == "RAW"
    assert dag.depth_layers == ((0,), (1, 2))
    assert verify_protocol_dag(dag).ok is True

    # Bundled YAML example protocols compile and verify cleanly
    for yaml_name in ("dilution_series.yaml", "plate_fill.yaml", "reservoir_mix.yaml"):
        ex_path = REPO_ROOT / "examples" / yaml_name
        ex_dag = build_protocol_dag(ex_path)
        ex_rep = verify_protocol_dag(ex_dag)
        assert ex_rep.ok is True, f"{yaml_name} failed DAG verification: {ex_rep.violations}"


def test_opentrons_python_v2_ast_parallel_modules_and_dual_pipettes() -> None:
    """Opentrons Python API v2 AST with thermocycler, heater_shaker, temp_mod, and dual pipettes."""
    py_source = '''
metadata = {"protocolName": "Concurrent Modules and Dual Mounts", "apiLevel": "2.16"}

def run(protocol):
    tips_l = protocol.load_labware("opentrons_96_tiprack_300ul", 1)
    tips_r = protocol.load_labware("opentrons_96_tiprack_20ul", 2)
    reservoir = protocol.load_labware("nest_12_reservoir_15ml", 3)
    tc_mod = protocol.load_module("thermocycler module gen2")
    pcr_plate = tc_mod.load_labware("nest_96_wellplate_100ul_pcr_full_skirt")
    hs_mod = protocol.load_module("heaterShakerModuleV1", 4)
    hs_plate = hs_mod.load_labware("corning_96_wellplate_360ul_flat")
    temp_mod = protocol.load_module("temperature module gen2", 6)
    cold_block = temp_mod.load_labware("opentrons_24_tuberack_nest_1.5ml_snapcap")

    pip_l = protocol.load_instrument("p300_single_gen2", "left", tip_racks=[tips_l])
    pip_r = protocol.load_instrument("p20_single_gen2", "right", tip_racks=[tips_r])

    buf = protocol.define_liquid("buffer", description="Buffer")
    enz = protocol.define_liquid("enzyme", description="Enzyme")
    reservoir["A1"].load_liquid(liquid=buf, volume=5000)
    cold_block["A1"].load_liquid(liquid=enz, volume=200)

    # Parallel wavefront: open TC lid, chill cold_block, latch heater-shaker
    tc_mod.open_lid()
    temp_mod.set_temperature(4)
    hs_mod.close_labware_latch()

    # Parallel pipetting on pcr_plate (left) and hs_plate (right)
    pip_l.transfer(50, reservoir["A1"], pcr_plate["A1"], new_tip="always")
    pip_r.transfer(10, cold_block["A1"], hs_plate["A1"], new_tip="always")

    # Independent module completions: close lid + PCR profile || shake hs_plate
    tc_mod.close_lid()
    tc_mod.execute_profile(steps=[{"temperature": 95, "hold_time_seconds": 15}], repetitions=10)
    hs_mod.set_and_wait_for_shake_speed(600)
'''
    dag = build_protocol_dag(py_source)
    rep = verify_protocol_dag(dag)
    assert rep.ok is True, rep.violations
    assert rep.confluent is True
    assert len(dag.depth_layers[0]) >= 3
    assert dag.parallelism_speedup > 1.2
    assert rep.final_volumes_nl["pcr_plate:A1"] == 50_000
    assert rep.final_volumes_nl["hs_plate:A1"] == 10_000

    # Also verify round-trip AST parsing of stepbot-generated Python code
    yaml_dict: dict[str, Any] = {
        "metadata": {"name": "Rendered Roundtrip", "apiLevel": "2.16"},
        "deck": {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "reservoir": {"labware": "nest_12_reservoir_15ml", "slot": 2},
            "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
        },
        "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
        "liquids": {"buffer": {"wells": "reservoir:A1", "volume": 2000.0}},
        "steps": [
            {"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 100.0}},
            {"discard": {"src": "plate:A1", "volume": 40.0}},
        ],
    }
    rendered_py = compile_protocol(yaml_dict)
    ast_dag = build_protocol_dag(rendered_py)
    ast_rep = verify_protocol_dag(ast_dag)
    assert ast_rep.ok is True
    assert ast_rep.final_volumes_nl["plate:A1"] == 60_000


def test_bench_note_compiler_shorthand_retroactive_wash_ranges_and_splitting() -> None:
    """NonStandardBenchNoteCompiler handles shorthand units, retroactive clauses, 3x wash, ranges, and >max splitting."""
    assert parse_temperature_shorthand_c("Incubate at RT") == (25.0, "RT->25.0C")
    assert parse_temperature_shorthand_c("Keep on ice") == (4.0, "ice->4.0C")
    assert parse_duration_shorthand_s("Incubate O/N") == (43_200.0, "O/N->43200s")
    assert parse_volume_shorthand_ul("Add 50 \u03bcL sample") == (50.0, "50 \u03bcL")
    assert parse_volume_shorthand_ul("Add 0.75 mL buffer") == (750.0, "0.75 mL")

    compiler = NonStandardBenchNoteCompiler()

    # 1. Retroactive clause ("before adding enzyme to A1, pre-mix buffer in A1") + "50 \u03bcL" + multi-well range
    notes_retro = (
        "Before adding 20 \u03bcL enzyme to A1, pre-mix 80 \u03bcL buffer in A1 (3x); "
        "Meanwhile, add 50 \u03bcL substrate to B1-B4 after dispensing 100 \u03bcL buffer to B1-B4; "
        "3x wash C1-C2 with 200 uL wash_buffer; "
        "Transfer 750 uL tris to D1; "
        "Chill plate on ice for 5 min; "
        "Incubate plate at RT O/N."
    )
    res = compiler.compile_bench_notes(notes_retro)
    assert res.verification_report.ok is True
    assert res.verification_report.confluent is True
    assert res.shorthand_normalizations["retroactive_rewrites"]

    # Verify causal order on A1: buffer transfer (node 0) -> pre-mix (node 1) -> enzyme transfer (node 2)
    a1_ops = [
        nd.op
        for nd in res.dag.nodes
        if "plate:A1" in nd.writes_resources or "plate:A1" in nd.reads_resources
    ]
    assert a1_ops[:3] == ["transfer", "mix", "transfer"]
    assert res.verification_report.final_volumes_nl["plate:A1"] == 100_000
    assert res.verification_report.final_volumes_nl["plate:B1"] == 150_000
    assert res.verification_report.final_volumes_nl["plate:B4"] == 150_000
    # 3x wash adds 200 uL and discards 200 uL three times -> net 0 nL left in C1/C2
    assert res.verification_report.final_volumes_nl["plate:C1"] == 0
    # 750 uL transfer to D1 on p300_single_gen2 splits into 3 strokes <= 300,000 nL!
    d1_nodes = [nd for nd in res.dag.nodes if "plate:D1" in nd.writes_resources]
    assert len(d1_nodes) == 1
    assert sum(d1_nodes[0].stroke_volumes_nl) == 750_000
    assert max(d1_nodes[0].stroke_volumes_nl) <= 300_000
    assert len(d1_nodes[0].stroke_volumes_nl) == 3


@pytest.mark.parametrize(
    "vague_note",
    [
        "Add a splash of ethanol to A1 and mix.",
        "Dispense some buffer into A1-A4.",
        "Add a drop of enzyme to B1.",
        "Transfer 50 uL buffer to A1, then incubate for a while.",
    ],
)
def test_bench_note_compiler_rejects_vague_quantities(vague_note: str) -> None:
    """Ambiguous unquantified expressions must fail closed rather than hallucinate numbers."""
    compiler = NonStandardBenchNoteCompiler()
    with pytest.raises(VagueBenchNoteError):
        compiler.compile_bench_notes(vague_note)


def test_cegar_verifier_feedback_repair_loop_with_flawed_llm_client() -> None:
    """CEGAR loop catches formal counterexample from LLM candidate, feeds it back, and repairs it."""

    class _FlawedThenRepairedLLMClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, ...]] = []

        def generate_protocol_json(
            self,
            bench_notes: str,
            *,
            deck_hint: Mapping[str, Any] | None = None,
            feedback: Sequence[str] = (),
        ) -> dict[str, Any]:
            self.calls.append(tuple(feedback))
            base: dict[str, Any] = {
                "metadata": {"name": "CEGAR Repair Demo", "apiLevel": "2.16"},
                "deck": {
                    "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
                    "tubes": {
                        "labware": "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap",
                        "slot": 2,
                    },
                    "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
                },
                "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
                "liquids": {
                    "enzyme_a": {"wells": "tubes:A1", "volume": 300.0},
                    "enzyme_b": {"wells": "tubes:B1", "volume": 300.0},
                },
                "steps": [],
            }
            if not feedback:
                # Attempt 0: LLM mistakenly puts thermocycler lid_closed=True while pipetting into plate!
                base["dag_modules"] = {
                    "tc": {"labware_alias": "plate", "lid_closed": True}
                }
                base["steps"] = [
                    {
                        "transfer": {
                            "src": "tubes:A1",
                            "dst": "plate:A1",
                            "volume": 50.0,
                            "new_tip": "always",
                        }
                    },
                    {
                        "transfer": {
                            "src": "tubes:B1",
                            "dst": "plate:B1",
                            "volume": 50.0,
                            "new_tip": "always",
                        }
                    },
                ]
                return base

            # Attempt 1: inspects counterexample `PIPETTE_INTO_SEALED_LABWARE` and fixes lid state!
            assert any("PIPETTE_INTO_SEALED_LABWARE" in fb for fb in feedback)
            base["dag_modules"] = {
                "tc": {"labware_alias": "plate", "lid_closed": False}
            }
            base["steps"] = [
                {
                    "transfer": {
                        "src": "tubes:A1",
                        "dst": "plate:A1",
                        "volume": 50.0,
                        "new_tip": "always",
                    }
                },
                {
                    "transfer": {
                        "src": "tubes:B1",
                        "dst": "plate:B1",
                        "volume": 50.0,
                        "new_tip": "always",
                    }
                },
            ]
            return base

    mock_client = _FlawedThenRepairedLLMClient()
    compiler = NonStandardBenchNoteCompiler(llm_client=mock_client, max_repairs=2)
    result = compiler.compile_bench_notes(
        "Transfer 50 uL enzyme_a to A1 and 50 uL enzyme_b to B1."
    )
    assert result.verification_report.ok is True
    assert result.repair_iterations == 1
    assert len(mock_client.calls) == 2

    # Unrepairable LLM client must fail closed after max_repairs
    class _AlwaysBrokenClient:
        def generate_protocol_json(
            self,
            bench_notes: str,
            *,
            deck_hint: Mapping[str, Any] | None = None,
            feedback: Sequence[str] = (),
        ) -> dict[str, Any]:
            return {
                "metadata": {"name": "Broken", "apiLevel": "2.16"},
                "deck": {
                    "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
                    "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 2},
                },
                "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
                "steps": [{"transfer": {"src": "plate:A1", "dst": "plate:A2", "volume": 50.0}}],
            }

    broken_compiler = NonStandardBenchNoteCompiler(
        llm_client=_AlwaysBrokenClient(), max_repairs=1
    )
    with pytest.raises(BenchNoteCompilationError):
        broken_compiler.compile_bench_notes("Transfer 50 uL sample from A1 to A2.")


def test_formal_verifier_catches_cycles_races_conservation_hygiene_lid_and_deadlines() -> None:
    """FormalProtocolDAGVerifier catches every mathematical and physical fault class."""
    clean_proto: dict[str, Any] = {
        "metadata": {"name": "Base Clean", "apiLevel": "2.16"},
        "deck": {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "tubes": {
                "labware": "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap",
                "slot": 2,
            },
            "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
        },
        "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
        "liquids": {
            "stock_a": {"wells": "tubes:A1", "volume": 500.0},
            "stock_b": {"wells": "tubes:B1", "volume": 500.0},
        },
        "steps": [
            {
                "transfer": {
                    "src": "tubes:A1",
                    "dst": "plate:A1",
                    "volume": 100.0,
                    "new_tip": "always",
                }
            },
            {
                "transfer": {
                    "src": "plate:A1",
                    "dst": "plate:A2",
                    "volume": 50.0,
                    "new_tip": "always",
                }
            },
        ],
    }
    clean_dag = build_protocol_dag(clean_proto)
    assert verify_protocol_dag(clean_dag).ok is True

    verifier = FormalProtocolDAGVerifier()

    # 1. Cycle injection (0 -> 1 -> 0)
    cyclic_dag = replace(
        clean_dag,
        edges=(
            *clean_dag.edges,
            DependencyEdge(src=1, dst=0, hazard="RAW", resource="plate:A1"),
        ),
    )
    cyc_rep = verifier.verify(cyclic_dag)
    assert cyc_rep.ok is False
    assert any(v.code == "DAG_CYCLE_DETECTED" for v in cyc_rep.violations)

    # 2. Invalid topological rank witness (tau(0)=2 >= tau(1)=1 on acyclic graph)
    bad_rank_nodes = (
        replace(clean_dag.nodes[0], topological_rank=2),
        replace(clean_dag.nodes[1], topological_rank=1),
    )
    bad_rank_dag = replace(clean_dag, nodes=bad_rank_nodes)
    rank_rep = verifier.verify(bad_rank_dag)
    assert rank_rep.ok is False
    assert any(v.code == "INVALID_TOPOLOGICAL_RANK_WITNESS" for v in rank_rep.violations)

    # 3. Missing Bernstein RAW hazard edge -> non-confluent linearizations & underflow!
    racy_dag = replace(clean_dag, edges=())
    race_rep = verifier.verify(racy_dag)
    assert race_rep.ok is False
    codes_race = {v.code for v in race_rep.violations}
    assert "BERNSTEIN_HAZARD_RACE" in codes_race

    # 4. Nanoliter conservation violation & unsplit pipette stroke violation
    corrupt_node0 = replace(
        clean_dag.nodes[0],
        volume_deltas_nl={"tubes:A1": -100_000, "plate:A1": 95_000},
        stroke_volumes_nl=(450_000,),
    )
    cons_dag = replace(clean_dag, nodes=(corrupt_node0, clean_dag.nodes[1]))
    cons_rep = verifier.verify(cons_dag)
    assert cons_rep.ok is False
    codes_cons = {v.code for v in cons_rep.violations}
    assert "NANOLITER_CONSERVATION_BROKEN" in codes_cons
    assert "STROKE_EXCEEDS_PIPETTE_MAX" in codes_cons

    # 5. Cross-reagent tip contamination (`new_tip='once'` across two distinct stocks into separate wells)
    contam_node = ProtocolStepNode(
        node_id=0,
        op="transfer",
        reads_resources=("tubes:A1", "tubes:B1"),
        writes_resources=("plate:A1", "plate:B1"),
        volume_deltas_nl={
            "tubes:A1": -50_000,
            "tubes:B1": -50_000,
            "plate:A1": 50_000,
            "plate:B1": 50_000,
        },
        duration_s=5.0,
        topological_rank=0,
        pipette="left",
        new_tip="once",
        requires_tip=True,
        allow_contamination=False,
        stroke_volumes_nl=(50_000, 50_000),
        params={
            "src": ["tubes:A1", "tubes:B1"],
            "dst": ["plate:A1", "plate:B1"],
            "volume_ul": 50.0,
        },
    )
    contam_dag = replace(clean_dag, nodes=(contam_node,), edges=(), topological_order=(0,), depth_layers=((0,),))
    contam_rep = verifier.verify(contam_dag)
    assert contam_rep.ok is False
    assert any(v.code == "CROSS_REAGENT_TIP_CONTAMINATION" for v in contam_rep.violations)

    # 6. Sealed-lid & heater-shaker latch interlocks
    open_pcr_node = ProtocolStepNode(
        node_id=0,
        op="thermocycler_profile",
        reads_resources=("seal:plate",),
        writes_resources=("module:tc", "labware_state:plate"),
        volume_deltas_nl={},
        duration_s=120.0,
        topological_rank=0,
        module="tc",
        params={"labware": "plate", "max_temperature_c": 95.0},
    )
    unlatched_hs_node = ProtocolStepNode(
        node_id=1,
        op="heater_shaker_shake",
        reads_resources=("seal:plate",),
        writes_resources=("module:hs", "labware_state:plate"),
        volume_deltas_nl={},
        duration_s=30.0,
        topological_rank=1,
        module="hs",
        params={"labware": "plate", "rpm": 800.0},
    )
    mod_fault_dag = replace(
        clean_dag,
        nodes=(open_pcr_node, unlatched_hs_node),
        edges=(DependencyEdge(src=0, dst=1, hazard="MODULE", resource="labware_state:plate"),),
        topological_order=(0, 1),
        depth_layers=((0,), (1,)),
    )
    mod_rep = verifier.verify(mod_fault_dag)
    assert mod_rep.ok is False
    mod_codes = {v.code for v in mod_rep.violations}
    assert "THERMOCYCLER_OPEN_LID_PROFILE" in mod_codes
    assert "HEATER_SHAKER_UNLATCHED" in mod_codes

    # 7. Temporal `max_lag_s` feasibility (feasible vs infeasible difference-bound cycle)
    feasible_deadline_dag = replace(
        clean_dag,
        edges=(
            DependencyEdge(
                src=0,
                dst=1,
                hazard="TEMPORAL",
                resource="quench_deadline",
                min_lag_s=2.0,
                max_lag_s=15.0,
            ),
        ),
    )
    feas_rep = verifier.verify(feasible_deadline_dag)
    assert feas_rep.ok is True
    gap = (
        feas_rep.schedule_start_s[1]
        - (feas_rep.schedule_start_s[0] + feasible_deadline_dag.nodes[0].duration_s)
    )
    assert 2.0 - 1e-6 <= gap <= 15.0 + 1e-6

    infeasible_deadline_dag = replace(
        clean_dag,
        edges=(
            DependencyEdge(
                src=0,
                dst=1,
                hazard="TEMPORAL",
                resource="quench_deadline",
                min_lag_s=30.0,
                max_lag_s=5.0,
            ),
        ),
    )
    infeas_rep = verifier.verify(infeasible_deadline_dag)
    assert infeas_rep.ok is False
    assert any(v.code == "TEMPORAL_MAX_LAG_INFEASIBLE" for v in infeas_rep.violations)


def test_cli_and_default_llm_client_factory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `python -m stepbot.protocol_dag` supports YAML, bench notes, output file, and Mermaid."""
    assert isinstance(build_default_llm_client("offline"), OfflineSemanticClauseParser)
    with pytest.raises(ValidationError):
        build_default_llm_client("unknown_provider")

    out_json = tmp_path / "dag_out.json"
    rc = dag_cli_main(
        [
            "Before adding 20 uL enzyme to A1, pre-mix 80 uL buffer in A1",
            "--bench-notes",
            "-o",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["dag"]["schema_version"] == SCHEMA_VERSION
    assert payload["verification"]["ok"] is True

    rc_mmd = dag_cli_main([str(REPO_ROOT / "examples" / "plate_fill.yaml"), "--mermaid"])
    assert rc_mmd == 0
    captured = capsys.readouterr().out
    assert "flowchart TD" in captured


def test_exact_brief_retroactive_premix_deadline_and_live_http_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact 'before adding enzyme to A1, pre-mix buffer in A1' + quench deadline + HTTP clients."""
    compiler = NonStandardBenchNoteCompiler()
    res = compiler.compile_bench_notes(
        "Before adding 20 uL enzyme to A1, pre-mix buffer in A1; "
        "Within 30 s of adding 15 uL activator to B1, add 15 uL quench to B1."
    )
    assert res.verification_report.ok is True
    assert res.verification_report.final_volumes_nl["plate:A1"] == 120_000
    assert res.verification_report.final_volumes_nl["plate:B1"] == 30_000
    assert any(e.max_lag_s == 30.0 for e in res.dag.edges)

    # Test OpenAI, Gemini, and Anthropic JSON-schema HTTP clients via mocked urlopen
    sample_proto = json.dumps(res.protocol_dict)

    class _FakeHttpResp:
        def __init__(self, body_obj: dict[str, Any]) -> None:
            self._bytes = json.dumps(body_obj).encode("utf-8")

        def read(self) -> bytes:
            return self._bytes

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _mock_urlopen(req: Any, timeout: float = 30.0) -> _FakeHttpResp:
        url = str(req.full_url)
        if "generativelanguage.googleapis.com" in url:
            return _FakeHttpResp(
                {"candidates": [{"content": {"parts": [{"text": sample_proto}]}}]}
            )
        if "api.anthropic.com" in url:
            return _FakeHttpResp(
                {
                    "content": [
                        {
                            "type": "tool_use",
                            "name": "emit_stepbot_protocol",
                            "input": res.protocol_dict,
                        }
                    ]
                }
            )
        return _FakeHttpResp(
            {"choices": [{"message": {"content": sample_proto}}]}
        )

    monkeypatch.setattr("urllib.request.urlopen", _mock_urlopen)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    for provider in ("openai", "gemini", "anthropic"):
        client = build_default_llm_client(provider)
        compiled = NonStandardBenchNoteCompiler(llm_client=client).compile_bench_notes(
            "Add 20 uL enzyme to A1."
        )
        assert compiled.verification_report.ok is True


def test_rt_pcr_disambiguation_and_expanded_vague_terms() -> None:
    from stepbot.llm_protocol_intake import assert_no_vague_quantities

    assert parse_temperature_shorthand_c("Incubate at RT for 10 min") == (25.0, "RT->25.0C")
    assert parse_temperature_shorthand_c("Incubate at room temperature for 10 min") == (25.0, "RT->25.0C")
    for non_temp in (
        "Run RT-PCR for 30 cycles",
        "Prepare RT-qPCR master mix",
        "Add RT enzyme to plate:A1",
        "Set up reverse transcriptase RT reaction",
    ):
        assert parse_temperature_shorthand_c(non_temp) is None, f"False RT match: {non_temp}"

    for phrase in (
        "Add a scoop of salt to plate:A1",
        "Add a spatula tip of catalyst",
        "Add a minimal amount of DMSO",
        "Add enough to cover the tissue",
        "Top up water q.s.",
        "Add buffer as required",
    ):
        with pytest.raises(VagueBenchNoteError):
            assert_no_vague_quantities(phrase)

