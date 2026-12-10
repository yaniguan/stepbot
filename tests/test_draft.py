"""Tests for the NL-to-YAML draft loop (`stepbot.draft`, issue #46). No model or network calls."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import yaml

from stepbot import compile_protocol, load_protocol_data
from stepbot.draft import (
    CallableGenerator,
    CommandGenerator,
    DraftRequest,
    ScriptedGenerator,
    action_trace,
    draft_protocol,
    extract_code_block,
    gate_yaml,
    main,
    protocol_json_schema,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

GOLD = load_protocol_data(ROOT / "examples" / "plate_fill.yaml")
GOLD_YAML = yaml.safe_dump(GOLD, sort_keys=False)


def _overfilled() -> str:
    bad = json.loads(json.dumps(GOLD))
    bad["steps"].append({"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 300}})
    return yaml.safe_dump(bad, sort_keys=False)


def test_schema_tracks_compiler_tables() -> None:
    schema = protocol_json_schema()
    assert schema["required"] == ["deck", "pipettes", "steps"]
    kinds = {next(iter(v["properties"])) for v in schema["properties"]["steps"]["items"]["oneOf"]}
    assert {"transfer", "distribute", "mix", "dilution_series", "comment"} <= kinds
    labware = schema["properties"]["deck"]["additionalProperties"]["properties"]["labware"]["enum"]
    assert "corning_96_wellplate_360ul_flat" in labware
    json.dumps(schema)


def test_schema_accepts_examples_structurally() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    for name in ("dilution_series.yaml", "plate_fill.yaml", "reservoir_mix.yaml"):
        jsonschema.validate(load_protocol_data(ROOT / "examples" / name), protocol_json_schema())


def test_gate_yaml_accepts_gold_and_matches_trace() -> None:
    gate = gate_yaml(GOLD_YAML)
    assert gate.ok and gate.stage == "check_mock"
    assert gate.python == compile_protocol(GOLD)
    assert gate.actions == action_trace(GOLD)


@pytest.mark.parametrize(
    "text,stage",
    [
        ("deck: [unclosed", "parse"),
        ("- just a list", "parse"),
        ("metadata: {name: x}\ndeck: {}\npipettes: {}\nsteps: []", "compile"),
    ],
)
def test_gate_yaml_rejects_with_stage(text: str, stage: str) -> None:
    gate = gate_yaml(text)
    assert not gate.ok and gate.stage == stage and gate.errors


def test_extract_code_block_strips_fences() -> None:
    assert extract_code_block("Here:\n```yaml\na: 1\n```\nthanks") == "a: 1\n"
    assert extract_code_block("a: 1") == "a: 1"


def test_loop_repairs_from_checker_feedback() -> None:
    gen = ScriptedGenerator([_overfilled(), GOLD_YAML])
    result = draft_protocol("fill a plate", gen, max_rounds=5)
    assert result.ok and result.rounds == 2
    assert result.actions == action_trace(GOLD)
    second = gen.requests[1]
    assert second.previous_output == _overfilled()
    assert any("holds only" in f or "capacity" in f or "exceed" in f for f in second.feedback), (
        second.feedback
    )
    assert result.receipt["history"][0]["stage"] == "compile"
    assert result.receipt["python_sha256"] is not None


def test_loop_gives_up_after_k_rounds_without_python() -> None:
    result = draft_protocol("x", ScriptedGenerator([_overfilled()]), max_rounds=3)
    assert not result.ok
    assert result.rounds == 3
    assert result.python is None
    assert [h["round"] for h in result.receipt["history"]] == [1, 2, 3]


def test_generator_receives_schema_for_constrained_decoding() -> None:
    seen: list[DraftRequest] = []

    def fn(req: DraftRequest) -> str:
        seen.append(req)
        return f"```yaml\n{GOLD_YAML}```"

    result = draft_protocol("x", CallableGenerator(fn))
    assert result.ok
    assert seen[0].schema["title"] == "stepbot protocol"
    assert seen[0].feedback == ()


def test_generator_exception_ends_loop_cleanly() -> None:
    def boom(_req: DraftRequest) -> str:
        raise RuntimeError("model offline")

    result = draft_protocol("x", CallableGenerator(boom))
    assert not result.ok
    assert result.receipt["history"][0]["stage"] == "generate"


def test_command_generator_and_cli(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.yaml"
    gold_path.write_text(GOLD_YAML, encoding="utf-8")
    script = tmp_path / "gen.py"
    script.write_text(
        "import json, sys\n"
        "req = json.load(sys.stdin)\n"
        "assert req['output_format'] == 'yaml'\n"
        f"sys.stdout.write(open({str(gold_path)!r}).read())\n",
        encoding="utf-8",
    )
    cmd = [sys.executable, str(script)]
    assert gate_yaml(CommandGenerator(cmd).generate(
        DraftRequest("x", 0, (), None, {}, "yaml")
    )).ok

    out_yaml = tmp_path / "out.yaml"
    out_py = tmp_path / "out.py"
    receipt = tmp_path / "receipt.json"
    rc = main(
        [
            "fill a plate",
            "--generator-cmd",
            f'"{sys.executable}" "{script}"',
            "-o",
            str(out_yaml),
            "--python",
            str(out_py),
            "--receipt",
            str(receipt),
        ]
    )
    assert rc == 0
    assert out_py.read_text(encoding="utf-8") == compile_protocol(GOLD)
    assert json.loads(receipt.read_text(encoding="utf-8"))["ok"] is True


def test_cli_schema(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--schema"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "stepbot protocol"


def test_prompt_suite_and_stub_arms() -> None:
    import nl_draft_eval as ev

    suite = ev.prompt_suite(20)
    assert len(suite) == 20 and len(ev.prompt_suite(36)) == 36
    assert len({s["prompt"] for s in suite}) == 20
    first = suite[0]["prompt"]
    assert "corning_96_wellplate_360ul_flat" in first and "uL" in first

    arms = ev.make_arms(48)
    sub = suite[:4]
    oracle = ev.evaluate_arm(sub, arms["stub_oracle"])
    assert oracle["pass"] == 4 and oracle["trace_match"] == 4
    assert oracle["mean_rounds_passing"] == 1.0
    repair = ev.evaluate_arm(sub, arms["stub_fault_then_repair"])
    assert repair["pass"] == 4
    assert all(r["rounds"] == 2 for r in repair["rows"]), repair["rows"]


def test_simulate_gate_times_out_instead_of_hanging(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import multiprocessing

    from stepbot import draft

    if importlib.util.find_spec("opentrons") is None:
        pytest.skip("opentrons not installed")
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("fork start method unavailable")

    def hang(_src: str) -> tuple[str, ...]:
        while True:
            pass

    monkeypatch.setattr(draft, "_simulate_inline", hang)
    errors = draft.raw_simulate_errors("", timeout_s=0.5)
    assert errors and "did not finish" in errors[0]


def test_python_arm_flags_simulate_pass_with_stepbot_fault() -> None:
    pytest.importorskip("opentrons.simulate")
    import nl_draft_eval as ev

    suite = [i for i in ev.prompt_suite(20) if i["prompt_id"] == "example_plate_fill"]
    arm = ev.evaluate_arm(suite, ev.make_arms(48)["stub_python_fault"])
    # The seeded fault for this prompt is an underfilled source: simulate accepts it,
    # stepbot's mock checker rejects it.
    assert arm["pass"] == 1
    assert arm["passes_simulate_fails_stepbot"] == 1
    assert arm["trace_match"] == 0
