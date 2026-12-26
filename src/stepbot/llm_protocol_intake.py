"""LLM and semantic-clause compiler from non-standard bench notes to verified ProtocolDAGs.

Provides pluggable JSON-schema LLM clients (OpenAI, Gemini, Anthropic) over Python
stdlib ``urllib.request``, a deterministic offline semantic-clause parser supporting
colloquial wet-lab shorthands (``"RT"``, ``"ice"``, ``"O/N"``, ``"50 uL"`` / ``"50 \u03bcL"``),
retroactive temporal clauses (``"before X, Y"``, ``"X after Y"``), ``"Nx wash"`` loops,
multi-well ranges (``"A1-A4"``), fail-closed vague-quantity rejection
(``"a splash of ethanol"``), and a CEGAR verifier-feedback repair loop producing both
valid ``stepbot`` protocols and formally verified ``autolab-protocol-dag/v1`` ``ProtocolDAG``s.
"""

from __future__ import annotations

import copy
import json
import os
import re
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from stepbot.codegen import render_protocol
from stepbot.compiler import parse_and_validate
from stepbot.models import ProtocolSpec, ValidationError
from stepbot.protocol_dag import (
    DAGVerificationReport,
    ProtocolDAG,
    build_protocol_dag,
    verify_protocol_dag,
)


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved



class VagueBenchNoteError(ValidationError):
    """Raised when bench notes contain unquantified or ambiguous physical quantities."""


class BenchNoteCompilationError(ValidationError):
    """Raised when CEGAR repair fails to synthesize a formally verified protocol DAG."""


class LLMProtocolClient(Protocol):
    """Structural interface for pluggable LLM JSON-schema protocol synthesis backends."""

    def generate_protocol_json(
        self,
        bench_notes: str,
        *,
        deck_hint: Mapping[str, Any] | None = None,
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Translate free-text bench notes (plus optional verifier counterexamples) into protocol JSON."""


@dataclass(frozen=True)
class BenchNoteCompilationResult:
    """Verified compilation bundle produced by ``NonStandardBenchNoteCompiler``."""

    protocol_dict: dict[str, Any]
    protocol_spec: ProtocolSpec
    python_source: str
    dag: ProtocolDAG
    verification_report: DAGVerificationReport
    repair_iterations: int
    feedback_history: tuple[str, ...] = ()
    shorthand_normalizations: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Fail-Closed Vague Quantity & Shorthand Unit Canonicalizers
# ---------------------------------------------------------------------------

_VAGUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vague_volume",
        re.compile(
            r"\b(?:a\s+splash(?:\s+of)?|splashes\s+of|a\s+drop\s+of|several\s+drops(?:\s+of)?|"
            r"a\s+pinch(?:\s+of)?|a\s+dash(?:\s+of)?|a\s+scoop(?:\s+of)?|a\s+spatula\s+tip(?:\s+of)?|"
            r"a\s+bit\s+of|a\s+little(?:\s+bit)?(?:\s+of)?|"
            r"some\s+(?:buffer|ethanol|etoh|water|pbs|enzyme|reagent|media|substrate|acid|base)|"
            r"generous\s+amount|tiny\s+amount|small\s+amount|minimal\s+amount|trace\s+amount|"
            r"enough\s+to\s+(?:cover|submerge)|to\s+taste|as\s+(?:needed|required)|q\.?s\.?|unmeasured)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vague_duration",
        re.compile(
            r"\b(?:for\s+a\s+while|briefly|a\s+few\s+moments|until\s+it\s+looks\s+ready|"
            r"wait\s+some\s+time)\b",
            re.IGNORECASE,
        ),
    ),
)

_VOL_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>uL|ul|\u03bcL|\u03bcl|\u00b5L|\u00b5l|mL|ml|nL|nl)\b"
)
_REPEAT_WASH_RE = re.compile(
    r"(?:(?P<n1>\d+)\s*[xX]\s*wash|wash\b.*?\b(?P<n2>\d+)\s*[xX]|wash\b.*?\b(?P<n3>\d+)\s+times)",
    re.IGNORECASE,
)
_MIX_REPS_RE = re.compile(r"(?P<reps>\d+)\s*[xX]\b")
_TEMP_NUM_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?:\u00b0\s*C|deg\s*C|C)\b",
    re.IGNORECASE,
)
_DUR_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b",
    re.IGNORECASE,
)
_DEADLINE_RE = re.compile(
    r"(?:within(?:\s+at\s+most)?|at\s+most|<=\s*)(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>s|sec|seconds|min|minutes)\b",
    re.IGNORECASE,
)

# Matches explicit `<labware>:<well_or_range>` or bare `<well_or_range>` (`A1`, `A1-A4`, `A1:A4`, `B1-B8`)
_EXPLICIT_LW_WELL_RE = re.compile(
    r"\b(?P<lw>[a-zA-Z_][a-zA-Z0-9_]*):(?P<w1>[A-P](?:[1-9]|1[0-9]|2[0-4]))"
    r"(?:\s*[-:]\s*(?P<w2>[A-P](?:[1-9]|1[0-9]|2[0-4])))?\b"
)
_BARE_WELL_TOKEN_RE = re.compile(
    r"\b(?P<w1>[A-H](?:[1-9]|1[0-2]))(?:\s*[-:]\s*(?:[a-zA-Z_]+:)?(?P<w2>[A-H](?:[1-9]|1[0-2])))?\b"
)


def assert_no_vague_quantities(bench_notes: str) -> None:
    """Deterministic fail-closed gate rejecting unquantified/vague bench-note phrases."""
    if not bench_notes or not bench_notes.strip():
        raise VagueBenchNoteError("Bench notes cannot be empty")
    for category, pattern in _VAGUE_PATTERNS:
        m = pattern.search(bench_notes)
        if m is not None:
            snippet = m.group(0)
            raise VagueBenchNoteError(
                f"[{category}] Ambiguous unquantified bench-note expression {snippet!r}; "
                "specify explicit numeric volume/duration units."
            )


def parse_volume_shorthand_ul(text: str) -> tuple[float, str] | None:
    """Extract the first numeric volume in ``text`` and convert to microliters."""
    m = _VOL_RE.search(text)
    if m is None:
        return None
    raw_val = float(m.group("val"))
    raw_unit = m.group("unit")
    unit_lower = raw_unit.lower().replace("\u03bc", "u").replace("\u00b5", "u")
    if unit_lower == "ul":
        return raw_val, m.group(0)
    if unit_lower == "ml":
        return raw_val * 1_000.0, m.group(0)
    if unit_lower == "nl":
        return raw_val / 1_000.0, m.group(0)
    return raw_val, m.group(0)


def parse_temperature_shorthand_c(text: str) -> tuple[float, str] | None:
    """Normalize shorthand temperature phrases (``'RT'``, ``'ice'``, ``'37 C'``) to Celsius."""
    if re.search(r"\b(?:on\s+ice|ice[- ]bath|ice[- ]cold|ice)\b", text, re.IGNORECASE):
        return 4.0, "ice->4.0C"
    if re.search(
        r"\b(?:room\s+temp(?:erature)?|ambient)\b"
        r"|(?<![-\w])RT(?![-\w])(?!\s*(?:[-/]\s*(?i:PCR|qPCR|LAMP)|(?i:reaction|buffer|enzyme|mix|primer|step|kit|product|polymerase|transcriptase)\b))",
        text,
    ):
        return 25.0, "RT->25.0C"
    if re.search(r"\broom\s+temp(?:erature)?\b", text, re.IGNORECASE):
        return 25.0, "room_temperature->25.0C"
    m = _TEMP_NUM_RE.search(text)
    if m is not None:
        return float(m.group("val")), m.group(0)
    return None


def parse_duration_shorthand_s(text: str) -> tuple[float, str] | None:
    """Normalize shorthand durations (``'O/N'``, ``'overnight'``, ``'5 min'``) to seconds."""
    if re.search(r"(?:\bO/N\b|\bovernight\b)", text, re.IGNORECASE):
        return 43_200.0, "O/N->43200s"
    m = _DUR_RE.search(text)
    if m is None:
        return None
    val = float(m.group("val"))
    u = m.group("unit").lower()
    if u.startswith("h"):
        return val * 3_600.0, m.group(0)
    if u.startswith("m"):
        return val * 60.0, m.group(0)
    return val, m.group(0)


# ---------------------------------------------------------------------------
# Pluggable Live HTTPS Structured-JSON LLM Clients (Stdlib Only)
# ---------------------------------------------------------------------------

PROTOCOL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "metadata": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
                "apiLevel": {"type": "string"},
            },
            "required": ["name"],
        },
        "deck": {"type": "object"},
        "pipettes": {"type": "object"},
        "liquids": {"type": "object"},
        "steps": {"type": "array", "items": {"type": "object"}},
        "dag_modules": {"type": "object"},
        "dag_module_steps": {"type": "array", "items": {"type": "object"}},
        "dag_temporal_constraints": {"type": "array", "items": {"type": "object"}},
    },
    "required": ["metadata", "deck", "pipettes", "steps"],
}


def _build_llm_system_prompt(feedback: Sequence[str]) -> str:
    base = (
        "You are a deterministic wet-lab liquid-handling compiler targeting stepbot YAML/JSON "
        "and autolab-protocol-dag/v1. Convert bench notes into a valid JSON object with keys "
        "metadata, deck, pipettes, liquids, steps (and optional dag_modules, dag_module_steps, "
        "dag_temporal_constraints). Canonicalize 'RT'->25C, 'ice'->4C, 'O/N'->43200s, 'uL' volumes, "
        "order retroactive 'before X, Y' or 'X after Y' clauses in true causal order (Y then X), "
        "unroll 'Nx wash' into explicit transfer+discard cycles, set multi_aspirate=true when "
        "volume > pipette max_volume, and NEVER invent numbers for vague quantities."
    )
    if not feedback:
        return base
    joined_fb = "\n".join(f"- {msg}" for msg in feedback)
    return f"{base}\n\nREPAIR THE FOLLOWING FORMAL VERIFIER COUNTEREXAMPLES:\n{joined_fb}"


class OpenAIJsonSchemaClient:
    """OpenAI-compatible Chat Completions JSON-schema client using stdlib ``urllib.request``."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_s = timeout_s

    def generate_protocol_json(
        self,
        bench_notes: str,
        *,
        deck_hint: Mapping[str, Any] | None = None,
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ValidationError("OPENAI_API_KEY is required for OpenAIJsonSchemaClient")
        user_payload = bench_notes
        if deck_hint:
            user_payload += f"\n\nDECK HINT JSON:\n{json.dumps(dict(deck_hint))}"
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _build_llm_system_prompt(feedback)},
                {"role": "user", "content": user_payload},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "stepbot_protocol",
                    "strict": False,
                    "schema": PROTOCOL_JSON_SCHEMA,
                },
            },
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        content = str(raw["choices"][0]["message"]["content"])
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValidationError("OpenAI JSON-schema response was not a JSON object")
        return parsed


class GeminiJsonSchemaClient:
    """Google Gemini ``generateContent`` structured JSON client using stdlib ``urllib.request``."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s

    def generate_protocol_json(
        self,
        bench_notes: str,
        *,
        deck_hint: Mapping[str, Any] | None = None,
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ValidationError("GEMINI_API_KEY is required for GeminiJsonSchemaClient")
        prompt = f"{_build_llm_system_prompt(feedback)}\n\nBENCH NOTES:\n{bench_notes}"
        if deck_hint:
            prompt += f"\n\nDECK HINT:\n{json.dumps(dict(deck_hint))}"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = str(raw["candidates"][0]["content"]["parts"][0]["text"])
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValidationError("Gemini structured response was not a JSON object")
        return parsed


class AnthropicJsonSchemaClient:
    """Anthropic Messages tool-schema structured JSON client using stdlib ``urllib.request``."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout_s = timeout_s

    def generate_protocol_json(
        self,
        bench_notes: str,
        *,
        deck_hint: Mapping[str, Any] | None = None,
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ValidationError("ANTHROPIC_API_KEY is required for AnthropicJsonSchemaClient")
        user_msg = bench_notes
        if deck_hint:
            user_msg += f"\n\nDECK HINT:\n{json.dumps(dict(deck_hint))}"
        body = {
            "model": self.model,
            "max_tokens": 4096,
            "system": _build_llm_system_prompt(feedback),
            "tools": [
                {
                    "name": "emit_stepbot_protocol",
                    "description": "Emit canonical stepbot protocol JSON",
                    "input_schema": PROTOCOL_JSON_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": "emit_stepbot_protocol"},
            "messages": [{"role": "user", "content": user_msg}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        for block in raw.get("content", []):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                inp = block.get("input")
                if isinstance(inp, dict):
                    return inp
        raise ValidationError("Anthropic response did not contain tool_use JSON payload")


# ---------------------------------------------------------------------------
# Offline Semantic-Clause Bench Note Parser
# ---------------------------------------------------------------------------


_REAGENT_NAMES: tuple[str, ...] = (
    "wash_buffer",
    "lysis_buffer",
    "reaction_buffer",
    "mastermix_a",
    "mastermix_b",
    "mastermix",
    "substrate_a",
    "substrate_b",
    "substrate",
    "activator",
    "quench",
    "enzyme_a",
    "enzyme_b",
    "enzyme",
    "primer_f",
    "primer_r",
    "primers",
    "primer",
    "template",
    "ethanol",
    "etoh",
    "dmso",
    "pbs",
    "tris",
    "water",
    "buffer",
    "sample",
    "dye",
)


def _split_sentences_and_reorder_retroactive(
    bench_notes: str,
) -> tuple[list[tuple[str, float | None]], dict[str, Any]]:
    """Split bench notes into causally ordered atomic clauses and record normalizations.

    Rewrites:
    - ``"Before <B>, <A>"`` / ``"Prior to <B>, <A>"`` -> ``[<A>, <B>]``
    - ``"<B> after <A>"`` -> ``[<A>, <B>]``
    - ``"Within <T> of <A>, <B>"`` -> ``[<A>, (<B>, max_lag_s=T)]``
    """
    normalizations: dict[str, Any] = {"retroactive_rewrites": [], "shorthands": []}

    raw_chunks = [
        chunk.strip().lstrip("-*0123456789.) ").strip()
        for line in bench_notes.splitlines()
        for chunk in re.split(r";|(?<!\d)\.(?!\d)", line)
        if chunk.strip()
    ]

    ordered: list[tuple[str, float | None]] = []

    for chunk in raw_chunks:
        # Strip discourse parallel prefixes (`Meanwhile, ...`, `In parallel, ...`, `Separately, ...`)
        cleaned = re.sub(
            r"^(?:meanwhile|in\s+parallel|separately|concurrently|at\s+the\s+same\s+time)\s*,\s*",
            "",
            chunk,
            flags=re.IGNORECASE,
        )

        # 1. `Within <= T of <A>, <B>`
        m_within = re.match(
            r"^within\s+(?:at\s+most\s+|<\=\s*)?(?P<val>\d+(?:\.\d+)?)\s*"
            r"(?P<unit>s|sec|seconds|min|minutes)\s+(?:of|after)\s+(?P<a>[^,]+),\s*(?P<b>.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_within is not None:
            v = float(m_within.group("val"))
            u = m_within.group("unit").lower()
            lag_s = v * 60.0 if u.startswith("m") else v
            cl_a = m_within.group("a").strip()
            cl_b = m_within.group("b").strip()
            normalizations["retroactive_rewrites"].append(f"deadline({lag_s}s): {cl_a} -> {cl_b}")
            ordered.append((cl_a, None))
            ordered.append((cl_b, lag_s))
            continue

        # 2. `Before <B>, <A>` or `Prior to <B>, <A>`
        m_before = re.match(
            r"^(?:before|prior\s+to)\s+(?P<b>[^,]+),\s*(?P<a>.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_before is not None:
            cl_a = m_before.group("a").strip()
            cl_b = m_before.group("b").strip()
            normalizations["retroactive_rewrites"].append(f"before_inversion: {cl_a} -> {cl_b}")
            ordered.append((cl_a, None))
            ordered.append((cl_b, None))
            continue

        # 3. `<B> after <A>` (avoiding `mix after` parameter phrase!)
        m_after = re.match(
            r"^(?P<b>.+?)\s+after\s+(?P<a>(?:adding|transferring|dispensing|pre-?mixing|mixing|"
            r"incubating|chilling|cooling|heating|washing|preparing)\b.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_after is not None:
            cl_a = m_after.group("a").strip()
            cl_b = m_after.group("b").strip()
            normalizations["retroactive_rewrites"].append(f"after_inversion: {cl_a} -> {cl_b}")
            ordered.append((cl_a, None))
            ordered.append((cl_b, None))
            continue

        # 4. Split `, then ` sequential connectors
        subparts = re.split(r",\s*then\s+|\s+and\s+then\s+", cleaned, flags=re.IGNORECASE)
        for sp in subparts:
            sp_clean = sp.strip()
            if not sp_clean:
                continue
            dl_m = _DEADLINE_RE.search(sp_clean)
            lag_opt: float | None = None
            if dl_m is not None:
                dv = float(dl_m.group("val"))
                du = dl_m.group("unit").lower()
                lag_opt = dv * 60.0 if du.startswith("m") else dv
            ordered.append((sp_clean, lag_opt))

    return ordered, normalizations


def _extract_reagent_name(clause: str) -> str:
    lower = clause.lower()
    for name in _REAGENT_NAMES:
        pattern = rf"\b{re.escape(name.replace('_', ' '))}\b|\b{re.escape(name)}\b"
        if re.search(pattern, lower):
            return name
    return "reagent"


def _extract_well_tokens(clause: str, *, default_labware: str = "plate") -> list[str]:
    """Extract canonical ``'<labware>:<well_or_range>'`` tokens from a clause in surface order."""
    spans: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []

    for m in _EXPLICIT_LW_WELL_RE.finditer(clause):
        s0, s1 = m.span()
        lw = m.group("lw")
        w1 = m.group("w1").upper()
        w2 = m.group("w2")
        tok = f"{lw}:{w1}-{w2.upper()}" if w2 else f"{lw}:{w1}"
        spans.append((s0, s1, tok))
        occupied.append((s0, s1))

    for m in _BARE_WELL_TOKEN_RE.finditer(clause):
        s0, s1 = m.span()
        if any(not (s1 <= o0 or s0 >= o1) for o0, o1 in occupied):
            continue
        w1 = m.group("w1").upper()
        w2 = m.group("w2")
        tok = f"{default_labware}:{w1}-{w2.upper()}" if w2 else f"{default_labware}:{w1}"
        spans.append((s0, s1, tok))

    spans.sort(key=lambda t: t[0])
    return [tok for _, _, tok in spans]


def _count_wells_in_spec(well_spec: str) -> int:
    _, expr = well_spec.split(":", 1)
    if "-" not in expr:
        return 1
    w1, w2 = expr.split("-", 1)
    r1, c1 = ord(w1[0]) - ord("A"), int(w1[1:])
    r2, c2 = ord(w2[0]) - ord("A"), int(w2[1:])
    return max(1, (abs(r2 - r1) + 1) * (abs(c2 - c1) + 1))


class OfflineSemanticClauseParser:
    """Deterministic semantic-clause compiler translating non-standard bench notes to stepbot JSON."""

    def generate_protocol_json(
        self,
        bench_notes: str,
        *,
        deck_hint: Mapping[str, Any] | None = None,
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        assert_no_vague_quantities(bench_notes)
        clauses, norm_meta = _split_sentences_and_reorder_retroactive(bench_notes)

        deck: dict[str, Any] = (
            copy.deepcopy(dict(deck_hint["deck"]))
            if deck_hint and "deck" in deck_hint
            else {
                "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
                "reservoir": {"labware": "nest_12_reservoir_15ml", "slot": 2},
                "tubes": {
                    "labware": "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap",
                    "slot": 4,
                },
                "tips300": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
                "tips20": {"labware": "opentrons_96_tiprack_20ul", "slot": 5},
            }
        )
        pipettes: dict[str, Any] = (
            copy.deepcopy(dict(deck_hint["pipettes"]))
            if deck_hint and "pipettes" in deck_hint
            else {
                "left": {"model": "p300_single_gen2", "tip_racks": ["tips300"]},
                "right": {"model": "p20_single_gen2", "tip_racks": ["tips20"]},
            }
        )
        liquids: dict[str, Any] = (
            copy.deepcopy(dict(deck_hint.get("liquids", {}))) if deck_hint else {}
        )

        # Allocate dedicated reservoir wells A1..A12 per reagent when not explicitly given
        reagent_source_well: dict[str, str] = {}
        reagent_drawn_ul: dict[str, float] = {}
        next_res_col = 1

        def _alloc_reagent_well(reagent: str) -> str:
            nonlocal next_res_col
            if reagent in liquids:
                w = liquids[reagent].get("wells")
                if isinstance(w, str):
                    return w
            if reagent not in reagent_source_well:
                if next_res_col <= 12:
                    reagent_source_well[reagent] = f"reservoir:A{next_res_col}"
                    next_res_col += 1
                else:
                    idx_t = next_res_col - 13
                    r_lbl = "ABCD"[min(3, idx_t // 6)]
                    c_lbl = (idx_t % 6) + 1
                    reagent_source_well[reagent] = f"tubes:{r_lbl}{c_lbl}"
                    next_res_col += 1
            return reagent_source_well[reagent]

        steps: list[dict[str, Any]] = []
        dag_modules: dict[str, Any] = {}
        dag_module_steps: list[dict[str, Any]] = []
        dag_temporal_constraints: list[dict[str, Any]] = []
        est_well_vol: dict[str, float] = {}
        max_well_vol_seen = 0.0

        def _choose_mount(vol_ul: float) -> tuple[str, float]:
            if "right" in pipettes and vol_ul < 20.0:
                return "right", 20.0
            return "left", 300.0

        for clause, deadline_lag_s in clauses:
            cl_low = clause.lower()
            vol_parsed = parse_volume_shorthand_ul(clause)
            temp_parsed = parse_temperature_shorthand_c(clause)
            dur_parsed = parse_duration_shorthand_s(clause)

            if vol_parsed is not None:
                norm_meta["shorthands"].append(f"{vol_parsed[1]}->{vol_parsed[0]:g}uL")
            if temp_parsed is not None:
                norm_meta["shorthands"].append(temp_parsed[1])
            if dur_parsed is not None:
                norm_meta["shorthands"].append(dur_parsed[1])

            # 1. Wash loop (`3x wash plate:A1-A4 with 200 uL wash_buffer`)
            m_wash = _REPEAT_WASH_RE.search(clause)
            if m_wash is not None:
                reps = int(m_wash.group("n1") or m_wash.group("n2") or m_wash.group("n3") or 3)
                if vol_parsed is None:
                    raise VagueBenchNoteError(
                        f"Wash step {clause!r} is missing an explicit numeric wash volume"
                    )
                w_vol = vol_parsed[0]
                wtoks = _extract_well_tokens(clause)
                target_wells = wtoks[-1] if wtoks else "plate:A1"
                reagent = _extract_reagent_name(clause)
                if reagent == "reagent":
                    reagent = "wash_buffer"
                src_well = (
                    wtoks[0]
                    if len(wtoks) >= 2 and wtoks[0].startswith(("reservoir:", "tubes:"))
                    else _alloc_reagent_well(reagent)
                )
                n_targets = _count_wells_in_spec(target_wells)
                mnt, m_max = _choose_mount(w_vol)
                for _ in range(reps):
                    t_entry: dict[str, Any] = {
                        "pipette": mnt,
                        "src": src_well,
                        "dst": target_wells,
                        "volume": w_vol,
                        "new_tip": "always",
                    }
                    if w_vol > m_max:
                        t_entry["multi_aspirate"] = True
                    steps.append({"transfer": t_entry})
                    d_entry: dict[str, Any] = {
                        "pipette": mnt,
                        "src": target_wells,
                        "volume": w_vol,
                        "new_tip": "always",
                    }
                    if w_vol > m_max:
                        d_entry["multi_aspirate"] = True
                    steps.append({"discard": d_entry})
                    reagent_drawn_ul[src_well] = (
                        reagent_drawn_ul.get(src_well, 0.0) + w_vol * n_targets
                    )
                max_well_vol_seen = max(max_well_vol_seen, w_vol)
                continue

            # 2. Pure mix / pre-mix (`pre-mix buffer in A1`, `mix 50 uL in A1 3x`)
            if re.match(r"^(?:pre-?mix(?:ing)?|mix(?:ing)?|pipette-?mix(?:ing)?)\b", cl_low):
                wtoks = _extract_well_tokens(clause)
                target_wells = wtoks[-1] if wtoks else "plate:A1"
                reps_m = _MIX_REPS_RE.search(clause)
                reps_val = int(reps_m.group("reps")) if reps_m is not None else 3
                reagent = _extract_reagent_name(clause)

                if vol_parsed is not None:
                    m_vol = vol_parsed[0]
                    # If the well currently has 0 uL and a reagent is named (e.g.
                    # "Before adding 20 uL enzyme to A1, pre-mix 80 uL buffer in A1"),
                    # dispense the reagent first and mix!
                    if est_well_vol.get(target_wells, 0.0) < m_vol and reagent != "reagent":
                        src_w = _alloc_reagent_well(reagent)
                        mnt_p, mmax_p = _choose_mount(m_vol)
                        p_entry: dict[str, Any] = {
                            "pipette": mnt_p,
                            "src": src_w,
                            "dst": target_wells,
                            "volume": m_vol,
                            "new_tip": "always",
                        }
                        if m_vol > mmax_p:
                            p_entry["multi_aspirate"] = True
                        steps.append({"transfer": p_entry})
                        n_t = _count_wells_in_spec(target_wells)
                        reagent_drawn_ul[src_w] = (
                            reagent_drawn_ul.get(src_w, 0.0) + m_vol * n_t
                        )
                        est_well_vol[target_wells] = (
                            est_well_vol.get(target_wells, 0.0) + m_vol
                        )
                        max_well_vol_seen = max(max_well_vol_seen, est_well_vol[target_wells])
                else:
                    # Infer safe mix stroke from existing well volume, or pre-load standard 100 uL buffer if pre-mixing named buffer
                    cur_v = est_well_vol.get(target_wells, 0.0)
                    if cur_v <= 0.0 and reagent != "reagent":
                        src_w = _alloc_reagent_well(reagent)
                        steps.append(
                            {
                                "transfer": {
                                    "pipette": "left",
                                    "src": src_w,
                                    "dst": target_wells,
                                    "volume": 100.0,
                                    "new_tip": "always",
                                }
                            }
                        )
                        n_t = _count_wells_in_spec(target_wells)
                        reagent_drawn_ul[src_w] = (
                            reagent_drawn_ul.get(src_w, 0.0) + 100.0 * n_t
                        )
                        est_well_vol[target_wells] = 100.0
                        cur_v = 100.0
                        max_well_vol_seen = max(max_well_vol_seen, 100.0)
                    elif cur_v <= 0.0:
                        raise VagueBenchNoteError(
                            f"Mix step {clause!r} specifies no volume on an empty well"
                        )
                    m_vol = min(max(cur_v * 0.5, 20.0), 250.0)

                mnt_m, mmax_m = _choose_mount(min(m_vol, 300.0))
                eff_mvol = min(m_vol, mmax_m, est_well_vol.get(target_wells, m_vol))
                steps.append(
                    {
                        "mix": {
                            "pipette": mnt_m,
                            "wells": target_wells,
                            "volume": round(eff_mvol, 2),
                            "reps": reps_val,
                            "new_tip": "once",
                        }
                    }
                )
                continue

            # 3. Discard / aspirate to waste (`discard 50 uL from A1`)
            if re.match(r"^(?:discard(?:ing)?|remov(?:e|ing)|aspirat(?:e|ing)\s+to\s+waste)\b", cl_low):
                if vol_parsed is None:
                    raise VagueBenchNoteError(
                        f"Discard step {clause!r} requires an explicit volume"
                    )
                d_vol = vol_parsed[0]
                wtoks = _extract_well_tokens(clause)
                src_t = wtoks[0] if wtoks else "plate:A1"
                mnt_d, mmax_d = _choose_mount(d_vol)
                disc_dict: dict[str, Any] = {
                    "pipette": mnt_d,
                    "src": src_t,
                    "volume": d_vol,
                    "new_tip": "always",
                }
                if d_vol > mmax_d:
                    disc_dict["multi_aspirate"] = True
                steps.append({"discard": disc_dict})
                est_well_vol[src_t] = max(0.0, est_well_vol.get(src_t, 0.0) - d_vol)
                continue

            # 4. Thermal / incubation / chill / delay (`incubate at RT for 10 min`, `chill on ice O/N`)
            if re.search(
                r"\b(?:incubat(?:e|ing)|chill(?:ing)?|cool(?:ing)?|equilibrat(?:e|ing)|hold(?:ing)?|wait(?:ing)?|sleep(?:ing)?|thermocycl(?:e|ing))\b",
                cl_low,
            ) and not re.search(
                r"\b(?:add(?:ing)?|transfer(?:ring)?|dispens(?:e|ing)|pipett(?:e|ing))\b",
                cl_low,
            ):
                dur_s = dur_parsed[0] if dur_parsed is not None else 60.0
                if temp_parsed is not None:
                    temp_c = temp_parsed[0]
                    wtoks = _extract_well_tokens(clause)
                    lw_t = wtoks[0].split(":", 1)[0] if wtoks else "plate"
                    mod_id = "temp_mod" if temp_c <= 37.0 else "tc_mod"
                    dag_modules.setdefault(mod_id, {"labware_alias": lw_t})
                    op_name = (
                        "temp_module_set_temp"
                        if mod_id == "temp_mod"
                        else "thermocycler_set_block_temp"
                    )
                    dag_module_steps.append(
                        {
                            "op": op_name,
                            "module": mod_id,
                            "labware": lw_t,
                            "temperature_c": temp_c,
                            "duration_s": dur_s,
                        }
                    )
                else:
                    steps.append({"delay": {"seconds": round(dur_s, 2)}})
                continue

            # 5. Liquid addition / transfer / dispense (`Add 50 uL buffer to A1-A4`)
            if re.search(
                r"\b(?:add(?:ing)?|transfer(?:ring)?|dispens(?:e|ing)|aliquot(?:ing)?|pipett(?:e|ing)|load(?:ing)?|pre-?load(?:ing)?|quench(?:ing)?)\b",
                cl_low,
            ):
                if vol_parsed is None:
                    raise VagueBenchNoteError(
                        f"Liquid-handling clause {clause!r} is missing a numeric volume"
                    )
                v_ul = vol_parsed[0]
                wtoks = _extract_well_tokens(clause)
                reagent = _extract_reagent_name(clause)

                if len(wtoks) >= 2 and re.search(r"\bfrom\b", cl_low):
                    # Check whether `from X to Y` or `to Y from X`
                    from_pos = cl_low.find("from")
                    to_pos = cl_low.find("to")
                    if to_pos != -1 and to_pos < from_pos:
                        dst_spec, src_spec = wtoks[0], wtoks[1]
                    else:
                        src_spec, dst_spec = wtoks[0], wtoks[1]
                elif wtoks:
                    dst_spec = wtoks[-1]
                    src_spec = _alloc_reagent_well(reagent)
                else:
                    dst_spec = "plate:A1"
                    src_spec = _alloc_reagent_well(reagent)

                mnt_t, mmax_t = _choose_mount(v_ul)
                tf_entry: dict[str, Any] = {
                    "pipette": mnt_t,
                    "src": src_spec,
                    "dst": dst_spec,
                    "volume": v_ul,
                    "new_tip": "always",
                }
                if v_ul > mmax_t:
                    tf_entry["multi_aspirate"] = True

                # Check inline mix (`with 3x mix`)
                if "mix" in cl_low:
                    reps_inline = _MIX_REPS_RE.search(clause)
                    r_cnt = int(reps_inline.group("reps")) if reps_inline else 3
                    tf_entry["mix_after"] = {
                        "reps": r_cnt,
                        "volume": round(min(v_ul * 0.8, mmax_t, max(v_ul * 0.5, 5.0)), 2),
                    }

                prev_step_idx = len(steps) - 1
                steps.append({"transfer": tf_entry})
                if deadline_lag_s is not None and prev_step_idx >= 0:
                    dag_temporal_constraints.append(
                        {
                            "src": prev_step_idx,
                            "dst": len(steps) - 1,
                            "min_lag_s": 0.0,
                            "max_lag_s": deadline_lag_s,
                            "resource": "quench_deadline",
                        }
                    )

                n_dst = _count_wells_in_spec(dst_spec)
                if src_spec.startswith(("reservoir:", "tubes:")):
                    reagent_drawn_ul[src_spec] = (
                        reagent_drawn_ul.get(src_spec, 0.0) + v_ul * n_dst
                    )
                est_well_vol[dst_spec] = est_well_vol.get(dst_spec, 0.0) + v_ul
                max_well_vol_seen = max(max_well_vol_seen, est_well_vol[dst_spec])
                continue

        if not steps and not dag_module_steps:
            raise VagueBenchNoteError(
                f"Could not extract any executable wet-lab operations from: {bench_notes!r}"
            )

        if not steps and dag_module_steps:
            steps.append({"comment": {"text": "Module-only thermal step sequence"}})

        # Upgrade plate to deep-well if cumulative volume > 360 uL
        if (
            max_well_vol_seen > 360.0
            and "plate" in deck
            and deck["plate"].get("labware") == "corning_96_wellplate_360ul_flat"
        ):
            deck["plate"]["labware"] = "nest_96_wellplate_2ml_deep"

        # Populate `liquids` with ample headroom for every drawn reagent source well
        well_to_reagent = {w: r for r, w in reagent_source_well.items()}
        for src_w, drawn in reagent_drawn_ul.items():
            r_name = well_to_reagent.get(src_w, f"source_{src_w.replace(':', '_')}")
            lw_prefix = src_w.split(":", 1)[0]
            lw_cap = 14_000.0 if lw_prefix == "reservoir" else 1_400.0
            if drawn + 100.0 > lw_cap and lw_prefix == "tubes":
                deck["tubes"]["labware"] = "opentrons_15_tuberack_falcon_15ml_conical"
                lw_cap = 14_500.0
            if r_name not in liquids:
                liquids[r_name] = {
                    "wells": src_w,
                    "volume": round(min(lw_cap, max(drawn * 1.5 + 100.0, 500.0)), 1),
                    "description": f"Auto-provisioned {r_name}",
                }

        proto: dict[str, Any] = {
            "metadata": {
                "name": "Compiled Bench Note Protocol",
                "description": "Compiled from non-standard bench notes via stepbot intake",
                "apiLevel": "2.16",
            },
            "deck": deck,
            "pipettes": pipettes,
            "liquids": liquids,
            "steps": steps,
            "_shorthand_normalizations": norm_meta,
        }
        if dag_modules:
            proto["dag_modules"] = dag_modules
        if dag_module_steps:
            proto["dag_module_steps"] = dag_module_steps
        if dag_temporal_constraints:
            proto["dag_temporal_constraints"] = dag_temporal_constraints
        return proto


def build_default_llm_client(provider: str = "offline") -> LLMProtocolClient:
    """Instantiate an ``LLMProtocolClient`` by provider name (``offline``, ``openai``, ``gemini``, ``anthropic``)."""
    norm = provider.strip().lower()
    if norm == "offline":
        return OfflineSemanticClauseParser()
    if norm == "openai":
        return OpenAIJsonSchemaClient()
    if norm == "gemini":
        return GeminiJsonSchemaClient()
    if norm == "anthropic":
        return AnthropicJsonSchemaClient()
    raise ValidationError(f"Unsupported LLM provider {provider!r}")


# ---------------------------------------------------------------------------
# CEGAR Verifier-Feedback Repair Loop (`NonStandardBenchNoteCompiler`)
# ---------------------------------------------------------------------------


def _apply_deterministic_protocol_repairs(
    candidate: dict[str, Any],
    error_text: str,
) -> dict[str, Any]:
    """Apply sound deterministic structural repairs for common LLM synthesis omissions."""
    repaired = copy.deepcopy(candidate)
    steps = repaired.get("steps")
    if not isinstance(steps, list):
        return repaired

    # 1. If volume exceeds pipette range without `multi_aspirate: True`, enable stroke splitting
    if "outside pipette" in error_text or "STROKE_EXCEEDS_PIPETTE_MAX" in error_text or "UNSPLIT_VOLUME_OVER_MAX" in error_text:
        for st in steps:
            if isinstance(st, dict):
                for kind in ("transfer", "discard"):
                    body = st.get(kind)
                    if isinstance(body, dict) and float(body.get("volume", 0.0)) > 20.0:
                        body["multi_aspirate"] = True

    # 2. If cross-contamination or tip reuse error occurred, upgrade `new_tip` to `'always'`
    if "contamination" in error_text.lower() or "CROSS_REAGENT_TIP_CONTAMINATION" in error_text:
        for st in steps:
            if isinstance(st, dict):
                for kind in ("transfer", "discard"):
                    body = st.get(kind)
                    if isinstance(body, dict):
                        body["new_tip"] = "always"
                if "distribute" in st and isinstance(st["distribute"], dict):
                    st["distribute"]["new_tip"] = "once"

    # 3. If thermocycler lid was left sealed during pipetting, clear initial `lid_closed` or insert `open_lid`
    if "PIPETTE_INTO_SEALED_LABWARE" in error_text:
        dmods = repaired.get("dag_modules")
        if isinstance(dmods, dict):
            for mcfg in dmods.values():
                if isinstance(mcfg, dict) and mcfg.get("lid_closed"):
                    mcfg["lid_closed"] = False

    return repaired


class NonStandardBenchNoteCompiler:
    """CEGAR compiler converting messy wet-lab bench notes into verified stepbot + ProtocolDAG artifacts."""

    def __init__(
        self,
        llm_client: LLMProtocolClient | None = None,
        *,
        max_repairs: int = 3,
    ) -> None:
        self.llm_client: LLMProtocolClient = (
            llm_client if llm_client is not None else OfflineSemanticClauseParser()
        )
        self.max_repairs = max(0, int(max_repairs))

    def compile_bench_notes(
        self,
        bench_notes: str,
        *,
        deck_hint: Mapping[str, Any] | None = None,
        max_repairs: int | None = None,
    ) -> BenchNoteCompilationResult:
        """Compile ``bench_notes`` via LLM/parser + CEGAR formal-verifier repair loop."""
        # Hard fail-closed pre-gate on vague quantities (never hallucinate volumes!)
        assert_no_vague_quantities(bench_notes)

        budget = self.max_repairs if max_repairs is None else max(0, int(max_repairs))
        feedback: list[str] = []
        candidate: dict[str, Any] | None = None

        for attempt in range(budget + 1):
            if candidate is None or feedback:
                candidate = self.llm_client.generate_protocol_json(
                    bench_notes,
                    deck_hint=deck_hint,
                    feedback=feedback,
                )

            work_dict = copy.deepcopy(candidate)
            norm_meta = work_dict.pop("_shorthand_normalizations", {})
            extra_mods = work_dict.pop("dag_modules", None)
            extra_mod_steps = work_dict.pop("dag_module_steps", None)
            temp_constraints = work_dict.pop("dag_temporal_constraints", None)

            try:
                spec = parse_and_validate(work_dict)
                py_src = render_protocol(spec)
                full_source: dict[str, Any] = copy.deepcopy(work_dict)
                if extra_mods is not None:
                    full_source["dag_modules"] = extra_mods
                if extra_mod_steps is not None:
                    full_source["dag_module_steps"] = extra_mod_steps
                if temp_constraints is not None:
                    full_source["dag_temporal_constraints"] = temp_constraints

                dag = build_protocol_dag(full_source)
                report = verify_protocol_dag(dag)
                if report.ok:
                    return BenchNoteCompilationResult(
                        protocol_dict=work_dict,
                        protocol_spec=spec,
                        python_source=py_src,
                        dag=dag,
                        verification_report=report,
                        repair_iterations=attempt,
                        feedback_history=tuple(feedback),
                        shorthand_normalizations=(
                            dict(norm_meta) if isinstance(norm_meta, dict) else {}
                        ),
                    )
                diag = "; ".join(
                    f"[{v.code}] {v.message} (nodes={list(v.node_ids)})"
                    for v in report.violations
                )
            except ValidationError as exc:
                diag = f"[STEPBOT_VALIDATION_ERROR] {exc}"

            feedback.append(diag)
            if attempt < budget and candidate is not None:
                # Apply deterministic repair hints in case the client is static or needs assistance,
                # while also passing `feedback` to `llm_client.generate_protocol_json` on next iteration!
                repaired_local = _apply_deterministic_protocol_repairs(candidate, diag)
                if repaired_local != candidate and isinstance(
                    self.llm_client, OfflineSemanticClauseParser
                ):
                    candidate = repaired_local
                    feedback_last = feedback.pop()
                    work_r = copy.deepcopy(candidate)
                    work_r.pop("_shorthand_normalizations", None)
                    em_r = work_r.pop("dag_modules", None)
                    ems_r = work_r.pop("dag_module_steps", None)
                    tc_r = work_r.pop("dag_temporal_constraints", None)
                    try:
                        spec_r = parse_and_validate(work_r)
                        py_r = render_protocol(spec_r)
                        full_r = copy.deepcopy(work_r)
                        if em_r is not None:
                            full_r["dag_modules"] = em_r
                        if ems_r is not None:
                            full_r["dag_module_steps"] = ems_r
                        if tc_r is not None:
                            full_r["dag_temporal_constraints"] = tc_r
                        dag_r = build_protocol_dag(full_r)
                        rep_r = verify_protocol_dag(dag_r)
                        if rep_r.ok:
                            return BenchNoteCompilationResult(
                                protocol_dict=work_r,
                                protocol_spec=spec_r,
                                python_source=py_r,
                                dag=dag_r,
                                verification_report=rep_r,
                                repair_iterations=attempt + 1,
                                feedback_history=(*feedback, feedback_last),
                                shorthand_normalizations=(
                                    dict(norm_meta)
                                    if isinstance(norm_meta, dict)
                                    else {}
                                ),
                            )
                    except ValidationError:
                        pass
                    feedback.append(feedback_last)

        raise BenchNoteCompilationError(
            f"Failed to synthesize formally verified ProtocolDAG after {budget + 1} attempts. "
            f"Counterexamples: {' | '.join(feedback)}"
        )
