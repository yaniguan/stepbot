"""Deterministic English renderings of stepbot protocol steps.

Shared by the NL draft benchmark (`benchmarks/nl_draft_eval.py`) and the Try-Again step
decoder (`stepbot.try_again_decoder`), which uses it to tell a step generator what each step
is meant to do.
"""

from __future__ import annotations

import json
from typing import Any


def fmt_wells(raw: Any) -> str:
    if isinstance(raw, list):
        return ", ".join(str(w) for w in raw)
    return str(raw)


def fmt_num(value: Any) -> str:
    return f"{float(value):g}" if isinstance(value, (int, float)) else str(value)


def describe_step(kind: str, p: Any) -> str:
    """Describe one `{kind: params}` protocol step in a short English phrase."""
    if not isinstance(p, dict):
        return f"note '{p}'" if kind == "comment" else kind
    src = p.get("src", p.get("source"))
    dst = p.get("dst", p.get("dest", p.get("destination")))
    extras = [
        f"{k.replace('_', ' ')} {fmt_num(v) if not isinstance(v, (list, dict)) else json.dumps(v)}"
        for k, v in p.items()
        if k not in ("src", "source", "dst", "dest", "destination", "volume", "pipette", "text", "message")
    ]
    tail = f" ({'; '.join(extras)})" if extras else ""
    who = f" with the {p['pipette']} pipette" if "pipette" in p else ""
    if kind in ("transfer", "distribute"):
        return f"{kind} {fmt_num(p.get('volume'))} uL from {fmt_wells(src)} to {fmt_wells(dst)}{who}{tail}"
    if kind == "mix":
        return f"mix {fmt_wells(p.get('wells', p.get('well')))} at {fmt_num(p.get('volume'))} uL{who}{tail}"
    if kind == "discard":
        return f"discard {fmt_num(p.get('volume'))} uL from {fmt_wells(src)}{who}{tail}"
    if kind == "dilution_series":
        return f"run a dilution series{who}{tail}"
    if kind in ("delay", "pause"):
        return f"{kind}{tail}"
    if kind == "comment":
        return f"note '{p.get('text', p.get('message', ''))}'"
    return f"{kind}{tail}"


def describe_step_object(step: Any) -> str:
    """Describe a whole step object (`{kind: params}`, possibly with several keys)."""
    if not isinstance(step, dict):
        return str(step)
    return "; ".join(describe_step(str(k), v) for k, v in step.items())
