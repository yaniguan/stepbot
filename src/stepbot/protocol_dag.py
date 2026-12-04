"""Step-to-DAG compiler, deterministic rule engine, and formal verifier for stepbot.

Compiles both ``stepbot`` YAML/JSON protocols (or ``ProtocolSpec`` objects) and Opentrons
Python API v2 ``.py`` ASTs into canonical ``autolab-protocol-dag/v1`` directed acyclic
graphs with fine-grained well-level ``RAW``/``WAR``/``WAW`` hazards, pipette-mount
tip-lifecycle chains, hardware module interlocks (``thermocycler``,
``temperature_module``, ``heater_shaker``), transitive reduction, parallel wavefronts,
deterministic physical rules, and formal acyclicity/confluence/volume/deadline
verification.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import heapq
import json
import math
import random
import sys
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from stepbot.catalog import (
    LABWARE_CATALOG,
    PIPETTE_CATALOG,
)
from stepbot.compiler import load_protocol_data, parse_and_validate
from stepbot.models import (
    CommentStep,
    DelayStep,
    DiscardStep,
    DistributeStep,
    DropTipStep,
    MixStep,
    PauseStep,
    PickUpTipStep,
    PipetteSpec,
    ProtocolSpec,
    TransferStep,
    ValidationError,
    flat_transfer_strokes,
    plan_distribute_chunks,
)

SCHEMA_VERSION = "autolab-protocol-dag/v1"
NL_PER_UL = 1_000

HazardKind = Literal[
    "RAW",
    "WAR",
    "WAW",
    "TIP_CHAIN",
    "MODULE",
    "SEAL_INTERLOCK",
    "BARRIER",
    "TEMPORAL",
]

_HAZARD_MAP: dict[str, HazardKind] = {
    "RAW": "RAW",
    "WAR": "WAR",
    "WAW": "WAW",
    "TIP_CHAIN": "TIP_CHAIN",
    "MODULE": "MODULE",
    "SEAL_INTERLOCK": "SEAL_INTERLOCK",
    "BARRIER": "BARRIER",
    "TEMPORAL": "TEMPORAL",
}

_DILUENT_KEYWORDS: frozenset[str] = frozenset(
    {"buffer", "pbs", "water", "diluent", "h2o", "tris", "saline", "media", "wash_buffer"}
)


def ul_to_nl(volume_ul: float) -> int:
    """Convert microliters to exact integer nanoliters (1 uL = 1,000 nL)."""
    if isinstance(volume_ul, bool) or not isinstance(volume_ul, (int, float)):
        raise ValidationError(f"Volume must be numeric, got {volume_ul!r}")
    val = float(volume_ul)
    if not math.isfinite(val):
        raise ValidationError(f"Volume must be finite, got {volume_ul!r}")
    return round(val * NL_PER_UL)


def _is_diluent_species(name: str) -> bool:
    norm = name.strip().lower()
    return norm in _DILUENT_KEYWORDS or norm.endswith(("_buffer", "_diluent"))


@dataclass(frozen=True)
class ProtocolStepNode:
    """One atomic or self-contained protocol operation node in ``ProtocolDAG``."""

    node_id: int
    op: str
    reads_resources: tuple[str, ...]
    writes_resources: tuple[str, ...]
    volume_deltas_nl: dict[str, int]
    duration_s: float
    topological_rank: int = 0
    pipette: str | None = None
    module: str | None = None
    new_tip: str = "once"
    requires_tip: bool = False
    allow_contamination: bool = False
    stroke_volumes_nl: tuple[int, ...] = ()
    trash_delta_nl: int = 0
    source_step_index: int | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize node to canonical JSON-compatible dictionary."""
        return {
            "node_id": self.node_id,
            "op": self.op,
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
            "volume_deltas_nl": dict(sorted(self.volume_deltas_nl.items())),
            "duration_s": round(self.duration_s, 6),
            "topological_rank": self.topological_rank,
            "pipette": self.pipette,
            "module": self.module,
            "new_tip": self.new_tip,
            "requires_tip": self.requires_tip,
            "allow_contamination": self.allow_contamination,
            "stroke_volumes_nl": list(self.stroke_volumes_nl),
            "trash_delta_nl": self.trash_delta_nl,
            "source_step_index": self.source_step_index,
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolStepNode:
        """Deserialize a ``ProtocolStepNode`` from a dictionary."""
        raw_deltas = data.get("volume_deltas_nl", {})
        deltas: dict[str, int] = {str(k): int(v) for k, v in dict(raw_deltas).items()}
        raw_strokes = data.get("stroke_volumes_nl", [])
        return cls(
            node_id=int(data["node_id"]),
            op=str(data["op"]),
            reads_resources=tuple(str(x) for x in data.get("reads_resources", [])),
            writes_resources=tuple(str(x) for x in data.get("writes_resources", [])),
            volume_deltas_nl=deltas,
            duration_s=float(data.get("duration_s", 0.0)),
            topological_rank=int(data.get("topological_rank", 0)),
            pipette=str(data["pipette"]) if data.get("pipette") is not None else None,
            module=str(data["module"]) if data.get("module") is not None else None,
            new_tip=str(data.get("new_tip", "once")),
            requires_tip=bool(data.get("requires_tip", False)),
            allow_contamination=bool(data.get("allow_contamination", False)),
            stroke_volumes_nl=tuple(int(x) for x in raw_strokes),
            trash_delta_nl=int(data.get("trash_delta_nl", 0)),
            source_step_index=(
                int(data["source_step_index"])
                if data.get("source_step_index") is not None
                else None
            ),
            params=dict(data.get("params", {})),
        )


@dataclass(frozen=True)
class DependencyEdge:
    """Directed causal or temporal precedence edge ``src -> dst``."""

    src: int
    dst: int
    hazard: HazardKind
    resource: str
    min_lag_s: float = 0.0
    max_lag_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize edge to canonical JSON-compatible dictionary."""
        return {
            "src": self.src,
            "dst": self.dst,
            "hazard": self.hazard,
            "resource": self.resource,
            "min_lag_s": round(self.min_lag_s, 6),
            "max_lag_s": round(self.max_lag_s, 6) if self.max_lag_s is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DependencyEdge:
        """Deserialize a ``DependencyEdge`` from a dictionary."""
        hazard_raw = str(data.get("hazard", "RAW"))
        hazard_val: HazardKind = _HAZARD_MAP.get(hazard_raw, "RAW")
        max_lag_raw = data.get("max_lag_s")
        return cls(
            src=int(data["src"]),
            dst=int(data["dst"]),
            hazard=hazard_val,
            resource=str(data.get("resource", "")),
            min_lag_s=float(data.get("min_lag_s", 0.0)),
            max_lag_s=float(max_lag_raw) if max_lag_raw is not None else None,
        )


@dataclass(frozen=True)
class ProtocolDAG:
    """Canonical ``autolab-protocol-dag/v1`` protocol execution DAG."""

    protocol_id: str
    nodes: tuple[ProtocolStepNode, ...]
    edges: tuple[DependencyEdge, ...]
    initial_volumes_nl: dict[str, int]
    well_capacities_nl: dict[str, int]
    initial_species: dict[str, tuple[str, ...]] = field(default_factory=dict)
    initial_sealed_labware: frozenset[str] = field(default_factory=frozenset)
    pipette_limits_nl: dict[str, tuple[int, int]] = field(default_factory=dict)
    module_labware: dict[str, str] = field(default_factory=dict)
    topological_order: tuple[int, ...] = ()
    depth_layers: tuple[tuple[int, ...], ...] = ()
    critical_path_s: float = 0.0
    total_serial_s: float = 0.0
    parallelism_speedup: float = 1.0
    source_repo: str = "stepbot"
    schema_version: str = SCHEMA_VERSION
    dag_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize ``ProtocolDAG`` to canonical JSON dictionary."""
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "source_repo": self.source_repo,
            "protocol_id": self.protocol_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "initial_volumes_nl": dict(sorted(self.initial_volumes_nl.items())),
            "well_capacities_nl": dict(sorted(self.well_capacities_nl.items())),
            "initial_species": {
                k: list(v) for k, v in sorted(self.initial_species.items())
            },
            "initial_sealed_labware": sorted(self.initial_sealed_labware),
            "pipette_limits_nl": {
                k: [v[0], v[1]] for k, v in sorted(self.pipette_limits_nl.items())
            },
            "module_labware": dict(sorted(self.module_labware.items())),
            "topological_order": list(self.topological_order),
            "depth_layers": [list(layer) for layer in self.depth_layers],
            "critical_path_s": round(self.critical_path_s, 6),
            "total_serial_s": round(self.total_serial_s, 6),
            "parallelism_speedup": round(self.parallelism_speedup, 6),
            "dag_sha256": self.dag_sha256,
        }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolDAG:
        """Deserialize ``ProtocolDAG`` from canonical dictionary."""
        nodes = tuple(ProtocolStepNode.from_dict(n) for n in data.get("nodes", []))
        edges = tuple(DependencyEdge.from_dict(e) for e in data.get("edges", []))
        init_vols = {
            str(k): int(v) for k, v in dict(data.get("initial_volumes_nl", {})).items()
        }
        caps = {
            str(k): int(v) for k, v in dict(data.get("well_capacities_nl", {})).items()
        }
        init_sp = {
            str(k): tuple(str(s) for s in v)
            for k, v in dict(data.get("initial_species", {})).items()
        }
        sealed = frozenset(str(x) for x in data.get("initial_sealed_labware", []))
        pip_lims: dict[str, tuple[int, int]] = {}
        for k, pair in dict(data.get("pipette_limits_nl", {})).items():
            seq = list(pair)
            pip_lims[str(k)] = (int(seq[0]), int(seq[1]))
        mod_lw = {
            str(k): str(v) for k, v in dict(data.get("module_labware", {})).items()
        }
        topo = tuple(int(x) for x in data.get("topological_order", []))
        layers = tuple(
            tuple(int(x) for x in layer) for layer in data.get("depth_layers", [])
        )
        dag = cls(
            protocol_id=str(data.get("protocol_id", "unnamed")),
            nodes=nodes,
            edges=edges,
            initial_volumes_nl=init_vols,
            well_capacities_nl=caps,
            initial_species=init_sp,
            initial_sealed_labware=sealed,
            pipette_limits_nl=pip_lims,
            module_labware=mod_lw,
            topological_order=topo,
            depth_layers=layers,
            critical_path_s=float(data.get("critical_path_s", 0.0)),
            total_serial_s=float(data.get("total_serial_s", 0.0)),
            parallelism_speedup=float(data.get("parallelism_speedup", 1.0)),
            source_repo=str(data.get("source_repo", "stepbot")),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            dag_sha256=str(data.get("dag_sha256", "")),
        )
        if not dag.dag_sha256:
            return _attach_sha256(dag)
        return dag

    def to_mermaid(self) -> str:
        """Render the DAG as a GitHub-compatible Mermaid ``flowchart TD`` diagram."""
        lines = ["flowchart TD"]
        for node in self.nodes:
            label = f"N{node.node_id}: {node.op} (r={node.topological_rank})"
            lines.append(f'    N{node.node_id}["{label}"]')
        for edge in self.edges:
            tag_str = str(edge.hazard)
            if edge.max_lag_s is not None:
                tag_str = f"{tag_str} <= {edge.max_lag_s:g}s"
            lines.append(f'    N{edge.src} -->|"{tag_str}: {edge.resource}"| N{edge.dst}')
        return "\n".join(lines)


@dataclass(frozen=True)
class DAGViolation:
    """Single deterministic rule or formal verifier violation with witness metadata."""

    code: str
    rule: str
    message: str
    node_ids: tuple[int, ...] = ()
    witness: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize violation to JSON-compatible dictionary."""
        return {
            "code": self.code,
            "rule": self.rule,
            "message": self.message,
            "node_ids": list(self.node_ids),
            "witness": dict(self.witness),
        }


@dataclass(frozen=True)
class DAGVerificationReport:
    """Combined deterministic rule engine + formal verifier report."""

    ok: bool
    violations: tuple[DAGViolation, ...]
    topological_ranks: dict[int, int]
    schedule_start_s: dict[int, float]
    final_volumes_nl: dict[str, int]
    final_species: dict[str, tuple[str, ...]]
    linearizations_checked: int
    confluent: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification report to JSON-compatible dictionary."""
        return {
            "ok": self.ok,
            "confluent": self.confluent,
            "linearizations_checked": self.linearizations_checked,
            "violations": [v.to_dict() for v in self.violations],
            "topological_ranks": {
                str(k): v for k, v in sorted(self.topological_ranks.items())
            },
            "schedule_start_s": {
                str(k): round(v, 6) for k, v in sorted(self.schedule_start_s.items())
            },
            "final_volumes_nl": dict(sorted(self.final_volumes_nl.items())),
            "final_species": {
                k: list(v) for k, v in sorted(self.final_species.items())
            },
        }


def _compute_dag_sha256(dag: ProtocolDAG) -> str:
    body = dag.to_dict()
    body["dag_sha256"] = ""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _attach_sha256(dag: ProtocolDAG) -> ProtocolDAG:
    digest = _compute_dag_sha256(dag)
    return ProtocolDAG(
        protocol_id=dag.protocol_id,
        nodes=dag.nodes,
        edges=dag.edges,
        initial_volumes_nl=dag.initial_volumes_nl,
        well_capacities_nl=dag.well_capacities_nl,
        initial_species=dag.initial_species,
        initial_sealed_labware=dag.initial_sealed_labware,
        pipette_limits_nl=dag.pipette_limits_nl,
        module_labware=dag.module_labware,
        topological_order=dag.topological_order,
        depth_layers=dag.depth_layers,
        critical_path_s=dag.critical_path_s,
        total_serial_s=dag.total_serial_s,
        parallelism_speedup=dag.parallelism_speedup,
        source_repo=dag.source_repo,
        schema_version=dag.schema_version,
        dag_sha256=digest,
    )


def transitive_reduce_edges(
    num_nodes: int,
    edges: Sequence[DependencyEdge],
) -> tuple[DependencyEdge, ...]:
    """Compute the transitive reduction (Hasse skeleton) while preserving temporal bounds.

    An edge ``(u -> v)`` is removed only if there is an alternate directed path
    ``u -> ... -> v`` of length >= 2 AND the direct edge carries no ``max_lag_s``
    deadline and no ``min_lag_s > 0`` stronger than path reachability.
    """
    if num_nodes <= 1 or not edges:
        return tuple(edges)

    # Deduplicate identical (src, dst) pairs by merging tightest constraints.
    merged: dict[tuple[int, int], DependencyEdge] = {}
    hazard_priority: dict[str, int] = {
        "SEAL_INTERLOCK": 7,
        "TIP_CHAIN": 6,
        "TEMPORAL": 5,
        "BARRIER": 4,
        "MODULE": 3,
        "RAW": 2,
        "WAW": 1,
        "WAR": 0,
    }
    for edge in edges:
        key = (edge.src, edge.dst)
        prev = merged.get(key)
        if prev is None:
            merged[key] = edge
            continue
        min_lag = max(prev.min_lag_s, edge.min_lag_s)
        if prev.max_lag_s is not None and edge.max_lag_s is not None:
            max_lag: float | None = min(prev.max_lag_s, edge.max_lag_s)
        elif prev.max_lag_s is not None:
            max_lag = prev.max_lag_s
        else:
            max_lag = edge.max_lag_s
        pick_edge = (
            edge
            if hazard_priority.get(edge.hazard, 0) > hazard_priority.get(prev.hazard, 0)
            else prev
        )
        merged[key] = DependencyEdge(
            src=edge.src,
            dst=edge.dst,
            hazard=pick_edge.hazard,
            resource=pick_edge.resource,
            min_lag_s=min_lag,
            max_lag_s=max_lag,
        )

    adj: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    for u, v in merged:
        if 0 <= u < num_nodes and 0 <= v < num_nodes and u != v:
            adj[u].append(v)

    # Check if topological order exists; if cyclic, return merged edges untouched so verifier catches cycle.
    indeg = [0] * num_nodes
    for neighbors in adj.values():
        for v in neighbors:
            indeg[v] += 1
    q: deque[int] = deque(i for i in range(num_nodes) if indeg[i] == 0)
    topo: list[int] = []
    while q:
        curr = q.popleft()
        topo.append(curr)
        for nxt in adj[curr]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if len(topo) != num_nodes:
        return tuple(sorted(merged.values(), key=lambda e: (e.src, e.dst)))

    reach_bits = [0] * num_nodes
    for u in reversed(topo):
        mask = 0
        for v in adj[u]:
            mask |= (1 << v) | reach_bits[v]
        reach_bits[u] = mask

    reduced: list[DependencyEdge] = []
    for (u, v), edge in sorted(merged.items()):
        if edge.max_lag_s is not None or edge.min_lag_s > 0.0:
            reduced.append(edge)
            continue
        implied = False
        target_bit = 1 << v
        for mid in adj[u]:
            if mid != v and (reach_bits[mid] & target_bit):
                implied = True
                break
        if not implied:
            reduced.append(edge)
    return tuple(reduced)


def _compute_topology_and_makespan(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[
    tuple[ProtocolStepNode, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    float,
    float,
    float,
]:
    """Compute topological order, depth layers (wavefronts), ranks, and critical-path makespan."""
    n = len(nodes)
    if n == 0:
        return (), (), (), 0.0, 0.0, 1.0

    adj: list[list[DependencyEdge]] = [[] for _ in range(n)]
    indeg = [0] * n
    for edge in edges:
        if 0 <= edge.src < n and 0 <= edge.dst < n:
            adj[edge.src].append(edge)
            indeg[edge.dst] += 1

    heap: list[int] = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    topo: list[int] = []
    depth = [0] * n
    earliest_start = [0.0] * n

    while heap:
        u = heapq.heappop(heap)
        topo.append(u)
        finish_u = earliest_start[u] + max(0.0, nodes[u].duration_s)
        for edge in adj[u]:
            v = edge.dst
            depth[v] = max(depth[v], depth[u] + 1)
            cand_start = finish_u + max(0.0, edge.min_lag_s)
            earliest_start[v] = max(earliest_start[v], cand_start)
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)

    if len(topo) != n:
        # Graph has a cycle; preserve raw node ranks so formal verifier reports exact cycle.
        serial = sum(max(0.0, nd.duration_s) for nd in nodes)
        return tuple(nodes), tuple(topo), (), serial, serial, 1.0

    max_depth = max(depth)
    layers_mut: list[list[int]] = [[] for _ in range(max_depth + 1)]
    for u in topo:
        layers_mut[depth[u]].append(u)
    for layer in layers_mut:
        layer.sort()

    ranked_nodes = tuple(
        ProtocolStepNode(
            node_id=nd.node_id,
            op=nd.op,
            reads_resources=nd.reads_resources,
            writes_resources=nd.writes_resources,
            volume_deltas_nl=nd.volume_deltas_nl,
            duration_s=nd.duration_s,
            topological_rank=depth[nd.node_id],
            pipette=nd.pipette,
            module=nd.module,
            new_tip=nd.new_tip,
            requires_tip=nd.requires_tip,
            allow_contamination=nd.allow_contamination,
            stroke_volumes_nl=nd.stroke_volumes_nl,
            trash_delta_nl=nd.trash_delta_nl,
            source_step_index=nd.source_step_index,
            params=nd.params,
        )
        for nd in nodes
    )

    critical_path_s = max(
        earliest_start[u] + max(0.0, nodes[u].duration_s) for u in range(n)
    )
    total_serial_s = sum(max(0.0, nd.duration_s) for nd in nodes)
    speedup = (
        total_serial_s / critical_path_s
        if critical_path_s > 1e-9 and total_serial_s > 0.0
        else 1.0
    )
    layers = tuple(tuple(layer) for layer in layers_mut)
    return ranked_nodes, tuple(topo), layers, critical_path_s, total_serial_s, speedup


def _build_hazard_edges(
    nodes: Sequence[ProtocolStepNode],
    *,
    explicit_temporal_edges: Sequence[DependencyEdge] = (),
    serialize_same_mount_sessions: bool = False,
) -> tuple[DependencyEdge, ...]:
    """Construct fine-grained Bernstein ``RAW``/``WAR``/``WAW``, tip, seal, and module edges.

    Pure subtractive aspirations from an unmodified source reservoir commute with one
    another across self-contained tip-lifecycle steps (enabling genuinely parallel
    preparation of independent mastermixes or plate columns), while ``RAW``, ``WAR``,
    and ``WAW`` edges strictly order any write (dispense, mix, seal, module operation).
    """
    edges: list[DependencyEdge] = list(explicit_temporal_edges)
    last_writer: dict[str, int] = {}
    readers_since_write: dict[str, list[int]] = {}
    last_barrier: int | None = None

    # Track open tip sessions (`pick_up_tip` .. `drop_tip` or `new_tip='never'`) per mount,
    # plus self-contained (`new_tip='once'/'always'`) nodes since the last explicit session.
    mount_tip_open: dict[str, bool] = {}
    mount_last_open_node: dict[str, int] = {}
    mount_last_session_end: dict[str, int] = {}
    mount_self_contained_since_session: dict[str, list[int]] = {}

    for node in nodes:
        nid = node.node_id

        if node.op in ("delay", "pause") and node.module is None:
            # Global protocol delay/pause acts as a synchronization barrier across prior steps.
            for prev_id in range(nid):
                edges.append(
                    DependencyEdge(
                        src=prev_id,
                        dst=nid,
                        hazard="BARRIER",
                        resource="protocol:clock",
                    )
                )
            last_barrier = nid
            continue

        if last_barrier is not None:
            edges.append(
                DependencyEdge(
                    src=last_barrier,
                    dst=nid,
                    hazard="BARRIER",
                    resource="protocol:clock",
                )
            )

        # Pipette tip-lifecycle chain tracking
        if node.pipette is not None:
            mnt = node.pipette
            mnt_res = f"mount:{mnt}"
            if node.op == "pick_up_tip":
                for sc_prev in mount_self_contained_since_session.get(mnt, ()):
                    edges.append(
                        DependencyEdge(
                            src=sc_prev,
                            dst=nid,
                            hazard="TIP_CHAIN",
                            resource=mnt_res,
                        )
                    )
                mount_self_contained_since_session[mnt] = []
                if mnt in mount_last_session_end:
                    edges.append(
                        DependencyEdge(
                            src=mount_last_session_end[mnt],
                            dst=nid,
                            hazard="TIP_CHAIN",
                            resource=mnt_res,
                        )
                    )
                elif mount_tip_open.get(mnt, False) and mnt in mount_last_open_node:
                    edges.append(
                        DependencyEdge(
                            src=mount_last_open_node[mnt],
                            dst=nid,
                            hazard="TIP_CHAIN",
                            resource=mnt_res,
                        )
                    )
                mount_tip_open[mnt] = True
                mount_last_open_node[mnt] = nid
            elif node.op == "drop_tip":
                if mnt in mount_last_open_node:
                    edges.append(
                        DependencyEdge(
                            src=mount_last_open_node[mnt],
                            dst=nid,
                            hazard="TIP_CHAIN",
                            resource=mnt_res,
                        )
                    )
                mount_tip_open[mnt] = False
                mount_last_session_end[mnt] = nid
            elif node.new_tip == "never" or mount_tip_open.get(mnt, False):
                if mnt in mount_last_open_node:
                    edges.append(
                        DependencyEdge(
                            src=mount_last_open_node[mnt],
                            dst=nid,
                            hazard="TIP_CHAIN",
                            resource=mnt_res,
                        )
                    )
                mount_last_open_node[mnt] = nid
            else:
                # Self-contained (`new_tip='once'` or `'always'`) node: runs AFTER any prior
                # explicit `drop_tip` session on the same mount, while staying parallel with
                # sibling self-contained nodes unless `serialize_same_mount_sessions=True`.
                if mnt in mount_last_session_end:
                    edges.append(
                        DependencyEdge(
                            src=mount_last_session_end[mnt],
                            dst=nid,
                            hazard="TIP_CHAIN",
                            resource=mnt_res,
                        )
                    )
                if serialize_same_mount_sessions:
                    mount_last_session_end[mnt] = nid
                else:
                    mount_self_contained_since_session.setdefault(mnt, []).append(nid)

        # Resource RAW, WAR, WAW, MODULE, and SEAL_INTERLOCK dependencies
        read_set = set(node.reads_resources)
        write_set = set(node.writes_resources)

        for res in sorted(read_set):
            if res in last_writer:
                w_prev = last_writer[res]
                if w_prev != nid:
                    haz: HazardKind = (
                        "SEAL_INTERLOCK"
                        if res.startswith("seal:")
                        else ("MODULE" if res.startswith("module:") else "RAW")
                    )
                    edges.append(
                        DependencyEdge(src=w_prev, dst=nid, hazard=haz, resource=res)
                    )

        for res in sorted(write_set):
            prev_readers = readers_since_write.get(res, [])
            if prev_readers:
                for r_prev in prev_readers:
                    if r_prev != nid:
                        haz_war: HazardKind = (
                            "SEAL_INTERLOCK"
                            if res.startswith("seal:")
                            else ("MODULE" if res.startswith("module:") else "WAR")
                        )
                        edges.append(
                            DependencyEdge(
                                src=r_prev, dst=nid, hazard=haz_war, resource=res
                            )
                        )
            elif res in last_writer:
                w_prev = last_writer[res]
                if w_prev != nid:
                    haz_waw: HazardKind = (
                        "SEAL_INTERLOCK"
                        if res.startswith("seal:")
                        else ("MODULE" if res.startswith("module:") else "WAW")
                    )
                    edges.append(
                        DependencyEdge(
                            src=w_prev, dst=nid, hazard=haz_waw, resource=res
                        )
                    )

        # Update tracking tables after recording incoming edges
        for res in sorted(read_set - write_set):
            readers_since_write.setdefault(res, []).append(nid)
        for res in sorted(write_set):
            last_writer[res] = nid
            readers_since_write[res] = []

    return transitive_reduce_edges(len(nodes), edges)


def _estimate_transfer_duration_s(
    strokes_ul: Sequence[float],
    pip_spec: PipetteSpec | None,
    *,
    mix_after: tuple[int, float] | None = None,
    new_tip: str = "once",
    pair_count: int = 1,
) -> float:
    asp_rate = pip_spec.nominal_aspirate_rate if pip_spec is not None else 92.86
    disp_rate = pip_spec.nominal_dispense_rate if pip_spec is not None else 92.86
    total = 0.0
    if new_tip == "once":
        total += 2.5
    elif new_tip == "always":
        total += 2.5 * max(1, pair_count)
    for sv in strokes_ul:
        total += (sv / max(asp_rate, 1.0)) + (sv / max(disp_rate, 1.0)) + 0.6
        if mix_after is not None:
            reps, mvol = mix_after
            total += reps * ((mvol / max(asp_rate, 1.0)) + (mvol / max(disp_rate, 1.0)))
    return round(max(total, 0.1), 4)


def _compile_from_protocol_spec(
    spec: ProtocolSpec,
    *,
    extra_modules: Mapping[str, Mapping[str, Any]] | None = None,
    extra_module_steps: Sequence[Mapping[str, Any]] | None = None,
    temporal_constraints: Sequence[Mapping[str, Any]] | None = None,
    coalesce_tip_sessions: bool = True,
) -> ProtocolDAG:
    """Lower a validated ``stepbot.models.ProtocolSpec`` into ``ProtocolDAG``."""
    init_volumes_nl: dict[str, int] = {}
    well_capacities_nl: dict[str, int] = {}
    initial_species: dict[str, tuple[str, ...]] = {}
    module_labware: dict[str, str] = {}
    initial_sealed: set[str] = set()

    for alias, item in spec.deck.items():
        if item.spec.is_tiprack:
            continue
        for well_name in item.spec.wells:
            wkey = f"{alias}:{well_name}"
            well_capacities_nl[wkey] = ul_to_nl(item.spec.max_volume_for(well_name))
            init_volumes_nl[wkey] = 0

    for liq in spec.liquids:
        vol_nl = ul_to_nl(liq.volume)
        for wref in liq.wells:
            wkey = wref.key()
            init_volumes_nl[wkey] = init_volumes_nl.get(wkey, 0) + vol_nl
            cur_sp = list(initial_species.get(wkey, ()))
            if liq.name not in cur_sp:
                cur_sp.append(liq.name)
            initial_species[wkey] = tuple(sorted(cur_sp))

    if extra_modules:
        for mod_name, mod_cfg in extra_modules.items():
            lw_alias = mod_cfg.get("labware_alias")
            if isinstance(lw_alias, str) and lw_alias:
                module_labware[mod_name] = lw_alias
                if bool(mod_cfg.get("lid_closed", False)):
                    initial_sealed.add(lw_alias)

    pipette_limits_nl: dict[str, tuple[int, int]] = {
        mount: (
            ul_to_nl(pcfg.spec.min_volume),
            ul_to_nl(pcfg.effective_max_volume),
        )
        for mount, pcfg in spec.pipettes.items()
    }

    nodes: list[ProtocolStepNode] = []
    steps_list = list(spec.steps)
    origins = list(spec.step_origins)

    idx = 0
    while idx < len(steps_list):
        step = steps_list[idx]
        orig = origins[idx] if idx < len(origins) else None
        src_idx = orig.source_step_index if orig is not None else None

        if isinstance(step, CommentStep):
            idx += 1
            continue

        # Coalesce `PickUpTipStep -> single liquid op (new_tip='never') -> DropTipStep`
        # emitted by `stepbot.compiler` into a self-contained `new_tip='once'` DAG node
        # so independent transfers/mixes/discards execute as genuinely parallel branches!
        if coalesce_tip_sessions and isinstance(step, PickUpTipStep) and idx + 2 < len(steps_list):
            mid_cand = steps_list[idx + 1]
            end_cand = steps_list[idx + 2]
            if isinstance(
                mid_cand, (TransferStep, DistributeStep, MixStep, DiscardStep)
            ) and isinstance(end_cand, DropTipStep):
                mid_nt = getattr(mid_cand, "new_tip", "never")
                if (
                    mid_cand.pipette == step.pipette
                    and end_cand.pipette == step.pipette
                    and mid_nt == "never"
                ):
                    mid_orig = origins[idx + 1] if (idx + 1) < len(origins) else orig
                    mid_src_idx = (
                        mid_orig.source_step_index if mid_orig is not None else src_idx
                    )
                    nodes.append(
                        _lower_liquid_step_to_node(
                            len(nodes),
                            mid_cand,
                            spec,
                            new_tip_override="once",
                            source_step_index=mid_src_idx,
                        )
                    )
                    idx += 3
                    continue

        if isinstance(step, PickUpTipStep):
            nodes.append(
                ProtocolStepNode(
                    node_id=len(nodes),
                    op="pick_up_tip",
                    reads_resources=(),
                    writes_resources=(f"mount:{step.pipette}",),
                    volume_deltas_nl={},
                    duration_s=1.2,
                    pipette=step.pipette,
                    new_tip="explicit",
                    requires_tip=False,
                    source_step_index=src_idx,
                )
            )
        elif isinstance(step, DropTipStep):
            nodes.append(
                ProtocolStepNode(
                    node_id=len(nodes),
                    op="drop_tip",
                    reads_resources=(f"mount:{step.pipette}",),
                    writes_resources=(f"mount:{step.pipette}",),
                    volume_deltas_nl={},
                    duration_s=1.2,
                    pipette=step.pipette,
                    new_tip="explicit",
                    requires_tip=True,
                    source_step_index=src_idx,
                )
            )
        elif isinstance(step, DelayStep):
            dur = max(0.0, step.minutes * 60.0 + step.seconds)
            nodes.append(
                ProtocolStepNode(
                    node_id=len(nodes),
                    op="delay",
                    reads_resources=(),
                    writes_resources=(),
                    volume_deltas_nl={},
                    duration_s=dur,
                    source_step_index=src_idx,
                    params={"seconds": dur},
                )
            )
        elif isinstance(step, PauseStep):
            nodes.append(
                ProtocolStepNode(
                    node_id=len(nodes),
                    op="pause",
                    reads_resources=(),
                    writes_resources=(),
                    volume_deltas_nl={},
                    duration_s=1.0,
                    source_step_index=src_idx,
                    params={"message": step.message},
                )
            )
        elif isinstance(step, (TransferStep, DistributeStep, MixStep, DiscardStep)):
            nodes.append(
                _lower_liquid_step_to_node(
                    len(nodes),
                    step,
                    spec,
                    new_tip_override=None,
                    source_step_index=src_idx,
                )
            )
        idx += 1

    if extra_module_steps:
        for mstep in extra_module_steps:
            nodes.append(
                _build_module_step_node(len(nodes), mstep, module_labware=module_labware)
            )

    temporal_edges: list[DependencyEdge] = []
    if temporal_constraints:
        for tc in temporal_constraints:
            u = int(tc["src"])
            v = int(tc["dst"])
            min_l = float(tc.get("min_lag_s", 0.0))
            max_l_raw = tc.get("max_lag_s")
            max_l = float(max_l_raw) if max_l_raw is not None else None
            temporal_edges.append(
                DependencyEdge(
                    src=u,
                    dst=v,
                    hazard="TEMPORAL",
                    resource=str(tc.get("resource", "temporal_constraint")),
                    min_lag_s=min_l,
                    max_lag_s=max_l,
                )
            )

    edges = _build_hazard_edges(nodes, explicit_temporal_edges=temporal_edges)
    ranked_nodes, topo, layers, crit_s, serial_s, speedup = _compute_topology_and_makespan(
        nodes, edges
    )
    dag = ProtocolDAG(
        protocol_id=spec.name or "stepbot_protocol",
        nodes=ranked_nodes,
        edges=edges,
        initial_volumes_nl=init_volumes_nl,
        well_capacities_nl=well_capacities_nl,
        initial_species=initial_species,
        initial_sealed_labware=frozenset(initial_sealed),
        pipette_limits_nl=pipette_limits_nl,
        module_labware=module_labware,
        topological_order=topo,
        depth_layers=layers,
        critical_path_s=crit_s,
        total_serial_s=serial_s,
        parallelism_speedup=speedup,
    )
    return _attach_sha256(dag)


def _lower_liquid_step_to_node(
    node_id: int,
    step: TransferStep | DistributeStep | MixStep | DiscardStep,
    spec: ProtocolSpec,
    *,
    new_tip_override: str | None,
    source_step_index: int | None,
) -> ProtocolStepNode:
    pip_cfg = spec.pipettes[step.pipette]
    pip_spec = pip_cfg.spec

    if isinstance(step, TransferStep):
        eff_new_tip = new_tip_override or step.new_tip
        srcs = list(step.src)
        dsts = list(step.dst)
        if len(srcs) == 1 and len(dsts) > 1:
            srcs = srcs * len(dsts)
        elif len(dsts) == 1 and len(srcs) > 1:
            dsts = dsts * len(srcs)

        air_gap = step.rheology.air_gap_ul if step.rheology is not None else 0.0
        single_pair_strokes_ul = flat_transfer_strokes(
            step.volume,
            pip_spec.max_volume,
            pip_cfg.effective_max_volume,
            air_gap=air_gap,
        )
        all_strokes_nl: list[int] = []
        deltas_nl: dict[str, int] = {}
        reads: set[str] = set()
        writes: set[str] = set()
        sealed_lws: set[str] = set()
        per_pair_nl = ul_to_nl(step.volume)

        for sref, dref in zip(srcs, dsts):
            sk = sref.key()
            dk = dref.key()
            reads.add(sk)
            writes.add(dk)
            sealed_lws.add(sref.labware)
            sealed_lws.add(dref.labware)
            deltas_nl[sk] = deltas_nl.get(sk, 0) - per_pair_nl
            deltas_nl[dk] = deltas_nl.get(dk, 0) + per_pair_nl
            all_strokes_nl.extend(ul_to_nl(sv) for sv in single_pair_strokes_ul)

        for lw in sorted(sealed_lws):
            reads.add(f"seal:{lw}")

        dur_s = _estimate_transfer_duration_s(
            single_pair_strokes_ul * max(1, len(srcs)),
            pip_spec,
            mix_after=step.mix_after,
            new_tip=eff_new_tip,
            pair_count=len(srcs),
        )
        params: dict[str, Any] = {
            "volume_ul": step.volume,
            "src": [r.key() for r in step.src],
            "dst": [r.key() for r in step.dst],
        }
        if step.mix_after is not None:
            params["mix_after"] = {"reps": step.mix_after[0], "volume_ul": step.mix_after[1]}
        return ProtocolStepNode(
            node_id=node_id,
            op="transfer",
            reads_resources=tuple(sorted(reads)),
            writes_resources=tuple(sorted(writes)),
            volume_deltas_nl=deltas_nl,
            duration_s=dur_s,
            pipette=step.pipette,
            new_tip=eff_new_tip,
            requires_tip=True,
            stroke_volumes_nl=tuple(all_strokes_nl),
            trash_delta_nl=0,
            source_step_index=source_step_index,
            params=params,
        )

    if isinstance(step, DistributeStep):
        eff_new_tip = new_tip_override or step.new_tip
        air_gap = step.rheology.air_gap_ul if step.rheology is not None else 0.0
        disp_vol_ul = (
            pip_spec.min_volume
            if step.disposal_volume is None
            else step.disposal_volume
        )
        chunks = plan_distribute_chunks(
            len(step.dst),
            step.volume,
            pip_cfg.effective_max_volume,
            disp_vol_ul,
            air_gap=air_gap,
        )
        per_dst_nl = ul_to_nl(step.volume)
        disp_nl = ul_to_nl(disp_vol_ul)
        total_asp_nl = per_dst_nl * len(step.dst) + disp_nl * len(chunks)
        trash_nl = disp_nl * len(chunks)

        sk = step.src.key()
        reads_d: set[str] = {sk, f"seal:{step.src.labware}"}
        writes_d: set[str] = set()
        deltas_d: dict[str, int] = {sk: -total_asp_nl}
        for dref in step.dst:
            dk = dref.key()
            writes_d.add(dk)
            reads_d.add(f"seal:{dref.labware}")
            deltas_d[dk] = deltas_d.get(dk, 0) + per_dst_nl

        stroke_vols_nl = tuple(per_dst_nl * clen + disp_nl for clen in chunks)
        dur_d = _estimate_transfer_duration_s(
            [ (per_dst_nl * clen + disp_nl) / NL_PER_UL for clen in chunks ],
            pip_spec,
            new_tip=eff_new_tip,
            pair_count=len(chunks),
        )
        return ProtocolStepNode(
            node_id=node_id,
            op="distribute",
            reads_resources=tuple(sorted(reads_d)),
            writes_resources=tuple(sorted(writes_d)),
            volume_deltas_nl=deltas_d,
            duration_s=dur_d,
            pipette=step.pipette,
            new_tip=eff_new_tip,
            requires_tip=True,
            stroke_volumes_nl=stroke_vols_nl,
            trash_delta_nl=trash_nl,
            source_step_index=source_step_index,
            params={
                "volume_ul": step.volume,
                "disposal_volume_ul": disp_vol_ul,
                "src": sk,
                "dst": [r.key() for r in step.dst],
            },
        )

    if isinstance(step, MixStep):
        eff_new_tip = new_tip_override or "never"
        wkeys = [w.key() for w in step.wells]
        reads_m: set[str] = set(wkeys)
        writes_m: set[str] = set(wkeys)
        for w in step.wells:
            reads_m.add(f"seal:{w.labware}")
        stroke_nl = ul_to_nl(step.volume)
        dur_m = _estimate_transfer_duration_s(
            [step.volume] * (step.reps * len(step.wells)),
            pip_spec,
            new_tip=eff_new_tip,
            pair_count=len(step.wells),
        )
        return ProtocolStepNode(
            node_id=node_id,
            op="mix",
            reads_resources=tuple(sorted(reads_m)),
            writes_resources=tuple(sorted(writes_m)),
            volume_deltas_nl={},
            duration_s=dur_m,
            pipette=step.pipette,
            new_tip=eff_new_tip,
            requires_tip=True,
            stroke_volumes_nl=(stroke_nl,) * (step.reps * len(step.wells)),
            trash_delta_nl=0,
            source_step_index=source_step_index,
            params={
                "volume_ul": step.volume,
                "reps": step.reps,
                "wells": wkeys,
            },
        )

    # DiscardStep
    eff_new_tip = new_tip_override or "never"
    sk_disc = step.src.key()
    disc_nl = ul_to_nl(step.volume)
    strokes_ul = step.effective_strokes()
    strokes_nl_disc = tuple(ul_to_nl(v) for v in strokes_ul)
    dur_disc = _estimate_transfer_duration_s(
        strokes_ul,
        pip_spec,
        new_tip=eff_new_tip,
        pair_count=1,
    )
    return ProtocolStepNode(
        node_id=node_id,
        op="discard",
        reads_resources=(f"seal:{step.src.labware}", sk_disc),
        writes_resources=(sk_disc,),
        volume_deltas_nl={sk_disc: -disc_nl},
        duration_s=dur_disc,
        pipette=step.pipette,
        new_tip=eff_new_tip,
        requires_tip=True,
        stroke_volumes_nl=strokes_nl_disc,
        trash_delta_nl=disc_nl,
        source_step_index=source_step_index,
        params={"volume_ul": step.volume, "src": sk_disc},
    )


def _build_module_step_node(
    node_id: int,
    raw_mod: Mapping[str, Any],
    *,
    module_labware: Mapping[str, str],
) -> ProtocolStepNode:
    """Create a ``ProtocolStepNode`` for a hardware module or container seal operation."""
    op = str(raw_mod["op"])
    mod_name = str(raw_mod["module"]) if raw_mod.get("module") is not None else None
    lw_alias = (
        str(raw_mod["labware"])
        if raw_mod.get("labware") is not None
        else (module_labware.get(mod_name, "") if mod_name is not None else "")
    )
    reads: set[str] = set()
    writes: set[str] = set()
    if mod_name:
        writes.add(f"module:{mod_name}")
    if lw_alias:
        if op in (
            "thermocycler_open_lid",
            "thermocycler_close_lid",
            "seal_labware",
            "unseal_labware",
        ):
            writes.add(f"seal:{lw_alias}")
        elif op in (
            "thermocycler_profile",
            "thermocycler_set_block_temp",
            "temp_module_set_temp",
            "heater_shaker_shake",
            "heater_shaker_latch_close",
            "heater_shaker_latch_open",
        ):
            reads.add(f"seal:{lw_alias}")
            # Touch module's labware wells only via module/seal resources unless whole-plate barrier
            writes.add(f"labware_state:{lw_alias}")
    dur_s = float(raw_mod.get("duration_s", 5.0))
    params = {
        k: v
        for k, v in raw_mod.items()
        if k not in {"op", "module", "duration_s"}
    }
    if lw_alias:
        params["labware"] = lw_alias
    return ProtocolStepNode(
        node_id=node_id,
        op=op,
        reads_resources=tuple(sorted(reads)),
        writes_resources=tuple(sorted(writes)),
        volume_deltas_nl={},
        duration_s=dur_s,
        module=mod_name,
        params=params,
    )


# ---------------------------------------------------------------------------
# Opentrons Python API v2 `.py` AST -> ProtocolDAG Compiler
# ---------------------------------------------------------------------------


def _eval_ast_literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return None


def _extract_well_keys_from_ast(
    expr: ast.AST,
    labware_vars: Mapping[str, str],
) -> list[str]:
    """Extract canonical ``'<labware>:<well>'`` keys from an Opentrons AST location argument."""
    # Unwrap `.top(...)` / `.bottom(...)` / `.center(...)`
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr in {"top", "bottom", "center"}
    ):
        return _extract_well_keys_from_ast(expr.func.value, labware_vars)

    # `plate["A1"]` or `plate.wells_by_name()["A1"]`
    if isinstance(expr, ast.Subscript):
        key_val = _eval_ast_literal(expr.slice)
        target = expr.value
        if (
            isinstance(target, ast.Call)
            and isinstance(target.func, ast.Attribute)
            and target.func.attr == "wells_by_name"
            and isinstance(target.func.value, ast.Name)
        ):
            lw_var = target.func.value.id
            if lw_var in labware_vars and isinstance(key_val, str):
                return [f"{lw_var}:{key_val}"]
        if isinstance(target, ast.Name) and target.id in labware_vars and isinstance(key_val, str):
            return [f"{target.id}:{key_val}"]

    # `[plate["A1"], plate["A2"]]`
    if isinstance(expr, (ast.List, ast.Tuple)):
        out: list[str] = []
        for elt in expr.elts:
            out.extend(_extract_well_keys_from_ast(elt, labware_vars))
        return out

    # `plate.columns_by_name()["1"]`
    if (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.value, ast.Call)
        and isinstance(expr.value.func, ast.Attribute)
        and expr.value.func.attr == "columns_by_name"
        and isinstance(expr.value.func.value, ast.Name)
    ):
        lw_var = expr.value.func.value.id
        col_val = _eval_ast_literal(expr.slice)
        if lw_var in labware_vars and isinstance(col_val, (str, int)):
            load_name = labware_vars[lw_var]
            if load_name in LABWARE_CATALOG:
                col_idx = int(col_val) - 1
                spec = LABWARE_CATALOG[load_name]
                if 0 <= col_idx <= spec.max_col:
                    return [f"{lw_var}:{w}" for w in spec.col_wells[col_idx]]
            return [f"{lw_var}:{r}{col_val}" for r in "ABCDEFGH"]

    return []


def _is_trash_ast(expr: ast.AST, trash_vars: set[str]) -> bool:
    if isinstance(expr, ast.Name) and expr.id in trash_vars:
        return True
    return bool(isinstance(expr, ast.Attribute) and expr.attr == "fixed_trash" and isinstance(expr.value, ast.Name))


def compile_opentrons_py_to_dag(
    python_source: str,
    *,
    protocol_id: str = "opentrons_py_protocol",
) -> ProtocolDAG:
    """Parse an Opentrons Python API v2 ``.py`` file via ``ast`` into ``ProtocolDAG``."""
    try:
        tree = ast.parse(python_source)
    except SyntaxError as exc:
        raise ValidationError(f"Invalid Python syntax in Opentrons protocol: {exc}") from exc

    protocol_name = protocol_id
    run_fn: ast.FunctionDef | None = None
    for top in tree.body:
        if isinstance(top, ast.Assign):
            for tgt in top.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "metadata":
                    meta_val = _eval_ast_literal(top.value)
                    if isinstance(meta_val, dict):
                        pname = meta_val.get("protocolName") or meta_val.get("name")
                        if isinstance(pname, str) and pname.strip():
                            protocol_name = pname.strip()
        elif isinstance(top, ast.FunctionDef) and top.name == "run":
            run_fn = top

    if run_fn is None or not run_fn.args.args:
        raise ValidationError("Opentrons Python API v2 file must define `def run(protocol):`")

    ctx_var = run_fn.args.args[0].arg
    labware_vars: dict[str, str] = {}
    module_vars: dict[str, str] = {}
    module_labware: dict[str, str] = {}
    pipette_vars: dict[str, tuple[str, PipetteSpec]] = {}
    liquid_names: dict[str, str] = {}
    trash_vars: set[str] = set()

    init_volumes_nl: dict[str, int] = {}
    well_capacities_nl: dict[str, int] = {}
    initial_species: dict[str, tuple[str, ...]] = {}
    pipette_limits_nl: dict[str, tuple[int, int]] = {}
    nodes: list[ProtocolStepNode] = []

    # Track pending aspirate volume on each mount for low-level `aspirate -> dispense` pairs
    pending_aspirate_nl: dict[str, int] = {}

    def _register_labware(var_name: str, load_name: str) -> None:
        labware_vars[var_name] = load_name
        spec = LABWARE_CATALOG.get(load_name)
        if spec is not None and not spec.is_tiprack:
            for w in spec.wells:
                wk = f"{var_name}:{w}"
                well_capacities_nl[wk] = ul_to_nl(spec.max_volume_for(w))
                init_volumes_nl.setdefault(wk, 0)

    def _kw_arg(call: ast.Call, name: str, pos: int | None = None) -> ast.AST | None:
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        if pos is not None and len(call.args) > pos:
            return call.args[pos]
        return None

    for stmt in run_fn.body:
        # Handle assignments: load_labware, load_module, load_instrument, load_trash_bin, liquids dict
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            val = stmt.value
            if isinstance(tgt, ast.Name) and isinstance(val, ast.Dict) and tgt.id == "liquids":
                for k_node, v_node in zip(val.keys, val.values):
                    if k_node is not None:
                        k_lit = _eval_ast_literal(k_node)
                        if isinstance(k_lit, str):
                            liquid_names[k_lit] = k_lit
                continue

            if isinstance(tgt, ast.Name) and isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute):
                recv = val.func.value
                method = val.func.attr
                if isinstance(recv, ast.Name) and recv.id == ctx_var:
                    if method == "load_labware" and val.args:
                        lw_name = _eval_ast_literal(val.args[0])
                        if isinstance(lw_name, str):
                            _register_labware(tgt.id, lw_name)
                    elif method == "load_module" and val.args:
                        mod_model = _eval_ast_literal(val.args[0])
                        if isinstance(mod_model, str):
                            module_vars[tgt.id] = mod_model
                    elif method == "load_instrument" and len(val.args) >= 2:
                        pmodel = _eval_ast_literal(val.args[0])
                        pmount = _eval_ast_literal(val.args[1])
                        if isinstance(pmodel, str) and isinstance(pmount, str):
                            pspec = PIPETTE_CATALOG.get(
                                pmodel,
                                PipetteSpec(pmodel, 1.0, 300.0, 1),
                            )
                            pipette_vars[tgt.id] = (pmount, pspec)
                            pipette_limits_nl[pmount] = (
                                ul_to_nl(pspec.min_volume),
                                ul_to_nl(pspec.max_volume),
                            )
                    elif method == "load_trash_bin":
                        trash_vars.add(tgt.id)
                    elif method == "define_liquid" and val.args:
                        lname = _eval_ast_literal(val.args[0])
                        if isinstance(lname, str):
                            liquid_names[tgt.id] = lname
                elif (
                    isinstance(recv, ast.Name)
                    and recv.id in module_vars
                    and method == "load_labware"
                    and val.args
                ):
                    lw_name = _eval_ast_literal(val.args[0])
                    if isinstance(lw_name, str):
                        _register_labware(tgt.id, lw_name)
                        module_labware[recv.id] = tgt.id
            continue

        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue

        call = stmt.value
        if not isinstance(call.func, ast.Attribute):
            continue

        recv = call.func.value
        method = call.func.attr

        # `plate["A1"].load_liquid(liquid=..., volume=...)`
        if method == "load_liquid":
            wkeys = _extract_well_keys_from_ast(recv, labware_vars)
            vol_node = _kw_arg(call, "volume", 1)
            liq_node = _kw_arg(call, "liquid", 0)
            vol_val = _eval_ast_literal(vol_node) if vol_node is not None else None
            sp_name = "reagent"
            if isinstance(liq_node, ast.Name) and liq_node.id in liquid_names:
                sp_name = liquid_names[liq_node.id]
            elif isinstance(liq_node, ast.Subscript):
                sl_lit = _eval_ast_literal(liq_node.slice)
                if isinstance(sl_lit, str):
                    sp_name = sl_lit
            if isinstance(vol_val, (int, float)) and wkeys:
                v_nl = ul_to_nl(float(vol_val))
                for wk in wkeys:
                    init_volumes_nl[wk] = init_volumes_nl.get(wk, 0) + v_nl
                    well_capacities_nl.setdefault(wk, max(360_000, v_nl * 2))
                    cur = list(initial_species.get(wk, ()))
                    if sp_name not in cur:
                        cur.append(sp_name)
                    initial_species[wk] = tuple(sorted(cur))
            continue

        # Protocol-level methods (`delay`, `pause`, `comment`)
        if isinstance(recv, ast.Name) and recv.id == ctx_var:
            if method == "delay":
                mins_n = _kw_arg(call, "minutes")
                secs_n = _kw_arg(call, "seconds")
                mins = float(_eval_ast_literal(mins_n) or 0.0) if mins_n is not None else 0.0
                secs = float(_eval_ast_literal(secs_n) or 0.0) if secs_n is not None else 0.0
                dur = max(0.0, mins * 60.0 + secs)
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="delay",
                        reads_resources=(),
                        writes_resources=(),
                        volume_deltas_nl={},
                        duration_s=dur,
                        params={"seconds": dur},
                    )
                )
            elif method == "pause":
                msg = (
                    str(_eval_ast_literal(call.args[0]))
                    if call.args and _eval_ast_literal(call.args[0]) is not None
                    else ""
                )
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="pause",
                        reads_resources=(),
                        writes_resources=(),
                        volume_deltas_nl={},
                        duration_s=1.0,
                        params={"message": msg},
                    )
                )
            continue

        # Pipette operations
        if isinstance(recv, ast.Name) and recv.id in pipette_vars:
            pmount, pspec = pipette_vars[recv.id]
            if method == "pick_up_tip":
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="pick_up_tip",
                        reads_resources=(),
                        writes_resources=(f"mount:{pmount}",),
                        volume_deltas_nl={},
                        duration_s=1.2,
                        pipette=pmount,
                        new_tip="explicit",
                        requires_tip=False,
                    )
                )
            elif method in {"drop_tip", "return_tip"}:
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="drop_tip",
                        reads_resources=(f"mount:{pmount}",),
                        writes_resources=(f"mount:{pmount}",),
                        volume_deltas_nl={},
                        duration_s=1.2,
                        pipette=pmount,
                        new_tip="explicit",
                        requires_tip=True,
                    )
                )
                pending_aspirate_nl[pmount] = 0
            elif method == "aspirate" and len(call.args) >= 2:
                vol_ul = float(_eval_ast_literal(call.args[0]) or 0.0)
                wkeys = _extract_well_keys_from_ast(call.args[1], labware_vars)
                v_nl = ul_to_nl(vol_ul)
                pending_aspirate_nl[pmount] = pending_aspirate_nl.get(pmount, 0) + v_nl
                reads_a: set[str] = set(wkeys)
                deltas_a: dict[str, int] = {}
                for wk in wkeys:
                    lw_a = wk.split(":", 1)[0]
                    reads_a.add(f"seal:{lw_a}")
                    deltas_a[wk] = deltas_a.get(wk, 0) - v_nl
                    well_capacities_nl.setdefault(wk, 360_000)
                    init_volumes_nl.setdefault(wk, 0)
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="aspirate",
                        reads_resources=tuple(sorted(reads_a)),
                        writes_resources=(),
                        volume_deltas_nl=deltas_a,
                        duration_s=round(vol_ul / max(pspec.nominal_aspirate_rate, 1.0) + 0.3, 4),
                        pipette=pmount,
                        new_tip="never",
                        requires_tip=True,
                        stroke_volumes_nl=(v_nl,),
                        params={"volume_ul": vol_ul, "src": wkeys},
                    )
                )
            elif method == "dispense" and len(call.args) >= 2:
                vol_ul = float(_eval_ast_literal(call.args[0]) or 0.0)
                v_nl = ul_to_nl(vol_ul)
                if _is_trash_ast(call.args[1], trash_vars):
                    pending_aspirate_nl[pmount] = max(
                        0, pending_aspirate_nl.get(pmount, 0) - v_nl
                    )
                    nodes.append(
                        ProtocolStepNode(
                            node_id=len(nodes),
                            op="dispense",
                            reads_resources=(),
                            writes_resources=(),
                            volume_deltas_nl={},
                            duration_s=round(
                                vol_ul / max(pspec.nominal_dispense_rate, 1.0) + 0.3, 4
                            ),
                            pipette=pmount,
                            new_tip="never",
                            requires_tip=True,
                            stroke_volumes_nl=(v_nl,),
                            trash_delta_nl=v_nl,
                            params={"volume_ul": vol_ul, "dst": ["trash"]},
                        )
                    )
                else:
                    wkeys = _extract_well_keys_from_ast(call.args[1], labware_vars)
                    pending_aspirate_nl[pmount] = max(
                        0, pending_aspirate_nl.get(pmount, 0) - v_nl
                    )
                    reads_dp: set[str] = set()
                    writes_dp: set[str] = set(wkeys)
                    deltas_dp: dict[str, int] = {}
                    for wk in wkeys:
                        lw_d = wk.split(":", 1)[0]
                        reads_dp.add(f"seal:{lw_d}")
                        deltas_dp[wk] = deltas_dp.get(wk, 0) + v_nl
                        well_capacities_nl.setdefault(wk, 360_000)
                        init_volumes_nl.setdefault(wk, 0)
                    nodes.append(
                        ProtocolStepNode(
                            node_id=len(nodes),
                            op="dispense",
                            reads_resources=tuple(sorted(reads_dp)),
                            writes_resources=tuple(sorted(writes_dp)),
                            volume_deltas_nl=deltas_dp,
                            duration_s=round(
                                vol_ul / max(pspec.nominal_dispense_rate, 1.0) + 0.3, 4
                            ),
                            pipette=pmount,
                            new_tip="never",
                            requires_tip=True,
                            stroke_volumes_nl=(v_nl,),
                            params={"volume_ul": vol_ul, "dst": wkeys},
                        )
                    )
            elif method == "blow_out":
                rem_nl = pending_aspirate_nl.get(pmount, 0)
                is_tr = bool(call.args and _is_trash_ast(call.args[0], trash_vars))
                if is_tr and rem_nl > 0:
                    pending_aspirate_nl[pmount] = 0
                    nodes.append(
                        ProtocolStepNode(
                            node_id=len(nodes),
                            op="blow_out",
                            reads_resources=(),
                            writes_resources=(),
                            volume_deltas_nl={},
                            duration_s=0.3,
                            pipette=pmount,
                            new_tip="never",
                            requires_tip=True,
                            trash_delta_nl=rem_nl,
                        )
                    )
            elif method == "transfer" and len(call.args) >= 3:
                vol_ul = float(_eval_ast_literal(call.args[0]) or 0.0)
                src_keys = _extract_well_keys_from_ast(call.args[1], labware_vars)
                dst_keys = _extract_well_keys_from_ast(call.args[2], labware_vars)
                nt_node = _kw_arg(call, "new_tip")
                new_tip_val = (
                    str(_eval_ast_literal(nt_node))
                    if nt_node is not None and _eval_ast_literal(nt_node) is not None
                    else "once"
                )
                if len(src_keys) == 1 and len(dst_keys) > 1:
                    src_keys = src_keys * len(dst_keys)
                elif len(dst_keys) == 1 and len(src_keys) > 1:
                    dst_keys = dst_keys * len(src_keys)

                strokes_ul = flat_transfer_strokes(vol_ul, pspec.max_volume, pspec.max_volume)
                per_pair_nl = ul_to_nl(vol_ul)
                reads_t: set[str] = set()
                writes_t: set[str] = set()
                deltas_t: dict[str, int] = {}
                all_str_nl: list[int] = []
                for sk, dk in zip(src_keys, dst_keys):
                    reads_t.add(sk)
                    writes_t.add(dk)
                    reads_t.add(f"seal:{sk.split(':', 1)[0]}")
                    reads_t.add(f"seal:{dk.split(':', 1)[0]}")
                    deltas_t[sk] = deltas_t.get(sk, 0) - per_pair_nl
                    deltas_t[dk] = deltas_t.get(dk, 0) + per_pair_nl
                    well_capacities_nl.setdefault(sk, 360_000)
                    well_capacities_nl.setdefault(dk, 360_000)
                    init_volumes_nl.setdefault(sk, 0)
                    init_volumes_nl.setdefault(dk, 0)
                    all_str_nl.extend(ul_to_nl(s) for s in strokes_ul)

                dur_t = _estimate_transfer_duration_s(
                    strokes_ul * max(1, len(src_keys)),
                    pspec,
                    new_tip=new_tip_val,
                    pair_count=len(src_keys),
                )
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="transfer",
                        reads_resources=tuple(sorted(reads_t)),
                        writes_resources=tuple(sorted(writes_t)),
                        volume_deltas_nl=deltas_t,
                        duration_s=dur_t,
                        pipette=pmount,
                        new_tip=new_tip_val,
                        requires_tip=True,
                        stroke_volumes_nl=tuple(all_str_nl),
                        params={"volume_ul": vol_ul, "src": src_keys, "dst": dst_keys},
                    )
                )
            elif method == "distribute" and len(call.args) >= 3:
                vol_ul = float(_eval_ast_literal(call.args[0]) or 0.0)
                src_keys = _extract_well_keys_from_ast(call.args[1], labware_vars)
                dst_keys = _extract_well_keys_from_ast(call.args[2], labware_vars)
                nt_node = _kw_arg(call, "new_tip")
                new_tip_val = (
                    str(_eval_ast_literal(nt_node))
                    if nt_node is not None and _eval_ast_literal(nt_node) is not None
                    else "once"
                )
                disp_node = _kw_arg(call, "disposal_volume")
                disp_ul = (
                    float(_eval_ast_literal(disp_node))
                    if disp_node is not None and _eval_ast_literal(disp_node) is not None
                    else pspec.min_volume
                )
                chunks = plan_distribute_chunks(
                    len(dst_keys), vol_ul, pspec.max_volume, disp_ul
                )
                sk0 = src_keys[0]
                per_nl = ul_to_nl(vol_ul)
                disp_nl = ul_to_nl(disp_ul)
                tot_asp_nl = per_nl * len(dst_keys) + disp_nl * len(chunks)
                trash_nl = disp_nl * len(chunks)
                reads_ds: set[str] = {sk0, f"seal:{sk0.split(':', 1)[0]}"}
                writes_ds: set[str] = set()
                deltas_ds: dict[str, int] = {sk0: -tot_asp_nl}
                for dk in dst_keys:
                    writes_ds.add(dk)
                    reads_ds.add(f"seal:{dk.split(':', 1)[0]}")
                    deltas_ds[dk] = deltas_ds.get(dk, 0) + per_nl
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="distribute",
                        reads_resources=tuple(sorted(reads_ds)),
                        writes_resources=tuple(sorted(writes_ds)),
                        volume_deltas_nl=deltas_ds,
                        duration_s=_estimate_transfer_duration_s(
                            [(per_nl * c + disp_nl) / NL_PER_UL for c in chunks],
                            pspec,
                            new_tip=new_tip_val,
                            pair_count=len(chunks),
                        ),
                        pipette=pmount,
                        new_tip=new_tip_val,
                        requires_tip=True,
                        stroke_volumes_nl=tuple(per_nl * c + disp_nl for c in chunks),
                        trash_delta_nl=trash_nl,
                        params={"volume_ul": vol_ul, "src": sk0, "dst": dst_keys},
                    )
                )
            elif method == "mix" and len(call.args) >= 3:
                reps = int(_eval_ast_literal(call.args[0]) or 1)
                vol_ul = float(_eval_ast_literal(call.args[1]) or 0.0)
                wkeys = _extract_well_keys_from_ast(call.args[2], labware_vars)
                reads_mx = set(wkeys) | {f"seal:{w.split(':', 1)[0]}" for w in wkeys}
                v_nl = ul_to_nl(vol_ul)
                nodes.append(
                    ProtocolStepNode(
                        node_id=len(nodes),
                        op="mix",
                        reads_resources=tuple(sorted(reads_mx)),
                        writes_resources=tuple(sorted(wkeys)),
                        volume_deltas_nl={},
                        duration_s=_estimate_transfer_duration_s(
                            [vol_ul] * (reps * max(1, len(wkeys))),
                            pspec,
                            new_tip="never",
                        ),
                        pipette=pmount,
                        new_tip="never",
                        requires_tip=True,
                        stroke_volumes_nl=(v_nl,) * (reps * max(1, len(wkeys))),
                        params={"reps": reps, "volume_ul": vol_ul, "wells": wkeys},
                    )
                )
            continue

        # Hardware module operations (`thermocycler`, `temperature_module`, `heater_shaker`)
        if isinstance(recv, ast.Name) and recv.id in module_vars:
            mod_var = recv.id
            lw_bound = module_labware.get(mod_var, "")
            if method == "open_lid":
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {"op": "thermocycler_open_lid", "module": mod_var, "duration_s": 5.0},
                        module_labware=module_labware,
                    )
                )
            elif method == "close_lid":
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {"op": "thermocycler_close_lid", "module": mod_var, "duration_s": 5.0},
                        module_labware=module_labware,
                    )
                )
            elif method == "set_block_temperature":
                temp_c = float(_eval_ast_literal(call.args[0]) or 25.0) if call.args else 25.0
                hold_s_n = _kw_arg(call, "hold_time_seconds")
                hold_m_n = _kw_arg(call, "hold_time_minutes")
                hold_s = float(_eval_ast_literal(hold_s_n) or 0.0) if hold_s_n is not None else 0.0
                hold_m = float(_eval_ast_literal(hold_m_n) or 0.0) if hold_m_n is not None else 0.0
                dur_bt = max(10.0, hold_m * 60.0 + hold_s)
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {
                            "op": "thermocycler_set_block_temp",
                            "module": mod_var,
                            "temperature_c": temp_c,
                            "duration_s": dur_bt,
                        },
                        module_labware=module_labware,
                    )
                )
            elif method == "set_lid_temperature":
                temp_c = float(_eval_ast_literal(call.args[0]) or 105.0) if call.args else 105.0
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {
                            "op": "thermocycler_set_lid_temp",
                            "module": mod_var,
                            "temperature_c": temp_c,
                            "duration_s": 15.0,
                        },
                        module_labware=module_labware,
                    )
                )
            elif method == "execute_profile":
                steps_n = _kw_arg(call, "steps", 0)
                reps_n = _kw_arg(call, "repetitions", 1)
                prof_steps = _eval_ast_literal(steps_n) if steps_n is not None else []
                reps_p = int(_eval_ast_literal(reps_n) or 1) if reps_n is not None else 1
                cycle_s = 30.0
                max_temp = 95.0
                if isinstance(prof_steps, list) and prof_steps:
                    cycle_s = sum(
                        float(s.get("hold_time_seconds", 0.0))
                        + float(s.get("hold_time_minutes", 0.0)) * 60.0
                        for s in prof_steps
                        if isinstance(s, dict)
                    )
                    temps = [
                        float(s["temperature"])
                        for s in prof_steps
                        if isinstance(s, dict) and "temperature" in s
                    ]
                    if temps:
                        max_temp = max(temps)
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {
                            "op": "thermocycler_profile",
                            "module": mod_var,
                            "max_temperature_c": max_temp,
                            "repetitions": reps_p,
                            "duration_s": max(10.0, cycle_s * reps_p),
                            "labware": lw_bound,
                        },
                        module_labware=module_labware,
                    )
                )
            elif method in {"set_temperature", "set_and_wait_for_temperature"}:
                temp_c = float(_eval_ast_literal(call.args[0]) or 25.0) if call.args else 25.0
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {
                            "op": "temp_module_set_temp",
                            "module": mod_var,
                            "temperature_c": temp_c,
                            "duration_s": 20.0,
                        },
                        module_labware=module_labware,
                    )
                )
            elif method == "close_labware_latch":
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {
                            "op": "heater_shaker_latch_close",
                            "module": mod_var,
                            "duration_s": 2.0,
                        },
                        module_labware=module_labware,
                    )
                )
            elif method == "open_labware_latch":
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {
                            "op": "heater_shaker_latch_open",
                            "module": mod_var,
                            "duration_s": 2.0,
                        },
                        module_labware=module_labware,
                    )
                )
            elif method == "set_and_wait_for_shake_speed":
                rpm = float(_eval_ast_literal(call.args[0]) or 500.0) if call.args else 500.0
                nodes.append(
                    _build_module_step_node(
                        len(nodes),
                        {
                            "op": "heater_shaker_shake",
                            "module": mod_var,
                            "rpm": rpm,
                            "duration_s": 10.0,
                        },
                        module_labware=module_labware,
                    )
                )

    edges = _build_hazard_edges(nodes)
    ranked_nodes, topo, layers, crit_s, serial_s, speedup = _compute_topology_and_makespan(
        nodes, edges
    )
    dag = ProtocolDAG(
        protocol_id=protocol_name,
        nodes=ranked_nodes,
        edges=edges,
        initial_volumes_nl=init_volumes_nl,
        well_capacities_nl=well_capacities_nl,
        initial_species=initial_species,
        pipette_limits_nl=pipette_limits_nl,
        module_labware=module_labware,
        topological_order=topo,
        depth_layers=layers,
        critical_path_s=crit_s,
        total_serial_s=serial_s,
        parallelism_speedup=speedup,
    )
    return _attach_sha256(dag)


def build_protocol_dag(
    source: ProtocolSpec | Mapping[str, Any] | Path | str,
    *,
    protocol_id: str | None = None,
    coalesce_tip_sessions: bool = True,
) -> ProtocolDAG:
    """Compile a ``stepbot`` YAML/JSON protocol, ``ProtocolSpec``, or Opentrons ``.py`` into ``ProtocolDAG``."""
    if isinstance(source, ProtocolSpec):
        return _compile_from_protocol_spec(
            source, coalesce_tip_sessions=coalesce_tip_sessions
        )

    if isinstance(source, Mapping):
        raw_copy = dict(source)
        extra_mods = raw_copy.pop("dag_modules", None)
        extra_mod_steps = raw_copy.pop("dag_module_steps", None)
        temp_constraints = raw_copy.pop("dag_temporal_constraints", None)
        spec = parse_and_validate(raw_copy)
        return _compile_from_protocol_spec(
            spec,
            extra_modules=extra_mods,
            extra_module_steps=extra_mod_steps,
            temporal_constraints=temp_constraints,
            coalesce_tip_sessions=coalesce_tip_sessions,
        )

    if isinstance(source, Path):
        if source.suffix.lower() == ".py":
            py_text = source.read_text(encoding="utf-8")
            return compile_opentrons_py_to_dag(
                py_text, protocol_id=protocol_id or source.stem
            )
        data = load_protocol_data(source)
        return build_protocol_dag(
            data,
            protocol_id=protocol_id,
            coalesce_tip_sessions=coalesce_tip_sessions,
        )

    # `source` is a `str`: file path, Opentrons Python source, or YAML/JSON string
    cand_path = Path(source)
    if "\n" not in source and len(source) < 260 and cand_path.exists():
        return build_protocol_dag(
            cand_path,
            protocol_id=protocol_id,
            coalesce_tip_sessions=coalesce_tip_sessions,
        )

    stripped = source.lstrip()
    if "def run(" in stripped:
        return compile_opentrons_py_to_dag(
            source, protocol_id=protocol_id or "opentrons_py_protocol"
        )

    import yaml

    loaded = yaml.safe_load(source)
    if not isinstance(loaded, dict):
        raise ValidationError("Protocol string must parse to a YAML/JSON mapping or Python `def run(protocol):`")
    return build_protocol_dag(
        loaded,
        protocol_id=protocol_id,
        coalesce_tip_sessions=coalesce_tip_sessions,
    )


# ---------------------------------------------------------------------------
# Deterministic Rule Engine & Formal Verifier
# ---------------------------------------------------------------------------


@dataclass
class _DeckSimState:
    volumes_nl: dict[str, int]
    species: dict[str, set[str]]
    sealed_labware: set[str]
    latched_modules: set[str]
    mount_has_tip: dict[str, bool]
    mount_tip_species: dict[str, set[str]]
    mount_held_nl: dict[str, int]
    mount_held_species: dict[str, set[str]]


def _clone_initial_state(dag: ProtocolDAG) -> _DeckSimState:
    vols = dict(dag.initial_volumes_nl)
    sp: dict[str, set[str]] = {
        k: set(v) for k, v in dag.initial_species.items()
    }
    for k, v in vols.items():
        if v > 0 and k not in sp:
            sp[k] = {f"initial_{k}"}
        else:
            sp.setdefault(k, set())
    return _DeckSimState(
        volumes_nl=vols,
        species=sp,
        sealed_labware=set(dag.initial_sealed_labware),
        latched_modules=set(),
        mount_has_tip={},
        mount_tip_species={},
        mount_held_nl={},
        mount_held_species={},
    )


class DeterministicDAGRuleEngine:
    """Deterministic physical, hygiene, conservation, and interlock rules for ``ProtocolDAG``."""

    def check(self, dag: ProtocolDAG) -> list[DAGViolation]:
        """Run all deterministic rules over ``dag`` nodes and static metadata."""
        violations: list[DAGViolation] = []
        for node in dag.nodes:
            # 1. Duration & vague parameter check
            if not math.isfinite(node.duration_s) or node.duration_s < 0.0:
                violations.append(
                    DAGViolation(
                        code="INVALID_DURATION",
                        rule="NonNegativeDurationRule",
                        message=f"Node {node.node_id} ({node.op}) has invalid duration {node.duration_s!r}",
                        node_ids=(node.node_id,),
                    )
                )
            if node.params.get("vague_quantity"):
                violations.append(
                    DAGViolation(
                        code="VAGUE_QUANTITY",
                        rule="NoVagueParameterRule",
                        message=f"Node {node.node_id} contains rejected vague quantity: {node.params.get('vague_quantity')!r}",
                        node_ids=(node.node_id,),
                    )
                )

            # 2. Integer-nanoliter step mass conservation
            # Low-level `aspirate` / `dispense` hold liquid inside the tip between paired calls;
            # compound transfer/distribute/discard/mix nodes must balance sum(deltas) + trash == 0.
            if node.op in {"transfer", "distribute", "discard", "mix"}:
                net_nl = sum(node.volume_deltas_nl.values()) + node.trash_delta_nl
                if net_nl != 0:
                    violations.append(
                        DAGViolation(
                            code="NANOLITER_CONSERVATION_BROKEN",
                            rule="IntegerNanoliterConservationRule",
                            message=(
                                f"Node {node.node_id} ({node.op}) violates nanoliter conservation: "
                                f"sum(well_deltas) + trash_delta = {net_nl} nL != 0"
                            ),
                            node_ids=(node.node_id,),
                            witness={"net_nl": net_nl},
                        )
                    )

            # 3. Pipette single-stroke volume bounds & multi-transfer splitting check
            if node.pipette is not None and node.pipette in dag.pipette_limits_nl:
                min_nl, max_nl = dag.pipette_limits_nl[node.pipette]
                if node.stroke_volumes_nl:
                    for sv_nl in node.stroke_volumes_nl:
                        if sv_nl <= 0 or sv_nl > max_nl:
                            violations.append(
                                DAGViolation(
                                    code="STROKE_EXCEEDS_PIPETTE_MAX",
                                    rule="MultiTransferVolumeSplitRule",
                                    message=(
                                        f"Node {node.node_id} ({node.op}) stroke {sv_nl} nL exceeds "
                                        f"pipette '{node.pipette}' max {max_nl} nL without splitting"
                                    ),
                                    node_ids=(node.node_id,),
                                    witness={
                                        "stroke_nl": sv_nl,
                                        "pipette_max_nl": max_nl,
                                        "pipette_min_nl": min_nl,
                                    },
                                )
                            )
                            break
                        if sv_nl < min_nl:
                            violations.append(
                                DAGViolation(
                                    code="STROKE_BELOW_PIPETTE_MIN",
                                    rule="MultiTransferVolumeSplitRule",
                                    message=(
                                        f"Node {node.node_id} ({node.op}) stroke {sv_nl} nL is below "
                                        f"pipette '{node.pipette}' min {min_nl} nL"
                                    ),
                                    node_ids=(node.node_id,),
                                    witness={
                                        "stroke_nl": sv_nl,
                                        "pipette_min_nl": min_nl,
                                    },
                                )
                            )
                            break
                elif node.op in {"transfer", "distribute", "discard"}:
                    # Missing stroke breakdown when total single-well delta > max_nl
                    max_abs_delta = max(
                        (abs(v) for v in node.volume_deltas_nl.values()), default=0
                    )
                    if max_abs_delta > max_nl:
                        violations.append(
                            DAGViolation(
                                code="UNSPLIT_VOLUME_OVER_MAX",
                                rule="MultiTransferVolumeSplitRule",
                                message=(
                                    f"Node {node.node_id} ({node.op}) moves {max_abs_delta} nL > "
                                    f"pipette max {max_nl} nL without multi-transfer stroke splitting"
                                ),
                                node_ids=(node.node_id,),
                                witness={
                                    "volume_nl": max_abs_delta,
                                    "pipette_max_nl": max_nl,
                                },
                            )
                        )
        return violations


def _find_cycle_witness(num_nodes: int, edges: Sequence[DependencyEdge]) -> list[int] | None:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for e in edges:
        if 0 <= e.src < num_nodes and 0 <= e.dst < num_nodes:
            adj[e.src].append(e.dst)

    color = [0] * num_nodes  # 0=unvisited, 1=visiting, 2=done
    parent = [-1] * num_nodes

    for start in range(num_nodes):
        if color[start] != 0:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        color[start] = 1
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                v = adj[u][idx]
                stack[-1] = (u, idx + 1)
                if color[v] == 1:
                    cycle = [v, u]
                    cur = u
                    while cur != v and parent[cur] != -1:
                        cur = parent[cur]
                        cycle.append(cur)
                    cycle.reverse()
                    return cycle
                if color[v] == 0:
                    parent[v] = u
                    color[v] = 1
                    stack.append((v, 0))
            else:
                color[u] = 2
                stack.pop()
    return None


def _generate_extremal_linearizations(
    num_nodes: int,
    edges: Sequence[DependencyEdge],
    *,
    random_samples: int = 4,
    seed: int = 0,
) -> list[list[int]]:
    """Generate distinct valid topological linearizations (lex-min, lex-max, and seeded random)."""
    if num_nodes == 0:
        return [[]]

    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    base_indeg = [0] * num_nodes
    for e in edges:
        adj[e.src].append(e.dst)
        base_indeg[e.dst] += 1

    orders: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    # 1. Lexicographically smallest Kahn order
    indeg = list(base_indeg)
    min_heap = [i for i in range(num_nodes) if indeg[i] == 0]
    heapq.heapify(min_heap)
    lex_min: list[int] = []
    while min_heap:
        u = heapq.heappop(min_heap)
        lex_min.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(min_heap, v)
    if len(lex_min) == num_nodes:
        t_min = tuple(lex_min)
        seen.add(t_min)
        orders.append(lex_min)

    # 2. Lexicographically largest Kahn order
    indeg = list(base_indeg)
    max_heap = [-i for i in range(num_nodes) if indeg[i] == 0]
    heapq.heapify(max_heap)
    lex_max: list[int] = []
    while max_heap:
        u = -heapq.heappop(max_heap)
        lex_max.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(max_heap, -v)
    if len(lex_max) == num_nodes:
        t_max = tuple(lex_max)
        if t_max not in seen:
            seen.add(t_max)
            orders.append(lex_max)

    # 3. Seeded randomized topological linearizations
    rng = random.Random(seed)
    for _ in range(random_samples):
        indeg = list(base_indeg)
        avail = [i for i in range(num_nodes) if indeg[i] == 0]
        cand: list[int] = []
        while avail:
            pick_idx = rng.randrange(len(avail))
            avail[pick_idx], avail[-1] = avail[-1], avail[pick_idx]
            u = avail.pop()
            cand.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    avail.append(v)
        if len(cand) == num_nodes:
            tc = tuple(cand)
            if tc not in seen:
                seen.add(tc)
                orders.append(cand)

    return orders


def _simulate_linearization(
    dag: ProtocolDAG,
    order: Sequence[int],
    *,
    collect_violations: bool,
) -> tuple[_DeckSimState, list[DAGViolation]]:
    """Simulate exact nanoliter well volumes, reagent lineage, tip hygiene, and seal interlocks."""
    state = _clone_initial_state(dag)
    violations: list[DAGViolation] = []

    def _check_tip_compat(
        nid: int,
        tip_sp: set[str],
        well_sp: set[str],
        allow_contam: bool,
    ) -> None:
        if allow_contam or not tip_sp or not well_sp:
            return
        non_dil_tip = {s for s in tip_sp if not _is_diluent_species(s)}
        non_dil_well = {s for s in well_sp if not _is_diluent_species(s)}
        # Contamination occurs when a tip carrying reagent A contacts well without A (or distinct reagent)
        if non_dil_tip and not non_dil_tip.issubset(well_sp):
            if collect_violations:
                violations.append(
                    DAGViolation(
                        code="CROSS_REAGENT_TIP_CONTAMINATION",
                        rule="MandatoryTipHygieneRule",
                        message=(
                            f"Node {nid} reuses tip carrying {sorted(non_dil_tip)} "
                            f"into well with {sorted(well_sp)}"
                        ),
                        node_ids=(nid,),
                        witness={
                            "tip_species": sorted(tip_sp),
                            "well_species": sorted(well_sp),
                        },
                    )
                )
        elif not non_dil_tip and tip_sp and non_dil_well and not tip_sp.issubset(well_sp):
            # Tip touched diluent and now dips into concentrated stock with `new_tip='never'`
            pass

    for nid in order:
        node = dag.nodes[nid]

        # Module & container seal state transitions
        if node.op in {"thermocycler_close_lid", "seal_labware"}:
            lw = str(node.params.get("labware", ""))
            if lw:
                state.sealed_labware.add(lw)
            continue
        if node.op in {"thermocycler_open_lid", "unseal_labware"}:
            lw = str(node.params.get("labware", ""))
            if lw:
                state.sealed_labware.discard(lw)
            continue
        if node.op == "thermocycler_profile":
            lw = str(node.params.get("labware", ""))
            max_t = float(node.params.get("max_temperature_c", 95.0))
            if lw and max_t >= 85.0 and lw not in state.sealed_labware and collect_violations:
                violations.append(
                    DAGViolation(
                        code="THERMOCYCLER_OPEN_LID_PROFILE",
                        rule="SealedLidInterlockRule",
                        message=(
                            f"Node {nid} runs thermocycler profile ({max_t} C) on '{lw}' "
                            "while lid is open"
                        ),
                        node_ids=(nid,),
                        witness={"labware": lw, "max_temperature_c": max_t},
                    )
                )
            continue
        if node.op == "heater_shaker_latch_close":
            if node.module:
                state.latched_modules.add(node.module)
            continue
        if node.op == "heater_shaker_latch_open":
            if node.module:
                state.latched_modules.discard(node.module)
            continue
        if node.op == "heater_shaker_shake":
            rpm = float(node.params.get("rpm", 0.0))
            if (
                rpm > 0.0
                and node.module
                and node.module not in state.latched_modules
                and collect_violations
            ):
                violations.append(
                    DAGViolation(
                        code="HEATER_SHAKER_UNLATCHED",
                        rule="SealedLidInterlockRule",
                        message=(
                            f"Node {nid} shakes module '{node.module}' at {rpm} rpm "
                            "while labware latch is open"
                        ),
                        node_ids=(nid,),
                        witness={"module": node.module, "rpm": rpm},
                    )
                )
            continue

        # Check sealed-lid interlock on every accessed well/seal resource
        for res in (*node.reads_resources, *node.writes_resources):
            if res.startswith("seal:"):
                lw_check = res.split(":", 1)[1]
                if lw_check in state.sealed_labware and collect_violations:
                    violations.append(
                        DAGViolation(
                            code="PIPETTE_INTO_SEALED_LABWARE",
                            rule="SealedLidInterlockRule",
                            message=(
                                f"Node {nid} ({node.op}) accesses labware '{lw_check}' "
                                "while lid/seal is closed"
                            ),
                            node_ids=(nid,),
                            witness={"labware": lw_check},
                        )
                    )
            elif ":" in res and not res.startswith(("mount:", "module:", "labware_state:", "protocol:")):
                lw_w = res.split(":", 1)[0]
                if lw_w in state.sealed_labware and collect_violations:
                    violations.append(
                        DAGViolation(
                            code="PIPETTE_INTO_SEALED_LABWARE",
                            rule="SealedLidInterlockRule",
                            message=(
                                f"Node {nid} ({node.op}) accesses '{res}' "
                                f"while labware '{lw_w}' is sealed"
                            ),
                            node_ids=(nid,),
                            witness={"well": res, "labware": lw_w},
                        )
                    )

        mnt = node.pipette
        if node.op == "pick_up_tip" and mnt is not None:
            if state.mount_has_tip.get(mnt, False) and collect_violations:
                violations.append(
                    DAGViolation(
                        code="DOUBLE_PICK_UP_TIP",
                        rule="MandatoryTipHygieneRule",
                        message=f"Node {nid} picks up tip on mount '{mnt}' while tip is already mounted",
                        node_ids=(nid,),
                    )
                )
            state.mount_has_tip[mnt] = True
            state.mount_tip_species[mnt] = set()
            state.mount_held_nl[mnt] = 0
            state.mount_held_species[mnt] = set()
            continue

        if node.op == "drop_tip" and mnt is not None:
            if not state.mount_has_tip.get(mnt, False) and collect_violations:
                violations.append(
                    DAGViolation(
                        code="DROP_WITHOUT_TIP",
                        rule="MandatoryTipHygieneRule",
                        message=f"Node {nid} drops tip on mount '{mnt}' when no tip is mounted",
                        node_ids=(nid,),
                    )
                )
            if state.mount_held_nl.get(mnt, 0) != 0 and collect_violations:
                violations.append(
                    DAGViolation(
                        code="DROP_TIP_WITH_HELD_LIQUID",
                        rule="IntegerNanoliterConservationRule",
                        message=(
                            f"Node {nid} drops tip on mount '{mnt}' while still holding "
                            f"{state.mount_held_nl[mnt]} nL unaccounted liquid"
                        ),
                        node_ids=(nid,),
                    )
                )
            state.mount_has_tip[mnt] = False
            state.mount_tip_species[mnt] = set()
            state.mount_held_nl[mnt] = 0
            state.mount_held_species[mnt] = set()
            continue

        if node.requires_tip and mnt is not None:
            if node.new_tip in {"once", "always"}:
                if state.mount_has_tip.get(mnt, False) and collect_violations:
                    violations.append(
                        DAGViolation(
                            code="MOUNT_TIP_COLLISION",
                            rule="MandatoryTipHygieneRule",
                            message=(
                                f"Node {nid} ({node.op}) starts new_tip={node.new_tip!r} "
                                f"while mount '{mnt}' already holds a tip"
                            ),
                            node_ids=(nid,),
                        )
                    )
                local_tip_sp: set[str] = set()
            else:
                if not state.mount_has_tip.get(mnt, False) and collect_violations:
                    violations.append(
                        DAGViolation(
                            code="MISSING_TIP",
                            rule="MandatoryTipHygieneRule",
                            message=f"Node {nid} ({node.op}) executes liquid handling without a mounted tip",
                            node_ids=(nid,),
                        )
                    )
                local_tip_sp = state.mount_tip_species.setdefault(mnt, set())

            # Execute physical volume & species updates
            if node.op in {"transfer", "distribute"}:
                srcs_p = node.params.get("src", [])
                dsts_p = node.params.get("dst", [])
                src_list = [srcs_p] if isinstance(srcs_p, str) else list(srcs_p)
                dst_list = [dsts_p] if isinstance(dsts_p, str) else list(dsts_p)
                if len(src_list) == 1 and len(dst_list) > 1:
                    src_list = src_list * len(dst_list)
                elif len(dst_list) == 1 and len(src_list) > 1:
                    dst_list = dst_list * len(src_list)

                # Apply exact volume_deltas_nl and propagate species from src -> dst
                for sk, dk in zip(src_list, dst_list):
                    if node.new_tip == "always":
                        local_tip_sp = set()
                    s_sp = state.species.setdefault(str(sk), set())
                    d_sp = state.species.setdefault(str(dk), set())
                    _check_tip_compat(nid, local_tip_sp, s_sp, node.allow_contamination)
                    carried = set(s_sp) | local_tip_sp
                    local_tip_sp |= set(s_sp)
                    # Dispense into destination contacts destination liquid if bottom-dispensed
                    _check_tip_compat(
                        nid,
                        {x for x in local_tip_sp if x not in s_sp},
                        d_sp,
                        node.allow_contamination,
                    )
                    d_sp |= carried
                    local_tip_sp |= set(d_sp)

                for wk, delta in node.volume_deltas_nl.items():
                    after = state.volumes_nl.get(wk, 0) + delta
                    state.volumes_nl[wk] = after
                    cap = dag.well_capacities_nl.get(wk)
                    if after < 0 and collect_violations:
                        violations.append(
                            DAGViolation(
                                code="WELL_UNDERFLOW",
                                rule="WellVolumeBoundsRule",
                                message=f"Node {nid} ({node.op}) underflows '{wk}' to {after} nL",
                                node_ids=(nid,),
                                witness={"well": wk, "volume_nl": after},
                            )
                        )
                    if cap is not None and after > cap and collect_violations:
                        violations.append(
                            DAGViolation(
                                code="WELL_OVERFLOW",
                                rule="WellVolumeBoundsRule",
                                message=(
                                    f"Node {nid} ({node.op}) overflows '{wk}' to {after} nL "
                                    f"(capacity {cap} nL)"
                                ),
                                node_ids=(nid,),
                                witness={"well": wk, "volume_nl": after, "capacity_nl": cap},
                            )
                        )
                    if after == 0:
                        state.species[wk] = set()

            elif node.op == "aspirate":
                for wk, delta in node.volume_deltas_nl.items():
                    s_sp = state.species.setdefault(wk, set())
                    _check_tip_compat(nid, local_tip_sp, s_sp, node.allow_contamination)
                    local_tip_sp |= set(s_sp)
                    state.mount_held_species.setdefault(mnt, set()).update(s_sp)
                    state.mount_held_nl[mnt] = state.mount_held_nl.get(mnt, 0) + abs(delta)
                    after = state.volumes_nl.get(wk, 0) + delta
                    state.volumes_nl[wk] = after
                    if after < 0 and collect_violations:
                        violations.append(
                            DAGViolation(
                                code="WELL_UNDERFLOW",
                                rule="WellVolumeBoundsRule",
                                message=f"Node {nid} (aspirate) underflows '{wk}' to {after} nL",
                                node_ids=(nid,),
                                witness={"well": wk, "volume_nl": after},
                            )
                        )

            elif node.op == "dispense":
                if node.trash_delta_nl > 0:
                    state.mount_held_nl[mnt] = max(
                        0, state.mount_held_nl.get(mnt, 0) - node.trash_delta_nl
                    )
                    if state.mount_held_nl[mnt] == 0:
                        state.mount_held_species[mnt] = set()
                for wk, delta in node.volume_deltas_nl.items():
                    d_sp = state.species.setdefault(wk, set())
                    held_sp = state.mount_held_species.get(mnt, set())
                    d_sp |= held_sp | local_tip_sp
                    local_tip_sp |= set(d_sp)
                    state.mount_held_nl[mnt] = max(
                        0, state.mount_held_nl.get(mnt, 0) - delta
                    )
                    if state.mount_held_nl[mnt] == 0:
                        state.mount_held_species[mnt] = set()
                    after = state.volumes_nl.get(wk, 0) + delta
                    state.volumes_nl[wk] = after
                    cap = dag.well_capacities_nl.get(wk)
                    if cap is not None and after > cap and collect_violations:
                        violations.append(
                            DAGViolation(
                                code="WELL_OVERFLOW",
                                rule="WellVolumeBoundsRule",
                                message=(
                                    f"Node {nid} (dispense) overflows '{wk}' to {after} nL "
                                    f"(capacity {cap} nL)"
                                ),
                                node_ids=(nid,),
                                witness={"well": wk, "volume_nl": after, "capacity_nl": cap},
                            )
                        )

            elif node.op == "blow_out":
                if node.trash_delta_nl > 0:
                    state.mount_held_nl[mnt] = max(
                        0, state.mount_held_nl.get(mnt, 0) - node.trash_delta_nl
                    )
                    state.mount_held_species[mnt] = set()

            elif node.op == "mix":
                wells_m = node.params.get("wells", list(node.writes_resources))
                mix_nl = node.stroke_volumes_nl[0] if node.stroke_volumes_nl else 0
                for wk in wells_m:
                    wk_s = str(wk)
                    cur_v = state.volumes_nl.get(wk_s, 0)
                    if cur_v < mix_nl and collect_violations:
                        violations.append(
                            DAGViolation(
                                code="MIX_UNDERFLOW",
                                rule="WellVolumeBoundsRule",
                                message=(
                                    f"Node {nid} (mix) requires {mix_nl} nL in '{wk_s}' "
                                    f"but well only has {cur_v} nL"
                                ),
                                node_ids=(nid,),
                                witness={"well": wk_s, "volume_nl": cur_v, "mix_nl": mix_nl},
                            )
                        )
                    w_sp = state.species.setdefault(wk_s, set())
                    _check_tip_compat(nid, local_tip_sp, w_sp, node.allow_contamination)
                    w_sp |= local_tip_sp
                    local_tip_sp |= set(w_sp)

            elif node.op == "discard":
                for wk, delta in node.volume_deltas_nl.items():
                    w_sp = state.species.setdefault(wk, set())
                    _check_tip_compat(nid, local_tip_sp, w_sp, node.allow_contamination)
                    local_tip_sp |= set(w_sp)
                    after = state.volumes_nl.get(wk, 0) + delta
                    state.volumes_nl[wk] = after
                    if after < 0 and collect_violations:
                        violations.append(
                            DAGViolation(
                                code="WELL_UNDERFLOW",
                                rule="WellVolumeBoundsRule",
                                message=f"Node {nid} (discard) underflows '{wk}' to {after} nL",
                                node_ids=(nid,),
                                witness={"well": wk, "volume_nl": after},
                            )
                        )
                    if after == 0:
                        state.species[wk] = set()

            if node.new_tip in {"once", "always"}:
                # Self-contained tip lifecycle drops tip cleanly at end of node
                state.mount_has_tip[mnt] = False
                state.mount_tip_species[mnt] = set()

    return state, violations


def _solve_difference_bounds_schedule(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[bool, dict[int, float], list[int]]:
    """Solve temporal difference-bound constraints via Bellman-Ford.

    Constraints:
    - ``start[v] >= start[u] + duration[u] + min_lag_s``
      -> ``start[u] - start[v] <= -(duration[u] + min_lag_s)`` (edge ``v -> u`` weight ``-(dur + min_lag)``)
    - ``start[v] <= start[u] + duration[u] + max_lag_s``
      -> ``start[v] - start[u] <= duration[u] + max_lag_s`` (edge ``u -> v`` weight ``dur + max_lag``)
    - ``start[u] >= 0`` -> ``0 - start[u] <= 0`` (virtual source ``n -> u`` weight ``0``)

    Finding the earliest feasible start schedule ``start[u] >= 0`` corresponds to negating
    longest-path potentials in the negated graph: we negate variables ``x[u] = -start[u]`` so
    ``x[u] <= 0`` (``source -> u`` weight ``0``),
    ``x[v] - x[u] <= -(dur[u] + min_lag)`` (edge ``u -> v`` weight ``-(dur[u] + min_lag)``), and
    ``x[u] - x[v] <= dur[u] + max_lag`` (edge ``v -> u`` weight ``dur[u] + max_lag``).
    A negative cycle in ``x`` implies infeasible temporal deadlines!
    """
    n = len(nodes)
    if n == 0:
        return True, {}, []

    bf_edges: list[tuple[int, int, float]] = []
    # Anchor x[u] <= 0 from virtual super-source `n`: `x[u] - x[n] <= 0`
    for u in range(n):
        bf_edges.append((n, u, 0.0))

    for e in edges:
        if not (0 <= e.src < n and 0 <= e.dst < n):
            continue
        dur_u = max(0.0, nodes[e.src].duration_s)
        # x[dst] - x[src] <= -(dur_u + min_lag_s)
        bf_edges.append((e.src, e.dst, -(dur_u + e.min_lag_s)))
        if e.max_lag_s is not None:
            # x[src] - x[dst] <= dur_u + max_lag_s
            bf_edges.append((e.dst, e.src, dur_u + e.max_lag_s))

    dist = [0.0] * (n + 1)
    parent = [-1] * (n + 1)
    last_relaxed = -1

    for _ in range(n + 1):
        last_relaxed = -1
        for u, v, w in bf_edges:
            if dist[u] + w < dist[v] - 1e-9:
                dist[v] = dist[u] + w
                parent[v] = u
                last_relaxed = v
        if last_relaxed == -1:
            break

    if last_relaxed != -1:
        cur = last_relaxed
        for _ in range(n + 1):
            cur = parent[cur]
        cyc: list[int] = []
        walk = cur
        while True:
            if walk < n:
                cyc.append(walk)
            walk = parent[walk]
            if walk == cur or len(cyc) > n + 2:
                break
        cyc.reverse()
        return False, {}, cyc

    schedule = {u: round(max(0.0, -dist[u]), 6) for u in range(n)}
    return True, schedule, []


class FormalProtocolDAGVerifier:
    """Formal mathematical verifier checking acyclicity, Bernstein confluence, bounds, and deadlines."""

    def __init__(self, *, random_linearizations: int = 6, seed: int = 0) -> None:
        self.rule_engine = DeterministicDAGRuleEngine()
        self.random_linearizations = random_linearizations
        self.seed = seed

    def verify(self, dag: ProtocolDAG) -> DAGVerificationReport:
        """Run deterministic rules + formal DAG verification certificates."""
        violations = self.rule_engine.check(dag)
        n = len(dag.nodes)
        ranks = {nd.node_id: nd.topological_rank for nd in dag.nodes}

        # 1. Node ID contiguity & edge endpoint validity
        expected_ids = tuple(range(n))
        actual_ids = tuple(nd.node_id for nd in dag.nodes)
        if actual_ids != expected_ids:
            violations.append(
                DAGViolation(
                    code="INVALID_NODE_IDS",
                    rule="NodeIndexingCertificate",
                    message=f"Expected contiguous node_ids 0..{n - 1}, got {actual_ids}",
                )
            )
            return DAGVerificationReport(
                ok=False,
                violations=tuple(violations),
                topological_ranks=ranks,
                schedule_start_s={},
                final_volumes_nl=dict(dag.initial_volumes_nl),
                final_species=dict(dag.initial_species),
                linearizations_checked=0,
                confluent=False,
            )

        for edge in dag.edges:
            if not (0 <= edge.src < n and 0 <= edge.dst < n):
                violations.append(
                    DAGViolation(
                        code="EDGE_OUT_OF_RANGE",
                        rule="TopologicalRankCertificate",
                        message=f"Edge ({edge.src} -> {edge.dst}) out of range 0..{n - 1}",
                    )
                )

        # 2. Topological rank acyclicity witness: forall (u -> v) in E, tau(u) < tau(v)
        cyc = _find_cycle_witness(n, dag.edges)
        if cyc is not None:
            violations.append(
                DAGViolation(
                    code="DAG_CYCLE_DETECTED",
                    rule="TopologicalRankCertificate",
                    message=f"Directed dependency cycle detected: {cyc}",
                    node_ids=tuple(cyc),
                    witness={"cycle": cyc},
                )
            )
            return DAGVerificationReport(
                ok=False,
                violations=tuple(violations),
                topological_ranks=ranks,
                schedule_start_s={},
                final_volumes_nl=dict(dag.initial_volumes_nl),
                final_species=dict(dag.initial_species),
                linearizations_checked=0,
                confluent=False,
            )

        for edge in dag.edges:
            ru = dag.nodes[edge.src].topological_rank
            rv = dag.nodes[edge.dst].topological_rank
            if not (ru < rv):
                violations.append(
                    DAGViolation(
                        code="INVALID_TOPOLOGICAL_RANK_WITNESS",
                        rule="TopologicalRankCertificate",
                        message=(
                            f"Edge ({edge.src} -> {edge.dst}) violates topological rank "
                            f"witness: tau({edge.src})={ru} >= tau({edge.dst})={rv}"
                        ),
                        node_ids=(edge.src, edge.dst),
                        witness={"src": edge.src, "dst": edge.dst, "tau_src": ru, "tau_dst": rv},
                    )
                )

        # 3. Pairwise Bernstein hazard completeness over transitive closure
        reach_bits = [0] * n
        adj: list[list[int]] = [[] for _ in range(n)]
        indeg = [0] * n
        for e in dag.edges:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
        topo_local: list[int] = []
        while q:
            u = q.popleft()
            topo_local.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        for u in reversed(topo_local):
            mask = 0
            for v in adj[u]:
                mask |= (1 << v) | reach_bits[v]
            reach_bits[u] = mask

        for u in range(n):
            for v in range(u + 1, n):
                ordered = bool((reach_bits[u] & (1 << v)) or (reach_bits[v] & (1 << u)))
                if ordered:
                    continue
                nu = dag.nodes[u]
                nv = dag.nodes[v]
                ru_set = set(nu.reads_resources)
                wu_set = set(nu.writes_resources)
                rv_set = set(nv.reads_resources)
                wv_set = set(nv.writes_resources)

                conflict_ww = wu_set & wv_set
                conflict_rw = (ru_set & wv_set) | (wu_set & rv_set)
                conflicts = conflict_ww | conflict_rw
                if conflicts:
                    violations.append(
                        DAGViolation(
                            code="BERNSTEIN_HAZARD_RACE",
                            rule="BernsteinHazardCompleteness",
                            message=(
                                f"Unordered concurrent nodes ({u}, {v}) have conflicting "
                                f"read/write hazards on {sorted(conflicts)}"
                            ),
                            node_ids=(u, v),
                            witness={"resources": sorted(conflicts)},
                        )
                    )
                elif (
                    nu.pipette is not None
                    and nu.pipette == nv.pipette
                    and (nu.new_tip in {"never", "explicit"} or nv.new_tip in {"never", "explicit"})
                ):
                    violations.append(
                        DAGViolation(
                            code="UNORDERED_MOUNT_TIP_SESSION",
                            rule="BernsteinHazardCompleteness",
                            message=(
                                f"Unordered nodes ({u}, {v}) share stateful tip mount "
                                f"'{nu.pipette}' without TIP_CHAIN ordering"
                            ),
                            node_ids=(u, v),
                            witness={"mount": nu.pipette},
                        )
                    )

        # 4. Multi-linearization execution simulation & confluence proof
        orders = _generate_extremal_linearizations(
            n,
            dag.edges,
            random_samples=self.random_linearizations,
            seed=self.seed,
        )
        confluent = True
        ref_vols: dict[str, int] | None = None
        ref_species: dict[str, tuple[str, ...]] | None = None
        ref_order: list[int] = []

        for idx_ord, order in enumerate(orders):
            sim_state, sim_viols = _simulate_linearization(
                dag,
                order,
                collect_violations=(idx_ord == 0),
            )
            if idx_ord == 0:
                violations.extend(sim_viols)
                # Ensure no un-dropped explicit tips remain at protocol completion
                for mnt, has_t in sim_state.mount_has_tip.items():
                    if has_t:
                        violations.append(
                            DAGViolation(
                                code="UNDROPPED_TIP_AT_END",
                                rule="MandatoryTipHygieneRule",
                                message=f"Mount '{mnt}' still holds an un-dropped tip at DAG completion",
                            )
                        )
            cur_vols = dict(sim_state.volumes_nl)
            cur_sp = {k: tuple(sorted(v)) for k, v in sim_state.species.items()}
            if ref_vols is None:
                ref_vols = cur_vols
                ref_species = cur_sp
                ref_order = order
            elif cur_vols != ref_vols or cur_sp != ref_species:
                confluent = False
                diff_wells = sorted(
                    {
                        k
                        for k in set(cur_vols) | set(ref_vols)
                        if cur_vols.get(k) != ref_vols.get(k)
                        or cur_sp.get(k, ()) != (ref_species or {}).get(k, ())
                    }
                )
                violations.append(
                    DAGViolation(
                        code="NON_CONFLUENT_LINEARIZATIONS",
                        rule="BernsteinConfluenceCertificate",
                        message=(
                            f"Two valid topological linearizations diverge on wells {diff_wells}"
                        ),
                        witness={
                            "order_a": ref_order,
                            "order_b": order,
                            "divergent_wells": diff_wells,
                        },
                    )
                )
                break

        # 5. Difference-bound temporal `min_lag_s` / `max_lag_s` feasibility
        feasible_t, schedule_s, neg_cyc = _solve_difference_bounds_schedule(
            dag.nodes, dag.edges
        )
        if not feasible_t:
            violations.append(
                DAGViolation(
                    code="TEMPORAL_MAX_LAG_INFEASIBLE",
                    rule="DifferenceBoundDeadlineCertificate",
                    message=(
                        f"Infeasible temporal min_lag_s / max_lag_s constraints "
                        f"(negative difference-bound cycle over nodes {neg_cyc})"
                    ),
                    node_ids=tuple(neg_cyc),
                    witness={"negative_cycle": neg_cyc},
                )
            )

        final_v = ref_vols if ref_vols is not None else dict(dag.initial_volumes_nl)
        final_s = ref_species if ref_species is not None else dict(dag.initial_species)
        return DAGVerificationReport(
            ok=(len(violations) == 0 and confluent and feasible_t),
            violations=tuple(violations),
            topological_ranks=ranks,
            schedule_start_s=schedule_s,
            final_volumes_nl=final_v,
            final_species=final_s,
            linearizations_checked=len(orders),
            confluent=confluent,
        )


def verify_protocol_dag(dag: ProtocolDAG) -> DAGVerificationReport:
    """Convenience entry point to run ``FormalProtocolDAGVerifier`` on ``dag``."""
    return FormalProtocolDAGVerifier().verify(dag)


# ---------------------------------------------------------------------------
# CLI (`python -m stepbot.protocol_dag`)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line interface for compiling and formally verifying ``stepbot`` protocol DAGs."""
    parser = argparse.ArgumentParser(
        prog="python -m stepbot.protocol_dag",
        description="Compile stepbot YAML/JSON, Opentrons .py, or messy bench notes into verified ProtocolDAGs.",
    )
    parser.add_argument(
        "input",
        help="Path to .yaml/.yml/.json/.py protocol file, or .txt bench notes with --bench-notes",
    )
    parser.add_argument(
        "--bench-notes",
        action="store_true",
        help="Parse input as non-standard bench prose via NonStandardBenchNoteCompiler",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Optional output path for canonical autolab-protocol-dag/v1 JSON",
    )
    parser.add_argument(
        "--mermaid",
        action="store_true",
        help="Print Mermaid flowchart TD instead of JSON",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    in_path = Path(args.input)
    if args.bench_notes:
        from stepbot.llm_protocol_intake import NonStandardBenchNoteCompiler

        text = in_path.read_text(encoding="utf-8") if in_path.exists() else args.input
        compiler = NonStandardBenchNoteCompiler()
        res = compiler.compile_bench_notes(text)
        dag = res.dag
        report = res.verification_report
    else:
        dag = build_protocol_dag(in_path if in_path.exists() else args.input)
        report = verify_protocol_dag(dag)

    if args.mermaid:
        out_str = dag.to_mermaid() + "\n"
    else:
        payload = {
            "dag": dag.to_dict(),
            "verification": report.to_dict(),
        }
        out_str = json.dumps(payload, indent=2, sort_keys=False) + "\n"

    if args.output:
        Path(args.output).write_text(out_str, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(out_str)

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
