#!/usr/bin/env python3
"""Build Hy4 expert permutations from accepted NInfer route traces.

The pair counts and adjacent-pair score come directly from route rows. No frequency cutoff or
performance target is imposed. Each layer uses the higher-scoring of its original order and a
deterministic greedy co-occurrence path. See the accompanying report for the exact method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from tools.artifact.reader import Artifact
from tools.hy4_t6.routetrace import read


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode()


def write_json_atomic(path: Path, value) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        os.unlink(temporary)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def pair_key(a: int, b: int, experts: int) -> int:
    if a > b:
        a, b = b, a
    return a * experts + b


def adjacent_score(order: list[int], pairs: Counter, experts: int) -> int:
    return sum(pairs.get(pair_key(a, b, experts), 0) for a, b in zip(order, order[1:]))


def greedy_order(pairs: Counter, experts: int) -> list[int]:
    if not pairs:
        return list(range(experts))
    key, _ = min(pairs.items(), key=lambda item: (-item[1], item[0]))
    first, second = divmod(key, experts)
    path = [first, second]
    unused = set(range(experts)) - set(path)
    while unused:
        best = None
        for candidate in sorted(unused):
            for side in (0, 1):
                endpoint = path[0] if side == 0 else path[-1]
                key = pair_key(candidate, endpoint, experts)
                rank = (-pairs.get(key, 0), candidate, side)
                if best is None or rank < best[0]:
                    best = (rank, candidate, side)
        _, candidate, side = best
        if side == 0:
            path.insert(0, candidate)
        else:
            path.append(candidate)
        unused.remove(candidate)
    return path


def top_pairs(pairs: Counter, experts: int, limit: int = 10) -> list[dict]:
    rows = []
    for key, count in sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:limit]:
        a, b = divmod(key, experts)
        rows.append({"experts": [a, b], "count": count})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--order-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--provenance-out", type=Path, required=True)
    parser.add_argument("--raw-primary", type=Path, required=True)
    parser.add_argument("--raw-mirror", type=Path, required=True)
    parser.add_argument("--raw-relocated", type=Path, required=True)
    parser.add_argument("--source-artifact-id", required=True)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()

    if len(args.source_sha256) != 64:
        parser.error("--source-sha256 must be a SHA-256 hex digest")
    int(args.source_sha256, 16)
    with Artifact(args.artifact) as artifact:
        artifact_id = artifact.artifact_id.hex()
        config = artifact.directory.components["text"]["config"]
        objects = artifact.objects
        file_bytes = artifact.file_bytes
    if artifact_id != args.source_artifact_id:
        raise ValueError(f"artifact ID {artifact_id} != requested {args.source_artifact_id}")
    if config.get("model_type") != "hy4_flash":
        raise ValueError("order generator requires a hy4_flash artifact")
    experts = int(config["n_routed_experts"])
    dense = int(config["first_k_dense_replace"])
    layers = int(config["num_hidden_layers"]) - dense
    if experts != 512 or layers != 41 or dense != 1:
        raise ValueError(f"unexpected Hy4 geometry: experts={experts}, MoE layers={layers}, dense={dense}")
    for path in (args.raw_primary, args.raw_mirror, args.raw_relocated):
        if path.stat().st_size != file_bytes:
            raise ValueError(f"raw file size mismatch: {path}")

    pair_counts = defaultdict(Counter)
    expert_counts = defaultdict(Counter)
    trace_reports = []
    row_counts = defaultdict(int)
    for path in args.trace:
        trace = read(str(path))
        if trace.header["experts"] != experts or trace.header["layers"] != layers:
            raise ValueError(f"trace geometry mismatch: {path}")
        if trace.header["top_k"] != int(config["num_experts_per_tok"]):
            raise ValueError(f"trace top-k mismatch: {path}")
        if trace.footer.get("status") != "complete":
            raise ValueError(f"trace is not complete: {path}")
        for call in trace.calls:
            layer = call.layer
            if not 0 <= layer < layers:
                raise ValueError(f"invalid trace layer {layer} in {path}")
            for ids, _, _, _ in call.rows.values():
                row_counts[layer] += 1
                expert_counts[layer].update(ids)
                for index, a in enumerate(ids):
                    for b in ids[index + 1:]:
                        pair_counts[layer][pair_key(a, b, experts)] += 1
        trace_reports.append({
            "path": str(path), "sha256": sha256_file(path),
            "records": trace.records, "steps": len(trace.steps),
            "route_rows": sum(len(call.rows) for call in trace.calls),
            "footer": trace.footer,
        })

    order = {}
    layer_reports = {}
    for trace_layer in range(layers):
        artifact_layer = trace_layer + dense
        prefix = f"text/layers/{artifact_layer}/moe"
        pairs = pair_counts[trace_layer]
        identity = list(range(experts))
        greedy = greedy_order(pairs, experts)
        candidates = [(adjacent_score(identity, pairs, experts), identity, "artifact_id_order"),
                      (adjacent_score(greedy, pairs, experts), greedy, "greedy_cooccurrence_path")]
        best_score = max(score for score, _, _ in candidates)
        _, selected, method = min((candidate for candidate in candidates
                                   if candidate[0] == best_score),
                                  key=lambda candidate: canonical(candidate[1]))
        if sorted(selected) != identity:
            raise AssertionError(f"invalid permutation for {prefix}")
        order[prefix] = selected
        identity_score = adjacent_score(identity, pairs, experts)
        layer_reports[prefix] = {
            "trace_layer": trace_layer,
            "artifact_layer": artifact_layer,
            "method": method,
            "route_rows": row_counts[trace_layer],
            "distinct_experts": len(expert_counts[trace_layer]),
            "identity_adjacent_score": identity_score,
            "selected_adjacent_score": best_score,
            "adjacent_score_delta": best_score - identity_score,
            "top_cooccurring_pairs": top_pairs(pairs, experts),
            "top_adjacent_pairs_in_selected_order": top_pairs(
                Counter({pair_key(a, b, experts): pairs.get(pair_key(a, b, experts), 0)
                         for a, b in zip(selected, selected[1:])}), experts),
            "order_sha256": hashlib.sha256(canonical(selected)).hexdigest(),
        }

    write_json_atomic(args.order_out, order)
    report = {
        "format": "ninfer-hy4-expert-order-report-v1",
        "method": {
            "pair_count": "For every route row, increment each unordered expert pair once per co-occurrence across all supplied traces.",
            "candidate_orders": "Original expert-ID order and a deterministic greedy path. Start with the strongest pair (count descending, pair key ascending), then repeatedly add the unused expert with the strongest count to either path endpoint (count descending, expert ID ascending, left endpoint before right).",
            "selection": "Per layer, select the candidate with the higher sum of pair counts across adjacent experts; ties use the lexicographically smaller canonical order. No cutoff or target is imposed.",
            "layer_mapping": f"trace layer i maps to artifact layer i + {dense} because first_k_dense_replace={dense}",
        },
        "source_artifact_id": artifact_id,
        "source_sha256": args.source_sha256,
        "traces": trace_reports,
        "layers": layer_reports,
    }
    write_json_atomic(args.report_out, report)
    provenance = {
        "format": "ninfer-hy4-expert-pack-provenance-v1",
        "source_artifact_id": artifact_id,
        "source_sha256": args.source_sha256,
        "raw_primary": str(args.raw_primary),
        "raw_mirror_original_path": str(args.raw_mirror),
        "raw_mirror_relocated_path": str(args.raw_relocated),
        "raw_fallback": "Original primary and original mirror path (symlink to relocated raw mirror) are preserved; packed outputs use new paths.",
        "route_traces": trace_reports,
        "order_file": str(args.order_out),
        "order_file_sha256": sha256_file(args.order_out),
        "order_report": str(args.report_out),
        "order_report_sha256": sha256_file(args.report_out),
        "builder_donor": {
            "name": "SGLang Expert Pack builder approach",
            "commit": "81c9f837f19ff8dfe1a9fcd1abfc6069dd28d2ec",
            "license": "Apache-2.0",
            "adaptation": "NInfer v4 extent writer and Hy4 stacked-bank slicing; route-derived per-layer permutations; original NInfer pack.py emission retained.",
        },
        "transport_at_order_capture": "NINFER_FULL_MIRROR_SPLIT_MAX_N=0; NINFER_FULL_MIRROR_TAIL_AWARE=0",
    }
    write_json_atomic(args.provenance_out, provenance)
    print(json.dumps({
        "order": str(args.order_out), "report": str(args.report_out),
        "provenance": str(args.provenance_out),
        "layers": len(order),
        "greedy_layers": sum(row["method"] == "greedy_cooccurrence_path"
                             for row in layer_reports.values()),
        "identity_layers": sum(row["method"] == "artifact_id_order"
                               for row in layer_reports.values()),
        "adjacent_score_delta": sum(row["adjacent_score_delta"]
                                    for row in layer_reports.values()),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
