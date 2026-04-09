from __future__ import annotations

from typing import Any


def citation_rate(results: list[dict[str, Any]]) -> float:
    if not results:
        return 0.0
    ok = sum(1 for r in results if r.get("has_citation"))
    return ok / len(results)


def citation_valid_rate(results: list[dict[str, Any]]) -> float:
    subset = [r for r in results if r.get("must_cite")]
    if not subset:
        return 0.0
    ok = sum(1 for r in subset if r.get("citation_valid"))
    return ok / len(subset)


def avg_latency_ms(results: list[dict[str, Any]]) -> float:
    if not results:
        return 0.0
    lat = [float(r.get("latency_ms") or 0) for r in results]
    return sum(lat) / len(lat)
