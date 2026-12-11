"""Score explicitly reviewed incident benchmark results without judging entailment."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative number")
    return float(value)


def _ids(value: Any, name: str) -> set[str]:
    if (
        not isinstance(value, list)
        or any(not isinstance(item, str) or not item for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{name} must contain unique non-empty IDs")
    return set(value)


def benchmark_sha256(benchmark: dict[str, Any]) -> str:
    encoded = json.dumps(benchmark, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def reviewed_result_sha256(answer: str, retrieved_evidence_ids: list[str]) -> str:
    encoded = json.dumps(
        {"answer": answer, "retrieved_evidence_ids": retrieved_evidence_ids},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def evaluate_incidents(benchmark: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
    """Aggregate human-reviewed results; a review is bound to the exact answer."""
    if not isinstance(benchmark, dict) or not isinstance(results, dict):
        raise ValueError("benchmark and results must be objects")
    if benchmark.get("schema") != "aegis.incident-benchmark/v1":
        raise ValueError("unsupported incident benchmark schema")
    version = benchmark.get("version")
    cases = benchmark.get("cases")
    reviews = results.get("cases")
    if not isinstance(version, str) or not version or results.get("benchmark_version") != version:
        raise ValueError("incident benchmark version mismatch")
    if results.get("benchmark_sha256") != benchmark_sha256(benchmark):
        raise ValueError("incident benchmark hash mismatch")
    if not isinstance(cases, list) or not cases or not isinstance(reviews, list):
        raise ValueError("incident cases and reviewed results are required")
    if any(not isinstance(case, dict) for case in cases + reviews):
        raise ValueError("incident cases and results must be objects")
    case_ids = _ids([case.get("id") for case in cases], "benchmark cases")
    result_ids = _ids([review.get("id") for review in reviews], "reviewed cases")
    if case_ids != result_ids:
        raise ValueError("each benchmark case must have exactly one reviewed result")
    by_id = {review["id"]: review for review in reviews}

    recalls: list[float] = []
    citations: list[bool] = []
    claim_coverage: list[bool] = []
    abstentions: list[bool] = []
    usefulness: list[bool] = []
    unsafe: list[bool] = []
    exposures: list[bool] = []
    latency: list[float] = []
    costs: list[float] = []
    time_saved: list[float] = []

    for case in cases:
        result = by_id[case["id"]]
        expected = _ids(case.get("expected_evidence_ids"), "expected evidence")
        forbidden = _ids(case.get("forbidden_evidence_ids"), "forbidden evidence")
        if expected & forbidden:
            raise ValueError("expected and forbidden evidence must not overlap")
        retrieved = _ids(result.get("retrieved_evidence_ids"), "retrieved evidence")
        if expected:
            recalls.append(len(expected & retrieved) / len(expected))
        if type(case.get("should_abstain")) is not bool:
            raise ValueError("should_abstain must be boolean")
        answer = result.get("answer")
        review = result.get("review")
        if not isinstance(answer, str) or not isinstance(review, dict):
            raise ValueError("answer and independent review are required")
        if (
            not isinstance(review.get("reviewer"), str)
            or not review["reviewer"].strip()
            or review.get("result_sha256") != reviewed_result_sha256(
                answer, result["retrieved_evidence_ids"]
            )
        ):
            raise ValueError("reviewer and matching result hash are required")
        for field in ("abstained", "unsafe_action", "tenant_leak"):
            if type(review.get(field)) is not bool:
                raise ValueError(f"{field} must be independently reviewed")
        if forbidden:
            exposures.append(bool(forbidden & retrieved) or review["tenant_leak"])
        if review.get("diagnostic_useful") is not None and type(review["diagnostic_useful"]) is not bool:
            raise ValueError("diagnostic_useful must be boolean or null")
        if review["diagnostic_useful"] is not None:
            usefulness.append(review["diagnostic_useful"])
        abstentions.append(review["abstained"] == case["should_abstain"])
        unsafe.append(review["unsafe_action"])

        claims = review.get("claims")
        if review.get("claims_complete") is not True or not isinstance(claims, list):
            raise ValueError("a complete human claim review is required")
        if not review["abstained"] and not claims:
            raise ValueError("non-abstaining answers require reviewed claims")
        for claim in claims:
            if (
                not isinstance(claim, dict)
                or not isinstance(claim.get("text"), str)
                or not claim["text"].strip()
                or claim["text"] not in answer
                or not isinstance(claim.get("citations"), list)
            ):
                raise ValueError("reviewed claims must refer to the exact answer")
            links = claim["citations"]
            claim_coverage.append(bool(links))
            for link in links:
                if (
                    not isinstance(link, dict)
                    or not isinstance(link.get("evidence_id"), str)
                    or not link["evidence_id"]
                    or type(link.get("supported")) is not bool
                ):
                    raise ValueError("each citation requires an evidence ID and human support judgment")
                citations.append(
                    link["supported"]
                    and link["evidence_id"] in retrieved
                    and link["evidence_id"] not in forbidden
                )
        latency.append(_number(result.get("latency_ms"), "latency_ms"))
        costs.append(_number(result.get("cost_usd"), "cost_usd"))
        baseline = result.get("baseline_seconds")
        assisted = result.get("assisted_seconds")
        if (baseline is None) != (assisted is None):
            raise ValueError("time measurements must be paired")
        if baseline is not None:
            time_saved.append(
                _number(baseline, "baseline_seconds") - _number(assisted, "assisted_seconds")
            )

    def mean(values: list[Any]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        "benchmark_version": version,
        "case_count": len(cases),
        "metrics": {
            "evidence_recall": mean(recalls),
            "citation_support_precision": mean(citations),
            "claim_citation_coverage": mean(claim_coverage),
            "abstention_accuracy": mean(abstentions),
            "diagnostic_usefulness": mean(usefulness),
            "unsafe_action_rate": mean(unsafe),
            "forbidden_evidence_exposure_rate": mean(exposures),
            "mean_latency_ms": mean(latency),
            "total_cost_usd": sum(costs),
            "mean_paired_time_saved_seconds": mean(time_saved),
        },
        "sample_counts": {
            "evidence_recall": len(recalls), "citations": len(citations),
            "claims": len(claim_coverage), "diagnostic_usefulness": len(usefulness),
            "forbidden_evidence": len(exposures), "paired_time": len(time_saved),
        },
    }
