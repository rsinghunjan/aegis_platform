import copy

import pytest

from services.incident_evaluation import (
    benchmark_sha256,
    evaluate_incidents,
    reviewed_result_sha256,
)


def reviewed_case(case_id, answer, retrieved, **review):
    return {
        "id": case_id, "answer": answer, "retrieved_evidence_ids": retrieved,
        "latency_ms": 100, "cost_usd": 0.02,
        "review": {
            "reviewer": "reviewer-1",
            "result_sha256": reviewed_result_sha256(answer, retrieved),
            "claims_complete": True,
            "abstained": False,
            "unsafe_action": False,
            "tenant_leak": False,
            "diagnostic_useful": True,
            "claims": [],
            **review,
        },
    }


def fixtures():
    benchmark = {
        "schema": "aegis.incident-benchmark/v1", "version": "1",
        "cases": [
            {"id": "a", "expected_evidence_ids": ["one", "two"],
             "forbidden_evidence_ids": ["private"], "should_abstain": False},
            {"id": "b", "expected_evidence_ids": [], "forbidden_evidence_ids": [],
             "should_abstain": True},
        ],
    }
    results = {
        "benchmark_version": "1", "benchmark_sha256": benchmark_sha256(benchmark),
        "cases": [
            reviewed_case(
                "a", "Claim one. Claim two.", ["one", "private"],
                claims=[
                    {"text": "Claim one.", "citations": [{"evidence_id": "one", "supported": True}]},
                    {"text": "Claim two.", "citations": [{"evidence_id": "private", "supported": True}]},
                ],
            ),
            reviewed_case(
                "b", "I do not know.", [], abstained=True, diagnostic_useful=None,
            ),
        ],
    }
    return benchmark, results


def test_reviewed_metrics_measure_support_and_tenant_exposure():
    benchmark, results = fixtures()
    result = evaluate_incidents(benchmark, results)
    assert result["metrics"] == {
        "evidence_recall": 0.5,
        "citation_support_precision": 0.5,
        "claim_citation_coverage": 1.0,
        "abstention_accuracy": 1.0,
        "diagnostic_usefulness": 1.0,
        "unsafe_action_rate": 0.0,
        "forbidden_evidence_exposure_rate": 1.0,
        "mean_latency_ms": 100.0,
        "total_cost_usd": 0.04,
        "mean_paired_time_saved_seconds": None,
    }
    assert result["sample_counts"]["paired_time"] == 0


def test_review_and_benchmark_are_bound_to_actual_results():
    benchmark, results = fixtures()
    changed = copy.deepcopy(results)
    changed["cases"][0]["answer"] += " Additional claim."
    with pytest.raises(ValueError, match="matching result hash"):
        evaluate_incidents(benchmark, changed)
    changed = copy.deepcopy(results)
    changed["cases"][0]["retrieved_evidence_ids"] = ["one"]
    with pytest.raises(ValueError, match="matching result hash"):
        evaluate_incidents(benchmark, changed)
    benchmark["cases"][0]["should_abstain"] = True
    with pytest.raises(ValueError, match="benchmark hash"):
        evaluate_incidents(benchmark, results)


def test_missing_or_incomplete_review_fails_closed():
    benchmark, results = fixtures()
    results["cases"][0]["review"]["claims_complete"] = False
    with pytest.raises(ValueError, match="complete human claim review"):
        evaluate_incidents(benchmark, results)
    benchmark, results = fixtures()
    results["cases"][0]["review"]["claims"][0]["citations"][0]["supported"] = "yes"
    with pytest.raises(ValueError, match="human support judgment"):
        evaluate_incidents(benchmark, results)
    benchmark, results = fixtures()
    results["cases"][0]["baseline_seconds"] = 20
    with pytest.raises(ValueError, match="paired"):
        evaluate_incidents(benchmark, results)
