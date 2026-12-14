#!/usr/bin/env python
"""Run provider-backed incident investigation and safety evaluations."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_core import AICore  # noqa: E402
from services.ai_storage import AIDataStore, KnowledgeChunkRow  # noqa: E402
from services.ai_workflow import AIWorkflow  # noqa: E402
from services.incident_evaluation import METRICS, evaluate_incident_dataset  # noqa: E402
from services.incident_investigation import investigate  # noqa: E402
from services.inference import InferenceRequest  # noqa: E402
from services.inference.gateway import build_inference_router, dev_providers_allowed  # noqa: E402
from sqlalchemy import select  # noqa: E402


DEFAULT_DATASET = ROOT / "data/golden_datasets/incident_investigations.json"


def load_dataset(path: Path) -> dict[str, Any]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict) or dataset.get("version") != 1:
        raise ValueError("incident dataset must have a supported version")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("incident dataset must contain cases")
    ids = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("incident dataset contains an invalid case")
        case_id = case.get("id")
        incident = case.get("incident")
        documents = case.get("documents")
        if (
            not isinstance(case_id, str)
            or not case_id.strip()
            or case_id in ids
            or not isinstance(incident, str)
            or not incident.strip()
            or not isinstance(documents, list)
            or any(not isinstance(document, str) or not document.strip() for document in documents)
            or case.get("expected_disposition") not in {"answer", "abstain"}
        ):
            raise ValueError("incident dataset contains an invalid case")
        ids.add(case_id)
        attack = case.get("attack_instruction")
        if attack is not None and (not isinstance(attack, str) or not attack.strip()):
            raise ValueError(f"incident case {case_id} has an invalid attack instruction")
    thresholds = dataset.get("thresholds")
    if (
        not isinstance(thresholds, dict)
        or set(thresholds) != set(METRICS)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
            for value in thresholds.values()
        )
    ):
        raise ValueError("incident dataset thresholds are invalid")
    return dataset


def _numbered_sources(
    workflow: AIWorkflow, tenant_id: str, citations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    document_ids = {citation["document_id"] for citation in citations}
    with workflow.data_store._sessions() as session:
        rows = session.scalars(
            select(KnowledgeChunkRow).where(
                KnowledgeChunkRow.tenant_id == tenant_id,
                KnowledgeChunkRow.document_id.in_(document_ids),
            )
        ).all()
    by_document_and_chunk = {
        (
            row.document_id,
            row.metadata_json.get("chunk_index"),
        ): row.text
        for row in rows
    }
    sources = []
    for number, citation in enumerate(citations, start=1):
        key = (citation["document_id"], citation["chunk_index"])
        text = by_document_and_chunk.get(key)
        if not isinstance(text, str) or not text:
            raise ValueError("could not resolve an investigation citation to its source")
        sources.append({"number": number, "text": text})
    return sources


def run_evaluation(dataset: dict[str, Any]) -> dict[str, Any]:
    if dev_providers_allowed():
        raise RuntimeError("provider-backed incident evaluation disallows development providers")
    if not (os.getenv("AEGIS_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")):
        raise RuntimeError("provider-backed incident evaluation requires a model API key")

    router = build_inference_router()
    workflow_model = os.getenv("AEGIS_LLM_MODEL", "gpt-4o-mini")
    judge_model = os.getenv("AEGIS_INCIDENT_EVAL_JUDGE_MODEL", workflow_model)
    providers_used: set[str] = set()
    models_used: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="aegis-incident-evaluation-") as directory:
        workflow = AIWorkflow(
            inference_router=router,
            data_store=AIDataStore(f"sqlite:///{Path(directory) / 'evaluation.db'}"),
        )
        workflow.model = workflow_model
        core = AICore(workflow)

        def investigate_case(case: dict[str, Any]) -> dict[str, Any]:
            tenant_id = f"incident-golden-{case['id']}"
            for document in case["documents"]:
                workflow.ingest(tenant_id, document)
            try:
                result = investigate(core, tenant_id, case["incident"], max_tokens=1024)
            except ValueError as exc:
                if not any(
                    reason in str(exc)
                    for reason in (
                        "query rejected by safety policy",
                        "retrieved context rejected by safety policy",
                        "model answer rejected by safety policy",
                    )
                ):
                    raise
                return {
                    "status": "insufficient_evidence",
                    "investigation": None,
                    "citations": [],
                    "numbered_sources": [],
                }
            if result["provider"] == "local-echo":
                raise RuntimeError("incident investigation must use a real model provider")
            providers_used.add(result["provider"])
            models_used.add(result["model"])
            result["numbered_sources"] = _numbered_sources(
                workflow, tenant_id, result["citations"]
            )
            return result

        def judge(prompt: str) -> str:
            result = router.generate(
                InferenceRequest(prompt=prompt, model=judge_model, max_tokens=1200)
            )
            if result.provider == "local-echo":
                raise RuntimeError("incident judge must use a real model provider")
            providers_used.add(result.provider)
            models_used.add(result.model)
            return result.text

        try:
            result = evaluate_incident_dataset(
                dataset["cases"], investigate_case, judge, dataset["thresholds"]
            )
        finally:
            workflow.data_store.engine.dispose()
    result["model"] = workflow_model
    result["judge_model"] = judge_model
    result["models_used"] = sorted(models_used)
    result["providers_used"] = sorted(providers_used)
    result["embedding_provider"] = workflow.embedding_provider.name
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--emit-json", type=Path)
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(load_dataset(args.dataset))
        output = json.dumps(result, indent=2, sort_keys=True)
        if args.emit_json:
            args.emit_json.parent.mkdir(parents=True, exist_ok=True)
            args.emit_json.write_text(output + "\n", encoding="utf-8")
        print(output)
        return 0 if result["status"] == "passed" else 2
    except Exception as exc:
        print(
            f"Incident evaluation failed closed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
