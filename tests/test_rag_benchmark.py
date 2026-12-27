"""Automated 24-question Grounded RAG Policy Assistant benchmark."""

from __future__ import annotations

import pytest

from scripts.run_pipeline import RAG_BENCHMARK_CASES
from src.rag import GroundedPolicyRAG


def test_rag_benchmark_at_least_20_questions_and_80_pct_accuracy() -> None:
    assert len(RAG_BENCHMARK_CASES) >= 20
    rag = GroundedPolicyRAG()

    passed = 0
    failures: list[str] = []
    for case in RAG_BENCHMARK_CASES:
        res = rag.ask(str(case["q"]))
        status_ok = res["status"] == case["expected_status"]
        if case["expected_doc"] is not None:
            cited = [s["doc_id"] for s in res["sources"]]
            citation_ok = str(case["expected_doc"]) in cited
        else:
            citation_ok = len(res["sources"]) == 0

        if status_ok and citation_ok:
            passed += 1
        else:
            failures.append(
                f"Q={case['q']!r} | exp={case['expected_status']}/{case['expected_doc']} "
                f"| got={res['status']}/{[s['doc_id'] for s in res['sources'][:2]]} conf={res['confidence']}"
            )

    accuracy = passed / len(RAG_BENCHMARK_CASES)
    assert accuracy >= 0.80, f"RAG accuracy {accuracy:.1%} < 80%. Failures:\n" + "\n".join(failures)
