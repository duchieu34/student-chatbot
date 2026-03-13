"""
scripts/evaluate.py

Simple offline evaluation with predefined Vietnamese Q&A pairs.

For each question the script:
  1. Calls the full RAG pipeline (retrieve + generate)
  2. Checks whether expected keywords appear in the answer
  3. Prints a pass/fail summary

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --output results/eval_$(date +%F).json
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.WARNING)  # suppress RAG INFO noise

from app.services.chat_service import chat  # noqa: E402 (after sys.path fix)

# ---------------------------------------------------------------------------
# Evaluation set  (question + expected keywords in answer)
# ---------------------------------------------------------------------------
EVAL_SET = [
    {
        "id": "Q1",
        "question": "Điều kiện để bị cảnh báo học vụ là gì?",
        "expected_keywords": ["cảnh báo", "điểm", "học kỳ"],
        "note": "Should match academic_regulations or gpa_rules",
    },
    {
        "id": "Q2",
        "question": "Học phí phải đóng trước ngày mấy?",
        "expected_keywords": ["học phí", "hạn", "ngày"],
        "note": "Should match tuition_policy",
    },
    {
        "id": "Q3",
        "question": "Làm thế nào để xin bảng điểm chính thức?",
        "expected_keywords": ["bảng điểm", "phòng", "đào tạo"],
        "note": "Should match administrative_guide",
    },
    {
        "id": "Q4",
        "question": "Sinh viên được phép nghỉ tối đa bao nhiêu buổi học?",
        "expected_keywords": ["nghỉ", "buổi"],
        "note": "Should match academic_regulations",
    },
    {
        "id": "Q5",
        "question": "Học bổng khuyến khích học tập được xét dựa trên tiêu chí nào?",
        "expected_keywords": ["học bổng", "điểm"],
        "note": "Should match tuition_policy or faq",
    },
    {
        "id": "Q6",
        "question": "Điểm GPA được tính như thế nào?",
        "expected_keywords": ["gpa", "điểm", "tín chỉ"],
        "note": "Should match gpa_rules",
    },
    {
        "id": "Q7",
        "question": "Chương trình trao đổi sinh viên với NASA là gì?",
        "expected_keywords": [],  # Out-of-domain → expected fallback
        "note": "Out-of-domain: fallback_used should be True",
    },
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_evaluation(output_path: str = None):
    results = []
    passed = 0

    print("\n" + "=" * 65)
    print("  EVALUATION RESULTS")
    print("=" * 65)

    for pair in EVAL_SET:
        qid = pair["id"]
        question = pair["question"]
        expected = pair["expected_keywords"]

        response = chat(question)
        answer_lower = response.answer.lower()

        # Keyword matching (case-insensitive)
        if expected:
            matched = [kw for kw in expected if kw.lower() in answer_lower]
            keyword_ratio = len(matched) / len(expected)
            passed_check = keyword_ratio >= 0.5
        else:
            # Out-of-domain: pass if the chatbot uses a fallback
            keyword_ratio = None
            passed_check = response.fallback_used

        if passed_check:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"

        top_score = response.scores[0] if response.scores else 0.0
        print(f"\n  [{status}] {qid}: {question}")
        print(f"         fallback={response.fallback_used}  top_score={top_score:.3f}")
        if keyword_ratio is not None:
            print(f"         keyword_match={keyword_ratio:.0%}  matched={matched}")
        print(f"         answer: {response.answer[:120]}…")

        results.append({
            "id": qid,
            "question": question,
            "answer": response.answer,
            "top_score": top_score,
            "fallback_used": response.fallback_used,
            "keyword_ratio": keyword_ratio,
            "pass": passed_check,
            "note": pair.get("note", ""),
        })

    print("\n" + "=" * 65)
    print(f"  SUMMARY: {passed}/{len(EVAL_SET)} passed")
    print("=" * 65 + "\n")

    # Persist results
    out = Path(output_path) if output_path else Path(__file__).parent / "eval_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  Detailed results → {out}\n")

    return passed, len(EVAL_SET)


def main():
    parser = argparse.ArgumentParser(description="Run offline evaluation.")
    parser.add_argument("--output", default=None, help="Path to save JSON results.")
    args = parser.parse_args()
    run_evaluation(args.output)


if __name__ == "__main__":
    main()
