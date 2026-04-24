from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class Verdict:
    decision: str
    reasons: List[str]


def first_face_gender(face_response: Dict[str, Any]) -> str:
    details = face_response.get("FaceDetails", [])
    if not details:
        return "unknown"
    gender = details[0].get("Gender", {})
    return f"{gender.get('Value', 'unknown')} ({gender.get('Confidence', 0):.2f}%)"


def score_from_compare(compare_response: Dict[str, Any]) -> float:
    matches = compare_response.get("FaceMatches", [])
    if not matches:
        return 0.0
    return float(matches[0].get("Similarity", 0.0))


def rule_based_verdict(similarity: float, threshold: float) -> Verdict:
    reasons: List[str] = []
    if similarity >= threshold:
        reasons.append(f"Similarity {similarity:.2f}% >= threshold {threshold:.2f}%")
        decision = "PASS"
    elif similarity >= max(0, threshold - 10):
        reasons.append(f"Similarity {similarity:.2f}% is borderline")
        decision = "REVIEW"
    else:
        reasons.append(f"Similarity {similarity:.2f}% < threshold {threshold:.2f}%")
        decision = "FAIL"

    return Verdict(decision=decision, reasons=reasons)
