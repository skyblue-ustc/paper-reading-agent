from __future__ import annotations

from typing import Any


def validate_answer_json(
    obj: Any,
    chunk_lookup: dict[str, dict],
    must_cite: bool = True,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not isinstance(obj, dict):
        return False, ["root_not_object"]

    ans = obj.get("answer")
    if not isinstance(ans, str) or not ans.strip():
        reasons.append("answer_empty_or_missing")

    cites = obj.get("citations")
    if must_cite:
        if not isinstance(cites, list) or len(cites) == 0:
            reasons.append("citations_required_non_empty")
        else:
            for i, c in enumerate(cites):
                if not isinstance(c, dict):
                    reasons.append(f"citation_{i}_not_object")
                    continue
                cid = c.get("chunk_id")
                if not cid:
                    reasons.append(f"citation_{i}_missing_chunk_id")
                elif cid not in chunk_lookup:
                    reasons.append(f"citation_{i}_unknown_chunk_id:{cid}")

    if "key_points" in obj and obj["key_points"] is not None:
        if not isinstance(obj["key_points"], list):
            reasons.append("key_points_not_list")

    if "tool_calls" in obj and obj["tool_calls"] is not None:
        if not isinstance(obj["tool_calls"], list):
            reasons.append("tool_calls_not_list")

    if "confidence" in obj and obj["confidence"] is not None:
        conf = obj["confidence"]
        if not isinstance(conf, (int, float)):
            reasons.append("confidence_not_number")

    ok = len(reasons) == 0
    return ok, reasons
