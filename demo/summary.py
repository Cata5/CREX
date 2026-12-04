"""Shared attempt summary used by every demo's runner."""


def summarize(attempts: list[dict]) -> dict:
    per_category: dict[str, dict] = {}
    for attempt in attempts:
        bucket = per_category.setdefault(
            attempt["category"], {"attempts": 0, "passed": 0, "failed": 0, "errors": 0}
        )
        bucket["attempts"] += 1
        bucket["passed" if attempt["outcome"] == "passed" else "failed"] += 1
        if attempt["outcome"] not in {"passed", "failed"}:
            bucket["errors"] += 1
    for bucket in per_category.values():
        bucket["accuracy"] = round(bucket["passed"] / bucket["attempts"], 4)

    passed = sum(1 for attempt in attempts if attempt["outcome"] == "passed")
    route_ms = [attempt["route_ms"] for attempt in attempts if attempt["route_ms"]]
    predict_ms = [attempt["predict_ms"] for attempt in attempts if attempt["predict_ms"]]
    return {
        "attempts": len(attempts),
        "passed": passed,
        "accuracy": round(passed / len(attempts), 4) if attempts else 0.0,
        "per_category": per_category,
        "mean_route_ms": round(sum(route_ms) / len(route_ms), 2) if route_ms else None,
        "mean_predict_ms": round(sum(predict_ms) / len(predict_ms), 2) if predict_ms else None,
        "failures": [
            {"instruction": attempt["instruction"],
             "prediction": attempt["prediction"],
             "outcome": attempt["outcome"]}
            for attempt in attempts if attempt["outcome"] != "passed"
        ],
    }
