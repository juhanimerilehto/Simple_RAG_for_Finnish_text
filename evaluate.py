"""Check both rankings against independently located Finnish text and pages."""

import json
import time
from studio import execute, DATA


def validate():
    rubric = json.loads((DATA / "reference.json").read_text(encoding="utf-8-sig"))
    report = {}
    for semantic in [False, True]:
        start = time.perf_counter()
        rows = []
        for item in rubric:
            result = execute(dict(question=item["question"], semantic=semantic))
            for doc in result["answers"]:
                key = doc["id"]
                on_page = (
                    bool(doc["page"])
                    and execute(
                        dict(op="page", id=key, page=doc["page"], quote=doc["quote"])
                    )["matched"]
                )
                rows.append(
                    dict(
                        id=item["id"],
                        edition=key,
                        page=doc["page"],
                        section=doc["section"],
                        method=doc["method"],
                        page_hit=doc["page"] == item[key + "_page"],
                        section_hit=doc["section"] == item[key + "_section"],
                        quote_hit=item[key + "_excerpt"] in doc["quote"],
                        highlight=on_page,
                    )
                )
        hits = sum(
            all(r[k] for k in ("page_hit", "section_hit", "quote_hit", "highlight"))
            for r in rows
        )
        report["lsa_requested" if semantic else "lexical"] = dict(
            verified=hits,
            total=len(rows),
            seconds=round(time.perf_counter() - start, 3),
            results=rows,
        )
    comparison = execute(dict(op="compare"))
    found = {
        row["id"]: any(
            change["kind"] == "changed"
            and row["old_excerpt"] in change["old"]["quote"]
            and row["new_excerpt"] in change["new"]["quote"]
            for change in comparison["changes"]
        )
        for row in rubric
    }
    report["comparison"] = {"counts": comparison["counts"], "matched_pairs": found}
    return report


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
