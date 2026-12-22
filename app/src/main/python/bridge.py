import json
import vignette_core as core


def scan_image(path: str) -> str:
    _, rows = core.scan(path)
    summary = core.summarize(rows)

    clean_rows = []
    for r in rows:
        clean_rows.append({
            "name": r.get("name", "?"),
            "dose": r.get("dose", ""),
            "ppa": r.get("ppa"),
            "ok": bool(r.get("ok")),
            "box": [int(v) for v in r.get("box", (0, 0, 0, 0))],
        })

    clean_summary = []
    for g in summary:
        ppas = [
            {"ppa": p, "qty": q}
            for p, q in sorted(g["ppas"].items(), key=lambda kv: (kv[0] is None, kv[0] or 0))
        ]
        clean_summary.append({
            "name": g["name"],
            "dose": g["dose"],
            "qty": g["qty"],
            "ppas": ppas,
            "warning": bool(g["warning"]),
        })

    return json.dumps({
        "count": len(clean_rows),
        "rows": clean_rows,
        "summary": clean_summary,
    }, ensure_ascii=False)
