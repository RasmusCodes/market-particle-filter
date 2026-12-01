"""Write docs/RESULTS.md and the results table in README.md from the result records (never by hand).

    python scripts/write_results_md.py        (after `python -m marketpf export`)
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"


def main():
    idx = json.loads((REPO / "results" / "index.json").read_text(encoding="utf-8"))
    rows, sections = [], []
    for e in idx["experiments"]:
        r = json.loads((REPO / e["result"]).read_text(encoding="utf-8"))
        q = " (quick run)" if r["config"].get("quick") else ""
        rows.append(f"| [{e['id']}](docs/RESULTS.md#{e['id'].lower()}) | {r['title']} | {r['data_class']} | {r['answer']['text']} |")
        notes = "".join(f"\n> {n}\n" for n in r.get("notes", []))
        tables = ", ".join(f"[`{Path(t).name}`](../results/experiments/{e['id']}/{t})" for t in r["tables"])
        prov = "; ".join(f"{d['dataset']} ({d['source']}, {d['license']}, {d.get('timestamp_basis', '')})" for d in r["data_provenance"]) or "simulated data only"
        sections.append(f"""## {e['id']}

**{r['title']}** · data class: `{r['data_class']}`{q}

**Question.** {r['question']}

**Method.** {r['method']}

**Expected beforehand.** {r.get('expectation', '')}

**Answer.** {r['answer']['text']}
{notes}
- Run `{r['run_id']}`, model `{r['model_version']}`, config hash `{r['config_hash']}`, {r['started_at']} to {r['finished_at']} ({r['runtime_seconds']:.0f} s)
- Data: {prov}
- Tables: {tables}
""")
    doc = ("# Results\n\nGenerated from `results/experiments/<ID>/result.json` by `scripts/write_results_md.py`; every "
           "number below is read from those files. Data classes: `synthetic` = simulated with a known answer, "
           "`historical` = real data evaluated out of sample, `backtest` = simulated trading with costs. Nothing here "
           "is live trading or a recommendation.\n\n" + "\n".join(sections))
    (REPO / "docs" / "RESULTS.md").write_text(doc, encoding="utf-8")
    table = "| | Question | Data | Answer |\n|---|---|---|---|\n" + "\n".join(rows)
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    a, b = readme.index(START) + len(START), readme.index(END)
    (REPO / "README.md").write_text(readme[:a] + "\n" + table + "\n" + readme[b:], encoding="utf-8")
    print(f"wrote docs/RESULTS.md and README results table ({len(rows)} experiments)")


if __name__ == "__main__":
    main()
