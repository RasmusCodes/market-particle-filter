"""Command line: ``python -m marketpf <command>``.

    fetch <stage>...        data pipeline stages: universe wrds alfred wiki french build sec sec_quality price_check
                            (or 'all'; sec needs SEC_USER_AGENT)
    experiment <id>...      run research experiments (E1..E9 or 'all'); results -> results/experiments/<id>/
    export                  standardized JSON/CSV + web bundle (web/data/) + rts/qros integration files
    serve [--port 8822]     FastAPI service over the stored results (optional dependency)
    selftest                quick correctness checks of the engine against exact answers
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="marketpf", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("stages", nargs="+")
    e = sub.add_parser("experiment"); e.add_argument("ids", nargs="+"); e.add_argument("--quick", action="store_true")
    sub.add_parser("export")
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8822); s.add_argument("--host", default="127.0.0.1")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)

    if a.cmd == "fetch":
        from marketpf.data.pipeline import STAGES
        stages = list(STAGES) if a.stages == ["all"] else a.stages
        for st in stages:
            if st not in STAGES:
                ap.error(f"unknown stage {st!r}; choose from {list(STAGES)}")
            print(f"== {st}")
            STAGES[st]()
        return 0
    if a.cmd == "experiment":
        from marketpf.experiments import run_experiments
        return run_experiments(a.ids, quick=a.quick)
    if a.cmd == "export":
        from marketpf.export.bundle import export_all
        export_all()
        return 0
    if a.cmd == "serve":
        import uvicorn
        from marketpf.api.server import app
        uvicorn.run(app, host=a.host, port=a.port)
        return 0
    if a.cmd == "selftest":
        from marketpf.selftest import run
        return run()
    return 1


if __name__ == "__main__":
    sys.exit(main())
