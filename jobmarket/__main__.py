"""Command line.

python -m jobmarket import my_postings.csv      # add a CSV/Excel file
python -m jobmarket remotive --category data     # fetch remote jobs (needs internet)
python -m jobmarket report --out report.md       # market report (Markdown or .xlsx)
python -m jobmarket stats                        # quick summary in the terminal
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import analytics as A
from .db import session_scope
from .ingest import ImportError_, fetch_remotive, import_file, import_records, remotive_to_records
from .report import build_excel, build_markdown
from .service import Store


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jobmarket")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import")
    i.add_argument("file")
    r = sub.add_parser("remotive")
    r.add_argument("--category", default="data")
    rep = sub.add_parser("report")
    rep.add_argument("--out", default="report.md")
    rep.add_argument("--no-sample", action="store_true", help="exclude the synthetic sample")
    sub.add_parser("stats")
    args = ap.parse_args(argv)
    store = Store()

    if args.cmd == "import":
        try:
            with session_scope(store.Session) as s:
                print(import_file(s, Path(args.file).read_bytes(), Path(args.file).name).summary)
        except (ImportError_, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    elif args.cmd == "remotive":
        with session_scope(store.Session) as s:
            print(
                import_records(
                    s, remotive_to_records(fetch_remotive(args.category)), "remotive", f"remotive:{args.category}"
                ).summary
            )
    else:
        f = (
            A.Filters(sources=[x for x in store.sources() if x != "sample"])
            if getattr(args, "no_sample", False)
            else A.Filters()
        )
        with store.Session() as s:
            jobs, js = A.jobs_frame(s, f), A.job_skills_frame(s, f)
        if args.cmd == "stats":
            ov = A.overview(jobs, js)
            print(f"{ov.get('postings', 0):,} postings, sources: {', '.join(store.sources())}")
            if ov.get("postings"):
                print(A.role_counts(jobs).head(10).to_string(index=False))
                print(A.top_skills(js, len(jobs), n=10)[["skill", "share"]].to_string(index=False))
        elif args.out.endswith(".xlsx"):
            Path(args.out).write_bytes(build_excel(jobs, js))
            print(f"Report written to {args.out}")
        else:
            Path(args.out).write_text(build_markdown(jobs, js), encoding="utf-8")
            print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
