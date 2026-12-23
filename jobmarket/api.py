"""REST API (FastAPI).

Run:  uvicorn jobmarket.api:app --reload      then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import math
from datetime import date
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from . import analytics as A
from .db import Company, Job, session_scope
from .ingest import ImportError_, import_file
from .report import build_excel, build_markdown
from .service import Store

MAX_UPLOAD = 20 * 1024 * 1024

app = FastAPI(
    title="Egypt Job Market Intelligence API",
    version="1.0.0",
    description="Job postings, skills demand, salaries and career advice. "
    "Data source is tagged on every posting: `sample` (synthetic), `upload`, `remotive`.",
)


@lru_cache(maxsize=1)
def get_store() -> Store:
    return Store()


def filters(
    source: list[str] = Query(default=[]),
    role: list[str] = Query(default=[]),
    governorate: list[str] = Query(default=[]),
    work_mode: list[str] = Query(default=[]),
    level: list[str] = Query(default=[]),
    date_from: date | None = None,
    date_to: date | None = None,
) -> A.Filters:
    return A.Filters(source, role, governorate, work_mode, level, date_from, date_to)


def _clean(records: list[dict]) -> list[dict]:
    out = []
    for r in records:
        out.append({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
    return out


def _frames(store: Store, f: A.Filters):
    with store.Session() as s:
        return A.jobs_frame(s, f), A.job_skills_frame(s, f)


@app.get("/health")
def health(store: Store = Depends(get_store)):
    with store.Session() as s:
        n = s.scalar(select(func.count()).select_from(Job))
    return {"status": "ok", "postings": n, "sources": store.sources()}


@app.get("/jobs")
def list_jobs(
    f: A.Filters = Depends(filters),
    q: str | None = None,
    page: int = Query(1, ge=1),
    size: int = Query(25, ge=1, le=200),
    store: Store = Depends(get_store),
):
    stmt = f.apply(select(Job, Company.name).outerjoin(Company, Job.company_id == Company.id))
    if q:
        stmt = stmt.where(Job.title.ilike(f"%{q}%"))
    with store.Session() as s:
        total = s.scalar(select(func.count()).select_from(stmt.subquery()))
        rows = s.execute(stmt.order_by(Job.posted_date.desc(), Job.id).offset((page - 1) * size).limit(size)).all()
        items = [
            {
                "id": j.id,
                "source": j.source,
                "is_sample": j.is_sample,
                "title": j.title,
                "role": j.role_family,
                "company": c,
                "city": j.city,
                "governorate": j.governorate,
                "work_mode": j.work_mode,
                "experience_level": j.experience_level,
                "salary_monthly_egp": j.salary_monthly_egp,
                "posted_date": j.posted_date,
                "url": j.url,
            }
            for j, c in rows
        ]
    return {"total": total, "page": page, "size": size, "items": items}


@app.get("/stats/overview")
def stats_overview(f: A.Filters = Depends(filters), store: Store = Depends(get_store)):
    jobs, js = _frames(store, f)
    ov = A.overview(jobs, js)
    return {k: (v.date().isoformat() if hasattr(v, "date") else v) for k, v in ov.items()}


@app.get("/stats/roles")
def stats_roles(f: A.Filters = Depends(filters), store: Store = Depends(get_store)):
    jobs, _ = _frames(store, f)
    return _clean(A.role_counts(jobs).to_dict("records")) if not jobs.empty else []


@app.get("/stats/skills")
def stats_skills(
    f: A.Filters = Depends(filters),
    for_role: str | None = None,
    n: int = Query(20, ge=1, le=100),
    store: Store = Depends(get_store),
):
    jobs, js = _frames(store, f)
    return _clean(A.top_skills(js, len(jobs), role=for_role, n=n).to_dict("records"))


@app.get("/stats/salaries")
def stats_salaries(
    by: str = Query("role_family", pattern="^(role_family|experience_level|governorate|work_mode)$"),
    f: A.Filters = Depends(filters),
    store: Store = Depends(get_store),
):
    jobs, _ = _frames(store, f)
    return _clean(A.salary_by(jobs, by).to_dict("records")) if not jobs.empty else []


@app.get("/stats/trends")
def stats_trends(f: A.Filters = Depends(filters), store: Store = Depends(get_store)):
    jobs, js = _frames(store, f)
    monthly = A.monthly_postings(jobs)
    monthly["month"] = monthly["month"].astype(str)
    return {
        "monthly_postings": _clean(monthly.to_dict("records")),
        "rising_skills": _clean(A.rising_skills(js, jobs).head(15).to_dict("records")),
    }


class AdviceRequest(BaseModel):
    skills: list[str] = Field(..., min_length=1, examples=[["Python", "SQL", "Excel"]])
    target_role: str = Field(..., examples=["Data Analyst"])


@app.post("/recommend")
def recommend(req: AdviceRequest, f: A.Filters = Depends(filters), store: Store = Depends(get_store)):
    jobs, js = _frames(store, f)
    if not (jobs["role_family"] == req.target_role).any():
        raise HTTPException(404, f"No postings for role '{req.target_role}' in the selected data.")
    adv = A.career_advice(js, jobs, req.skills, req.target_role)
    return {
        "role": adv.role,
        "postings": adv.postings,
        "match_score": round(adv.match_score, 3),
        "missing_skills": _clean(adv.missing[["skill", "share"]].to_dict("records")),
        "skills_you_have": _clean(adv.have[["skill", "share"]].to_dict("records")),
        "best_matching_roles": _clean(adv.roles_ranked.head(5).to_dict("records")),
        "advice": adv.text,
    }


@app.post("/import")
async def import_upload(file: UploadFile = File(...), store: Store = Depends(get_store)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "File is larger than 20 MB.")
    try:
        with session_scope(store.Session) as s:
            res = import_file(s, raw, file.filename or "upload.csv")
    except ImportError_ as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "rows_in": res.rows_in,
        "added": res.added,
        "duplicates": res.skipped_duplicates,
        "invalid": res.skipped_invalid,
        "summary": res.summary,
    }


@app.get("/report.xlsx")
def report_xlsx(f: A.Filters = Depends(filters), store: Store = Depends(get_store)):
    jobs, js = _frames(store, f)
    return Response(
        build_excel(jobs, js),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=egypt_job_market_report.xlsx"},
    )


@app.get("/report.md", response_class=PlainTextResponse)
def report_md(f: A.Filters = Depends(filters), store: Store = Depends(get_store)):
    jobs, js = _frames(store, f)
    return build_markdown(jobs, js)
