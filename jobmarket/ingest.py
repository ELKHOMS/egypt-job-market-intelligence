"""Getting job postings into the database.

Three ways in, each tagged with its ``source`` so real and sample data are
never mixed up:

* ``import_frame`` / ``import_file`` - a CSV or Excel file the user collected
  (e.g. postings copied by hand, or a published dataset such as the Wuzzuf
  jobs export on Kaggle). Column names are matched flexibly, and a separate
  skills column is read together with the description.
* ``fetch_remotive`` - the public Remotive API (remote jobs; used within its
  terms: occasional requests, attribution kept in the ``url`` field).
* the synthetic sample created by ``scripts/make_sample_data.py``.

Every posting goes through the same enrichment (role family, skills,
experience, salary, location, work mode) and is de-duplicated by
(source, external_id), or by a hash of title+company+date when the file has
no ID column.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from datetime import date

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import Company, ImportLog, Job, JobSkill, Skill
from .parsing import (
    detect_work_mode,
    experience_level,
    extract_skills,
    normalize_location,
    normalize_title,
    parse_experience,
    parse_salary,
    role_family,
    skill_category,
)

COLUMN_ALIASES = {
    "title": ["title", "job_title", "job title", "position", "role", "job"],
    "company": ["company", "company_name", "employer", "organization", "organisation"],
    "location": ["location", "city", "job_location", "area", "governorate"],
    "description": ["description", "job_description", "details", "summary"],
    "requirements": ["requirements", "job_requirements"],
    "posted_date": ["posted_date", "date", "posted", "publication_date", "date_posted", "created_at", "post_date"],
    "salary": ["salary", "salary_range", "compensation", "pay"],
    "salary_min": ["salary_min", "salary_minimum", "min_salary"],
    "salary_max": ["salary_max", "salary_maximum", "max_salary"],
    "currency": ["currency", "salary_currency"],
    "salary_period": ["payment_period", "salary_period", "pay_period"],
    "experience": [
        "experience",
        "years_of_experience",
        "experience_needed",
        "exp",
        "yearsexp",
        "years_exp",
        "experience_years",
    ],
    "skills": ["skills", "required_skills", "key_skills", "tags"],
    "work_mode": ["work_mode", "workplace", "remote", "job_type_location", "workplace_type"],
    "employment_type": ["employment_type", "job_type", "type", "contract"],
    "url": ["url", "link", "job_url", "apply_url"],
    "external_id": ["id", "job_id", "external_id"],
    "industry": ["industry", "sector", "job_industry1", "job_industry"],
}
REQUIRED = ["title"]


class ImportError_(ValueError):
    """Raised when a file can't be imported (missing title column, unreadable)."""


@dataclass
class ImportResult:
    rows_in: int
    added: int
    skipped_duplicates: int
    skipped_invalid: int
    source: str

    @property
    def summary(self) -> str:
        return (
            f"{self.rows_in} rows read: {self.added} added, {self.skipped_duplicates} duplicates skipped, "
            f"{self.skipped_invalid} invalid rows skipped."
        )


def map_columns(columns: list[str]) -> dict[str, str]:
    """Return {standard_name: column_in_file}."""

    def key(text: str) -> str:
        return "_".join(str(text).strip().lower().replace("-", " ").replace("_", " ").split())

    norm = {c: key(c) for c in columns}
    mapping = {}
    for std, aliases in COLUMN_ALIASES.items():
        keys = {key(a) for a in aliases}
        for col, n in norm.items():
            if n in keys:
                mapping[std] = col
                break
    return mapping


def read_table(raw: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    try:
        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(io.BytesIO(raw))
        if name.endswith(".json"):
            return pd.read_json(io.BytesIO(raw))
        for enc in ("utf-8-sig", "cp1256", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), encoding=enc)
            except UnicodeDecodeError:
                continue
    except Exception as exc:
        raise ImportError_(f"Could not read {filename}: {exc}") from exc
    raise ImportError_(f"Could not decode {filename}.")


def _clean(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text if text and text.lower() not in _PLACEHOLDERS else None


_PLACEHOLDERS = {"select", "n/a", "na", "none", "-", "null"}


def _amount(value) -> float | None:
    try:
        x = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return x if x > 0 else None  # 0 means "not stated" in exports like WUZZUF's


def _salary_text(record: dict) -> str | None:
    """A salary string from one 'salary' column, or from separate min/max/currency/period columns."""
    if _clean(record.get("salary")):
        return _clean(record.get("salary"))
    lo, hi = _amount(record.get("salary_min")), _amount(record.get("salary_max"))
    if lo is None and hi is None:
        return None
    rng = f"{lo:g} - {hi:g}" if lo is not None and hi is not None and hi != lo else f"{lo or hi:g}"
    cur = _clean(record.get("currency")) or ""
    per = _clean(record.get("salary_period"))
    return f"{rng} {cur}".strip() + (f" per {per}" if per else "")


def _experience_text(value) -> str | None:
    text = _clean(value)
    if text and re.fullmatch(r"[\d\s.+\-]+|\d+\s*to\s*\d+", text):  # a bare "1-3" or "5+" from a years column
        text += " years"
    return text


def enrich(record: dict) -> dict:
    """Standard fields for one posting, derived from its raw text."""
    title = _clean(record.get("title")) or ""
    desc = _clean(record.get("description")) or ""
    reqs = _clean(record.get("requirements"))
    if reqs:
        desc = f"{desc}\nRequirements: {reqs}".strip()
    listed = _clean(record.get("skills"))
    if listed:  # a separate skills column (e.g. the Wuzzuf export) counts as part of the posting's text
        desc = f"{desc}\nSkills: {listed}".strip()
    exp_text = " ".join(filter(None, [_experience_text(record.get("experience")), desc]))
    exp_min, exp_max = parse_experience(exp_text)
    sal_text = _salary_text(record)
    salary = parse_salary(sal_text) if sal_text else parse_salary(desc)
    city, gov = normalize_location(_clean(record.get("location")))
    monthly = salary.monthly_mid()
    posted = (
        pd.to_datetime(record.get("posted_date"), errors="coerce") if record.get("posted_date") is not None else None
    )
    return {
        "title": title[:250],
        "title_normalized": normalize_title(title)[:250],
        "role_family": role_family(title, desc),
        "city": city,
        "governorate": gov,
        "work_mode": detect_work_mode(
            _clean(record.get("work_mode")), _clean(record.get("location")), title, desc[:400]
        ),
        "employment_type": _clean(record.get("employment_type")),
        "experience_min": exp_min,
        "experience_max": exp_max,
        "experience_level": experience_level(exp_min, exp_max, title),
        "salary_min": salary.min,
        "salary_max": salary.max,
        "salary_currency": salary.currency,
        "salary_period": salary.period,
        "salary_monthly_egp": round(monthly, 2) if monthly is not None and salary.currency == "EGP" else None,
        "posted_date": posted.date() if posted is not None and not pd.isna(posted) else None,
        "description": desc or None,
        "url": _clean(record.get("url")),
        "skills": extract_skills(title + "\n" + desc),
    }


def _external_id(record: dict, enriched: dict) -> str:
    given = _clean(record.get("external_id"))
    if given:
        return given[:120]
    key = "|".join(
        str(x)
        for x in (
            enriched["title"],
            _clean(record.get("company")),
            enriched["posted_date"],
            (enriched["description"] or "")[:200],
        )
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


class _Cache:
    def __init__(self, session: Session):
        self.session = session
        self.skills = {s.name: s for s in session.scalars(select(Skill))}
        self.companies = {c.name: c for c in session.scalars(select(Company))}

    def skill(self, name: str) -> Skill:
        if name not in self.skills:
            s = Skill(name=name, category=skill_category(name))
            self.session.add(s)
            self.session.flush()
            self.skills[name] = s
        return self.skills[name]

    def company(self, name: str | None, industry: str | None = None) -> Company | None:
        if not name:
            return None
        name = name[:200]
        if name not in self.companies:
            c = Company(name=name, industry=industry)
            self.session.add(c)
            self.session.flush()
            self.companies[name] = c
        return self.companies[name]


def _flush_skills(session: Session, cache: "_Cache", pending: list) -> None:
    """Write a batch of new jobs, then their skill links (one flush per batch, not per job)."""
    if not pending:
        return
    session.flush()
    session.add_all(JobSkill(job_id=job.id, skill_id=cache.skill(name).id) for job, names in pending for name in names)
    pending.clear()


def import_records(
    session: Session, records: list[dict], source: str, label: str, is_sample: bool = False
) -> ImportResult:
    cache = _Cache(session)
    existing = set(session.scalars(select(Job.external_id).where(Job.source == source)))
    added = dup = invalid = 0
    pending: list[tuple[Job, list[str]]] = []
    for rec in records:
        if not _clean(rec.get("title")):
            invalid += 1
            continue
        e = enrich(rec)
        ext = _external_id(rec, e)
        if ext in existing:
            dup += 1
            continue
        existing.add(ext)
        skills = e.pop("skills")
        job = Job(
            source=source,
            is_sample=is_sample,
            external_id=ext,
            company=cache.company(_clean(rec.get("company")), _clean(rec.get("industry"))),
            **e,
        )
        session.add(job)
        pending.append((job, skills))
        added += 1
        if len(pending) >= 1000:
            _flush_skills(session, cache, pending)
    _flush_skills(session, cache, pending)
    session.add(
        ImportLog(source=source, label=label[:250], rows_in=len(records), rows_added=added, rows_skipped=dup + invalid)
    )
    session.flush()
    return ImportResult(len(records), added, dup, invalid, source)


def import_frame(
    session: Session, df: pd.DataFrame, source: str = "upload", label: str = "upload", is_sample: bool = False
) -> ImportResult:
    mapping = map_columns(list(df.columns))
    missing = [c for c in REQUIRED if c not in mapping]
    if missing:
        raise ImportError_(f"The file needs a job title column (one of: {', '.join(COLUMN_ALIASES['title'])}).")
    records = [{std: row[col] for std, col in mapping.items()} for _, row in df.iterrows()]
    return import_records(session, records, source, label, is_sample)


def import_file(session: Session, raw: bytes, filename: str, source: str = "upload") -> ImportResult:
    return import_frame(session, read_table(raw, filename), source=source, label=filename)


# ----------------------------------------------------------------- Remotive
REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
REMOTIVE_CATEGORIES = {"data": "data", "software-dev": "software-dev", "devops": "devops"}


def remotive_to_records(payload: dict, egypt_friendly_only: bool = True) -> list[dict]:
    """Convert a Remotive API response into import records.

    With ``egypt_friendly_only`` keep jobs whose candidate location allows
    Egypt (Egypt, Africa, MENA, EMEA, Middle East, Worldwide/Anywhere).
    """
    ok = ("egypt", "africa", "mena", "emea", "middle east", "worldwide", "anywhere")
    records = []
    for job in payload.get("jobs", []):
        loc = (job.get("candidate_required_location") or "").lower()
        if egypt_friendly_only and not any(k in loc for k in ok):
            continue
        records.append(
            {
                "external_id": str(job.get("id")),
                "title": job.get("title"),
                "company": job.get("company_name"),
                "location": "Remote",
                "work_mode": "remote",
                "description": _strip_html(job.get("description") or "") + " " + " ".join(job.get("tags") or []),
                "posted_date": (job.get("publication_date") or "")[:10] or None,
                "salary": job.get("salary") or None,
                "employment_type": job.get("job_type"),
                "url": job.get("url"),
            }
        )
    return records


def _strip_html(text: str) -> str:
    import re

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))


def fetch_remotive(category: str = "data", limit: int = 200, timeout: float = 30.0) -> dict:
    """Download remote jobs from Remotive's public API (needs internet)."""
    import httpx

    resp = httpx.get(REMOTIVE_URL, params={"category": category, "limit": limit}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def today() -> date:
    return date.today()
