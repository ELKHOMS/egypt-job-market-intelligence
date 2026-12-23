"""Shared setup used by the API, the dashboard and the CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from .db import Job, init_db, make_engine, session_factory, session_scope
from .ingest import import_frame

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_jobs_egypt.csv"


class Store:
    """Holds the engine and session factory; loads the sample data once if
    the database is empty (so a fresh clone works immediately)."""

    def __init__(self, url: str | None = None, seed_sample: bool = True):
        self.engine: Engine = make_engine(url)
        init_db(self.engine)
        self.Session: sessionmaker = session_factory(self.engine)
        if seed_sample:
            self.ensure_sample()

    def ensure_sample(self) -> int:
        with session_scope(self.Session) as s:
            if s.scalar(select(func.count()).select_from(Job).where(Job.source == "sample")):
                return 0
            if not SAMPLE_CSV.exists():
                return 0
            return import_frame(
                s, pd.read_csv(SAMPLE_CSV), source="sample", label=SAMPLE_CSV.name, is_sample=True
            ).added

    def sources(self) -> list[str]:
        with self.Session() as s:
            return [r[0] for r in s.execute(select(Job.source).distinct())]
