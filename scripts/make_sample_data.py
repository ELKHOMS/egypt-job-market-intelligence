"""Generate data/sample_jobs_egypt.csv: a SYNTHETIC set of tech job postings.

This is NOT real market data. It exists so the platform can be run and
tested without scraping any website. The generator writes postings as raw
text (title, location, salary text, experience text, description) so the
real parsing pipeline has to extract the skills, roles, salaries and
locations itself. Proportions were chosen to look plausible, not measured.

Run:  python scripts/make_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "sample_jobs_egypt.csv"
RNG = np.random.default_rng(7)

ROLES = {  # weight, title variants, skill probabilities, salary range (EGP / month, mid-level)
    "Data Analyst": (
        16,
        ["Data Analyst", "Business Data Analyst", "Reporting Analyst", "Sales Data Analyst", "Data Analyst (Power BI)"],
        {
            "SQL": 0.85,
            "Excel": 0.8,
            "Power BI": 0.65,
            "Python": 0.5,
            "Tableau": 0.25,
            "Statistics": 0.4,
            "Data Visualization": 0.45,
            "Communication": 0.5,
            "English": 0.45,
            "Data Cleaning": 0.3,
            "Pandas": 0.2,
            "Business Analysis": 0.25,
            "Looker": 0.05,
            "R": 0.1,
        },
        (14000, 30000),
    ),
    "BI Developer": (
        7,
        ["BI Developer", "Power BI Developer", "Business Intelligence Developer", "BI Engineer"],
        {
            "Power BI": 0.9,
            "SQL": 0.9,
            "Data Warehousing": 0.6,
            "SSIS": 0.35,
            "ETL": 0.5,
            "Excel": 0.4,
            "Tableau": 0.2,
            "SQL Server": 0.5,
            "Azure": 0.25,
            "Data Visualization": 0.5,
            "Python": 0.2,
        },
        (18000, 38000),
    ),
    "Data Scientist": (
        6,
        ["Data Scientist", "Machine Learning Scientist", "Data Scientist - NLP"],
        {
            "Python": 0.95,
            "Machine Learning": 0.9,
            "SQL": 0.7,
            "Statistics": 0.7,
            "Pandas": 0.6,
            "Scikit-learn": 0.55,
            "Deep Learning": 0.4,
            "TensorFlow": 0.3,
            "PyTorch": 0.35,
            "NLP": 0.3,
            "Spark": 0.2,
            "AWS": 0.2,
            "Git": 0.3,
            "LLMs": 0.15,
        },
        (25000, 55000),
    ),
    "Data Engineer": (
        6,
        ["Data Engineer", "Big Data Engineer", "ETL Developer", "Analytics Engineer"],
        {
            "SQL": 0.9,
            "Python": 0.85,
            "ETL": 0.7,
            "Spark": 0.6,
            "Airflow": 0.5,
            "Data Warehousing": 0.55,
            "AWS": 0.4,
            "Azure": 0.35,
            "Kafka": 0.3,
            "dbt": 0.2,
            "Docker": 0.35,
            "PostgreSQL": 0.3,
            "GCP": 0.2,
            "Linux": 0.3,
        },
        (25000, 55000),
    ),
    "AI Engineer": (
        5,
        [
            "AI Engineer",
            "Machine Learning Engineer",
            "LLM Engineer",
            "Computer Vision Engineer",
            "Generative AI Engineer",
        ],
        {
            "Python": 0.95,
            "Machine Learning": 0.8,
            "Deep Learning": 0.7,
            "PyTorch": 0.6,
            "TensorFlow": 0.35,
            "LLMs": 0.35,
            "SQL": 0.35,
            "NLP": 0.4,
            "Computer Vision": 0.3,
            "Docker": 0.45,
            "MLOps": 0.35,
            "FastAPI": 0.3,
            "AWS": 0.3,
            "Git": 0.4,
        },
        (30000, 65000),
    ),
    "Backend Developer": (
        14,
        [
            ".NET Developer",
            "Backend Developer",
            "Python Developer",
            "Java Developer",
            "Node.js Developer",
            "PHP Laravel Developer",
        ],
        {
            "SQL": 0.7,
            "REST APIs": 0.75,
            "Git": 0.6,
            "Docker": 0.35,
            "Microservices": 0.3,
            "PostgreSQL": 0.3,
            "SQL Server": 0.3,
            "MySQL": 0.3,
            "Redis": 0.2,
            "Agile": 0.4,
            "System Design": 0.4,
            "Testing": 0.3,
        },
        (18000, 45000),
    ),
    "Frontend Developer": (
        9,
        ["Frontend Developer", "React Developer", "Angular Developer", "Front-End Engineer"],
        {
            "JavaScript": 0.9,
            "TypeScript": 0.6,
            "HTML/CSS": 0.85,
            "React": 0.55,
            "Angular": 0.4,
            "Git": 0.6,
            "REST APIs": 0.5,
            "Agile": 0.3,
            "Testing": 0.25,
        },
        (15000, 40000),
    ),
    "Full-Stack Developer": (
        7,
        ["Full-Stack Developer", "Full Stack Engineer", "MERN Stack Developer"],
        {
            "JavaScript": 0.85,
            "React": 0.55,
            "Node.js": 0.6,
            "SQL": 0.5,
            "MongoDB": 0.35,
            "HTML/CSS": 0.7,
            "Git": 0.6,
            "Docker": 0.3,
            "TypeScript": 0.4,
            "REST APIs": 0.6,
        },
        (18000, 45000),
    ),
    "Software Engineer": (
        10,
        ["Software Engineer", "Software Developer", "Software Development Engineer"],
        {
            "Java": 0.35,
            "C#": 0.3,
            "Python": 0.4,
            "C++": 0.2,
            "SQL": 0.5,
            "Git": 0.6,
            "System Design": 0.5,
            "Agile": 0.45,
            "Testing": 0.35,
            "Docker": 0.3,
            "Linux": 0.3,
            "Problem Solving": 0.5,
            "English": 0.4,
        },
        (20000, 50000),
    ),
    "Mobile Developer": (
        6,
        ["Flutter Developer", "Android Developer", "iOS Developer", "Mobile Developer"],
        {"Flutter": 0.5, "Dart": 0.45, "Kotlin": 0.3, "Swift": 0.2, "REST APIs": 0.6, "Git": 0.55, "Agile": 0.3},
        (16000, 40000),
    ),
    "DevOps Engineer": (
        5,
        ["DevOps Engineer", "Cloud Engineer", "Site Reliability Engineer"],
        {
            "Docker": 0.85,
            "Kubernetes": 0.7,
            "AWS": 0.6,
            "Azure": 0.35,
            "CI/CD": 0.8,
            "Linux": 0.8,
            "Git": 0.6,
            "Python": 0.35,
            "GCP": 0.2,
        },
        (25000, 55000),
    ),
    "QA Engineer": (
        5,
        ["QA Engineer", "Software Tester", "Test Automation Engineer"],
        {"Testing": 0.95, "SQL": 0.4, "Agile": 0.5, "Git": 0.3, "Python": 0.25, "Java": 0.2, "REST APIs": 0.35},
        (12000, 30000),
    ),
    "Business Analyst": (
        4,
        ["Business Analyst", "IT Business Analyst"],
        {
            "Business Analysis": 0.9,
            "SQL": 0.45,
            "Excel": 0.6,
            "Agile": 0.5,
            "Communication": 0.7,
            "English": 0.6,
            "Power BI": 0.25,
        },
        (15000, 35000),
    ),
}
# Skills whose demand grows over the two years (share multiplier at the end vs the start)
TRENDING = {
    "LLMs": 1.8,
    "dbt": 2.0,
    "Power BI": 1.3,
    "MLOps": 1.6,
    "Azure": 1.3,
    "Docker": 1.2,
    "SSIS": 0.6,
    "PHP": 0.8,
}
SKILL_ALIASES_IN_TEXT = {
    "Power BI": ["Power BI", "PowerBI", "Power BI (DAX)"],
    "SQL": ["SQL", "T-SQL", "SQL queries"],
    "Excel": ["Excel", "Advanced Excel", "MS Excel"],
    "LLMs": ["LLMs", "Generative AI", "RAG"],
    "Machine Learning": ["machine learning", "ML"],
    "Docker": ["Docker"],
    "Git": ["Git", "GitHub"],
}
LOCATIONS = [
    ("New Cairo, Cairo", 0.2),
    ("Nasr City, Cairo", 0.1),
    ("Maadi, Cairo", 0.08),
    ("Heliopolis, Cairo", 0.05),
    ("Smart Village, Giza", 0.1),
    ("6th of October, Giza", 0.07),
    ("Sheikh Zayed, Giza", 0.07),
    ("Dokki, Giza", 0.04),
    ("Alexandria", 0.12),
    ("Mansoura", 0.04),
    ("Tanta", 0.02),
    ("Assiut", 0.02),
    ("New Administrative Capital", 0.03),
    ("Cairo, Egypt", 0.06),
]
COMPANIES = [
    "Nile Analytics",
    "Delta Fintech",
    "Pyramid Software",
    "Lotus Telecom",
    "Sphinx Retail Group",
    "Cairo Cloud Labs",
    "Alex Logistics",
    "Horus Health Tech",
    "Giza Payments",
    "Red Sea Travel Tech",
    "Nubia AI",
    "Memphis Insurance",
    "Karnak E-commerce",
    "Sinai Energy",
    "Tahrir Media",
    "Zamalek Bank (sample)",
    "Fustat Solutions",
    "Luxor Games",
    "Aswan Agritech",
    "Suez Manufacturing",
    "Rosetta EdTech",
    "Dahab Consulting",
    "Siwa Mobility",
    "Abydos Data",
    "Edfu Systems",
    "Philae Partners",
    "Qena Foods",
    "Mokattam Motors",
]
LEVELS = [
    ("Internship / Entry", 0, 0, 0.5),
    ("Junior", 1, 2, 0.75),
    ("Mid", 3, 4, 1.0),
    ("Senior", 5, 7, 1.45),
    ("Lead", 8, 10, 1.9),
]


def experience_text(lo: int, hi: int) -> str:
    if lo == 0:
        return RNG.choice(
            ["Fresh graduates are welcome", "0-1 years of experience", "Internship, no experience needed"]
        )
    form = RNG.integers(4)
    return [
        f"{lo}-{hi} years of experience",
        f"{lo}+ years",
        f"At least {lo} years of experience",
        f"Minimum of {lo} years experience",
    ][form]


def make(n: int = 2600) -> pd.DataFrame:
    names = list(ROLES)
    weights = np.array([ROLES[r][0] for r in names], dtype=float)
    weights /= weights.sum()
    start = pd.Timestamp("2024-01-01")
    rows = []
    for i in range(n):
        role = RNG.choice(names, p=weights)
        _, titles, skills, (s_lo, s_hi) = ROLES[role]
        posted = start + pd.Timedelta(days=int(RNG.integers(0, 731)))
        progress = (posted - start).days / 730
        lvl_name, e_lo, e_hi, mult = LEVELS[RNG.choice(len(LEVELS), p=[0.1, 0.3, 0.32, 0.2, 0.08])]
        prefix = {
            "Internship / Entry": RNG.choice(["Junior", "Intern", "Graduate"]),
            "Junior": "Junior",
            "Mid": "",
            "Senior": "Senior",
            "Lead": "Lead",
        }[lvl_name]
        title = (prefix + " " + RNG.choice(titles)).strip()
        chosen = []
        for skill, p in skills.items():
            if skill in TRENDING:
                p = min(0.97, p * (1 + (TRENDING[skill] - 1) * progress))
            if RNG.random() < p:
                chosen.append(skill)
        if (
            "LLMs" not in skills
            and role in ("Data Scientist", "Data Analyst", "Software Engineer")
            and RNG.random() < 0.12 * progress
        ):
            chosen.append("LLMs")
        mentions = [RNG.choice(SKILL_ALIASES_IN_TEXT.get(s, [s])) for s in chosen]
        mode = RNG.choice(
            ["On-site", "Hybrid", "Remote"], p=[0.55, 0.33, 0.12] if progress < 0.5 else [0.48, 0.38, 0.14]
        )
        loc = LOCATIONS[
            RNG.choice(len(LOCATIONS), p=np.array([p for _, p in LOCATIONS]) / sum(p for _, p in LOCATIONS))
        ][0]
        lo_years, hi_years = e_lo, e_hi if e_hi > e_lo else e_lo + 1
        desc = (
            f"We are hiring a {title} to join our team in {loc.split(',')[0]}. "
            f"Requirements: {experience_text(lo_years, hi_years)}. "
            f"Must have: {', '.join(mentions[: max(2, len(mentions) // 2)])}. "
            + (f"Nice to have: {', '.join(mentions[len(mentions) // 2 :])}. " if len(mentions) > 3 else "")
            + {
                "On-site": "Work from our office, Sunday to Thursday.",
                "Hybrid": "Hybrid: 3 days from office.",
                "Remote": "Fully remote within Egypt.",
            }[mode]
        )
        salary = ""
        if RNG.random() < 0.32:  # most postings in Egypt hide the salary
            mid = RNG.uniform(s_lo, s_hi) * mult * (1 + 0.15 * progress)  # nominal growth
            lo_s = round(mid * 0.85, -3)
            hi_s = round(mid * 1.15, -3)
            salary = RNG.choice(
                [
                    f"{lo_s:,.0f} - {hi_s:,.0f} EGP / month",
                    f"EGP {lo_s / 1000:.0f}k-{hi_s / 1000:.0f}k",
                    f"{lo_s * 12:,.0f} - {hi_s * 12:,.0f} EGP per year",
                ]
            )
        elif RNG.random() < 0.5:
            salary = "Confidential"
        rows.append(
            {
                "job_id": f"S{i:05d}",
                "title": title,
                "company": RNG.choice(COMPANIES),
                "location": loc,
                "posted_date": posted.date().isoformat(),
                "salary": salary,
                "work_mode": mode,
                "employment_type": RNG.choice(
                    ["Full Time", "Full Time", "Full Time", "Part Time", "Internship"]
                    if lvl_name == "Internship / Entry"
                    else ["Full Time"]
                ),
                "description": desc,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    df = make()
    df.to_csv(OUT, index=False)
    print(f"{len(df):,} synthetic postings written to {OUT}")
