import pytest

from jobmarket.parsing import (
    detect_work_mode,
    experience_level,
    extract_skills,
    normalize_location,
    normalize_title,
    parse_experience,
    parse_salary,
    role_family,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Python, SQL (PostgreSQL), Power BI with DAX and Tableau",
            {"Python", "SQL", "PostgreSQL", "Power BI", "Tableau"},
        ),
        ("Java and Spring Boot", {"Java", "Spring Boot"}),
        ("JavaScript and React", {"JavaScript", "React"}),
        ("C#, .NET Core and CI/CD with Jenkins", {"C#", ".NET", "CI/CD"}),
        ("scikit-learn, pandas and LLM / RAG pipelines", {"Scikit-learn", "Pandas", "LLMs"}),
        ("Knowledge of R and statistics", {"R", "Statistics"}),
    ],
)
def test_extract_skills(text, expected):
    assert expected <= set(extract_skills(text))


@pytest.mark.parametrize(
    "text,absent",
    [
        ("Java developer", "JavaScript"),
        ("You will go to the client office", "Go"),
        ("our team works remotely", "R"),
        ("great problem solving", "Excel"),
    ],
)
def test_no_false_skills(text, absent):
    assert absent not in extract_skills(text)


@pytest.mark.parametrize(
    "title,family",
    [
        ("Sr. Data Analyst (Power BI) - Cairo", "Data Analyst"),
        ("Business Analyst", "Business Analyst"),
        ("Power BI Developer", "BI Developer"),
        ("Machine Learning Engineer", "AI Engineer"),
        ("Machine Learning Scientist", "Data Scientist"),
        ("Analytics Engineer", "Data Engineer"),
        ("Junior .NET Developer", "Backend Developer"),
        ("Flutter Developer", "Mobile Developer"),
        ("Test Automation Engineer", "QA Engineer"),
        ("Full Stack Engineer", "Full-Stack Developer"),
        ("Software Engineer", "Software Engineer"),
        ("Accountant", "Other"),
    ],
)
def test_role_family(title, family):
    assert role_family(title) == family


def test_normalize_title_drops_seniority_and_location():
    assert normalize_title("Sr. Data Analyst - Cairo") == "Data Analyst"
    assert normalize_title("Junior Python Developer") == "Python Developer"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("3-5 years of experience", (3, 5)),
        ("2+ years", (2, None)),
        ("At least 4 years", (4, None)),
        ("Minimum of 7 years experience", (7, None)),
        ("1 to 3 yrs", (1, 3)),
        ("Fresh graduates are welcome", (0, 1)),
        ("No requirements listed", (None, None)),
    ],
)
def test_parse_experience(text, expected):
    assert parse_experience(text) == expected


def test_experience_level():
    assert experience_level(0, 1) == "Internship / Entry"
    assert experience_level(3, 5) == "Mid"
    assert experience_level(5, None) == "Senior"
    assert experience_level(None, None, "Senior Data Analyst") == "Senior"
    assert experience_level(None, None, "Data Analyst") == "Not specified"


@pytest.mark.parametrize(
    "text,lo,hi,cur,monthly",
    [
        ("15,000 - 25,000 EGP / month", 15000, 25000, "EGP", 20000),
        ("EGP 20k-30k", 20000, 30000, "EGP", 25000),
        ("120,000 - 180,000 EGP per year", 120000, 180000, "EGP", 12500),
        ("$3,000 - $4,500 per month", 3000, 4500, "USD", 3750),
    ],
)
def test_parse_salary(text, lo, hi, cur, monthly):
    s = parse_salary(text)
    assert (s.min, s.max, s.currency) == (lo, hi, cur)
    assert s.monthly_mid() == pytest.approx(monthly)


@pytest.mark.parametrize("text", ["Confidential", "Competitive package", "3-5 years", "", None])
def test_no_salary(text):
    assert parse_salary(text).min is None


@pytest.mark.parametrize(
    "text,gov",
    [
        ("New Cairo, Cairo", "Cairo"),
        ("Smart Village", "Giza"),
        ("6th of October, Giza", "Giza"),
        ("Alexandria", "Alexandria"),
        ("القاهرة", "Cairo"),
        ("Mansoura", "Dakahlia"),
        ("Dubai", None),
    ],
)
def test_locations(text, gov):
    assert normalize_location(text)[1] == gov


def test_work_mode():
    assert detect_work_mode("Hybrid: 3 days from office") == "Hybrid"
    assert detect_work_mode("Fully remote within Egypt") == "Remote"
    assert detect_work_mode("Work onsite in Giza") == "On-site"
    assert detect_work_mode("Great team") == "Not specified"
