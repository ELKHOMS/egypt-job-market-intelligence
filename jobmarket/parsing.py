"""Turning free-text job postings into structured fields.

Every function here is pure (text in, value out) so it is easy to test and
reuse. Nothing is guessed when the text gives no evidence: missing salary
or experience stays ``None``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .taxonomy import EXPERIENCE_LEVELS, LOCATIONS, OTHER_ROLE, ROLE_FAMILIES, SKILLS, WORK_MODES

# ----------------------------------------------------------------- skills
_BOUNDARY_L = r"(?<![\w+#.])"
_BOUNDARY_R = r"(?![\w+#])"


@lru_cache(maxsize=1)
def _skill_patterns() -> list[tuple[str, re.Pattern]]:
    patterns = []
    for name, info in SKILLS.items():
        terms = [name] + info["aliases"]
        # longest first so "power bi" wins over "bi"
        alt = "|".join(re.escape(t.lower()) for t in sorted(set(terms), key=len, reverse=True))
        flags = 0 if name in ("R", "Go") else re.IGNORECASE
        if name == "R":  # only the capital letter R as a word, or explicit aliases
            alt = r"R(?=[\s,/;)]|$)|" + "|".join(re.escape(a) for a in info["aliases"])
            patterns.append((name, re.compile(_BOUNDARY_L + "(?:" + alt + ")" + _BOUNDARY_R)))
            continue
        if name == "Go":
            alt = r"Go(?=[\s,/;)]|$)(?!\s+(?:to|through|beyond|live|above))|golang"
            patterns.append((name, re.compile(_BOUNDARY_L + "(?:" + alt + ")" + _BOUNDARY_R)))
            continue
        patterns.append((name, re.compile(_BOUNDARY_L + "(?:" + alt + ")" + _BOUNDARY_R, flags)))
    return patterns


def extract_skills(text: str | None) -> list[str]:
    """Canonical skill names found in the text, in taxonomy order."""
    if not text:
        return []
    found = []
    for name, pattern in _skill_patterns():
        if pattern.search(text if name in ("R", "Go") else text.lower()):
            found.append(name)
    return found


def skill_category(name: str) -> str:
    return SKILLS.get(name, {}).get("category", "Other")


# ------------------------------------------------------------------ roles
_SENIORITY_WORDS = r"\b(?:senior|sr\.|sr|junior|jr\.|jr|lead|principal|staff|head of|internship|intern|trainee|associate|mid[- ]level|entry[- ]level|graduate)(?:\b|(?<=\.))"


def normalize_title(title: str | None) -> str:
    """'Sr. Data Analyst (Power BI) - Cairo' -> 'Data Analyst (Power BI)'."""
    if not title:
        return ""
    t = re.sub(_SENIORITY_WORDS, " ", title, flags=re.IGNORECASE)
    t = re.split(r"\s[-|–—]\s|\s@\s|\bin\b\s+(cairo|giza|alex)", t, flags=re.IGNORECASE)[0]
    return re.sub(r"\s+", " ", t).strip(" -,/") or title.strip()


def role_family(title: str | None, description: str | None = None) -> str:
    """Map a job title to a role family. The description is only used when
    the title alone is too vague (e.g. 'Specialist')."""
    for text in (title or "", (title or "") + " " + (description or "")[:300]):
        low = text.lower()
        for family, patterns in ROLE_FAMILIES:
            if any(re.search(p, low) for p in patterns):
                return family
    return OTHER_ROLE


def seniority_from_title(title: str | None) -> str | None:
    low = (title or "").lower()
    if re.search(r"\b(intern|internship|trainee|graduate|entry[- ]level|fresh)\b", low):
        return "Internship / Entry"
    if re.search(r"\b(junior|jr\.?)\b", low):
        return "Junior"
    if re.search(r"\b(head of|manager|director|principal|lead)\b", low):
        return "Lead / Manager"
    if re.search(r"\b(senior|sr\.?|staff)\b", low):
        return "Senior"
    if re.search(r"\bmid[- ]?level\b", low):
        return "Mid"
    return None


# ------------------------------------------------------------- experience
_NUM = r"(\d{1,2})"


def parse_experience(text: str | None) -> tuple[int | None, int | None]:
    """Years of experience asked for: '3-5 years' -> (3, 5), '2+ years' -> (2, None),
    'at least 4 years' -> (4, None), 'fresh graduates' -> (0, 1)."""
    if not text:
        return None, None
    low = text.lower().replace("–", "-").replace("—", "-")
    m = re.search(_NUM + r"\s*(?:-|to)\s*" + _NUM + r"\s*\+?\s*(?:years?|yrs?|سنوات|سنة)", low)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (min(a, b), max(a, b)) if max(a, b) <= 30 else (None, None)
    m = re.search(r"(?:at least|minimum(?: of)?|min\.?|over|more than)\s*" + _NUM + r"\s*\+?\s*(?:years?|yrs?)", low)
    if m:
        return int(m.group(1)), None
    m = re.search(_NUM + r"\s*\+\s*(?:years?|yrs?)|" + _NUM + r"\s*(?:years?|yrs?)(?:\s*\+|\s+or more)", low)
    if m:
        return int(m.group(1) or m.group(2)), None
    m = re.search(_NUM + r"\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp\b|in\b|working|hands)", low)
    if m:
        return int(m.group(1)), None
    if re.search(r"fresh grad|no experience|0 years|entry level|خريج", low):
        return 0, 1
    return None, None


def experience_level(min_years: int | None, max_years: int | None = None, title: str | None = None) -> str:
    from_title = seniority_from_title(title)
    if min_years is None:
        return from_title or "Not specified"
    years = min_years if max_years is None else (min_years + max_years) / 2
    for name, lo, hi in EXPERIENCE_LEVELS:
        if lo <= years <= hi + 0.99:
            return name
    return EXPERIENCE_LEVELS[-1][0]


# ----------------------------------------------------------------- salary
@dataclass
class Salary:
    min: float | None
    max: float | None
    currency: str | None
    period: str | None  # "month" or "year"

    def monthly_mid(self) -> float | None:
        if self.min is None:
            return None
        mid = self.min if self.max is None else (self.min + self.max) / 2
        return mid / 12 if self.period == "year" else mid


_CURRENCY = {
    "egp": "EGP",
    "le": "EGP",
    "l.e": "EGP",
    "ج.م": "EGP",
    "جنيه": "EGP",
    "pounds": "EGP",
    "usd": "USD",
    "$": "USD",
    "dollars": "USD",
    "eur": "EUR",
    "€": "EUR",
    "sar": "SAR",
    "aed": "AED",
}


def _to_number(s: str) -> float:
    s = s.lower().replace(",", "").strip()
    mult = 1000 if s.endswith("k") else 1
    return float(s.rstrip("k")) * mult


def parse_salary(text: str | None) -> Salary:
    """'15,000 - 25,000 EGP / month' -> Salary(15000, 25000, 'EGP', 'month').

    Returns all-None when no explicit salary range is found. 'Confidential'
    or 'competitive' are not salaries.
    """
    none = Salary(None, None, None, None)
    if not text:
        return none
    low = text.lower().replace("–", "-").replace("—", "-")
    if re.search(r"confidential|competitive|negotiable|attractive package", low) and not re.search(r"\d{3,}", low):
        return none
    num = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?k?)"
    cur = r"(egp|le|l\.e|usd|\$|eur|€|sar|aed|ج\.م|جنيه|pounds|dollars)"
    pat = (
        rf"{cur}?\s*{num}\s*(?:-|to|و)\s*{cur}?\s*{num}\s*{cur}?"
        r"|" + rf"{cur}\s*{num}|{num}\s*{cur}"
    )
    m = re.search(pat, low)
    if not m:
        return none
    g = m.groups()
    if g[1] is not None:
        lo, hi = _to_number(g[1]), _to_number(g[3])
        currency = next((c for c in (g[0], g[2], g[4]) if c), None)
    elif g[6] is not None:
        lo, hi, currency = _to_number(g[6]), None, g[5]
    else:
        lo, hi, currency = _to_number(g[7]), None, g[8]
    if lo < 100:  # "3-5" is years, not money
        return none
    if hi is not None and hi < lo:
        lo, hi = hi, lo
    currency = _CURRENCY.get(currency, "EGP") if currency else "EGP"
    period = "year" if re.search(r"per year|/ ?year|annual|yearly|p\.a\.|سنوي", low) else "month"
    return Salary(lo, hi, currency, period)


# --------------------------------------------------------- location/mode
def normalize_location(text: str | None) -> tuple[str | None, str | None]:
    """Return (city/area as written, governorate). Unknown -> (text, None)."""
    if not text:
        return None, None
    low = text.lower().strip()
    for key in sorted(LOCATIONS, key=len, reverse=True):
        if re.search(r"(?<![\w])" + re.escape(key) + r"(?![\w])", low):
            city = text.split(",")[0].strip()
            return city, LOCATIONS[key]
    if re.search(r"\bremote\b|anywhere|worldwide", low):
        return "Remote", None
    return text.strip(), None


def detect_work_mode(*texts: str | None) -> str:
    joined = " ".join(t for t in texts if t).lower()
    for mode in ("Hybrid", "Remote", "On-site"):
        if any(re.search(p, joined) for p in WORK_MODES[mode]):
            return mode
    return "Not specified"
