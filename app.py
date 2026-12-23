"""Streamlit dashboard for Egypt Job Market Intelligence.

Run:  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from jobmarket import analytics as A
from jobmarket.db import session_scope
from jobmarket.ingest import ImportError_, fetch_remotive, import_file, import_records, remotive_to_records
from jobmarket.report import build_excel, build_markdown
from jobmarket.service import Store
from jobmarket.taxonomy import COMPARE_ROLES, OTHER_ROLE, SKILLS

BLUE, ORANGE, GREEN, PURPLE, RED = "#2563eb", "#f97316", "#10b981", "#a855f7", "#ef4444"
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [BLUE, ORANGE, GREEN, PURPLE, RED, "#0ea5e9", "#eab308", "#64748b"]

st.set_page_config(page_title="Egypt Job Market Intelligence", page_icon="🇪🇬", layout="wide")
st.markdown(
    """<style>
.block-container{padding-top:4.5rem}
.kpi{background:linear-gradient(135deg,#eff6ff,#f8fafc);border:1px solid #dbeafe;border-radius:14px;padding:12px 16px}
.kpi .v{font-size:1.45rem;font-weight:700;color:#1d4ed8;line-height:1.2}.kpi .l{font-size:.82rem;color:#475569}
.sample{background:#fff7ed;border:1px solid #fed7aa;color:#9a3412;border-radius:10px;padding:8px 14px;margin-bottom:10px}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def store() -> Store:
    return Store()


def kpi(col, label, value):
    col.markdown(
        f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{label}</div></div>", unsafe_allow_html=True
    )


@st.cache_data(ttl=60, show_spinner=False)
def load(f_key: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = A.Filters(*[list(x) if isinstance(x, tuple) else x for x in f_key])
    with store().Session() as s:
        return A.jobs_frame(s, f), A.job_skills_frame(s, f)


S = store()
all_jobs, _ = load(((), (), (), (), (), None, None))
if all_jobs.empty:
    st.warning("The database is empty. Import a CSV/Excel file in the Data tab.")

SOURCE_LABELS = {"sample": "Sample (synthetic)", "upload": "Uploaded files", "remotive": "Remotive API (real, remote)"}

with st.sidebar:
    st.title("🇪🇬 Job Market")
    st.caption("Tech and data jobs in Egypt: demand, skills, salaries and career advice.")
    sources = sorted(all_jobs["source"].unique()) if not all_jobs.empty else []
    default_src = [s for s in sources if s != "sample"] or sources
    sel_src = st.multiselect("Data source", sources, default=default_src, format_func=lambda s: SOURCE_LABELS.get(s, s))
    roles_all = [r for r in all_jobs["role_family"].value_counts().index] if not all_jobs.empty else []
    sel_roles = st.multiselect("Roles", roles_all)
    govs = sorted(all_jobs["governorate"].dropna().unique()) if not all_jobs.empty else []
    sel_gov = st.multiselect("Governorate", govs)
    sel_mode = st.multiselect("Work mode", ["On-site", "Hybrid", "Remote", "Not specified"])
    sel_lvl = st.multiselect(
        "Experience level", ["Internship / Entry", "Junior", "Mid", "Senior", "Lead / Manager", "Not specified"]
    )
    if not all_jobs.empty and all_jobs["posted_date"].notna().any():
        dmin, dmax = all_jobs["posted_date"].min().date(), all_jobs["posted_date"].max().date()
        dates = st.date_input("Posted between", (dmin, dmax), min_value=dmin, max_value=dmax)
        d_from, d_to = dates if isinstance(dates, tuple) and len(dates) == 2 else (dmin, dmax)
        if (d_from, d_to) == (dmin, dmax):  # full range: don't filter, so postings without a date stay in
            d_from = d_to = None
        elif all_jobs["posted_date"].isna().any():
            st.caption("Postings without a date are left out while a date range is set.")
    else:
        d_from = d_to = None

key = (tuple(sel_src), tuple(sel_roles), tuple(sel_gov), tuple(sel_mode), tuple(sel_lvl), d_from, d_to)
jobs, js = load(key)

st.title("Egypt Job Market Intelligence")
if not jobs.empty and jobs["is_sample"].any():
    share = jobs["is_sample"].mean()
    st.markdown(
        f"<div class='sample'>⚠️ <b>{share:.0%} of the postings shown are synthetic sample data</b>, generated to "
        "demonstrate the platform. Import real postings in the <b>Data</b> tab and untick the sample source "
        "for real market figures.</div>",
        unsafe_allow_html=True,
    )

tabs = st.tabs(
    ["📊 Overview", "🛠️ Skills", "👔 Roles", "💰 Salaries", "📍 Where & how", "📈 Trends", "🧭 Career advisor", "🗂️ Data"]
)

if jobs.empty:
    for t in tabs[:-1]:
        t.info("No postings match the filters.")
else:
    ov = A.overview(jobs, js)
    # ---------------------------------------------------------------- overview
    with tabs[0]:
        c = st.columns(6)
        kpi(c[0], "Postings", f"{ov['postings']:,}")
        kpi(c[1], "Companies", f"{ov['companies']:,}")
        kpi(c[2], "Distinct skills", ov["distinct_skills"])
        kpi(c[3], "Remote / hybrid", f"{ov['remote_share']:.0%} / {ov['hybrid_share']:.0%}")
        kpi(c[4], "Show a salary", f"{ov['salary_disclosed_share']:.0%}")
        kpi(c[5], "Median salary (EGP/mo)", f"{ov['median_salary_egp']:,.0f}" if ov["median_salary_egp"] else "n/a")
        st.write("")
        a, b = st.columns(2)
        rc = A.role_counts(jobs)
        fig = px.bar(
            rc.sort_values("postings"),
            x="postings",
            y="role",
            orientation="h",
            text="postings",
            title="Postings by role",
            labels={"role": "", "postings": "Postings"},
        )
        a.plotly_chart(fig.update_layout(height=430), width="stretch")
        ts = A.top_skills(js, len(jobs), n=15).sort_values("share")
        fig = px.bar(
            ts,
            x="share",
            y="skill",
            orientation="h",
            color="category",
            title="Most requested skills (share of postings)",
            labels={"share": "Share of postings", "skill": ""},
        )
        b.plotly_chart(fig.update_layout(height=430, xaxis_tickformat=".0%"), width="stretch")
        a, b = st.columns(2)
        m = A.monthly_postings(jobs).groupby("month")["postings"].sum().reset_index()
        a.plotly_chart(
            px.area(m, x="month", y="postings", title="Postings per month").update_layout(height=320), width="stretch"
        )
        b.plotly_chart(
            px.bar(
                A.top_companies(jobs, 10),
                x="postings",
                y="company",
                orientation="h",
                hover_data=["roles"],
                title="Top hiring companies",
            ).update_layout(height=320, yaxis={"categoryorder": "total ascending"}),
            width="stretch",
        )

    # ------------------------------------------------------------------ skills
    with tabs[1]:
        role_opt = ["All roles"] + [r for r in A.role_counts(jobs)["role"] if r != OTHER_ROLE]
        r_sel = st.selectbox("Skills for", role_opt)
        role = None if r_sel == "All roles" else r_sel
        a, b = st.columns([3, 2])
        ts = A.top_skills(js, len(jobs), role=role, n=25)
        fig = px.bar(
            ts.sort_values("share"),
            x="share",
            y="skill",
            orientation="h",
            color="category",
            height=640,
            labels={"share": "Share of postings", "skill": ""},
            title=f"Top skills: {r_sel}",
        )
        a.plotly_chart(fig.update_layout(xaxis_tickformat=".0%"), width="stretch")
        with b:
            cat = js[js["role_family"] == role] if role else js
            by_cat = cat.groupby("category")["job_id"].nunique().reset_index(name="postings")
            st.plotly_chart(
                px.pie(by_cat, names="category", values="postings", hole=0.5, title="Skill categories")
                .update_layout(height=320, showlegend=False)
                .update_traces(textinfo="label+percent"),
                width="stretch",
            )
            if role:
                lift = A.skill_lift(js, jobs, role).head(10)
                st.markdown(
                    f"**What makes {role} different** (skills much more common here than in the market overall)"
                )
                st.dataframe(
                    lift[["skill", "role_share", "overall_share", "lift"]],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "role_share": st.column_config.NumberColumn("In role", format="percent"),
                        "overall_share": st.column_config.NumberColumn("Overall", format="percent"),
                        "lift": st.column_config.NumberColumn("Lift", format="%.1fx"),
                    },
                )
        st.subheader("Which skills appear together")
        top_names = A.top_skills(js, len(jobs), role=role, n=12)["skill"].tolist()
        co = A.co_occurrence(js if role is None else js[js["role_family"] == role], top_names)
        if not co.empty:
            st.plotly_chart(
                px.imshow(co, text_auto=True, color_continuous_scale="Blues", aspect="auto").update_layout(height=480),
                width="stretch",
            )

    # ------------------------------------------------------------------- roles
    with tabs[2]:
        present = [r for r in COMPARE_ROLES if r in set(jobs["role_family"])]
        chosen = st.multiselect(
            "Compare roles", [r for r in A.role_counts(jobs)["role"] if r != OTHER_ROLE], default=present[:5]
        )
        if chosen:
            comp = A.compare_roles(jobs, js, chosen)
            st.dataframe(
                comp,
                hide_index=True,
                width="stretch",
                column_config={
                    "share_of_market": st.column_config.NumberColumn("Share of market", format="percent"),
                    "remote_or_hybrid": st.column_config.NumberColumn("Remote/hybrid", format="percent"),
                    "median_salary_egp": st.column_config.NumberColumn("Median salary EGP", format="%,.0f"),
                    "salary_n": st.column_config.NumberColumn("Salaries seen"),
                    "median_years_asked": st.column_config.NumberColumn("Median years asked", format="%.1f"),
                    "entry_level_share": st.column_config.NumberColumn("Entry/junior share", format="percent"),
                },
            )
            mat = A.skills_by_role_matrix(js, jobs, chosen, 18)
            if not mat.empty:
                st.plotly_chart(
                    px.imshow(
                        mat,
                        text_auto=".0%",
                        color_continuous_scale="Blues",
                        aspect="auto",
                        title="Share of each role's postings asking for the skill",
                    ).update_layout(height=600),
                    width="stretch",
                )
            lv = (
                jobs[jobs["role_family"].isin(chosen)]
                .groupby(["role_family", "experience_level"])
                .size()
                .reset_index(name="n")
            )
            lv["share"] = lv["n"] / lv.groupby("role_family")["n"].transform("sum")
            st.plotly_chart(
                px.bar(
                    lv,
                    x="role_family",
                    y="share",
                    color="experience_level",
                    title="Experience level asked",
                    category_orders={
                        "experience_level": [
                            "Internship / Entry",
                            "Junior",
                            "Mid",
                            "Senior",
                            "Lead / Manager",
                            "Not specified",
                        ]
                    },
                    labels={"role_family": "", "share": ""},
                ).update_layout(yaxis_tickformat=".0%", height=380),
                width="stretch",
            )

    # ---------------------------------------------------------------- salaries
    with tabs[3]:
        st.caption(
            f"Only {ov['salary_disclosed_share']:.0%} of postings show a salary. Salaries are converted to EGP per "
            f"month; groups with fewer than {A.MIN_SALARY_SAMPLES} salaries are hidden."
        )
        by = st.radio(
            "Group by",
            ["role_family", "experience_level", "governorate", "work_mode"],
            horizontal=True,
            format_func=lambda x: x.replace("_", " ").title(),
        )
        sal = A.salary_by(jobs, by)
        if sal.empty:
            st.info("Not enough postings with a salary for these filters.")
        else:
            fig = px.bar(
                sal,
                x=by,
                y="median",
                error_y=sal["p75"] - sal["median"],
                error_y_minus=sal["median"] - sal["p25"],
                text=sal["median"].map("{:,.0f}".format),
                hover_data=["postings_with_salary"],
                labels={"median": "Median EGP / month", by: ""},
                title="Median monthly salary (bars show the middle 50%)",
            )
            st.plotly_chart(fig.update_layout(height=430), width="stretch")
            st.dataframe(sal, hide_index=True, width="stretch")
        sj = jobs.dropna(subset=["salary_monthly_egp"])
        if len(sj) >= A.MIN_SALARY_SAMPLES:
            st.plotly_chart(
                px.box(
                    sj,
                    x="experience_level",
                    y="salary_monthly_egp",
                    points=False,
                    category_orders={
                        "experience_level": ["Internship / Entry", "Junior", "Mid", "Senior", "Lead / Manager"]
                    },
                    labels={"salary_monthly_egp": "EGP / month", "experience_level": ""},
                    title="Salary spread by experience level",
                ).update_layout(height=380),
                width="stretch",
            )

    # ----------------------------------------------------------- where & how
    with tabs[4]:
        a, b = st.columns(2)
        loc = A.distribution(jobs, "governorate")
        a.plotly_chart(
            px.bar(
                loc.head(12).sort_values("postings"),
                x="postings",
                y="governorate",
                orientation="h",
                title="Postings by governorate",
                labels={"governorate": ""},
            ).update_layout(height=420),
            width="stretch",
        )
        wm = A.distribution(jobs, "work_mode")
        b.plotly_chart(
            px.pie(
                wm,
                names="work_mode",
                values="postings",
                hole=0.5,
                title="Work mode",
                color="work_mode",
                color_discrete_map={"On-site": BLUE, "Hybrid": ORANGE, "Remote": GREEN, "Not specified": "#94a3b8"},
            ).update_layout(height=420),
            width="stretch",
        )
        mode_role = jobs.groupby(["role_family", "work_mode"]).size().reset_index(name="n")
        mode_role["share"] = mode_role["n"] / mode_role.groupby("role_family")["n"].transform("sum")
        st.plotly_chart(
            px.bar(
                mode_role[mode_role["role_family"] != OTHER_ROLE],
                x="share",
                y="role_family",
                color="work_mode",
                orientation="h",
                title="Work mode by role",
                labels={"role_family": "", "share": ""},
                color_discrete_map={"On-site": BLUE, "Hybrid": ORANGE, "Remote": GREEN, "Not specified": "#94a3b8"},
            ).update_layout(height=460, xaxis_tickformat=".0%"),
            width="stretch",
        )

    # ----------------------------------------------------------------- trends
    with tabs[5]:
        mp = A.monthly_postings(jobs, [r for r in A.role_counts(jobs)["role"].head(6) if r != OTHER_ROLE])
        st.plotly_chart(
            px.line(
                mp, x="month", y="postings", color="role_family", markers=True, title="Monthly postings, top roles"
            ).update_layout(height=400),
            width="stretch",
        )
        rising = A.rising_skills(js, jobs)
        a, b = st.columns(2)
        if not rising.empty:
            top_up = pd.concat([rising.head(8), rising.tail(5)])
            fig = px.bar(
                top_up.sort_values("change_pts"),
                x="change_pts",
                y="skill",
                orientation="h",
                color=top_up.sort_values("change_pts")["change_pts"] > 0,
                color_discrete_map={True: GREEN, False: RED},
                title="Change in share of postings (second half vs first half)",
                labels={"change_pts": "Percentage points", "skill": ""},
            )
            a.plotly_chart(fig.update_layout(showlegend=False, height=460), width="stretch")
        picks = b.multiselect(
            "Track skills",
            sorted(js["skill"].unique()),
            default=[s for s in ["LLMs", "Power BI", "Python", "SQL"] if s in set(js["skill"])],
        )
        if picks:
            tr = A.skill_trend(js, jobs, picks, "Q")
            b.plotly_chart(
                px.line(
                    tr, x="period", y="share", color="skill", markers=True, title="Share of postings per quarter"
                ).update_layout(height=400, yaxis_tickformat=".0%"),
                width="stretch",
            )

    # ---------------------------------------------------------- career advisor
    with tabs[6]:
        st.subheader("Where do your skills fit?")
        role_choices = [r for r in A.role_counts(jobs)["role"] if r != OTHER_ROLE]
        a, b = st.columns([2, 1])
        my = a.multiselect("Your skills", sorted(SKILLS), default=["Python", "SQL", "Excel", "Power BI"])
        target = b.selectbox(
            "Target role",
            role_choices,
            index=role_choices.index("Data Analyst") if "Data Analyst" in role_choices else 0,
        )
        if my and target:
            adv = A.career_advice(js, jobs, my, target)
            c = st.columns(3)
            kpi(c[0], f"Match with {target}", f"{adv.match_score:.0%}")
            kpi(c[1], f"{target} postings", f"{adv.postings:,}")
            kpi(
                c[2],
                "Best-matching role",
                f"{adv.roles_ranked.iloc[0]['role']}" if not adv.roles_ranked.empty else "n/a",
            )
            st.write("")
            for line in adv.text:
                st.markdown(f"- {line}")
            a, b = st.columns(2)
            if not adv.missing.empty:
                fig = px.bar(
                    adv.missing.sort_values("share"),
                    x="share",
                    y="skill",
                    orientation="h",
                    color_discrete_sequence=[ORANGE],
                    title="Skills to learn next (share of postings that ask for them)",
                    labels={"share": "", "skill": ""},
                )
                a.plotly_chart(fig.update_layout(xaxis_tickformat=".0%", height=420), width="stretch")
            if not adv.roles_ranked.empty:
                fig = px.bar(
                    adv.roles_ranked.head(8).sort_values("match_score"),
                    x="match_score",
                    y="role",
                    orientation="h",
                    title="Your match with each role",
                    labels={"match_score": "", "role": ""},
                    hover_data=["postings"],
                )
                b.plotly_chart(fig.update_layout(xaxis_tickformat=".0%", height=420), width="stretch")
            st.caption(
                "Match = share of the role's demand you already cover, using the 15 most requested technical skills "
                "weighted by how often postings ask for them. Soft skills and languages are left out."
            )

# -------------------------------------------------------------------- data
with tabs[7]:
    st.subheader("Add real job postings")
    st.markdown(
        "Collect postings you are allowed to use (for example ones you copy by hand from job boards, or a public "
        "dataset such as the Wuzzuf jobs export on Kaggle) into a CSV or Excel file with at least a **title** column. "
        "Optional columns: company, location or city, description, skills, posted_date, salary, experience, "
        "work_mode, employment_type, url, id. "
        "Skills, role, seniority, salary and location are extracted automatically."
    )
    template = pd.DataFrame(
        [
            {
                "title": "Junior Data Analyst",
                "company": "Example Co",
                "location": "Nasr City, Cairo",
                "posted_date": "2026-01-15",
                "salary": "15,000 - 20,000 EGP / month",
                "experience": "1-2 years",
                "work_mode": "Hybrid",
                "description": "SQL, Excel and Power BI. Python is a plus.",
                "url": "https://example.com/job/1",
            }
        ]
    )
    st.download_button(
        "⬇️ CSV template", template.to_csv(index=False).encode("utf-8"), "job_postings_template.csv", "text/csv"
    )
    up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    if up is not None and st.button("Import file", type="primary"):
        try:
            with session_scope(S.Session) as s:
                res = import_file(s, up.getvalue(), up.name)
            st.success(res.summary)
            st.cache_data.clear()
        except ImportError_ as exc:
            st.error(str(exc))
    with st.expander("Import remote jobs from the Remotive public API (real data, needs internet)"):
        st.caption(
            "Fetches remote jobs whose location allows candidates from Egypt, Africa, MENA, EMEA or worldwide. "
            "Remotive asks that the API is called only a few times a day; each job keeps a link back to Remotive."
        )
        cat = st.selectbox("Category", ["data", "software-dev", "devops"])
        if st.button("Fetch from Remotive"):
            try:
                payload = fetch_remotive(cat)
                with session_scope(S.Session) as s:
                    res = import_records(s, remotive_to_records(payload), "remotive", f"remotive:{cat}")
                st.success(res.summary)
                st.cache_data.clear()
            except Exception as exc:
                st.error(f"Could not reach the Remotive API: {exc}")
    st.subheader("Browse postings")
    if not jobs.empty:
        q = st.text_input("Search titles")
        view = jobs if not q else jobs[jobs["title"].str.contains(q, case=False, na=False)]
        st.dataframe(
            view[
                [
                    "source",
                    "posted_date",
                    "title",
                    "role_family",
                    "company",
                    "city",
                    "governorate",
                    "work_mode",
                    "experience_level",
                    "salary_monthly_egp",
                    "url",
                ]
            ].sort_values("posted_date", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={"url": st.column_config.LinkColumn("Link")},
        )
        a, b = st.columns(2)
        a.download_button(
            "⬇️ Market report (Excel)",
            build_excel(jobs, js),
            "egypt_job_market_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        b.download_button(
            "⬇️ Market report (Markdown)", build_markdown(jobs, js), "egypt_job_market_report.md", width="stretch"
        )
