"""Part C (BI Extension) -- multi-dimensional cohort & BI analytics beyond Python plots.

Produces:
  * reports/bi/student_bi_export.csv   (clean, decoded labels for Power BI / Tableau)
  * reports/bi/bi_course_risk.csv      (Course x Tuition Status x Outcome summary)
  * reports/bi/bi_cohort_funnel.csv    (Sem-1 performance tier x Sem-2 outcome matrix)
  * reports/metrics/bi_insights.json   (exact numbers quoted in REPORT.md §C.7)
  * reports/bi_dashboard.html          (standalone interactive BI dashboard with slicers)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data_loader import load_raw

# Official UCI #697 course codebook labels (Realinho et al., 2021)
COURSE_LABELS = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equiniculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing Mgmt",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}


def _age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 20, 25, 35, 200],
                  labels=["<=20", "21-25", "26-35", "36+"]).astype(str)


def _sem1_tier(approved: pd.Series) -> pd.Series:
    return pd.cut(approved, bins=[-1, 0, 3, 5, 30],
                  labels=["0 units", "1-3 units", "4-5 units", "6+ units"]).astype(str)


def prepare_bi_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Attach decoded human-readable dimensions suitable for BI slicing."""
    bi = df.copy()
    bi["Course_Name"] = bi["Course"].map(COURSE_LABELS).fillna(bi["Course"].astype(str))
    bi["Tuition_Status"] = np.where(bi["Tuition fees up to date"] == 1, "Up to date", "In arrears")
    bi["Scholarship_Status"] = np.where(bi["Scholarship holder"] == 1, "Scholarship", "No scholarship")
    bi["Attendance_Mode"] = np.where(bi["Daytime/evening attendance"] == 1, "Daytime", "Evening")
    bi["Gender_Label"] = np.where(bi["Gender"] == 1, "Male", "Female")
    bi["Age_Band"] = _age_band(bi["Age at enrollment"])
    bi["Sem1_Approved_Tier"] = _sem1_tier(bi["Curricular units 1st sem (approved)"])
    bi["Is_Dropout"] = (bi[config.TARGET] == "Dropout").astype(int)
    bi["Is_Graduate"] = (bi[config.TARGET] == "Graduate").astype(int)
    bi["Is_Enrolled"] = (bi[config.TARGET] == "Enrolled").astype(int)
    return bi


def compute_bi_tables(bi: pd.DataFrame) -> dict:
    """Compute multi-dimensional OLAP slice tables not shown in Figures 01-06."""
    # 1. Course-level risk profile + interaction with Tuition Status
    course_grp = (
        bi.groupby("Course_Name", observed=True)
        .agg(
            students=(config.TARGET, "size"),
            dropout_rate=("Is_Dropout", "mean"),
            graduate_rate=("Is_Graduate", "mean"),
            enrolled_rate=("Is_Enrolled", "mean"),
            avg_sem2_approved=("Curricular units 2nd sem (approved)", "mean"),
            arrears_share=("Tuition fees up to date", lambda s: float((s == 0).mean())),
        )
        .reset_index()
    )
    course_grp["dropout_pct"] = (course_grp["dropout_rate"] * 100).round(1)
    course_grp["graduate_pct"] = (course_grp["graduate_rate"] * 100).round(1)
    course_grp["enrolled_pct"] = (course_grp["enrolled_rate"] * 100).round(1)
    course_grp["avg_sem2_approved"] = course_grp["avg_sem2_approved"].round(2)
    course_grp["arrears_pct"] = (course_grp["arrears_share"] * 100).round(1)
    course_grp = course_grp.sort_values("dropout_pct", ascending=False)

    # 2. Age Band x Attendance Mode x Scholarship multi-factor matrix
    demo_grp = (
        bi.groupby(["Age_Band", "Attendance_Mode", "Scholarship_Status"], observed=True)
        .agg(
            students=(config.TARGET, "size"),
            dropout_pct=("Is_Dropout", lambda s: round(float(s.mean() * 100), 1)),
            graduate_pct=("Is_Graduate", lambda s: round(float(s.mean() * 100), 1)),
        )
        .reset_index()
    )

    # 3. Sem-1 Approval Tier x Tuition Status cohort matrix (early-warning funnel)
    funnel_grp = (
        bi.groupby(["Sem1_Approved_Tier", "Tuition_Status"], observed=True)
        .agg(
            students=(config.TARGET, "size"),
            dropout_pct=("Is_Dropout", lambda s: round(float(s.mean() * 100), 1)),
            enrolled_pct=("Is_Enrolled", lambda s: round(float(s.mean() * 100), 1)),
            graduate_pct=("Is_Graduate", lambda s: round(float(s.mean() * 100), 1)),
            avg_sem2_approved=("Curricular units 2nd sem (approved)", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
    )

    # 4. Macro-economic cohort year-level summary (unique GDP values act as cohort proxy)
    macro_grp = (
        bi.groupby(["Unemployment rate", "GDP"], observed=True)
        .agg(
            students=(config.TARGET, "size"),
            dropout_pct=("Is_Dropout", lambda s: round(float(s.mean() * 100), 1)),
        )
        .reset_index()
        .sort_values("Unemployment rate")
    )

    return {
        "course_risk": course_grp,
        "demo_matrix": demo_grp,
        "sem1_funnel": funnel_grp,
        "macro_cohort": macro_grp,
    }


def _build_html_dashboard(bi: pd.DataFrame, tables: dict) -> str:
    """Create a self-contained interactive BI dashboard (no external CDN needed)."""
    records = bi[[
        "Course_Name", "Tuition_Status", "Scholarship_Status", "Attendance_Mode",
        "Gender_Label", "Age_Band", "Sem1_Approved_Tier", config.TARGET,
        "Curricular units 1st sem (approved)", "Curricular units 2nd sem (approved)",
        "Admission grade",
    ]].rename(columns={
        "Curricular units 1st sem (approved)": "sem1_app",
        "Curricular units 2nd sem (approved)": "sem2_app",
        "Admission grade": "adm_grade",
    }).to_dict(orient="records")

    courses = sorted(bi["Course_Name"].unique().tolist())
    age_bands = ["<=20", "21-25", "26-35", "36+"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Student Retention BI Analytics Dashboard (UCI #697)</title>
<style>
  :root {{ --bg:#0d1520; --panel:#15202e; --border:#253547; --text:#eaf1f8; --muted:#8fa3b8;
           --drop:#d1495b; --enr:#edae49; --grad:#00798c; --accent:#2ec4b6; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
          background:var(--bg); color:var(--text); padding:20px; }}
  .wrap {{ max-width:1280px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:16px; }}
  .filters {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr));
              gap:10px; background:var(--panel); border:1px solid var(--border);
              border-radius:12px; padding:12px; margin-bottom:16px; }}
  label {{ display:block; font-size:11px; color:var(--muted); margin-bottom:4px; text-transform:uppercase; }}
  select, button {{ width:100%; padding:7px 9px; border-radius:8px; border:1px solid var(--border);
                    background:#0d1520; color:var(--text); font-size:12.5px; }}
  button {{ background:var(--accent); color:#05201a; font-weight:700; cursor:pointer; border:none; margin-top:15px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .kpi .lbl {{ font-size:11px; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:26px; font-weight:700; margin-top:4px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media(max-width:900px) {{ .grid {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .card h2 {{ margin:0 0 10px; font-size:14px; color:var(--accent); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ padding:6px 8px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  .bar-bg {{ height:10px; background:#0d1520; border-radius:5px; overflow:hidden; display:flex; }}
  .seg-d {{ background:var(--drop); }} .seg-e {{ background:var(--enr); }} .seg-g {{ background:var(--grad); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Student Dropout &amp; Retention — Interactive BI Dashboard</h1>
  <div class="sub">Multi-dimensional OLAP slicing over UCI #697 (4,424 students) beyond static Python EDA plots:
    drill down by Degree Course, Tuition Status, Scholarship, Attendance Mode, and Age Cohort.</div>

  <div class="filters">
    <div><label>Course</label><select id="f-course"><option value="ALL">All Courses (17)</option>
      {"".join(f'<option value="{c}">{c}</option>' for c in courses)}</select></div>
    <div><label>Tuition Status</label><select id="f-tuition"><option value="ALL">All</option>
      <option value="Up to date">Up to date</option><option value="In arrears">In arrears</option></select></div>
    <div><label>Scholarship</label><select id="f-schol"><option value="ALL">All</option>
      <option value="Scholarship">Scholarship</option><option value="No scholarship">No scholarship</option></select></div>
    <div><label>Attendance</label><select id="f-att"><option value="ALL">All</option>
      <option value="Daytime">Daytime</option><option value="Evening">Evening</option></select></div>
    <div><label>Age Band</label><select id="f-age"><option value="ALL">All</option>
      {"".join(f'<option value="{a}">{a}</option>' for a in age_bands)}</select></div>
    <div><button id="reset">Reset Slicers</button></div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Filtered Students</div><div class="val" id="k-n">-</div></div>
    <div class="kpi"><div class="lbl">Dropout Rate</div><div class="val" style="color:var(--drop)" id="k-drop">-</div></div>
    <div class="kpi"><div class="lbl">Graduate Rate</div><div class="val" style="color:var(--grad)" id="k-grad">-</div></div>
    <div class="kpi"><div class="lbl">Enrolled Rate</div><div class="val" style="color:var(--enr)" id="k-enr">-</div></div>
    <div class="kpi"><div class="lbl">Mean Sem-2 Approved</div><div class="val" id="k-s2">-</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. Course Risk Ranking (Top 10 by Dropout %)</h2>
      <table id="t-course"><thead><tr><th>Course</th><th>N</th><th>Dropout %</th><th>Composition (D/E/G)</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>2. Early-Warning Funnel: Sem-1 Approved Tier &rarr; Outcome</h2>
      <table id="t-funnel"><thead><tr><th>Sem-1 Approved</th><th>N</th><th>Dropout %</th><th>Graduate %</th><th>Avg Sem-2</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>3. Age Band &times; Attendance Cohort Breakdown</h2>
      <table id="t-demo"><thead><tr><th>Cohort</th><th>N</th><th>Dropout %</th><th>Graduate %</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>4. Financial Intervention Matrix (Tuition &times; Scholarship)</h2>
      <table id="t-fin"><thead><tr><th>Financial Segment</th><th>N</th><th>Dropout %</th><th>Graduate %</th></tr></thead><tbody></tbody></table>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(records)};
const els = ['f-course','f-tuition','f-schol','f-att','f-age'].map(id => document.getElementById(id));
document.getElementById('reset').onclick = () => {{ els.forEach(e => e.value = 'ALL'); render(); }};
els.forEach(e => e.onchange = render);

function agg(rows, keyFn) {{
  const m = new Map();
  for (const r of rows) {{
    const k = keyFn(r);
    if (!m.has(k)) m.set(k, {{k, n:0, d:0, e:0, g:0, s2:0}});
    const a = m.get(k);
    a.n++; a.s2 += r.sem2_app;
    if (r.Target === 'Dropout') a.d++;
    else if (r.Target === 'Enrolled') a.e++;
    else a.g++;
  }}
  return [...m.values()];
}}

function render() {{
  const [c, t, s, a, ag] = els.map(e => e.value);
  const rows = DATA.filter(r =>
    (c==='ALL'||r.Course_Name===c) && (t==='ALL'||r.Tuition_Status===t) &&
    (s==='ALL'||r.Scholarship_Status===s) && (a==='ALL'||r.Attendance_Mode===a) && (ag==='ALL'||r.Age_Band===ag)
  );
  const n = rows.length;
  const d = rows.filter(r=>r.Target==='Dropout').length;
  const g = rows.filter(r=>r.Target==='Graduate').length;
  const e = rows.filter(r=>r.Target==='Enrolled').length;
  const s2 = n ? rows.reduce((acc,r)=>acc+r.sem2_app,0)/n : 0;
  document.getElementById('k-n').textContent = n.toLocaleString();
  document.getElementById('k-drop').textContent = n ? (d/n*100).toFixed(1)+'%' : '0%';
  document.getElementById('k-grad').textContent = n ? (g/n*100).toFixed(1)+'%' : '0%';
  document.getElementById('k-enr').textContent = n ? (e/n*100).toFixed(1)+'%' : '0%';
  document.getElementById('k-s2').textContent = s2.toFixed(2);

  const byCourse = agg(rows, r=>r.Course_Name).sort((x,y)=>(y.d/y.n)-(x.d/x.n)).slice(0,10);
  document.querySelector('#t-course tbody').innerHTML = byCourse.map(x => {{
    const dp=(x.d/x.n*100).toFixed(1), ep=(x.e/x.n*100).toFixed(1), gp=(x.g/x.n*100).toFixed(1);
    return `<tr><td>${{x.k}}</td><td>${{x.n}}</td><td>${{dp}}%</td>
      <td><div class="bar-bg"><span class="seg-d" style="width:${{dp}}%"></span><span class="seg-e" style="width:${{ep}}%"></span><span class="seg-g" style="width:${{gp}}%"></span></div></td></tr>`;
  }}).join('');

  const tierOrder = ['0 units','1-3 units','4-5 units','6+ units'];
  const byFunnel = agg(rows, r=>r.Sem1_Approved_Tier).sort((x,y)=>tierOrder.indexOf(x.k)-tierOrder.indexOf(y.k));
  document.querySelector('#t-funnel tbody').innerHTML = byFunnel.map(x =>
    `<tr><td>${{x.k}}</td><td>${{x.n}}</td><td>${{(x.d/x.n*100).toFixed(1)}}%</td><td>${{(x.g/x.n*100).toFixed(1)}}%</td><td>${{(x.s2/x.n).toFixed(2)}}</td></tr>`
  ).join('');

  const byDemo = agg(rows, r=>r.Age_Band + ' / ' + r.Attendance_Mode).sort((x,y)=>(y.d/y.n)-(x.d/x.n));
  document.querySelector('#t-demo tbody').innerHTML = byDemo.map(x =>
    `<tr><td>${{x.k}}</td><td>${{x.n}}</td><td>${{(x.d/x.n*100).toFixed(1)}}%</td><td>${{(x.g/x.n*100).toFixed(1)}}%</td></tr>`
  ).join('');

  const byFin = agg(rows, r=>r.Tuition_Status + ' / ' + r.Scholarship_Status).sort((x,y)=>(y.d/y.n)-(x.d/x.n));
  document.querySelector('#t-fin tbody').innerHTML = byFin.map(x =>
    `<tr><td>${{x.k}}</td><td>${{x.n}}</td><td>${{(x.d/x.n*100).toFixed(1)}}%</td><td>${{(x.g/x.n*100).toFixed(1)}}%</td></tr>`
  ).join('');
}}
render();
</script>
</body>
</html>"""


def main() -> dict:
    df = load_raw()
    bi = prepare_bi_frame(df)
    tables = compute_bi_tables(bi)

    bi_dir = config.REPORTS / "bi"
    bi_dir.mkdir(parents=True, exist_ok=True)
    bi.to_csv(bi_dir / "student_bi_export.csv", index=False)
    tables["course_risk"].to_csv(bi_dir / "bi_course_risk.csv", index=False)
    tables["demo_matrix"].to_csv(bi_dir / "bi_demo_matrix.csv", index=False)
    tables["sem1_funnel"].to_csv(bi_dir / "bi_cohort_funnel.csv", index=False)

    html_path = config.REPORTS / "bi_dashboard.html"
    html_path.write_text(_build_html_dashboard(bi, tables), encoding="utf-8")

    insights = {
        "top_dropout_courses": tables["course_risk"].head(5).to_dict(orient="records"),
        "lowest_dropout_courses": tables["course_risk"].tail(5).to_dict(orient="records"),
        "sem1_tuition_funnel": tables["sem1_funnel"].to_dict(orient="records"),
        "age_attendance_scholarship": tables["demo_matrix"].to_dict(orient="records"),
        "macro_cohort_range": tables["macro_cohort"].to_dict(orient="records"),
    }
    (config.METRICS_DIR / "bi_insights.json").write_text(json.dumps(insights, indent=2))
    print(f"[C-BI] BI dashboard -> {html_path.relative_to(config.ROOT)}")
    print(f"[C-BI] BI CSV exports -> {bi_dir.relative_to(config.ROOT)}/")
    return insights


if __name__ == "__main__":
    main()
