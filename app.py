"""
From Matrix to Pulse — a guided lesson on how ECM composition shapes artery mechanics and blood flow.
BME 5420 Mechanobiology final project (blood-flow module).

Run locally:   streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from physics import simulate, wall, verification
from physics.params import (BLOOD, VESSEL, HEMO, LOAD_SHARE, ECM_COMPONENTS, MMHG, DYN_CM2, VALIDATION, v)

st.set_page_config(page_title="From Matrix to Pulse", page_icon="🩸", layout="wide")
DATA = Path(__file__).parent / "data"
C_NOW, C_BASE = "#d62728", "#7f7f7f"
LABEL = {
    "collagen_IV": "Collagen IV", "collagen_VI": "Collagen VI", "fibrillar_collagen": "Fibrillar collagen",
    "fibronectin": "Fibronectin", "laminin": "Laminin", "osteopontin": "Osteopontin",
    "tenascin_C": "Tenascin-C", "thrombospondin": "Thrombospondin", "vitronectin": "Vitronectin", "elastin": "Elastin",
}
BASE_RATIOS = {k: 1.0 for k in ECM_COMPONENTS}

# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
@st.cache_data
def run(ratio_items, elastin=1.0):
    return simulate.run(dict(ratio_items), elastin)


def sim(elastin=1.0, **changes):
    return run(tuple(sorted(dict(BASE_RATIOS, **changes).items())), elastin)


BASE = sim()


@st.cache_data
def load_data():
    stats = pd.read_csv(DATA / "cohort_stats.csv", index_col="component")
    slides = pd.read_csv(DATA / "sample_slides.csv")
    return stats, slides


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _layout(f, title, xt, yt, h=320):
    f.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, height=h,
                    margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=-0.28))
    return f


def wave(key, scale, title, ytitle, s, label="your artery"):
    t = s["t"] * 1e3
    f = go.Figure()
    f.add_scatter(x=t, y=BASE[key] * scale, name="healthy artery", line=dict(color=C_BASE, dash="dash"))
    if s is not BASE:
        f.add_scatter(x=t, y=s[key] * scale, name=label, line=dict(color=C_NOW, width=3))
    return _layout(f, title, "time within one heartbeat (ms)", ytitle)


def pressure_fig(s, label="your artery"):
    return wave("P", 1 / MMHG, "Blood pressure over one heartbeat", "mmHg", s, label)


def radius_fig(s, label="your artery"):
    return wave("radius_t", 1e3, "Artery radius over one heartbeat", "mm", s, label)


def wss_fig(s, label="your artery"):
    return wave("tau", 1 / DYN_CM2, "Wall shear stress on the endothelium", "dyn/cm²", s, label)


def stress_fig(ratios, elastin, s, h=380):
    c = wall.calibrate()
    r = dict(ratios, elastin=elastin)
    lam = np.linspace(1.0, 1.75, 250)
    parts = [wall.stress_parts(L, r) for L in lam]
    f = go.Figure()
    f.add_scatter(x=lam, y=[p["elastin"] / 1e3 for p in parts], name="Elastin", stackgroup="one", mode="none",
                  fillcolor="rgba(31,119,180,0.55)")
    f.add_scatter(x=lam, y=[p["fibrillar_collagen"] / 1e3 for p in parts], name="Fibrillar collagen",
                  stackgroup="one", mode="none", fillcolor="rgba(214,39,40,0.55)")
    f.add_scatter(x=lam, y=[sum(p[k] for k in ["collagen_IV", "laminin", "collagen_VI"]) / 1e3 for p in parts],
                  name="Basement membrane + collagen VI", stackgroup="one", mode="none", fillcolor="rgba(127,127,127,0.5)")
    P = v(HEMO, "P_mean_target") * MMHG
    f.add_scatter(x=lam, y=P * lam**2 * c["R0"] / c["h0"] / 1e3, name="stress the pressure demands",
                  line=dict(color="black", dash="dot"))
    f.add_vline(x=s["stretch"], line_color=C_NOW, annotation_text=f"wall settles here (λ = {s['stretch']:.2f})")
    f.add_vline(x=c["lam_r"], line_color="gray", line_dash="dash",
                annotation_text="collagen becomes taut", annotation_position="bottom right")
    f.update_yaxes(range=[0, 150])
    return _layout(f, "How the wall carries the pressure", "wall stretch λ (radius ÷ unloaded radius)",
                   "wall stress (kPa)", h)


def profile_fig(s, i):
    r = s["r"] * 1e3
    f = go.Figure()
    f.add_scatter(x=np.r_[-r[::-1], r], y=np.r_[s["u"][i][::-1], s["u"][i]] * 100, fill="tozeroy",
                  line=dict(color=C_NOW, width=3), showlegend=False)
    umax = np.abs(s["u"]).max() * 100 * 1.05
    f.update_yaxes(range=[-umax * 0.35, umax])
    return _layout(f, f"Blood velocity across the artery at t = {s['t'][i]*1e3:.0f} ms",
                   "distance from the center (mm)", "velocity (cm/s)")


def metrics(s, keys):
    spec = {
        "E": ("Wall stiffness", lambda x: f"{x/1e3:.0f} kPa", lambda d: f"{d/1e3:+.0f} kPa"),
        "pwv": ("Pulse wave speed", lambda x: f"{x:.1f} m/s", lambda d: f"{d:+.1f} m/s"),
        "bp": ("Blood pressure", None, None),
        "pulse_pressure": ("Pulse pressure", lambda x: f"{x:.0f} mmHg", lambda d: f"{d:+.0f} mmHg"),
        "cyclic_strain_pct": ("Stretch per beat", lambda x: f"{x:.1f} %", lambda d: f"{d:+.1f} %"),
        "radius": ("Radius", lambda x: f"{x*1e3:.2f} mm", lambda d: f"{d*1e3:+.2f} mm"),
        "wss_mean_dyn": ("Mean shear stress", lambda x: f"{x:.1f} dyn/cm²", lambda d: f"{d:+.1f}"),
    }
    cols = st.columns(len(keys))
    for col, k in zip(cols, keys):
        name, fmt, dfmt = spec[k]
        if k == "bp":
            col.metric(name, f"{s['P_sys']:.0f}/{s['P_dia']:.0f} mmHg")
            continue
        d = s[k] - BASE[k]
        col.metric(name, fmt(s[k]), dfmt(d) if s is not BASE and abs(d) > 1e-9 else None, delta_color="off")


def predict(qid, question, options, correct, why):
    """Ask for a prediction; return True once the student has answered."""
    st.markdown(f"**🤔 Predict first:** {question}")
    ans = st.radio(question, options, index=None, key=qid, label_visibility="collapsed")
    if ans is None:
        st.caption("Pick an answer to run the experiment.")
        return False
    if ans == correct:
        st.success(f"Correct! {why}")
    else:
        st.warning(f"Not quite: the answer is **{correct}**. {why}")
    return True


# ---------------------------------------------------------------------------
# Quiz (same 3 questions before and after = pre/post test)
# ---------------------------------------------------------------------------
QUIZ = [
    ("If the amount of fibrillar collagen in an artery wall doubles, the pulse wave speed will…",
     ["decrease", "stay the same", "increase"], "increase"),
    ("An artery loses half of its elastin (as in ageing). At normal blood pressure it becomes…",
     ["narrower and softer", "wider and stiffer", "wider and softer", "unchanged"], "wider and stiffer"),
    ("Doubling tenascin-C (a matricellular protein) in the wall mostly changes…",
     ["the wall stiffness", "the blood pressure", "signals to cells, not the wall mechanics", "the shear stress"],
     "signals to cells, not the wall mechanics"),
]


def quiz(prefix):
    answers = []
    for i, (q, opts, _) in enumerate(QUIZ):
        answers.append(st.radio(f"**Q{i+1}.** {q}", opts, index=None, key=f"{prefix}_{i}"))
    return answers


def score(answers):
    return sum(a == c for a, (_, _, c) in zip(answers, QUIZ))


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def step_welcome():
    st.markdown(
        """
### Why does the *matrix* of an artery matter for blood flow?
An artery wall is built from **extracellular matrix (ECM)** proteins. Some of them carry load (elastin, collagen);
others mainly send signals to cells. In this ~15-minute lesson you will change the ECM of a medium-sized artery
(modeled on the human **brachial artery** in your upper arm) and see how it changes:

- 🧱 **wall stiffness**, i.e. how hard the wall resists stretching
- 💓 **blood pressure** and how fast the pulse travels
- 🔁 **cyclic stretch** felt by smooth muscle cells in the wall
- 🌊 **shear stress** felt by endothelial cells lining the wall

**By the end you should be able to:** (1) explain why elastin and collagen give arteries their non-linear stiffness,
(2) predict how fibrosis and elastin loss change blood pressure, and (3) tell load-bearing ECM apart from signaling ECM.
"""
    )
    st.divider()
    st.markdown("#### Quick warm-up quiz (not graded)")
    st.caption("Answer what you think now. You'll see the same 3 questions at the end.")
    st.session_state.pre = quiz("pre")


def step_healthy():
    st.markdown(
        """
### Meet a healthy artery
Each heartbeat pushes a pulse of blood into the artery. Pressure rises (**systole**) and falls (**diastole**),
and the elastic wall **bulges and recoils** with it, like a balloon breathing in and out.
Below are the model's predictions for a healthy brachial artery.
"""
    )
    metrics(BASE, ["bp", "pulse_pressure", "cyclic_strain_pct", "pwv"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(pressure_fig(BASE), width="stretch")
    c2.plotly_chart(radius_fig(BASE), width="stretch")
    st.info(
        "**Key terms.** *Pulse pressure* = systolic − diastolic. *Stretch per beat* = how much the radius changes; "
        "smooth muscle cells sense this. *Pulse wave speed* = how fast the pressure wave travels along the artery. "
        "Stiffer walls carry it faster (c = √(E·h / ρ·D), the Moens–Korteweg equation)."
    )


def step_wall():
    st.markdown(
        """
### What is the wall made of?
Think of the wall as **springs working side by side**:

- **Elastin** is a soft, stretchy spring. It carries load from the very first bit of stretch.
- **Fibrillar collagen** is a *slack rope*. Its fibers are wavy (crimped) and carry nothing until the wall
  stretches past a threshold; then they pull tight and resist **strongly**.

The colored areas below are stacked: each color is the stress one component carries. The wall settles where the
stack meets the dotted line, the stress that blood pressure demands (Laplace's law: σ = P·R/h).
"""
    )
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(stress_fig(BASE_RATIOS, 1.0, BASE), width="stretch")
    with c2:
        share = BASE["load_share"]
        f = go.Figure(go.Bar(
            x=[100 * share["elastin"], 100 * share["fibrillar_collagen"],
               100 * (share["collagen_IV"] + share["laminin"] + share["collagen_VI"])],
            y=["Elastin", "Fibrillar collagen", "Basement membrane + col VI"], orientation="h",
            marker_color=["rgba(31,119,180,0.8)", "rgba(214,39,40,0.8)", "rgba(127,127,127,0.8)"]))
        st.plotly_chart(_layout(f, "Who carries the load in a healthy wall?", "% of wall stress", "", 280),
                        width="stretch")
        st.success("**Take-away:** this is why arteries get *stiffer the more you stretch them*. "
                   "At low pressure elastin dominates; at normal pressure collagen has joined in.")


def step_collagen():
    st.markdown("### Experiment 1 · Add collagen (fibrosis)")
    st.markdown("In **fibrosis**, cells deposit extra fibrillar collagen into the wall.")
    if not predict("pred_col", "What happens to the **pulse pressure** if collagen increases?",
                   ["it goes down", "it stays the same", "it goes up"], "it goes up",
                   "More collagen makes the wall stiffer, so it buffers each heartbeat less: systolic pressure "
                   "rises and diastolic falls."):
        return
    x = st.slider("Fibrillar collagen (× healthy amount)", 0.5, 3.0, 2.0, 0.1, key="col")
    s = sim(fibrillar_collagen=x)
    metrics(s, ["E", "pwv", "bp", "pulse_pressure", "cyclic_strain_pct"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(pressure_fig(s), width="stretch")
    c2.plotly_chart(stress_fig(dict(BASE_RATIOS, fibrillar_collagen=x), 1.0, s, 320), width="stretch")
    st.info("**Notice:** the red collagen band grows, so the wall reaches the required stress at a *smaller* stretch, "
            "on a steeper part of the curve. Steeper means stiffer, which means a faster pulse wave and a bigger pressure swing.")


def step_elastin():
    st.markdown("### Experiment 2 · Lose elastin (ageing)")
    st.markdown("With age, elastic fibers fragment and are not replaced. Let's remove elastin.")
    if not predict("pred_el", "With **less elastin**, at the same blood pressure the artery becomes…",
                   ["narrower and softer", "wider and softer", "wider and stiffer"], "wider and stiffer",
                   "Losing elastin sounds like it should make the wall softer, but the wall stretches further until "
                   "the stiff collagen takes over. Ageing arteries really do get larger *and* stiffer."):
        return
    x = st.slider("Elastin (× healthy amount)", 0.1, 1.0, 0.5, 0.05, key="el")
    s = sim(elastin=x)
    metrics(s, ["radius", "E", "pwv", "pulse_pressure"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(stress_fig(BASE_RATIOS, x, s, 360), width="stretch")
    with c2:
        share = s["load_share"]
        st.plotly_chart(pressure_fig(s), width="stretch")
        st.markdown(f"Collagen now carries **{100*share['fibrillar_collagen']:.0f} %** of the load "
                    f"(healthy: {100*BASE['load_share']['fibrillar_collagen']:.0f} %).")
    st.info("**Notice:** the operating point slides to the right (a wider artery) and onto the steep collagen region "
            "(a stiffer artery). This counter-intuitive result is why a simple 'average the stiffnesses' model fails.")


def step_signaling():
    st.markdown("### Experiment 3 · Change a signaling protein")
    st.markdown(
        "Five of the nine ECM proteins in our dataset (fibronectin, tenascin-C, osteopontin, thrombospondin, "
        "vitronectin) are **matricellular / adhesive**: they bind cell receptors (integrins) and change cell behavior, "
        "but form no load-bearing fibers.")
    if not predict("pred_sig", "If tenascin-C **triples**, what happens to blood pressure?",
                   ["it rises a lot", "it barely changes", "it falls a lot"], "it barely changes",
                   "Tenascin-C carries essentially no mechanical load. Its effects act through cell signaling "
                   "(e.g. migration, inflammation), which can *later* remodel the load-bearing matrix."):
        return
    x = st.slider("Tenascin-C (× healthy amount)", 0.5, 3.0, 3.0, 0.1, key="tn")
    s = sim(tenascin_C=x)
    metrics(s, ["E", "pwv", "bp", "pulse_pressure"])
    st.plotly_chart(pressure_fig(s), width="stretch")
    st.info("**Take-away:** in mechanobiology, ask *which* ECM component changed. Load-bearing proteins change "
            "the forces cells feel right away. Signaling proteins change how cells *respond*, and cells may then "
            "remodel the wall over weeks to months.")


def step_flow():
    st.markdown(
        """
### Blood flow and shear stress
Blood rubs against the endothelial cells lining the artery. That friction is the **wall shear stress (WSS)**,
one of the strongest mechanical signals in the vasculature. Low or reversing shear is linked to atherosclerosis.

Because flow pulses, the velocity profile is **not** the simple parabola from steady flow. Near the wall blood
slows and can even reverse during each beat. (The *Womersley number* α ≈ 3 here measures how pulsatile the flow is.)
"""
    )
    choice = st.radio("Artery to show", ["Healthy", "Fibrosis (2× collagen)", "Aged (50 % elastin)"], horizontal=True)
    s = {"Healthy": BASE, "Fibrosis (2× collagen)": sim(fibrillar_collagen=2.0),
         "Aged (50 % elastin)": sim(elastin=0.5)}[choice]
    phase = st.slider("Move through one heartbeat (%)", 0, 99, 12)
    i = int(phase / 100 * len(s["t"]))
    c1, c2 = st.columns(2)
    c1.plotly_chart(profile_fig(s, i), width="stretch")
    f = wss_fig(s, choice)
    f.add_vline(x=s["t"][i] * 1e3, line_color="black")
    c2.plotly_chart(f, width="stretch")
    metrics(s, ["radius", "wss_mean_dyn", "cyclic_strain_pct"])
    st.info("**Try this:** compare *Healthy* and *Aged*. The aged artery is wider, so the same blood flow produces "
            "**lower** shear stress. Its stiffer wall also stretches **less** per beat. Both cell types (endothelial "
            "and smooth muscle) now feel a different mechanical environment.")


def step_patients():
    stats, slides = load_data()
    mean = stats["mean"].to_dict()
    st.markdown(
        """
### Real patients
Our teammate's AI model reads **H&E-stained lung adenocarcinoma slides** (TCGA) and predicts how enriched each
ECM component is relative to other patients. What would an artery built with each patient's matrix look like?
"""
    )
    rows = []
    for _, r in slides.iterrows():
        ratios = {k: float(r[k]) / mean[k] for k in ECM_COMPONENTS}
        s = run(tuple(sorted(ratios.items())), 1.0)
        rows.append({"patient": r["case_id"], "fibrillar collagen (× avg)": ratios["fibrillar_collagen"],
                     "stiffness (kPa)": s["E"] / 1e3, "pulse wave speed (m/s)": s["pwv"],
                     "pulse pressure (mmHg)": s["pulse_pressure"]})
    df = pd.DataFrame(rows)
    st.dataframe(df.style.format(precision=2), width="stretch", hide_index=True)
    f = go.Figure(go.Scatter(x=df["fibrillar collagen (× avg)"], y=df["pulse wave speed (m/s)"], mode="markers+text",
                             text=df["patient"], textposition="top center", marker=dict(size=12, color=C_NOW)))
    st.plotly_chart(_layout(f, "More collagen → faster pulse wave", "fibrillar collagen (× cohort average)",
                            "pulse wave speed (m/s)", 340), width="stretch")
    st.info("**Notice:** real patients differ by only ~±15 % in collagen, so their arteries differ modestly. The "
            "fibrosis experiment (2×) was an exaggeration to make the effect easy to see. Also note: these values come "
            "from tumor tissue and elastin is not measured, so this is a *what-if* thought experiment.")
    st.caption("Values shown are RNA-derived enrichment scores for sample slides; model predictions will replace them.")


def step_wrapup():
    st.markdown(
        """
### Summary
| Change in the matrix | Wall | Blood pressure | What cells feel |
|---|---|---|---|
| ➕ Fibrillar collagen (fibrosis) | stiffer, slightly narrower | wider pulse pressure | less stretch per beat |
| ➖ Elastin (ageing) | **wider and stiffer** | wider pulse pressure | lower shear stress, less stretch |
| ➕ Signaling protein (e.g. tenascin-C) | unchanged | unchanged | different *signals*, not forces |

#### Final quiz
Same three questions as the start. How did you do?
"""
    )
    post = quiz("post")
    if all(a is not None for a in post):
        pre = st.session_state.get("pre", [None] * 3)
        c1, c2 = st.columns(2)
        c1.metric("Warm-up score", f"{score(pre)}/3")
        c2.metric("Final score", f"{score(post)}/3", f"{score(post) - score(pre):+d}")
        for i, (a, (q, _, c)) in enumerate(zip(post, QUIZ)):
            if a != c:
                st.warning(f"Q{i+1}: the answer is **{c}**.")
        if score(post) == 3:
            st.balloons()


def behind_the_model():
    with st.expander("🔬 Behind the model (for instructors and curious students)"):
        t1, t2, t3, t4 = st.tabs(["How it works", "Verification & validation", "Scaling sheet", "Assumptions"])
        with t1:
            st.markdown(
                """
1. **ECM → wall law.** Elastin, collagen IV, laminin, collagen VI act as linear springs; fibrillar collagen is
   recruited above a threshold stretch, then stiffens quadratically. Constants are calibrated to a healthy brachial artery.
2. **Equilibrium** at mean pressure (Laplace's law, thin incompressible wall) gives radius, thickness and incremental stiffness E.
3. **Pulse wave speed** (Moens–Korteweg) and characteristic impedance Z = ρc/A.
4. **3-element Windkessel** driven by a measured-shape inflow gives the pressure waveform.
5. **Linearized distension** gives the radius over the cycle.
6. **Womersley solution** gives the pulsatile velocity profile and wall shear stress.
"""
            )
        with t2:
            w1, w8 = verification.check_womersley(harmonic=1), verification.check_womersley(harmonic=8)
            pois, wk, mk = verification.check_poiseuille(), verification.check_windkessel(), verification.check_moens_korteweg()
            st.markdown("**Verification** (each solver vs an independent solution):")
            st.dataframe(pd.DataFrame([
                ["Steady flow vs Poiseuille", f"{100*pois['profile_rel_error']:.4f} %"],
                [f"Womersley vs finite differences, 1st harmonic", f"{100*w1['max_rel_error']:.3f} %"],
                [f"Womersley vs finite differences, 8th harmonic", f"{100*w8['max_rel_error']:.3f} %"],
                ["Windkessel mean pressure", f"{100*wk['mean_rel_error']:.4f} %"],
                ["Moens–Korteweg consistency", f"{100*mk['rel_error']:.4f} %"],
            ], columns=["check", "max error"]), width="stretch", hide_index=True)
            st.markdown("**Validation** (healthy model vs published human brachial data, not used as inputs):")
            rows = []
            for item in VALIDATION:
                m = BASE[item["key"]]
                z = abs(m - item["lit"]) / item["lit_sd"]
                rows.append([item["quantity"], f"{m:.1f}", f"{item['lit']:.1f} ± {item['lit_sd']:.1f}", item["unit"],
                             "✅" if z <= 1 else ("🟡" if z <= 2 else "❌"), item["source"]])
            st.dataframe(pd.DataFrame(rows, columns=["quantity", "model", "published", "unit", "fit", "source"]),
                         width="stretch", hide_index=True)
            st.caption("Known miss: cyclic diameter change is ~2× too high (thin, linearized wall; no smooth-muscle tone).")
        with t3:
            rows = []
            for name, table in [("Blood", BLOOD), ("Vessel", VESSEL), ("Hemodynamics", HEMO)]:
                for k, e in table.items():
                    rows.append([name, k, f"{e['value']:.4g}", e["unit"], "1:1", e["source"]])
            for k, e in LOAD_SHARE.items():
                rows.append(["Load share", LABEL[k], f"{e['value']:.4g}", "fraction", "1:1", e["source"]])
            df = pd.DataFrame(rows, columns=["group", "quantity", "value", "unit", "scale", "source"])
            st.dataframe(df, width="stretch", hide_index=True)
            st.download_button("Download scaling sheet (CSV)", df.to_csv(index=False), "scaling_sheet.csv")
        with t4:
            st.markdown(
                """
- ECM values are **relative gene-set enrichment** from lung tumor tissue, applied to an artery as a *what-if*.
- **Elastin is not predicted** by the H&E model; it is set by hand.
- Matricellular proteins are treated as non-load-bearing.
- Wall stretch at mean pressure (1.5) and the elastin/collagen load split (40/50 %) are **assumed**.
- Prescribed inflow; downstream bed stiffens with the wall; rigid-tube Womersley flow at the mean radius;
  Newtonian blood; no wave reflections.
"""
            )


STEPS = [
    ("Welcome", step_welcome),
    ("A healthy artery", step_healthy),
    ("What the wall is made of", step_wall),
    ("Experiment 1: collagen", step_collagen),
    ("Experiment 2: elastin", step_elastin),
    ("Experiment 3: signaling", step_signaling),
    ("Blood flow & shear", step_flow),
    ("Real patients", step_patients),
    ("Wrap-up & quiz", step_wrapup),
]

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
if "step" not in st.session_state:
    st.session_state.step = 0


def go_to(i):
    st.session_state.step = i


with st.sidebar:
    st.markdown("### Lesson steps")
    for i, (name, _) in enumerate(STEPS):
        mark = "▶️" if i == st.session_state.step else ("✅" if i < st.session_state.step else "▫️")
        st.button(f"{mark} {i}. {name}", key=f"nav{i}", on_click=go_to, args=(i,), width="stretch",
                  type="primary" if i == st.session_state.step else "tertiary")

step = st.session_state.step
st.title("🩸 From Matrix to Pulse")
st.caption("How the extracellular matrix of an artery shapes its mechanics, blood pressure and blood flow")
st.progress((step + 1) / len(STEPS), text=f"Step {step} of {len(STEPS) - 1} · {STEPS[step][0]}")

STEPS[step][1]()

st.divider()
b1, _, b2 = st.columns([1, 4, 1])
if step > 0:
    b1.button("← Back", on_click=go_to, args=(step - 1,), width="stretch")
if step < len(STEPS) - 1:
    b2.button("Next →", on_click=go_to, args=(step + 1,), type="primary", width="stretch")
if step == len(STEPS) - 1:
    behind_the_model()
