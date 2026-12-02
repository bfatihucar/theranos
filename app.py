"""
Theranos: Extracellular Matrix to Pulse — a guided mechanobiology lesson.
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

st.set_page_config(page_title="Theranos: Extracellular Matrix to Pulse", page_icon="🩸", layout="wide")
DATA = Path(__file__).parent / "ecm_model"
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
    """444 TCGA-LUAD slides with RNA-derived (ssGSEA) enrichment scores for 9 ECM components."""
    df = pd.read_csv(DATA / "groundtruth.csv")
    mean = df[ECM_COMPONENTS].mean()
    ratios = df[ECM_COMPONENTS] / mean
    rho = v(BLOOD, "rho")
    rows = []
    for _, r in ratios.iterrows():
        ws = wall.wall_state(r.to_dict())
        rows.append({"E_kPa": ws["E"] / 1e3, "pwv": wall.wave_speed(ws["E"], ws["radius"], ws["thickness"], rho),
                     "radius_mm": ws["radius"] * 1e3})
    cohort = pd.concat([df[["slide_id", "case_id", "split"]], ratios, pd.DataFrame(rows)], axis=1)
    return cohort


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
    ("An artery loses half of its elastin (as in ageing). At normal blood pressure it becomes…",
     ["narrower and softer", "wider and stiffer", "wider and softer", "unchanged"], "wider and stiffer"),
    ("Endothelial cells exposed to chronically LOW, oscillating shear stress tend to…",
     ["make more nitric oxide and stay quiet", "switch on inflammatory (NF-κB) programs", "stop sensing force",
      "turn into smooth muscle cells"], "switch on inflammatory (NF-κB) programs"),
    ("When blood flow through an artery stays high for weeks, the artery…",
     ["stiffens to resist the flow", "narrows to slow the blood", "widens until shear stress returns to normal",
      "does nothing; arteries are passive tubes"], "widens until shear stress returns to normal"),
]


def quiz(prefix):
    answers = []
    for i, (q, opts, _) in enumerate(QUIZ):
        answers.append(st.radio(f"**Q{i+1}.** {q}", opts, index=None, key=f"{prefix}_{i}"))
    return answers


def score(answers):
    return sum(a == c for a, (_, _, c) in zip(answers, QUIZ))


# ---------------------------------------------------------------------------
# Mechanobiology helpers
# ---------------------------------------------------------------------------
LOOP_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12];
  ecm [label="Extracellular matrix\\n(elastin, collagen, …)", fillcolor="#f4cccc"];
  mech [label="Wall mechanics\\n(stiffness, radius)", fillcolor="#fde9d9"];
  force [label="Forces on cells\\nshear stress · cyclic stretch\\n· matrix stiffness", fillcolor="#fff2cc"];
  sense [label="Mechanosensing\\nPiezo1, integrins,\\nPECAM-1/VE-cadherin", fillcolor="#d9ead3"];
  resp [label="Cell response\\nNO, inflammation,\\nYAP/TAZ, phenotype", fillcolor="#cfe2f3"];
  ecm -> mech -> force -> sense -> resp;
  resp -> ecm [label="  remodeling (weeks to years)", fontname="Helvetica", fontsize=11, color="#d62728", fontcolor="#d62728", constraint=false];
}
"""


def _pct(a, b):
    return float(round(100 * (a - b) / b)) + 0.0  # +0.0 avoids printing "-0"


def cell_view(s):
    """Translate the model's mechanical changes into literature-based directions of cell response."""
    d_wss, d_E, d_str = _pct(s["wss_mean_dyn"], BASE["wss_mean_dyn"]), _pct(s["E"], BASE["E"]), \
        _pct(s["cyclic_strain_pct"], BASE["cyclic_strain_pct"])
    st.markdown("#### 🔬 Cell's-eye view")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown(f"**Endothelial cell** (lines the lumen, senses shear)  \nMean shear stress: **{d_wss:+.0f} %**")
        if d_wss < -5:
            st.markdown("⬇️ Lower shear → less **KLF2/eNOS** (less nitric oxide), more **NF-κB** inflammatory "
                        "signaling: the *atheroprone* direction.")
        elif d_wss > 5:
            st.markdown("⬆️ Higher laminar shear → more **KLF2/eNOS/NO**: the *atheroprotective* direction.")
        else:
            st.markdown("➖ Shear essentially unchanged; the endothelium has nothing new to sense.")
    with c2.container(border=True):
        st.markdown(f"**Smooth muscle cell** (in the wall, senses stretch and stiffness)  \n"
                    f"Matrix stiffness: **{d_E:+.0f} %** · Stretch per beat: **{d_str:+.0f} %**")
        msgs = []
        if d_E > 5:
            msgs.append("⬆️ Stiffer matrix → integrins/focal adhesions pull harder, **YAP/TAZ** moves to the nucleus → "
                        "push toward a proliferative, matrix-producing *synthetic* phenotype.")
        if d_str < -5:
            msgs.append("⬇️ Less cyclic stretch: the rhythmic cue that helps keep these cells *contractile* weakens.")
        if not msgs:
            msgs.append("➖ Stiffness and stretch essentially unchanged.")
        st.markdown("  \n".join(msgs))
    st.caption("Arrows show the direction of change reported in the mechanobiology literature; the model computes "
               "the forces, not the gene expression.")


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def step_welcome():
    st.markdown(
        """
### Cells feel forces, and they rebuild their matrix in response
An artery wall is built from **extracellular matrix (ECM)**. Some ECM proteins carry load (elastin, collagen);
others mainly send signals to cells. The matrix sets the **forces** the cells experience, cells **sense** those
forces, and they **remodel** the matrix in return. In this ~15-minute lesson you will change the ECM of a medium-sized
artery (modeled on the human **brachial artery** in your upper arm) and follow that loop:
"""
    )
    st.graphviz_chart(LOOP_DOT, width="stretch")
    st.markdown(
        """
**By the end you should be able to:** (1) explain how elastin and collagen set wall stiffness, (2) predict which
forces endothelial and smooth muscle cells feel when the matrix changes and how they respond, and (3) describe how
arteries remodel to restore their mechanical set points.
"""
    )
    st.divider()
    st.markdown("#### Quick warm-up quiz (not graded)")
    st.caption("Answer what you think now. You'll see the same 3 questions at the end.")
    st.session_state.pre = quiz("pre")


def step_healthy():
    st.markdown(
        """
### The forces cells live with
Every heartbeat, pressure rises (**systole**) and falls (**diastole**) and the wall **bulges and recoils**.
Two cell types feel this in different ways:

- **Smooth muscle cells** in the wall are stretched and relaxed ~100,000 times a day (**cyclic stretch**).
- **Endothelial cells** lining the lumen are dragged by flowing blood (**shear stress**).
"""
    )
    metrics(BASE, ["bp", "cyclic_strain_pct", "wss_mean_dyn", "pwv"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(pressure_fig(BASE), width="stretch")
    c2.plotly_chart(radius_fig(BASE), width="stretch")
    st.info("These numbers are the **mechanical environment** that healthy cells are tuned to. In the next steps you "
            "will perturb it and ask: what do the cells notice?")


def step_mechanosensing():
    st.markdown("### How cells feel force")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown(
            """
#### 🌊 Endothelial cells → shear stress
- **Sensors:** the sugary **glycocalyx**, the **PECAM-1 / VE-cadherin / VEGFR2** junction complex, the ion
  channel **Piezo1**, and primary cilia.
- **Steady, high laminar shear:** transcription factors **KLF2/KLF4** rise, **eNOS** makes **nitric oxide (NO)**
  → vessel relaxes, stays anti-inflammatory and anti-thrombotic.
- **Low or oscillating shear** (branch points, curves): **NF-κB** turns on adhesion molecules (VCAM-1) → the
  *atheroprone* state where plaques form.
"""
        )
    with c2.container(border=True):
        st.markdown(
            """
#### 🧱 Smooth muscle cells → stretch and stiffness
- **Sensors:** **integrins** in focal adhesions (talin unfolds under force, recruiting vinculin),
  stretch-activated channels (**Piezo1**, TRP), and the actin cytoskeleton.
- **Stiff matrix:** more actomyosin tension → **YAP/TAZ** move into the nucleus → proliferation.
- **Phenotype switch:** healthy cells are *contractile*; abnormal stretch or a stiff matrix pushes them toward a
  *synthetic* state that migrates, divides and **secretes more collagen**.
"""
        )
    st.success("**Key idea:** the same matrix change can be *read* very differently by each cell type. "
               "From here on, every experiment ends with a **🔬 cell's-eye view**.")


def step_wall():
    st.markdown(
        """
### What is the wall made of?
Think of the wall as **springs working side by side**:

- **Elastin** is a soft, stretchy spring. It carries load from the very first bit of stretch.
- **Fibrillar collagen** is a *slack rope*. Its fibers are crimped and carry nothing until the wall stretches
  past a threshold; then they pull tight and resist **strongly**.

The colored areas are stacked: each color is the stress one component carries. The wall settles where the stack
meets the dotted line, the stress that blood pressure demands (Laplace's law: σ = P·R/h).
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
        st.success("**Take-away:** arteries get *stiffer the more you stretch them*. That stiffness is exactly what a "
                   "smooth muscle cell's integrins pull against.")


def step_collagen():
    st.markdown("### Experiment 1 · Add collagen (fibrosis)")
    st.markdown("In fibrosis, *synthetic* smooth muscle cells and fibroblasts deposit extra fibrillar collagen.")
    if not predict("pred_col", "What will the **smooth muscle cells** notice most?",
                   ["a softer matrix", "a stiffer matrix and less stretch", "much higher shear stress"],
                   "a stiffer matrix and less stretch",
                   "More collagen stiffens the wall, so it also stretches less per beat. (Shear also rises a little, "
                   "because the stiffer wall settles at a slightly smaller radius.)"):
        return
    x = st.slider("Fibrillar collagen (× healthy amount)", 0.5, 3.0, 2.0, 0.1, key="col")
    s = sim(fibrillar_collagen=x)
    metrics(s, ["E", "cyclic_strain_pct", "wss_mean_dyn", "pulse_pressure"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(stress_fig(dict(BASE_RATIOS, fibrillar_collagen=x), 1.0, s, 320), width="stretch")
    c2.plotly_chart(radius_fig(s), width="stretch")
    cell_view(s)
    st.warning("**A vicious cycle:** stiffer matrix → YAP/TAZ-driven synthetic phenotype → *more* collagen → even "
               "stiffer matrix. This positive feedback is one reason fibrosis and arterial stiffening progress.")


def step_elastin():
    st.markdown("### Experiment 2 · Lose elastin (ageing)")
    st.markdown("With age, elastic fibers fragment and adult cells barely make new elastin, so it is not replaced.")
    if not predict("pred_el", "With **less elastin**, at the same blood pressure the artery becomes…",
                   ["narrower and softer", "wider and softer", "wider and stiffer"], "wider and stiffer",
                   "The wall stretches further until the stiff collagen takes over. Ageing arteries really do get "
                   "larger *and* stiffer."):
        return
    x = st.slider("Elastin (× healthy amount)", 0.1, 1.0, 0.5, 0.05, key="el")
    s = sim(elastin=x)
    metrics(s, ["radius", "E", "wss_mean_dyn", "pulse_pressure"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(stress_fig(BASE_RATIOS, x, s, 360), width="stretch")
    c2.plotly_chart(wss_fig(s), width="stretch")
    cell_view(s)
    st.info("**Notice:** this one matrix change hits *both* cell types. The wider lumen lowers shear on the endothelium, "
            "and the stiffer, collagen-dominated wall changes what smooth muscle cells feel. This is one mechanical "
            "link between ageing and atherosclerosis risk.")


def step_signaling():
    st.markdown("### Experiment 3 · Change a signaling protein")
    st.markdown(
        "Five of the nine ECM proteins in our dataset are **matricellular / adhesive** (fibronectin, tenascin-C, "
        "osteopontin, thrombospondin, vitronectin). They form no load-bearing fibers; instead they bind cell "
        "receptors (mostly **integrins**) and change what cells do.")
    if not predict("pred_sig", "If tenascin-C **triples**, what happens to the forces on the cells right away?",
                   ["they rise a lot", "they barely change", "they fall a lot"], "they barely change",
                   "Tenascin-C carries essentially no mechanical load, so the forces stay the same. Its effects "
                   "are biochemical."):
        return
    x = st.slider("Tenascin-C (× healthy amount)", 0.5, 3.0, 3.0, 0.1, key="tn")
    s = sim(tenascin_C=x)
    metrics(s, ["E", "cyclic_strain_pct", "wss_mean_dyn", "pulse_pressure"])
    cell_view(s)
    st.markdown(
        """
**So what *do* these proteins do?** They change how cells *respond*, which can rebuild the mechanics later:

| Protein | Signaling role (examples) |
|---|---|
| **Thrombospondin-1** | activates latent **TGF-β** → cells make more collagen (a route to fibrosis) |
| **Tenascin-C** | weakens focal adhesions (de-adhesive) → cells migrate; rises after injury and with high stretch |
| **Osteopontin** | integrin ligand promoting smooth muscle migration, inflammation, vascular calcification |
| **Fibronectin** | integrin ligand that supports the *synthetic* smooth muscle phenotype; template for collagen assembly |
"""
    )
    st.success("**Take-away:** load-bearing ECM changes the forces *now*; signaling ECM changes the cells' *response*, "
               "which then remodels the load-bearing matrix over weeks to months.")


def step_flow():
    st.markdown(
        """
### Inside the artery: what the endothelium feels
Because flow pulses, the velocity profile is **not** a steady parabola. During each beat, blood near the wall slows
and briefly **reverses**. Endothelial cells read both the *size* of the shear and its *direction changes*;
oscillating shear is a hallmark of plaque-prone regions.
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
    st.caption("Tip: slide to ~35 % of the beat to see near-wall flow reversal (negative shear).")


def step_remodeling():
    st.markdown(
        """
### Cells fight back: remodeling to a set point
Arteries are not passive tubes. Endothelial cells act like a **shear-stress thermostat**: if blood flow stays high
for weeks, they release NO and signal the wall to **widen** until shear returns to its set point. If flow drops,
the artery narrows. Because shear scales as τ ∝ Q / R³, restoring it needs R to grow as Q^(1/3).
"""
    )
    from physics import womersley, windkessel
    rho, mu = v(BLOOD, "rho"), v(BLOOD, "mu")
    R0 = BASE["radius"]
    f = st.slider("Chronic change in blood flow (× normal), e.g. from regular exercise", 0.5, 3.0, 1.5, 0.1)
    t, Q, T = windkessel.inflow_waveform(Q_mean=v(HEMO, "Q_mean") * f)
    before = womersley.solve(Q, T, R0, rho, mu)
    R1 = R0 * f ** (1 / 3)
    after = womersley.solve(Q, T, R1, rho, mu)
    c = st.columns(4)
    c[0].metric("Shear set point", f"{BASE['wss_mean_dyn']:.1f} dyn/cm²")
    c[1].metric("Day 1 (no remodeling)", f"{before['tau'].mean()/DYN_CM2:.1f} dyn/cm²",
                f"{_pct(before['tau'].mean()/DYN_CM2, BASE['wss_mean_dyn']):+.0f} %", delta_color="off")
    c[2].metric("Weeks later: radius", f"{R1*1e3:.2f} mm", f"{(R1-R0)*1e3:+.2f} mm", delta_color="off")
    c[3].metric("Weeks later: shear", f"{after['tau'].mean()/DYN_CM2:.1f} dyn/cm²",
                f"{_pct(after['tau'].mean()/DYN_CM2, BASE['wss_mean_dyn']):+.0f} %", delta_color="off")
    fig = go.Figure()
    tm = t * 1e3
    fig.add_scatter(x=tm, y=BASE["tau"] / DYN_CM2, name="normal flow", line=dict(color=C_BASE, dash="dash"))
    fig.add_scatter(x=tm, y=before["tau"] / DYN_CM2, name="day 1: new flow, old radius", line=dict(color=C_NOW, width=3))
    fig.add_scatter(x=tm, y=after["tau"] / DYN_CM2, name="after remodeling", line=dict(color="#2ca02c", width=3))
    st.plotly_chart(_layout(fig, "Shear stress before and after remodeling", "time within one heartbeat (ms)",
                            "dyn/cm²"), width="stretch")
    st.info("**Real-world check:** in racquet-sport athletes, the brachial artery of the playing arm is wider "
            "(4.9 mm) than in the other arm (4.3 mm) (Rowley et al., 2011). That is a local, flow-driven remodeling "
            "response. Arteries also thicken their walls under high pressure to bring **wall stress** back to its set "
            "point; that is the smooth-muscle side of the same idea.")
    st.warning("**When the thermostat fails:** with endothelial dysfunction (low NO) or an already stiff, "
               "collagen-rich wall, remodeling is impaired, and abnormal forces persist and drive disease.")


def step_patients():
    cohort = load_data()
    st.markdown(
        f"""
### Real patients
Our image model reads **H&E-stained lung adenocarcinoma slides** and estimates how enriched each ECM component is.
It learns from RNA-derived enrichment scores for **{len(cohort)} TCGA lung adenocarcinoma patients**; those scores
are what you see here, each expressed relative to the average patient (1.0 = average).

What would an artery built from each patient's matrix feel like?
"""
    )
    order = cohort.sort_values("fibrillar_collagen", ascending=False).reset_index(drop=True)
    labels = [f"{r.case_id} · fibrillar collagen {r.fibrillar_collagen:.2f}×" for r in order.itertuples()]
    pick = st.selectbox("Choose a patient (sorted from most to least fibrillar collagen)", range(len(order)),
                        format_func=lambda i: labels[i], index=0)
    p = order.iloc[pick]
    ratios = {k: float(p[k]) for k in ECM_COMPONENTS}
    s = run(tuple(sorted(ratios.items())), 1.0)

    c1, c2 = st.columns(2)
    load_bearing = {k for k in ECM_COMPONENTS if LOAD_SHARE[k]["value"] > 0}
    f = go.Figure(go.Bar(
        x=[ratios[k] for k in ECM_COMPONENTS], y=[LABEL[k] for k in ECM_COMPONENTS], orientation="h",
        marker_color=["rgba(214,39,40,0.8)" if k in load_bearing else "rgba(31,119,180,0.8)" for k in ECM_COMPONENTS]))
    f.add_vline(x=1.0, line_dash="dash", line_color="black", annotation_text="average patient")
    f.update_xaxes(range=[0.7, 1.3])
    c1.plotly_chart(_layout(f, f"Matrix of {p['case_id']} (red: load-bearing · blue: signaling)",
                            "enrichment (× average)", "", 380), width="stretch")
    f = go.Figure()
    f.add_scatter(x=cohort["fibrillar_collagen"], y=cohort["pwv"], mode="markers", name="all patients",
                  marker=dict(color="rgba(127,127,127,0.35)", size=6))
    f.add_scatter(x=[p["fibrillar_collagen"]], y=[p["pwv"]], mode="markers", name=p["case_id"],
                  marker=dict(color=C_NOW, size=16, line=dict(color="black", width=1)))
    c2.plotly_chart(_layout(f, "Where this patient sits in the cohort", "fibrillar collagen (× average)",
                            "pulse wave speed (m/s)", 380), width="stretch")

    metrics(s, ["E", "pwv", "cyclic_strain_pct", "wss_mean_dyn"])
    cell_view(s)
    sig = max(["tenascin_C", "thrombospondin", "osteopontin", "fibronectin", "vitronectin"], key=lambda k: ratios[k])
    st.markdown(f"**Signaling readout:** this patient's most enriched signaling protein is **{LABEL[sig]}** "
                f"({ratios[sig]:.2f}× average), a hint about how strongly cells are being pushed to remodel.")
    st.info(f"**Notice:** across all {len(cohort)} patients, fibrillar collagen ranges only "
            f"{cohort['fibrillar_collagen'].min():.2f}–{cohort['fibrillar_collagen'].max():.2f}× the average, so real "
            "arteries would differ modestly. The experiments above exaggerated the changes to make them visible. These "
            "scores come from tumor tissue and elastin is not measured, so this is a *what-if* thought experiment.")


def step_wrapup():
    st.markdown(
        """
### Summary
| Matrix change | What the wall does | Endothelial cell | Smooth muscle cell |
|---|---|---|---|
| ➕ Fibrillar collagen (fibrosis) | stiffer, slightly narrower, stretches less | slightly higher shear | stiffer matrix → YAP/TAZ, synthetic, makes more collagen (vicious cycle) |
| ➖ Elastin (ageing) | **wider and stiffer** | lower shear → less NO, more inflammation | collagen-dominated, stiffer environment |
| ➕ Signaling protein (e.g. tenascin-C) | unchanged (for now) | – | altered adhesion and migration → remodeling later |
| ➕ Chronic blood flow | widens over weeks | senses high shear → NO → triggers remodeling | rebuilds the wall to the new size |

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
        t1, t2, t3, t4, t5 = st.tabs(["How it works", "Verification & validation", "Scaling sheet", "Assumptions", "Mechanobiology reading"])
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
                ["Womersley vs finite differences, 1st harmonic", f"{100*w1['max_rel_error']:.3f} %"],
                ["Womersley vs finite differences, 8th harmonic", f"{100*w8['max_rel_error']:.3f} %"],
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
- **Elastin is not among the nine ECM components** in our dataset; it is set by hand.
- Matricellular proteins are treated as non-load-bearing.
- Wall stretch at mean pressure (1.5) and the elastin/collagen load split (40/50 %) are **assumed**.
- Prescribed inflow; downstream bed stiffens with the wall; rigid-tube Womersley flow at the mean radius;
  Newtonian blood; no wave reflections.
- Cell responses in the "cell's-eye view" are **directions reported in the literature**, not model outputs.
- The remodeling step uses the classic shear set-point rule (R ∝ Q^(1/3)) with the wall otherwise unchanged.
"""
            )
        with t5:
            st.markdown(
                """
- Chiu JJ, Chien S. Effects of disturbed flow on vascular endothelium. *Physiol Rev* 2011;91:327–387.
- Tzima E et al. A mechanosensory complex that mediates the endothelial cell response to fluid shear stress. *Nature* 2005;437:426–431.
- Li J et al. Piezo1 integration of vascular architecture with physiological force. *Nature* 2014;515:279–282.
- Dupont S et al. Role of YAP/TAZ in mechanotransduction. *Nature* 2011;474:179–183.
- Humphrey JD, Dufresne ER, Schwartz MA. Mechanotransduction and extracellular matrix homeostasis. *Nat Rev Mol Cell Biol* 2014;15:802–812.
- Kamiya A, Togawa T. Adaptive regulation of wall shear stress to flow change in the canine carotid artery. *Am J Physiol* 1980;239:H14–H21.
- Rowley NJ et al. Exercise and arterial adaptation in humans. *J Appl Physiol* 2011;110:1190–1195.
"""
            )


STEPS = [
    ("Welcome", step_welcome),
    ("Forces cells live with", step_healthy),
    ("How cells feel force", step_mechanosensing),
    ("What the wall is made of", step_wall),
    ("Experiment 1: collagen", step_collagen),
    ("Experiment 2: elastin", step_elastin),
    ("Experiment 3: signaling", step_signaling),
    ("Inside the artery", step_flow),
    ("Cells fight back", step_remodeling),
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
st.title("🩸 Theranos: Extracellular Matrix to Pulse")
st.caption("A mechanobiology lesson: how the matrix sets the forces on vascular cells, and how cells answer back")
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
