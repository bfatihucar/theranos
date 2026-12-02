# Theranos: Extracellular Matrix to Pulse

**From a tissue slide to the forces a cell feels.** A teaching project for BME 5420 *Mechanobiology* (The Ohio State University, Autumn 2026).

> **Live lesson:** [https://theranos.streamlit.app] · **Run it yourself:** see [Quick start](#quick-start)

This repository is meant to be **read and reused by future students**. It shows, end to end, how you can go from a
picture of tissue to a quantitative, testable statement about the mechanical environment of cells, and it is honest
about where each step is strong and where it is weak.

---

## Contents
1. [The big idea](#1-the-big-idea)
2. [Quick start](#quick-start)
3. [Project map](#3-project-map)
4. [Part 1: H&E slide → ECM composition](#4-part-1-he-slide--ecm-composition)
5. [Part 2: ECM composition → forces on cells](#5-part-2-ecm-composition--forces-on-cells)
6. [How we know Part 2 works](#6-how-we-know-part-2-works)
7. [Assumptions and limitations](#7-assumptions-and-limitations)
8. [The lesson, step by step](#8-the-lesson-step-by-step)
9. [Ideas for future students](#9-ideas-for-future-students)
10. [Glossary](#10-glossary)
11. [References](#11-references)

---

## 1. The big idea

Cells live inside the **extracellular matrix (ECM)**. The matrix does two very different jobs:

- **It carries load.** Elastin and collagen set how stiff a tissue is, which sets the **forces** cells feel.
- **It sends signals.** Matricellular proteins (fibronectin, tenascin-C, osteopontin, thrombospondin, vitronectin)
  bind integrins and change what cells *do*, without carrying much load.

Cells **sense** those forces (mechanotransduction) and **respond**, often by rebuilding the matrix. That closes a loop:

```mermaid
flowchart LR
    A["Extracellular matrix<br/>elastin, collagen, ..."] --> B["Wall mechanics<br/>stiffness, radius"]
    B --> C["Forces on cells<br/>shear stress, cyclic stretch,<br/>matrix stiffness"]
    C --> D["Mechanosensing<br/>Piezo1, integrins,<br/>PECAM-1/VE-cadherin"]
    D --> E["Cell response<br/>NO, inflammation,<br/>YAP/TAZ, phenotype"]
    E -- "remodeling (weeks to years)" --> A
```

Our project walks around this loop using an artery as the example tissue:

1. **Part 1** reads an H&E slide and estimates the ECM composition.
2. **Part 2** turns that composition into the forces on vascular cells and how those cells would respond.
3. The result is an **interactive ~15-minute lesson** for advanced undergraduates.

---

## Quick start

**Just want to learn?** Open the live lesson link above. No installation needed.

**Want to run or change the lesson?** You need Python 3.10–3.12.

```bash
git clone https://github.com/bfatihucar/theranos.git
cd theranos
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt pytest
python -m pytest -q                  # 9 tests should pass
python -m streamlit run app.py       # opens http://localhost:8501
```

> On macOS with Homebrew Python, always use a virtual environment as above; installing packages globally is blocked.
> If an install fails on a very new Python (e.g. 3.14), recreate the environment with Python 3.12.

**Want to train the image model (Part 1)?** That needs an NVIDIA GPU and the TCGA data; see
[`ecm_model/README.md`](ecm_model/README.md).

---

## 3. Project map

```
theranos/
├── app.py                     # Part 2: the Streamlit lesson (11 guided steps)
├── physics/                   # Part 2: the model, one idea per file
│   ├── params.py              #   every parameter, with its source and DOI  ← start here
│   ├── wall.py                #   ECM → nonlinear wall → stiffness, radius
│   ├── windkessel.py          #   heartbeat → blood pressure waveform
│   ├── womersley.py           #   pulsatile flow → velocity profile, wall shear stress
│   ├── simulate.py            #   runs the whole chain in one call
│   └── verification.py        #   independent checks, incl. a finite-difference solver
├── tests/test_verification.py # 9 automated checks (pytest)
├── ecm_model/                 # Part 1: H&E slide → ECM composition
│   ├── README.md              #   full instructions for Part 1
│   ├── ssgseascoring.py       #   RNA → 9 ECM gene-set scores
│   ├── normalizessgsea.py     #   scores → relative composition (rows sum to 1)
│   ├── luadfolds.py           #   train / validation / test splits
│   ├── TrainModel             #   graph attention network training (Python script, no extension)
│   ├── infmech.py             #   inference on a new slide
│   ├── fold_1_best_model.pt   #   trained weights (fold 1)
│   ├── groundtruth.csv        #   ECM scores for 444 patients ← the lesson reads this file
│   └── Regression_Results_Word.docx  # model performance report
└── requirements.txt           # packages for the lesson (Part 2 only)
```

The only connection between the two parts is **`ecm_model/groundtruth.csv`**: one row per patient, nine ECM columns.

---

## 4. Part 1: H&E slide → ECM composition

*Full details, commands and requirements: [`ecm_model/README.md`](ecm_model/README.md).*

**Data.** 444 lung adenocarcinoma patients from TCGA (TCGA-LUAD), each with an H&E whole-slide image and bulk
RNA-seq.

**Labels: what "ECM composition" means here.** For each patient we score nine ECM gene sets with
single-sample GSEA (ssGSEA). Each gene set contains the ECM genes **and the integrins that bind them**, e.g.
fibrillar collagen = *COL1A1, COL1A2, COL3A1, … + ITGA1, ITGA2, ITGA10, ITGA11, ITGB1*. So each score reflects a
matrix protein *and* the cell's machinery for sensing it, which is a nice mechanobiology detail. The nine scores are
then divided by their sum, so they describe **relative** composition, not absolute protein amounts.

**Model.** Each slide is cut into patches, and each patch is embedded with the pathology foundation model UNI2-h
(1,536 features). Up to 2,048 patches become nodes of a graph (connected when their embeddings are similar). Two
graph-attention layers plus multi-head attention pool them into one slide vector, and a decoder predicts the nine
scores.

**How well does it work? Read this carefully; it is a great lesson in its own right.**

| Metric (mean over 5 folds) | Typical value | What it tells you |
|---|---|---|
| Mean absolute error | ≈ 0.006–0.013 | Looks tiny… |
| Spread of the labels between patients | only ≈ 2–6 % of the mean | …but the labels barely vary, so "tiny" is not impressive |
| R² | **negative for all 9 targets** | Predictions are worse than just guessing the average patient |
| Pearson r | −0.19 to +0.21 (best: collagen IV) | Little patient-to-patient ordering is captured |

In short: the predictions *look* close to the ground truth because every patient is close to the average. The model
does not yet tell patients apart. **For this reason the lesson uses the RNA-derived ground-truth scores, not the
image-model predictions.** Improving this is the first idea in [Section 9](#9-ideas-for-future-students).

> **Takeaway for any ML project:** always compare your error to the natural spread of the data (R², correlation),
> not just to zero.

---

## 5. Part 2: ECM composition → forces on cells

This is the mechanobiology core. The model answers: *if an artery wall had this patient's matrix, what forces
would its cells feel, and how would they respond?* We model a medium muscular artery using human **brachial artery**
data (the artery in your upper arm, where blood pressure is measured).

### Step 1: Sort the matrix by job

| Group | Components | Role in the model |
|---|---|---|
| **Load-bearing fibers** | fibrillar collagen (I/III), elastin* | carry most of the wall stress |
| **Basement membrane / microfibrils** | collagen IV, laminin, collagen VI | carry a small share |
| **Matricellular / adhesive** | fibronectin, tenascin-C, osteopontin, thrombospondin, vitronectin | **no load**; they signal to cells |

\*Elastin is not among the nine gene sets, so in the lesson students set it by hand.

Each patient's score is divided by the cohort average, so **1.0 = average patient** and 1.10 = 10 % more.

### Step 2: Matrix → wall stiffness (`physics/wall.py`)

Picture the wall as **springs working side by side**:

- **Elastin** is a soft rubber band: linear, and it carries load from the first bit of stretch.
- **Collagen** is a slack rope: its fibers are crimped (wavy) and carry nothing until the wall is stretched past
  λ_r ≈ 1.31, then they pull tight and stiffen quickly (*fiber recruitment*, Roach & Burton 1957).

$$\sigma(\lambda) = \underbrace{k_{el}\,(\lambda-1)}_{\text{elastin}} + \underbrace{\textstyle\sum k_i\,(\lambda-1)}_{\text{basement membrane}} + \underbrace{k_c\,(\lambda-\lambda_r)^2}_{\text{collagen, only if }\lambda>\lambda_r}$$

Each term is multiplied by that component's enrichment from Part 1. Blood pressure stretches the wall until the
springs push back hard enough, which is **Laplace's law** for a thin tube:

$$\sigma = \frac{P\,R}{h}$$

Solving these two together gives the wall's **stretch, radius, thickness**, and its **incremental stiffness**
$E = \lambda\, d\sigma/d\lambda$, the stiffness a smooth muscle cell's integrins pull against.

The constants *k* are not guessed. They are **calibrated** so that an average patient reproduces a healthy brachial
artery (radius, thickness, stiffness and load shares in `physics/params.py`).

> **Why nonlinear?** With a simple weighted average of stiffnesses, losing elastin would make the wall *softer*.
> Real ageing arteries get **wider and stiffer**: the wall stretches further until the stiff collagen takes over.
> The recruitment model gets this right; it is a nice example of a model's structure carrying the biology.

### Step 3: Stiffness → the forces cells feel

| Force | Cell that senses it | Main sensors | Law used | File |
|---|---|---|---|---|
| **Matrix stiffness** | smooth muscle cell | integrins, focal adhesions (talin), YAP/TAZ | E = λ dσ/dλ | `wall.py` |
| **Cyclic stretch** (per heartbeat) | smooth muscle cell | Piezo1, TRP channels, cytoskeleton | linearized Laplace: ΔR = ΔP·R²/(E·h) | `wall.py` |
| **Wall shear stress** | endothelial cell | glycocalyx, PECAM-1/VE-cadherin/VEGFR2, Piezo1, cilia | Womersley flow + τ = −μ ∂u/∂r | `womersley.py` |

To get there we also compute (as realism checks):
- **Pulse wave speed**, Moens–Korteweg: $c = \sqrt{E h / \rho D}$. This is the clinical measure of arterial stiffness.
- **Blood pressure waveform**, 3-element Windkessel (an RC-circuit analogy of the circulation), in `windkessel.py`.
- **Pulsatile velocity profile**: Womersley's exact solution of the Navier–Stokes equations for a pulsing tube
  (Womersley number α ≈ 3.1 here), in `womersley.py`.

### Step 4: Forces → cell responses (from the literature)

The model computes **forces**; the **responses** are the well-established directions from the mechanobiology
literature, which the lesson shows in a "cell's-eye view" panel:

| Change in force | Cell | Expected response |
|---|---|---|
| Stiffer matrix ↑ | smooth muscle | YAP/TAZ to the nucleus → *contractile → synthetic* switch → more collagen (**vicious cycle**) |
| Less cyclic stretch ↓ | smooth muscle | weaker cue for the contractile phenotype |
| Lower shear ↓ | endothelium | less KLF2/eNOS/NO, more NF-κB → inflammatory, **atheroprone** |
| Higher laminar shear ↑ | endothelium | more KLF2/eNOS/NO → **atheroprotective** |
| More thrombospondin-1 | many | activates latent TGF-β → collagen synthesis (route to fibrosis) |

### Step 5: Cells fight back (remodeling)

Arteries keep their forces near a **set point**. If flow stays high, endothelial cells signal the artery to widen
until shear returns to normal. Since τ ∝ Q/R³, the radius grows as Q^(1/3) (Kamiya & Togawa 1980). Real data
agree: in racquet-sport players, the brachial artery of the playing arm is wider than in the other arm (Rowley et al. 2011).

### What happens in the model (healthy vs. two diseases)

| | Healthy | Fibrosis (2× collagen) | Ageing (50 % elastin) |
|---|---|---|---|
| Wall stiffness | 458 kPa | 583 kPa | 522 kPa |
| Pulse wave speed | 7.4 m/s | 8.7 m/s | 7.7 m/s |
| Pulse pressure | 40 mmHg | 51 mmHg | 42 mmHg |
| Radius | 2.05 mm | 1.97 mm | 2.10 mm |
| Stretch per beat | 4.7 % | 4.3 % | 4.6 % |
| Mean shear stress | 4.3 dyn/cm² | 4.9 dyn/cm² | 4.0 dyn/cm² |
| Collagen share of load | 50 % | 52 % | 69 % |

---

## 6. How we know Part 2 works

We separate two questions, as any modeling project should:

**Verification: are we solving the equations correctly?** (`physics/verification.py`, run by `pytest`)

| Check | Compared against | Max error |
|---|---|---|
| Steady flow | Poiseuille's analytic solution | ~0 % |
| Pulsatile flow, 1st harmonic | our own finite-difference (Crank–Nicolson) solver | 0.001 % |
| Pulsatile flow, 8th harmonic | finite-difference solver | 0.36 % |
| Windkessel mean pressure | Q̄·(Z_c + R) | ~0 % |
| Wave speed | Moens–Korteweg vs. compliance formula | ~0 % |
| Behavior | more collagen → stiffer; less elastin → wider *and* stiffer; signaling proteins → no change | passes |

**Validation: are we solving the right equations?** We compare the healthy model with human brachial measurements
that were **not** used to build it:

| Quantity | Model | Published (mean ± SD) | Agreement |
|---|---|---|---|
| Mean wall shear stress | 4.3 dyn/cm² | 5.0 ± 2.0 (Dammers 2002) | ✅ |
| Peak wall shear stress | 32 dyn/cm² | 30 ± 7 (Dammers 2002) | ✅ |
| Peak wall shear stress | 32 dyn/cm² | 37 ± 13 (Gnasso 2001) | ✅ |
| Diameter change per beat | 4.7 % | 2.0 ± 0.2 % (Balzer 2007) | ❌ ~2× too high |

The miss is informative: a thin, linear wall with no smooth-muscle tone is too stretchy locally. Fixing it is a good
student project.

---

## 7. Assumptions and limitations

Please read these before reusing any number:

- **Tumor matrix, applied to an artery.** The ECM scores come from lung adenocarcinoma tissue. Applying them to an
  artery is a deliberate *what-if* for teaching, not a clinical prediction.
- **Relative, not absolute.** Scores are relative gene-set enrichment (RNA), not protein amounts. Patients differ by
  only ±~15 % in collagen, so real patients look similar; the lesson's experiments exaggerate changes on purpose.
- **Elastin is not measured**; it is a manual input.
- **Assumed values** (no direct human brachial source found): wall stretch at mean pressure (1.5) and the
  elastin/collagen load split (40 % / 50 %). Everything else in `physics/params.py` has a source and DOI.
- **Fitted value**: the downstream time constant (3 s) is tuned so the healthy artery reads ~120/80 mmHg.
- **Simplifications**: thin-walled, linearized distension; no smooth-muscle tone; no wave reflections; Newtonian
  blood; the rest of the circulation stiffens along with this artery; a fixed inflow waveform.
- **Cell responses are not simulated**; they are literature-based directions shown next to computed forces.
- **Educational use only.** Nothing here is for clinical decisions.

---

## 8. The lesson, step by step

| # | Step | What students do | Mechanobiology idea |
|---|---|---|---|
| 0 | Welcome | warm-up quiz (3 questions) | the force → cell → matrix loop |
| 1 | Forces cells live with | see pressure and wall motion | shear vs. cyclic stretch |
| 2 | How cells feel force | read about sensors | mechanosensors of each cell type |
| 3 | What the wall is made of | explore the stress–stretch plot | elastin vs. collagen recruitment |
| 4 | Experiment 1: collagen | **predict**, then add collagen | stiffness → YAP/TAZ, vicious cycle |
| 5 | Experiment 2: elastin | **predict**, then remove elastin | ageing: wider *and* stiffer, low shear |
| 6 | Experiment 3: signaling | **predict**, then triple tenascin-C | load-bearing vs. signaling ECM |
| 7 | Inside the artery | scrub through a heartbeat | oscillating shear on the endothelium |
| 8 | Cells fight back | raise blood flow | remodeling to a shear set point |
| 9 | Real patients | pick any of 444 patients | from a real matrix to forces |
| 10 | Wrap-up | same quiz again, see improvement | summary table |

A collapsible **"Behind the model"** section on the last step shows verification, validation, the full
scaling sheet (downloadable CSV), assumptions, and a reading list. Instructors can use the pre/post quiz scores as
quick evidence of learning.

---

## 9. Ideas for future students

Pick one and you have a semester project:

1. **Make the image model tell patients apart.** Try predicting rank or z-scores instead of row-normalized values,
   predicting each gene set separately, using more patches, or a simpler baseline (e.g. a linear model on mean
   UNI2-h embeddings) to see what signal exists at all.
2. **Add elastin** (ELN, FBN1, FBLN5, LOX…) as a tenth gene set so it no longer needs to be set by hand.
3. **Fix the distension miss.** Add smooth-muscle tone (an active stress term) or a thick-walled wall model, and
   re-check against Balzer et al.
4. **Simulate remodeling over time.** Let collagen grow with stiffness (the vicious cycle) or radius adapt to shear,
   year by year, and watch an artery age.
5. **Model a mechanotransduction pathway.** Replace the literature arrows with a small model, e.g. YAP/TAZ nuclear
   fraction vs. substrate stiffness, or KLF2 vs. shear.
6. **Use the right tissue.** Apply the same pipeline to an artery dataset (e.g. GTEx artery RNA-seq) instead of tumor
   tissue.
7. **Add wave reflections** with a 1D network model to get realistic pressure shapes.

When you change parameters, edit only `physics/params.py`, keep the `source` field honest, and rerun `pytest`.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **ECM** | extracellular matrix: the protein network around cells |
| **Matricellular protein** | ECM protein that signals to cells (via integrins) rather than carrying load |
| **ssGSEA** | single-sample gene set enrichment analysis: scores how active a set of genes is in one sample |
| **Stretch λ** | current radius ÷ unloaded radius |
| **Incremental stiffness E** | slope of the stress–stretch curve at the operating point |
| **Laplace's law** | wall stress = pressure × radius ÷ thickness |
| **Pulse wave speed** | how fast the pressure pulse travels along the artery; higher = stiffer |
| **Pulse pressure** | systolic − diastolic pressure |
| **Wall shear stress (WSS)** | frictional drag of blood on the endothelium, in dyn/cm² |
| **Womersley number α** | how pulsatile the flow is (inertia vs. viscosity) |
| **Windkessel** | circuit analogy where arteries act as a capacitor that smooths each heartbeat |
| **YAP/TAZ** | transcriptional co-activators that enter the nucleus on stiff matrices |
| **KLF2 / eNOS / NO** | shear-activated, protective endothelial program |
| **NF-κB** | inflammatory program switched on by low or oscillating shear |
| **Contractile vs. synthetic** | the two main smooth muscle phenotypes: contracting vs. migrating, dividing, matrix-secreting |

---

## 11. References

**Model parameters and validation** (full list with DOIs in `physics/params.py`)
- Bank AJ et al. *Circulation* 1996;94:3263, doi:10.1161/01.cir.94.12.3263 (in vivo brachial wall mechanics, collagen recruitment)
- Roach MR, Burton AC. *Can J Biochem Physiol* 1957;35:681, doi:10.1139/o57-080 (elastin and collagen in arterial elasticity)
- Rowley NJ et al. *J Appl Physiol* 2011;110:1190, doi:10.1152/japplphysiol.01371.2010 (brachial diameter, wall thickness, athletes)
- Gordin D et al. *Diabetologia* 2007;50:1808, doi:10.1007/s00125-007-0730-0 (brachial pulse wave velocity)
- Dammers R et al. *Ultrasound Med Biol* 2002;28:1015, doi:10.1016/s0301-5629(02)00544-6 (brachial wall shear stress)
- Gnasso A et al. *Atherosclerosis* 2001;156:171, doi:10.1016/s0021-9150(00)00617-1 (brachial wall shear stress)
- Balzer J et al. *VASA* 2007;36:100, doi:10.1024/0301-1526.36.2.100 (brachial distension)
- Cho YI, Kensey KR. *Biorheology* 1991;28:241, doi:10.3233/bir-1991-283-415 (blood viscosity)
- Womersley JR. *J Physiol* 1955;127:553 (pulsatile flow in tubes)

**Mechanobiology background**
- Chiu JJ, Chien S. Effects of disturbed flow on vascular endothelium. *Physiol Rev* 2011;91:327–387.
- Tzima E et al. A mechanosensory complex that mediates the endothelial cell response to fluid shear stress. *Nature* 2005;437:426–431.
- Li J et al. Piezo1 integration of vascular architecture with physiological force. *Nature* 2014;515:279–282.
- Dupont S et al. Role of YAP/TAZ in mechanotransduction. *Nature* 2011;474:179–183.
- Humphrey JD, Dufresne ER, Schwartz MA. Mechanotransduction and extracellular matrix homeostasis. *Nat Rev Mol Cell Biol* 2014;15:802–812.
- Kamiya A, Togawa T. Adaptive regulation of wall shear stress to flow change in the canine carotid artery. *Am J Physiol* 1980;239:H14–H21.

**Data and tools**
- The Cancer Genome Atlas, lung adenocarcinoma (TCGA-LUAD).
- UNI2-h pathology foundation model, MahmoodLab (Hugging Face: MahmoodLab/UNI2-h).
- Streamlit, NumPy, SciPy, pandas, Plotly; PyTorch and PyTorch Geometric for Part 1.

---

*Built for BME 5420 Mechanobiology. Questions, fixes and extensions are welcome as GitHub issues or pull requests.*
