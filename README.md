# Theranos: Extracellular Matrix to Pulse
BME 5420 Mechanobiology final project

Our project has two parts, both in this repository:

1. **H&E slide → ECM composition** (`ecm_model/`)
   We predict the enrichment of 9 extracellular matrix components from H&E-stained lung adenocarcinoma slides
   (TCGA-LUAD), trained on RNA-derived ssGSEA enrichment scores. Details in [`ecm_model/README.md`](ecm_model/README.md).
2. **ECM composition → forces on vascular cells** (root folder)
   We turn ECM composition into artery-wall mechanics, the forces that endothelial and smooth muscle cells feel
   (matrix stiffness, cyclic stretch, shear stress), and their mechanobiological responses. This is delivered as a
   guided ~15-minute Streamlit lesson for advanced undergraduates, with a 3-question pre/post quiz.

## Run the lesson locally
    pip install -r requirements.txt
    streamlit run app.py

## Tests (verification against analytic / finite-difference solutions)
    python -m pytest -q

## Deploy
share.streamlit.io → Create app → this repo, branch `main`, main file `app.py`, Python 3.12.

## Layout
    app.py                     Streamlit lesson (11 guided steps + "Behind the model" section)
    physics/params.py          every parameter value with its source and DOI
    physics/wall.py            ECM ratios → nonlinear wall law → equilibrium stretch, radius, stiffness
    physics/windkessel.py      inflow waveform + 3-element Windkessel pressure
    physics/womersley.py       pulsatile velocity profile + wall shear stress
    physics/simulate.py        the full chain
    physics/verification.py    independent checks (incl. Crank–Nicolson finite-difference solver)
    tests/                     pytest verification suite
    ecm_model/                 Part 1: training, ssGSEA scoring, cross-validation folds, trained weights
    ecm_model/groundtruth.csv  ssGSEA enrichment of 9 ECM components for 444 TCGA-LUAD slides (read by the app)
