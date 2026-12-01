# Theranos: Extracellular Matrix to Pulse (BME 5420 Mechanobiology final project)

A guided ~15-minute mechanobiology lesson for advanced undergraduates: change the extracellular matrix of a
brachial-like artery and see wall stiffness, blood pressure, pulse wave speed, cyclic stretch, Womersley
velocity profiles and wall shear stress. Includes a 3-question pre/post quiz.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Tests (verification against analytic / finite-difference solutions)
    python -m pytest -q

## Deploy (browser link for class)
Push this folder to GitHub → share.streamlit.io → "New app" → pick the repo, main file `app.py`.

## Layout
    app.py                   Streamlit lesson (11 guided steps + 'Behind the model' section)
    physics/params.py        ALL parameter values + sources (PLACEHOLDERs need citations)
    physics/wall.py          ECM ratios → nonlinear wall law → equilibrium stretch, radius, stiffness
    physics/windkessel.py    inflow waveform + 3-element Windkessel pressure
    physics/womersley.py     pulsatile velocity profile + wall shear stress
    physics/simulate.py      the full chain
    physics/verification.py  independent checks (incl. Crank–Nicolson FD solver)
    data/cohort_stats.csv    cohort mean/std/min/max of the 9 ECM scores (from groundtruth.csv)
    data/sample_slides.csv   5 test-split slides spanning low → high fibrillar collagen

## Swapping in model predictions
Replace `data/sample_slides.csv` with the H&E model's predictions (same column names). Nothing else changes.
