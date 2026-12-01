"""Run with:  python -m pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from physics import verification as V, simulate, wall
from physics.params import VESSEL, v


def test_poiseuille_limit():
    r = V.check_poiseuille()
    assert r["profile_rel_error"] < 1e-10 and r["tau_rel_error"] < 1e-10


def test_womersley_vs_finite_difference_fundamental():
    assert V.check_womersley(harmonic=1)["max_rel_error"] < 0.01


def test_womersley_vs_finite_difference_high_harmonic():
    assert V.check_womersley(harmonic=8)["max_rel_error"] < 0.01


def test_windkessel_mean_pressure():
    assert V.check_windkessel()["mean_rel_error"] < 1e-10


def test_moens_korteweg_consistency():
    assert V.check_moens_korteweg()["rel_error"] < 1e-12


def test_calibration_reproduces_healthy_targets():
    ws = wall.wall_state(simulate.BASELINE)
    assert abs(ws["E"] / v(VESSEL, "E0") - 1) < 1e-6
    assert abs(ws["radius"] / v(VESSEL, "radius") - 1) < 1e-6
    assert abs(ws["stretch"] / v(VESSEL, "stretch0") - 1) < 1e-6


def test_more_collagen_stiffens():
    b = dict(simulate.BASELINE, fibrillar_collagen=2.0)
    assert simulate.run(b)["pwv"] > simulate.run(simulate.BASELINE)["pwv"]


def test_elastin_loss_stiffens_and_dilates():
    base, loss = simulate.run(simulate.BASELINE), simulate.run(simulate.BASELINE, elastin_ratio=0.5)
    assert loss["pwv"] > base["pwv"] and loss["radius"] > base["radius"]


def test_matricellular_proteins_do_not_change_mechanics():
    b = dict(simulate.BASELINE, tenascin_C=2.0, osteopontin=2.0)
    assert abs(simulate.run(b)["E"] - simulate.run(simulate.BASELINE)["E"]) < 1e-6
