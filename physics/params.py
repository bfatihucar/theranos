"""
All physical parameters in one place, in SI units.

Every number that appears in the scaling sheet lives here with a `source` field
(status tag + reference + DOI). Verify each number against the paper before submission.
"""

# Independent measurements used ONLY for validation (never as model inputs)
VALIDATION = [
    {"quantity": "Mean wall shear stress", "unit": "dyn/cm2", "lit": 5.0, "lit_sd": 2.0, "key": "wss_mean_dyn",
     "source": "Dammers R et al. 2002 (0.5 +/- 0.2 Pa), doi:10.1016/s0301-5629(02)00544-6"},
    {"quantity": "Peak wall shear stress", "unit": "dyn/cm2", "lit": 30.0, "lit_sd": 7.0, "key": "wss_peak_dyn",
     "source": "Dammers R et al. 2002 (3.0 +/- 0.7 Pa), doi:10.1016/s0301-5629(02)00544-6"},
    {"quantity": "Peak wall shear stress (2nd study)", "unit": "dyn/cm2", "lit": 37.3, "lit_sd": 12.8, "key": "wss_peak_dyn",
     "source": "Gnasso A et al. Atherosclerosis 2001;156:171, doi:10.1016/s0021-9150(00)00617-1"},
    {"quantity": "Cyclic diameter change", "unit": "%", "lit": 2.0, "lit_sd": 0.2, "key": "cyclic_strain_pct",
     "source": "Balzer J et al. VASA 2007 (FDC 0.02 +/- 0.002), doi:10.1024/0301-1526.36.2.100"},
]

MMHG = 133.322          # Pa per mmHg
DYN_CM2 = 0.1           # Pa per dyn/cm^2
ML = 1e-6               # m^3 per mL

# ---------------------------------------------------------------------------
# Status tags used in `source`:
#   CITED     - value taken directly from the reference (check the number in the paper)
#   DERIVED   - computed from cited values (formula given)
#   FITTED    - tuned so the model reproduces a cited target; not an independent input
#   ASSUMED   - no direct human brachial value found; teaching assumption
# Reference artery: healthy human BRACHIAL artery (a classic medium muscular artery).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Blood
# ---------------------------------------------------------------------------
BLOOD = {
    "rho": {"value": 1060.0, "unit": "kg/m^3",
            "source": "CITED (check number) - Kenner T. The measurement of blood density and its meaning. "
                      "Basic Res Cardiol 1989;84:111-124. doi:10.1007/BF01907921"},
    "mu":  {"value": 3.45e-3, "unit": "Pa*s",
            "source": "CITED - Newtonian blood viscosity 0.0345 P. Cho YI, Kensey KR. Biorheology "
                      "1991;28:241-262. doi:10.3233/bir-1991-283-415"},
}

# ---------------------------------------------------------------------------
# Healthy brachial artery at mean pressure (calibration targets; the wall-law
# constants in wall.py are derived from these)
# ---------------------------------------------------------------------------
VESSEL = {
    "radius":    {"value": 2.05e-3, "unit": "m",
                  "source": "CITED - resting brachial diameter 4.1 +/- 0.4 mm (healthy controls). Rowley NJ et al. "
                            "J Appl Physiol 2011;110:1190-1195. doi:10.1152/japplphysiol.01371.2010"},
    "thickness": {"value": 0.52e-3, "unit": "m",
                  "source": "CITED - brachial wall thickness 516-539 um (healthy controls). Rowley NJ et al. 2011 "
                            "(same as radius). Alt: IMT 0.351 mm, Balzer J et al. VASA 2007;36:100. doi:10.1024/0301-1526.36.2.100"},
    "E0":        {"value": 1060 * 7.4**2 * 4.1e-3 / 0.52e-3, "unit": "Pa",
                  "source": "DERIVED - Moens-Korteweg E = rho c^2 D / h with brachial PWV c = 7.4 m/s (healthy men, "
                            "Gordin D et al. Diabetologia 2007;50:1808. doi:10.1007/s00125-007-0730-0) -> ~458 kPa. "
                            "Cross-check: in vivo brachial Einc 384 kPa with smooth muscle relaxed, Bank AJ et al. "
                            "Circulation 1996;94:3263. doi:10.1161/01.cir.94.12.3263"},
    "stretch0":  {"value": 1.5, "unit": "-",
                  "source": "ASSUMED - circumferential stretch at mean pressure vs unloaded; no direct human brachial "
                            "value found. Sensitivity: see Wall mechanics tab"},
}

# ---------------------------------------------------------------------------
# Cardiac / downstream bed
# ---------------------------------------------------------------------------
HEMO = {
    "heart_rate":   {"value": 72.0, "unit": "bpm",
                     "source": "CITED (textbook) - typical resting heart rate; cite a physiology text (e.g. Guyton & Hall)"},
    "Q_mean":       {"value": 0.85e-6, "unit": "m^3/s",
                     "source": "DERIVED - resting forearm blood flow ~50 mL/min (forearm vascular conductance 52-63 "
                               "mL/min/100 mmHg x MAP ~85 mmHg). Barbosa TC et al. Am J Physiol Heart 2018;315:H1316. "
                               "doi:10.1152/ajpheart.00387.2018 ; Nyarko RA et al. MSSE 2025;57:1681. "
                               "doi:10.1249/MSS.0000000000003698"},
    "peak_to_mean": {"value": 6.0, "unit": "-",
                     "source": "DERIVED - brachial peak/mean wall shear rate ~3.0/0.5 Pa. Dammers R et al. Ultrasound "
                               "Med Biol 2002;28:1015. doi:10.1016/s0301-5629(02)00544-6"},
    "systole_frac": {"value": 0.35, "unit": "-",
                     "source": "ASSUMED - fraction of cycle in systole (~0.3 s at 72 bpm)"},
    "P_mean_target":{"value": 93.0, "unit": "mmHg",
                     "source": "DERIVED - MAP of a normal 120/80 mmHg BP: 80 + (120-80)/3 ~ 93. Whelton PK et al. "
                               "2017 ACC/AHA guideline. doi:10.1161/HYP.0000000000000065"},
    "tau_RC":       {"value": 3.0, "unit": "s",
                     "source": "FITTED - downstream bed time constant chosen so the healthy baseline gives ~120/80 mmHg "
                               "(model: 116/76). Teaching simplification: in vivo, brachial pressure is set centrally"},
}

# ---------------------------------------------------------------------------
# ECM -> wall stiffness (nonlinear, see wall.py)
#
# Circumferential wall stress  sigma(lam) = sum_i ratio_i * sigma_i(lam)
#   elastin, basement membrane, collagen VI : linear       sigma_i = k_i (lam - 1)
#   fibrillar collagen                      : exponential  sigma_c = k1 (exp(k2 (lam-1)^2) - 1)
#   ratio_i = (component score) / (cohort mean score)  -> 1.0 for an average slide
#   share_i = fraction of the healthy wall's stress carried by component i at
#             mean pressure (shares sum to 1); used to calibrate the k's.
#
# The teammate's model outputs relative ssGSEA enrichment, not concentration,
# so we work with ratios to the cohort average.
# Elastin is NOT one of the nine predicted components; it gets its own input.
# ---------------------------------------------------------------------------
ECM_COMPONENTS = [
    "collagen_IV", "collagen_VI", "fibrillar_collagen", "fibronectin", "laminin",
    "osteopontin", "tenascin_C", "thrombospondin", "vitronectin",
]

ROACH_BURTON = ("Roach MR, Burton AC. The reason for the shape of the distensibility curves of arteries. "
                "Can J Biochem Physiol 1957;35:681-690. doi:10.1139/o57-080")
LOAD_SHARE = {
    # load-bearing fibers: elastin dominates at low pressure, collagen at physiological pressure
    "elastin":            {"value": 0.40, "source": "ASSUMED (qualitative support) - collagen > elastin at physiological "
                                                    "pressure: " + ROACH_BURTON},
    "fibrillar_collagen": {"value": 0.50, "source": "ASSUMED (qualitative support) - " + ROACH_BURTON +
                                                    "; collagen recruited progressively with pressure: Bank AJ et al. 1996, "
                                                    "doi:10.1161/01.cir.94.12.3263"},
    # basement membrane / microfibrillar network
    "collagen_IV":        {"value": 0.025, "source": "ASSUMED - basement membrane, minor load"},
    "laminin":            {"value": 0.025, "source": "ASSUMED - basement membrane, minor load"},
    "collagen_VI":        {"value": 0.05, "source": "ASSUMED - microfibrillar network, minor load"},
    # matricellular / adhesive proteins: signal to cells, carry ~no load
    "fibronectin":        {"value": 0.0, "source": "matricellular/adhesive - assumed non-load-bearing"},
    "osteopontin":        {"value": 0.0, "source": "matricellular - assumed non-load-bearing"},
    "tenascin_C":         {"value": 0.0, "source": "matricellular - assumed non-load-bearing"},
    "thrombospondin":     {"value": 0.0, "source": "matricellular - assumed non-load-bearing"},
    "vitronectin":        {"value": 0.0, "source": "adhesive - assumed non-load-bearing"},
}


def v(table, key):
    """Shorthand: value of a parameter entry."""
    return table[key]["value"]
