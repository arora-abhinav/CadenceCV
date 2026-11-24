#Turns the raw measured metrics into "is this unusual for THIS runner" BEFORE anything gets retrieved.
#Neither retriever can judge magnitude (bm25 only matches the literal "168", the dense encoder puts 150 spm and
#185 spm in basically the same spot), so the comparison happens here in plain code against published reference
#values, and only the conclusions ("short contact time for his speed") get turned into queries.
#
#Sources (both already in the corpus, numbers typed in from the XML tables):
# - Malisoux et al. 2023, reference values, 860 recreational runners on an instrumented treadmill.
#   Table 5 = regression equations for the EXPECTED value given sex/age/height/mass/speed, Table 1 = SDs,
#   Table 4 = adjusted R^2 of each model. (Tables 2-3, the actual percentiles, are images in the XML so theyre
#   not used here - typing them in by hand would let me check the residual SD shortcut below)
# - Malisoux et al. 2024, symmetry, 836 runners. Table 1 = median (IQR) of each symmetry index
import math

#sex is coded the way the paper does it: men are the reference group (0), women = 1
def _sex(profile):
    return 1 if profile["sex"].lower().startswith("f") else 0


#Table 5, word for word. speed in km/h, height in m, mass in kg, age in years
REFERENCE_EQUATIONS = {
    "step_rate": lambda p: 203.056 + 0.193 * p["age"] - 44.242 * p["height_m"] + 3.067 * p["speed_kmh"],
    "contact_time": lambda p: 259.01 + 12.8 * _sex(p) + 0.855 * p["mass_kg"] + 77.122 * p["height_m"] - 17.314 * p["speed_kmh"],
    "swing_time": lambda p: 280.618 - 13.232 * _sex(p) - 0.765 * p["age"] - 1.039 * p["mass_kg"] + 139.558 * p["height_m"] + 3.307 * p["speed_kmh"],
    "duty_factor": lambda p: 44.446 + 1.756 * _sex(p) + 0.039 * p["age"] + 0.121 * p["mass_kg"] - 1.626 * p["speed_kmh"],
    "vertical_oscillation": lambda p: 36.451 - 6.749 * _sex(p) - 0.275 * p["age"] - 0.284 * p["mass_kg"] + 43.148 * p["height_m"],
    "vertical_stiffness": lambda p: 51.710 + 0.074 * p["age"] - 23.117 * p["height_m"] + 2.305 * p["speed_kmh"],
    "peak_vgrf": lambda p: 2.263 - 0.171 * _sex(p) - 0.003 * p["age"] - 0.006 * p["mass_kg"] + 0.063 * p["speed_kmh"],
}

#The paper doesnt report each regression's residual SD, so its approximated as SD * sqrt(1 - adj R^2)
#(Table 1 SD of all 860 runners, Table 4 adjusted R^2). Assumes the leftover spread is roughly normal
_TABLE1_SD_AND_R2 = {
    "step_rate": (9, 0.26),
    "contact_time": (35, 0.64),
    "swing_time": (38, 0.21),
    "duty_factor": (4, 0.55),
    "vertical_oscillation": (12, 0.19),
    "vertical_stiffness": (5.1, 0.39),
    "peak_vgrf": (0.23, 0.43),
}
RESIDUAL_SD = {k: sd * math.sqrt(1 - r2) for k, (sd, r2) in _TABLE1_SD_AND_R2.items()}

#Malisoux 2023 runners averaged 9.9 +- 1.5 km/h. Outside roughly that range the equations are extrapolating
REFERENCE_SPEED_RANGE_KMH = (8.0, 13.0)

#Malisoux 2024 Table 1, symmetry index median (Q1, Q3) in %
#Step length symmetry (1.4%, IQR 0.7-2.6) is NOT compared any more: ours is step TIME based and at 30 fps one frame is
#~9% of a step, so a single frame of per-leg detection bias reads as 6% "asymmetry" (Video18). Its in NO_REFERENCE
SYMMETRY_REFERENCE = {
    "Vertical Oscillation Symmetry (%)": ("vertical displacement of the centre of mass symmetry", 3.3, 1.5, 5.5),
}


#How each of OUR metrics maps onto the paper's variable. Each entry: (our key, how to get it into the paper's
#units, unit, readable name, aliases for the queries, note). estimated=True means our number isnt measured, its
#modelled off contact/flight times (Morin), so its percentile mostly repeats contact time - shown, never queried
COMPARABLE_METRICS = {
    "step_rate": {
        "source_key": "Cadence (steps/sec)", "convert": lambda m, p: m["Cadence (steps/sec)"] * 60, "unit": "steps/min",
        "name": "cadence", "aliases": ["step rate", "step frequency", "steps per minute"], "estimated": False,
    },
    "contact_time": {
        "source_key": "Contact Time (s)", "convert": lambda m, p: m["Contact Time (s)"] * 1000, "unit": "ms",
        "name": "ground contact time", "aliases": ["stance time", "contact phase duration"], "estimated": False,
    },
    #the paper calls this "flight time" but 289 ms contact + 444 ms "flight" = one whole stride at 164 spm, so its
    #one foot's time in the air = OUR swing time. OUR flight time (both feet off, ~0.11 s) has no reference
    "swing_time": {
        "source_key": "Swing Time (s)", "convert": lambda m, p: m["Swing Time (s)"] * 1000, "unit": "ms",
        "name": "swing time", "aliases": ["swing phase duration", "time each foot spends off the ground"], "estimated": False,
    },
    "duty_factor": {
        "source_key": "Duty Factor", "convert": lambda m, p: m["Duty Factor"] * 100, "unit": "%",
        "name": "duty factor", "aliases": ["ratio of contact time to stride time", "fraction of the stride spent on the ground"], "estimated": False,
    },
    "vertical_stiffness": {
        "source_key": "Vertical Stiffness (N/m)", "convert": lambda m, p: m["Vertical Stiffness (N/m)"] / (p["mass_kg"] * 9.81), "unit": "BW/m",
        "name": "vertical stiffness", "aliases": ["leg spring stiffness", "vertical leg stiffness"], "estimated": True,
    },
    "peak_vgrf": {
        "source_key": "Peak Vertical GRF (BW)", "convert": lambda m, p: m["Peak Vertical GRF (BW)"], "unit": "BW",
        "name": "peak vertical ground reaction force", "aliases": ["peak vertical force", "impact loading"], "estimated": True,
    },
}

#Everything we measure that has NO usable reference, and why. These go to the report model as "measured, no
#reference" so it can describe them but never call them high or low
NO_REFERENCE = {
    "Average Vertical Oscillation (px)": "in pixels, needs a pixel -> mm calibration before it can be compared",
    "Average Vertical Oscillation (cm)": "scaled from pixels with the runner's shin length, not validated against a reference system yet",
    "Average Stride Length (m)": "stated treadmill speed x measured stride time, no reference values in the corpus",
    "Average Flight Time (s)": "both-feet-off time; the paper's 'flight time' is per-foot swing time",
    "Aerial Time (s)": "same as flight time, no reference",
    "Running Speed (m/s)": "the runner's stated treadmill speed (an input, not measured from the video)",
    "Vertical Ratio (%)": "shin-scaled vertical oscillation over step length (from the stated speed), not validated yet",
    "Trunk Lean (deg)": "no reference values in the corpus",
    "Left Knee Flexion at Contact (deg)": "no reference values in the corpus",
    "Right Knee Flexion at Contact (deg)": "no reference values in the corpus",
    "Left Knee Flexion Excursion (deg)": "no reference values in the corpus",
    "Right Knee Flexion Excursion (deg)": "no reference values in the corpus",
    "Left Foot Strike Angle (deg)": "no reference values in the corpus",
    "Right Foot Strike Angle (deg)": "no reference values in the corpus",
    "Left Hip Extension at Toe-Off (deg)": "no reference values in the corpus",
    "Right Hip Extension at Toe-Off (deg)": "no reference values in the corpus",
    "Leg Stiffness (N/m)": "no reference values in the corpus",
    "COM Vertical Drop (m)": "modelled, no reference values in the corpus",
    "Knee Flexion Asymmetry (deg)": "left-right difference in degrees, no reference values in the corpus",
    "Foot Strike Angle Asymmetry (deg)": "left-right difference in degrees, no reference values in the corpus",
    "Stride Length Symmetry (%)": "step-time based; at 30 fps one frame is ~9% of a step, too coarse to compare with the published 0.7-2.6% range",
    "Left Foot Overstrides": "rule-of-thumb thresholds, no reference values in the corpus",
    "Right Foot Overstrides": "rule-of-thumb thresholds, no reference values in the corpus",
}

#percentile cut offs for the flags. <10th = low, >90th = high, everything in between = typical
LOW_PERCENTILE = 10
HIGH_PERCENTILE = 90


def percentile_from_z(z):
    #normal CDF -> percentile
    return 50 * (1 + math.erf(z / math.sqrt(2)))


def compare_to_reference(metrics, profile):
    """
    metrics : the evaluate_metrics.json dict
    profile : {"sex", "age", "height_m", "mass_kg", "speed_kmh"} from the intake. speed_kmh is the runner's STATED
              treadmill speed - the video one is unusable right now, and every equation is driven by speed
    Returns {"compared": {...}, "symmetry": {...}, "no_reference": {...}, "warnings": [...]}
    """
    warnings = []
    lo, hi = REFERENCE_SPEED_RANGE_KMH
    extrapolated = not (lo <= profile["speed_kmh"] <= hi)
    if extrapolated:
        warnings.append(f"Running speed {profile['speed_kmh']} km/h is outside the reference runners' typical "
                        f"{lo}-{hi} km/h, so every comparison below is an extrapolation.")

    compared = {}
    for metric_id, spec in COMPARABLE_METRICS.items():
        value = metrics.get(spec["source_key"])
        #suppressed / missing values are skipped, same as the report prompt says
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        measured = spec["convert"](metrics, profile)
        expected = REFERENCE_EQUATIONS[metric_id](profile)
        z = (measured - expected) / RESIDUAL_SD[metric_id]
        pct = percentile_from_z(z)
        flag = "low" if pct < LOW_PERCENTILE else "high" if pct > HIGH_PERCENTILE else "typical"
        compared[metric_id] = {
            "name": spec["name"],
            "measured": round(measured, 3),
            "expected_for_this_runner": round(expected, 3),
            "unit": spec["unit"],
            "z": round(z, 2),
            "percentile": round(pct),
            "flag": flag,
            "estimated": spec["estimated"],
            "extrapolated": extrapolated,
            "source": "Malisoux et al. 2023 reference equations (860 recreational runners)",
        }

    symmetry = {}
    for key, (name, median, q1, q3) in SYMMETRY_REFERENCE.items():
        value = metrics.get(key)
        if value is None:
            continue
        #only quartiles are published, so the most that can be said is "inside" or "above" the typical range
        flag = "above typical range" if value > q3 else "typical"
        symmetry[key] = {
            "name": name, "measured_pct": round(value, 2), "reference_median_pct": median,
            "reference_iqr_pct": [q1, q3], "flag": flag,
            "note": "single side view: the far leg is partly hidden, low confidence",
            "source": "Malisoux et al. 2024 (836 runners)",
        }

    no_reference = {k: why for k, why in NO_REFERENCE.items() if k in metrics}
    return {"compared": compared, "symmetry": symmetry, "no_reference": no_reference, "warnings": warnings}


#Only the things worth searching the literature for: flagged, measured (not modelled) metrics + unusual symmetry
def notable_findings(reference_report):
    findings = []
    for metric_id, c in reference_report["compared"].items():
        if c["flag"] == "typical" or c["estimated"]:
            continue
        spec = COMPARABLE_METRICS[metric_id]
        findings.append({
            "finding_id": f"{metric_id}_{c['flag']}",
            "metric": c["name"],
            "aliases": spec["aliases"],
            "direction": f"{c['flag']} relative to what is expected for the runner's speed, sex, age and body size "
                         f"(about the {c['percentile']}th percentile)",
        })
    for key, s in reference_report["symmetry"].items():
        if s["flag"] != "typical":
            findings.append({
                "finding_id": key.split(" (")[0].lower().replace(" ", "_"),
                "metric": s["name"],
                "aliases": ["between-limb asymmetry", "symmetry index"],
                "direction": "larger left-right asymmetry than most runners",
            })
    return findings
