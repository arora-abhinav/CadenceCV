#Checks for reference_values.py. Run with: python ml/rag/test_reference_values.py (or pytest)
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from reference_values import REFERENCE_EQUATIONS, compare_to_reference, notable_findings


def test_equations_reproduce_the_papers_male_means():
    #If the equations were typed in right, plugging in the AVERAGE man from Table 1 (41 y, 1.79 m, 79 kg, 10.5 km/h)
    #should land on the average man's values from the same table (164 spm, 283 ms, 39%)
    avg_man = {"sex": "male", "age": 41, "height_m": 1.79, "mass_kg": 79.0, "speed_kmh": 10.5}
    assert abs(REFERENCE_EQUATIONS["step_rate"](avg_man) - 164) < 1.5
    assert abs(REFERENCE_EQUATIONS["contact_time"](avg_man) - 283) < 3
    assert abs(REFERENCE_EQUATIONS["duty_factor"](avg_man) - 39) < 1.5
    assert abs(REFERENCE_EQUATIONS["peak_vgrf"](avg_man) - 2.29) < 0.05


def test_worked_example():
    #40 y man, 1.78 m, 75 kg, 10.8 km/h, 168 spm, 245 ms contact -> cadence typical (~64th), contact short (~9th)
    profile = {"sex": "male", "age": 40, "height_m": 1.78, "mass_kg": 75.0, "speed_kmh": 10.8}
    metrics = {"Cadence (steps/sec)": 168 / 60, "Contact Time (s)": 0.245}
    report = compare_to_reference(metrics, profile)
    cad, ct = report["compared"]["step_rate"], report["compared"]["contact_time"]
    assert abs(cad["expected_for_this_runner"] - 165.2) < 0.1 and cad["flag"] == "typical" and 60 <= cad["percentile"] <= 68
    assert abs(ct["expected_for_this_runner"] - 273.4) < 0.1 and ct["flag"] == "low" and 7 <= ct["percentile"] <= 11
    #only the short contact time is worth searching for
    assert [f["finding_id"] for f in notable_findings(report)] == ["contact_time_low"]


def test_speed_outside_reference_range_warns():
    profile = {"sex": "female", "age": 30, "height_m": 1.65, "mass_kg": 60.0, "speed_kmh": 16.0}
    report = compare_to_reference({"Cadence (steps/sec)": 3.0}, profile)
    assert report["warnings"] and report["compared"]["step_rate"]["extrapolated"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed:", name)
