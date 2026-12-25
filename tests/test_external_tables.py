"""figs/external_tables.py on made-up results and on the dry runs."""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figs"))
et = importlib.import_module("external_tables")


def odds(value: float, **more: object) -> dict:
    return {"log_odds_ratio": math.log(value), "se": 0.1, "ci95": [value * 0.8, value * 1.2], "events_in_those_strata": {"sdc": 40, "hdv": 50}, **more}


def test_every_kind_of_estimate_becomes_one_row():
    x = {"a": odds(1.5, over_womd={"log_ratio": math.log(1.1), "ci95": [0.9, 1.3], "womd": odds(1.36)}, lanes={"none": odds(2.0)}), "few": odds(9.0, few=True),
         "h": {"estimate": -0.1, "se": 0.05, "minus_womd": {"estimate": 0.02, "se": 0.06, "ci95": [-0.1, 0.14]}, "n_sdc": 7, "n_hdv": 9}, "n": 3, "none": None,
         "empty": {"log_odds_ratio": None, "events_in_those_strata": {"sdc": 0, "hdv": 3}}}
    lines = et.block("b", x)
    assert lines[4:] == ["| a | 1.50 [1.20, 1.80] | 40 / 50 | 1.10 [0.90, 1.30] |", "| a, lanes, none | 2.00 [1.60, 2.40] | 40 / 50 |  |", "| few | too few | 40 / 50 |  |",
                         "| h | -0.100 [-0.198, -0.002] | 7 / 9 | 0.020 [-0.100, 0.140] |", "| empty | none | 0 / 3 |  |", ""]
    bench = {"womd": {"main": {"odds_ratio": {"value": 1.2, "log": 0.18, "ci95": [1.0, 1.4]}, "events": [12.5, 30.0], "B": {"value": 1.1, "log": 0.1, "ci95": [1.0, 1.2]}}}, "H2": {"value": 0.0123, "ci95": [0.0, 0.02]}}
    assert et.block("b", bench)[4:-1] == ["| womd, main | 1.20 [1.00, 1.40] | 12.5 / 30 |", "| womd, main, B | 1.10 [1.00, 1.20] |  |", "| H2 | 0.012 [0.000, 0.020] |  |"]
    assert et.block("b", {"x": 1}) == []


def test_the_first_question_is_shown_whatever_it_rests_on():
    q = {"N1": odds(1.2, few=True), "over_womd": {"log_ratio": 0.0, "ci95": [0.8, 1.2]}, "over_both_womd_samples": {"log_ratio": math.log(0.9), "ci95": [0.7, 1.1]}, "reading": {"row": "undecided", "text": "t"}}
    text = et.document({"first_question": q, "data": {"logs": 3}}, None)
    assert "| N1 | 1.20 [0.96, 1.44] | 40 / 50 | 1.00 [0.80, 1.20] |" in text and "samples | 1.20 [0.96, 1.44] | 40 / 50 | 0.90 [0.70, 1.10] |" in text
    assert "Reading: undecided." in text and '"logs": 3' in text and "TGSIM (" not in text


def test_the_dry_runs_give_a_table(tmp_path):
    dev = et.ROOT / "results" / "external" / "dev"
    if not (dev / "nuplan_h1_blind.json").exists():
        pytest.skip("no dry run here")
    out = tmp_path / "t.md"
    assert et.main(["--nuplan", str(dev / "nuplan_h1_blind.json"), "--tgsim", str(dev / "tgsim_bench.json"), "--out", str(out)]) == 0
    text = out.read_text()
    assert text.count("\n### ") > 12 and "| H3, by_its_own_track |" in text and "nan" not in text and text.count("\n| ") > 400
    assert et.main(["--nuplan", str(tmp_path / "none"), "--tgsim", str(tmp_path / "none"), "--out", str(out)]) == 1
    assert json.loads((dev / "tgsim_bench.json").read_text())["main"]["statements"]["womd"]["registered"]["B"] and "odds_ratios, womd, registered, completed_unweighted, B |" in text


def test_an_estimate_with_the_speeds_held_has_its_ratio_to_the_one_without():
    held = {"above_the_one_without": {"log": math.log(0.8), "se": 0.05}}
    lines = et.block("b", {"a": odds(1.2, **held), "t": odds(1.2, df=8, **held), "few": odds(1.2, few=True, **held), "none": odds(1.2, above_the_one_without=None)})[4:-1]
    assert [x for x in lines if "over the one" in x] == ["| a, over the one without them | 0.80 [0.73, 0.88] |  |", "| t, over the one without them | 0.80 [0.71, 0.90] |  |"]
    assert et.estimate({"estimate": 0.0, "se": 1.0, "df": 8}) == "0.000 [-2.306, 2.306]"


def test_an_odds_ratio_of_the_bench_without_an_interval_or_without_a_value_keeps_its_row():
    bench = {"site": {"complete": {"a": {"odds_ratio": {"value": 0.7037}, "events": [35.0, 20.0]}, "b": {"odds_ratio": {"value": None}, "events": [4.0, 15.0]},
                                   "c": {"odds_ratio": {"value": 1.2, "log": 0.18, "ci95": [1.0, 1.4]}, "events": [12.5, 30.0]}}}}
    assert et.block("b", bench)[4:-1] == ["| site, complete, a | 0.70 (no interval) | 35 / 20 |", "| site, complete, b | none | 4 / 15 |", "| site, complete, c | 1.20 [1.00, 1.40] | 12.5 / 30 |"]
    assert et.estimate({"value": 0.7}) is None                                   # a bare number elsewhere in a file is no estimate


def test_a_block_says_which_errors_its_intervals_have_and_gives_its_other_numbers():
    lines = et.block("responses_near_the_ego", {"all": {"H3": {"estimate": 0.127, "se": 0.02, "ci95": [0.0813, 0.1724]}}})
    assert "OWN track" in lines[2] and "ALONE" in lines[2] and lines[6] == "| all, H3 | 0.127 [0.081, 0.172] |  |"
    apart = {"lanes": {"sdc": {"none": 0.237}}, "without_one_stretch": {"units": 97, "se_by_refits": 0.0842, "smallest": odds(1.27)},
             "drives_that_met_as_one": {**odds(1.31), "by_city": {"las_vegas": {"clusters": 23, "share_of_the_largest": 0.19}}}}
    text = "\n".join(et.others("taken_apart", apart))
    assert '"none": 0.237' in text and '"se_by_refits": 0.0842' in text and '"clusters": 23' in text and "smallest" not in text
    assert et.others("estimators", apart) == []


def test_what_was_fitted_on_too_few_cut_ins_is_left_out_and_halves_are_rounded_up():
    assert et.block("b", {"city": {**odds(0.67, few=True), "lanes_to_the_kerb": {"none": odds(3000.0)}}})[4:-1] == ["| city | too few | 40 / 50 |"]
    assert et.interval([-0.0595, 0.0516], 3) == "[-0.060, 0.052]" and et.interval([1.335, 1.5], 2) == "[1.34, 1.50]"
