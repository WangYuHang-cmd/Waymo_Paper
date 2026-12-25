"""qc/external_report.py: the page on file is what the result files give, and its sentences cannot stand beside other outcomes."""
from __future__ import annotations

import copy
import importlib
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qc"))
er = importlib.import_module("external_report")

pytestmark = pytest.mark.skipif(not (er.RESULTS / "nuplan_h1.json").exists() or not (er.RESULTS / "tgsim_bench.json").exists(), reason="the external plan has not been run")


@pytest.fixture(scope="module")
def files() -> tuple[dict, dict, list[dict], dict, dict | None]:
    return er.files()


def test_the_page_on_file_is_what_the_results_give(files):
    assert er.OUT.read_text() == er.document(*files)
    assert er.main(["--check"]) == 0


def test_every_start_is_in_the_record_with_how_it_ended(files):
    n, t, starts, rec, _ = files
    rows = er.record(starts, rec)
    assert len(rows) == 2 + len(starts) and sum("wrote" in r for r in rows) == 2
    last = {s["script"]: r for s, r in zip(starts, rec["starts"])}                  # the last start of each script wrote its result
    assert all(r["exit_status"] == 0 and r["wrote_the_result"] for r in last.values())
    left = [r["chunks_left"] for r in rec["starts"] if "chunks_left" in r]
    assert left == sorted(left, reverse=True) and rec["chunks_computed_twice"] == []
    assert sum(r.get("chunks_done_in_this_start", 0) for r in rec["starts"]) == rec["chunks_computed"] == rec["starts"][1]["of"]
    with pytest.raises(SystemExit, match="does not list the starts"):
        er.record(starts[:-1], rec)


@pytest.mark.parametrize("change", [
    lambda n, t: n["first_question"]["N1"].update(decision="inconclusive"),
    lambda n, t: n["first_question"]["reading"].update(row="undecided"),
    lambda n, t: n["second_question"]["H2"].update(decision="difference", row="also_by_hand"),
    lambda n, t: n["second_question"]["H4"].update(decision="equivalent", row="none_of_relevant_size"),
    lambda n, t: t["main"]["statements"]["womd"]["main"].update(not_by_the_viewpoint_alone=False),
    lambda n, t: t["main"]["statements"]["H3"].update(not_by_the_viewpoint_alone=False),
    lambda n, t: n["taken_apart"]["at_equal_speeds_and_room"]["completed"][er.PRIMARY]["above_the_one_without"].update(log=-0.2),
    lambda n, t: n["provenance"].update(deviation="X1"),
    lambda n, t: t["provenance"].update(code_modified_since_commit=True),
])
def test_the_sentences_do_not_stand_beside_other_outcomes(files, change):
    n, t = copy.deepcopy(files[0]), copy.deepcopy(files[1])
    change(n, t)
    with pytest.raises(SystemExit):
        er.document(n, t, *files[2:])


def test_the_ratio_to_womd_takes_the_larger_error_of_deviation_d6(files):
    if files[4] is None:
        pytest.skip("D6 has not been run")
    said = er.with_streets(files[0], files[4])
    assert "0.99 [0.77, 1.26] for completed cut-ins" in said and "0.92 [0.75, 1.14] for attempts" in said
    small = copy.deepcopy(files[4])
    for o in ("completed", "attempts"):
        small["over"][small["main_unit"]]["alike"][o]["by_place"]["se"] = 0.01
    assert er.with_streets(files[0], small) == ""


def test_an_odds_ratio_from_too_few_cut_ins_is_not_printed():
    assert er.odds({"log_odds_ratio": -0.4, "ci95": [0.0, 405376.66], "few": True}) == "too few"
    assert er.odds({"log_odds_ratio": None}) == "none" and er.odds(None) == "none"
    assert er.bench({"value": 0.6034}) == "0.60 (no interval)" and er.bench({"value": None}) == "none"


def test_every_quotation_is_in_the_frozen_plan():
    def plain(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[`*]", "", text))

    plan, seen = plain((er.ROOT / "prereg/EXTERNAL_PLAN.md").read_text()).lower().replace("'", '"'), 0
    for block in er.OUT.read_text().split("\n\n"):
        parts = plain(block).split('"')
        assert len(parts) % 2 == 1, block[:80]
        for passage in (x.strip(" .;,") for q in parts[1::2] for x in q.split("...")):
            seen += len(passage) > 2
            assert passage.lower().replace("'", '"') in plan, passage
    assert seen > 30
