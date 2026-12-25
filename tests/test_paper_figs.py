"""figs/: the numbers, tables and figures of the manuscript say what the committed results say."""
from __future__ import annotations

import csv
import importlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figs"))
pn = importlib.import_module("paper_numbers")
tables = importlib.import_module("make_tables")
figures = importlib.import_module("make_figures")
MACRO = re.compile(r"\\expandafter\\def\\csname nv@([A-Za-z0-9.]+)\\endcsname\{(.*)\}")


@pytest.fixture(scope="module")
def numbers() -> pn.Numbers:
    return pn.build()


def _resolve(source: str):
    """The value a source points to: a JSON pointer, or row and column of a csv file."""
    file, _, pointer = source.partition("#")
    path = [p.replace("~1", "/").replace("~0", "~") for p in pointer.split("/")[1:]]
    with open(ROOT / file, newline="") as fh:
        value = list(csv.DictReader(fh)) if file.endswith(".csv") else json.load(fh)
    for p in path:
        value = value[int(p)] if isinstance(value, list) else value[p]
    return value


def test_check_passes_on_the_committed_results_and_fails_on_a_stale_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert pn.main(["--check"]) == 0
    entries = json.loads(pn.NUMBERS.read_text())
    entries["H1.conf.or"]["value"] = 1.5
    (tmp_path / "numbers.json").write_text(json.dumps(entries))
    monkeypatch.setattr(pn, "NUMBERS", tmp_path / "numbers.json")
    assert pn.main(["--check"]) == 1


def test_every_source_leads_to_its_value(numbers: pn.Numbers) -> None:
    for key, e in numbers.entries.items():
        if not e["source"].startswith("derived: "):
            assert str(_resolve(e["source"])) == str(e["value"]), key


def test_formats() -> None:
    assert [pn.dec(1.755, 2), pn.dec(-0.1058, 3), pn.dec(-0.0004, 3), pn.dec(1276.83, 1), pn.dec(62000, 0)] == [
        "1.76", r"\ensuremath{-}0.106", "0.000", "1276.8", r"62\,000"]
    assert [pn.pval(3.3e-26), pn.pval(0.00066), pn.pval(0.0095)] == [r"\ensuremath{3\times10^{-26}}", r"\ensuremath{7\times10^{-4}}", "0.010"]
    assert pn.interval(3)([-0.1619, 0.0364]) == r"[\ensuremath{-}0.162,~0.036]"
    assert [pn.count(9906055), pn.percent()(0.369), pn.percent(1)(0.091)] == [r"9\,906\,055", r"37\%", r"9.1\%"]


def test_a_missing_path_is_loud(numbers: pn.Numbers, tmp_path: Path) -> None:
    with pytest.raises(pn.MissingPath, match="confirmatory.json#/hypotheses/H6"):
        numbers.file("confirm/confirmatory.json")["hypotheses"]["H6"]
    with pytest.raises(pn.MissingPath, match="missing result file"):
        pn.build(tmp_path)


def test_a_broken_post_hoc_file_is_listed_not_fatal(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results)
    (results / "validation" / "cutin_checks.V1.json").write_text('{"note": "half written')
    n = pn.build(results)
    assert any("unreadable result file: results/validation/cutin_checks.V1.json" in p for p in n.pending)
    assert "H1.val.or" in n.entries and "H1.val.room.or" not in n.entries


def test_macro_file_parses(numbers: pn.Numbers, tmp_path: Path) -> None:
    tex = pn.as_tex(numbers)
    macros = dict(m.groups() for m in map(MACRO.fullmatch, tex.splitlines()) if m)
    assert macros == {k: e["text"] for k, e in numbers.entries.items()}
    for key, text in macros.items():
        assert text.count("{") == text.count("}") and not re.search(r"(?<!\\)[%#&_]", text), key
    if shutil.which("pdflatex"):
        (tmp_path / "numbers.tex").write_text(tex)
        (tmp_path / "t.tex").write_text("\\documentclass{article}\\input{numbers}\\begin{document}\\nv{H2.conf.ci} $\\nv{H1.conf.pholm}$ "
                                        "\\nv{no.such.key}\\end{document}")
        subprocess.run(["pdflatex", "-draftmode", "-halt-on-error", "-interaction=nonstopmode", "t.tex"], cwd=tmp_path, check=True, capture_output=True)
        assert re.findall(r"Number `(.*)' undefined", (tmp_path / "t.log").read_text()) == ["no.such.key"]


def test_every_key_of_the_tables_exists(numbers: pn.Numbers) -> None:
    keys = tables.keys_in_code()
    assert len(keys) > 100
    if tables.TEXT.exists():                      # the wording is part of the manuscript, which is not in this repository
        written = {k for t in tables.build().values() for k in tables.KEY.findall(t)}
        assert keys - written <= {k for k in keys if ".dev." in k}
        keys |= written
    waiting, wrong = tables.unknown(keys, numbers)
    assert not wrong
    assert numbers.pending or all(re.match(r"(\w+\.)?nu\.", k) for k in waiting)          # those that nuPlan's results leave out: too few cut-ins


def test_figures_have_their_size_and_real_fonts_also_without_the_post_hoc_results(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results, ignore=shutil.ignore_patterns("*.D[3456].json", "*.V[1234].json"))
    n = pn.build(results)
    assert not any(pn.is_post_hoc(k) and (".conf." in k or ".val." in k) for k in n.entries)
    figures.style()
    for values in (figures.Values(n), figures.Values(pn.build())):
        for name, draw in figures.FIGURES.items():
            figures.save(draw(values), tmp_path / f"{name}.pdf")
            pdf = (tmp_path / f"{name}.pdf").read_bytes()
            width = float(re.search(rb"/MediaBox \[ 0 0 ([\d.]+) ", pdf)[1])
            assert width in (252.0, 515.52), name
            assert b"/Type3" not in pdf and b"/FontFile2" in pdf, name


def test_the_comparison_of_d4_is_read_as_the_deviation_says(numbers: pn.Numbers) -> None:
    bounds = [0.80, 1.25]
    cases = {(1.4, 0.10): "more frequent", (0.7, 0.10): "less frequent", (1.1, 0.04): "more frequent, by less than matters", (0.93, 0.03): "less frequent, by less than matters",
             (1.0, 0.13): "no difference that matters", (1.0, 0.14): "undecided", (1.2, 0.10): "undecided", (1.05, 0.10): "no difference that matters", (1.3, 0.14): "undecided"}
    assert {k: pn.reads(math.log(k[0]), k[1], bounds) for k in cases} == cases
    e = numbers.entries
    low, high = e["like.dev.out.beside.ci"]["value"]
    assert (e["like.dev.out.beside.p"]["value"] < 0.05) == (low > 1 or high < 1) == ("frequent" in e["like.dev.out.beside.reading"]["value"])
    assert low < e["like.dev.out.beside.ci90"]["value"][0] < e["like.dev.out.beside.or"]["value"] < e["like.dev.out.beside.ci90"]["value"][1] < high
    assert "like.dev.all.beside.p" not in e                                                        # one main comparison
    main, lane, rest = (e[f"like.dev.out.{k}.or"]["value"] for k in ("beside", "lane", "beside.overlane"))
    assert rest == pytest.approx(main / lane, abs=2e-3)
    low, high = e["like.dev.out.beside.overlane.ci"]["value"]
    assert low * high == pytest.approx(rest ** 2) and math.log(high / low) ** 2 == pytest.approx(sum(math.log(b / a) ** 2 for a, b in (e[f"like.dev.out.{k}.ci"]["value"] for k in ("beside", "lane"))), rel=1e-2)
    assert numbers.entries["step.dev.all.registered.every.or"]["value"] == pytest.approx(numbers.entries["H1.dev.or"]["value"], abs=1e-4)


def test_what_is_left_of_the_excess_is_read_as_deviation_d6_says(numbers: pn.Numbers) -> None:
    file = pn.FILES["conf"]["streets"]
    if not (pn.RESULTS / file).exists():
        assert not any(re.match(r"(street|left|habit|shared)\.conf\.", k) for k in numbers.entries) and any(file in p for p in numbers.pending)
    f, e = json.loads((pn.RESULTS / pn.FILES["dev"]["streets"]).read_text()), {k: v["value"] for k, v in numbers.entries.items()}
    for rows, r, of in (("by_place", "place", "sdc"), ("added", "main", "sdc"), ("lane", "own", "lane"), ("lane", "total", "sdc_vs_beside")):
        over = [f["explained"]["over"][u]["completed"][rows] for u in ("segment", f["main_unit"])]
        b, se = over[0]["all"][of]["log_odds_ratio"], max(v["all"][of][k] for v in over for k in ("se", "se_jackknife"))            # the largest of the errors
        assert e[f"left.dev.{r}.all.or"] == pytest.approx(math.exp(b)) and e[f"left.dev.{r}.all.ci"] == pytest.approx([math.exp(b - 1.96 * se), math.exp(b + 1.96 * se)])
        assert e[f"left.dev.{r}.all.change.or"] == pytest.approx(e[f"left.dev.{r}.all.or"] / e[f"left.dev.{r}.{'none' if rows == 'lane' else 'lane'}.or"])
        assert f"left.dev.{r}.none.change.or" not in e
    assert e["left.dev.place.none.or"] == pytest.approx(e["kerb.dev.along.or"], abs=1e-3) and e["left.dev.main.none.try.or"] == pytest.approx(e["like.dev.out.beside.try.or"], abs=1e-3)
    assert e["left.dev.own.none.or"] == pytest.approx(e["lane.dev.own.or"], abs=1e-3)
    q = f["driving"]["between"]["speed_m_s"]
    less, se = -q["segment"]["difference"], max(q["segment"]["se"], q["street_250_m"]["se"])
    assert e["manner.dev.speed.less"] == pytest.approx(less) and e["manner.dev.speed.ci"] == pytest.approx([less - 1.96 * se, less + 1.96 * se], abs=1e-3) and e["manner.dev.known.sdc"] < e["manner.dev.room.sdc"]
    assert {e[f"left.dev.case.{r}"] for r in ("main", "place", "own")} <= {"a", "b", "c"}
    assert e["street.dev.grow.least"] == min(e[f"street.dev.grow.H{k}"] for k in range(1, 6)) <= e["street.dev.grow.most"]
    low, high = sorted((e["left.dev.place.lane.with.or"], e["left.dev.place.lane.without.or"]))
    assert low < e["left.dev.place.lane.or"] < high
    assert math.prod(e["street.dev.H1.ci"]) == pytest.approx(e["H1.dev.or"] ** 2, rel=1e-3) and sum(e["street.dev.H3.ci"]) == pytest.approx(2 * e["H3.dev.b"], abs=1e-3)
    assert e["street.dev.main.ci"][0] < e["like.dev.out.beside.or"] < e["street.dev.main.ci"][1] and 0.5 < e["street.dev.grow.main"] < 2
    assert e["habit.dev.sdc.share"] > e["habit.dev.beside.share"] and e["habit.dev.slope.or"] > 1 and 0.5 < e["shared.dev.share"] < 1


@pytest.mark.parametrize("dry_run", ["nuplan_h1_womd_dev.json", "nuplan_h1_blind.json"])
def test_the_results_on_nuplan_are_read_once_they_exist(numbers: pn.Numbers, tmp_path: Path, dry_run: str) -> None:
    if (pn.RESULTS / pn.NUPLAN).exists():
        assert any(k.startswith("nu.N1.") for k in numbers.entries)
    else:
        assert not any(re.match(r"nu\.|\w+\.nu\.", k) for k in numbers.entries) and any(pn.NUPLAN in p for p in numbers.pending)
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results)
    shutil.copy(pn.RESULTS / "external" / "dev" / dry_run, results / pn.NUPLAN)
    raw = json.loads((results / pn.NUPLAN).read_text())
    n = pn.build(results)
    e = {k: v["value"] for k, v in n.entries.items()}
    assert not any(pn.NUPLAN in p for p in n.pending) and not re.search(r"\bnan\b|None", " ".join(v["text"] for k, v in n.entries.items() if ".nu." in k or k.startswith("nu.")))
    main = raw["first_question"]["N1"]
    assert e["nu.N1.or"] == pytest.approx(math.exp(main["log_odds_ratio"])) and e["nu.N1.decision"] in ("difference", "equivalent", "inconclusive")
    assert e["nu.reading"] == raw["first_question"]["reading"]["row"] and e["nu.N1.nsdc"] == main["events_in_those_strata"]["sdc"]
    assert {f"nu.{h}.{k}" for h in ("H2", "H3", "H4") for k in ("b", "ci", "pholm", "decision", "reading", "minus.ci")} <= set(e) and ("nu.H3.own.reading" in e) == (dry_run == "nuplan_h1_blind.json")
    few = {k[:-len(".nsdc")] for k in e if re.match(r"(nu|kerb\.nu|like\.nu|step\.nu)\..*\.nsdc$", k) and e[k] < 15 and "nu.N1" not in k and not re.match(r"nu\.H[2-5]$", k[:-len(".nsdc")])}
    assert not any(f"{k}.or" in e or f"{k}.over.or" in e for k in few)                 # the plan: fewer than 15 cut-ins of a kind, their numbers only
    if dry_run == "nuplan_h1_womd_dev.json":                                       # the script run on the development subset: its estimates again
        same = [k for k in e if re.match(r"(like|step|place)\.dev\..*\.(or|n|nsdc|nhdv)$", k) and k.replace(".dev.", ".nu.", 1) in e]
        assert len(same) > 200 and all(e[k.replace(".dev.", ".nu.", 1)] == pytest.approx(e[k]) for k in same)
        kerb = [k for k in e if re.match(r"kerb\.dev\..*\.(or|nsdc|nbeside|nelse|none|one|two|more)$", k)]
        assert len(kerb) > 40 and all(e[k.replace(".dev.", ".nu.", 1)] == pytest.approx(e[k]) for k in kerb)
        assert e["nu.H1.or"] == pytest.approx(e["H1.dev.or"], abs=1e-3) and e["nu.H4.minus.b"] == 0.0
        assert "nu.n.segments" not in e and "like.nu.out.beside.reading" not in e   # D4's rule is for WOMD; nuPlan has the plan's
    else:
        assert e["nu.n.segments"] == 1272 and "nu.city.lasvegas.nsdc" in e and "nu.city.boston.or" not in e
        assert len(few) > 50


def test_the_results_of_the_bench_are_read_once_they_exist(numbers: pn.Numbers, tmp_path: Path) -> None:
    if not (pn.RESULTS / pn.BENCH).exists():
        assert not any(k.startswith("tg.") for k in numbers.entries) and any(pn.BENCH in p for p in numbers.pending)
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results)
    shutil.copy(pn.RESULTS / "external" / "dev" / "tgsim_bench.json", results / pn.BENCH)
    n = pn.build(results)
    e = {k: v["value"] for k, v in n.entries.items() if k.startswith("tg.")}
    main = json.loads((results / pn.BENCH).read_text())["main"]
    assert not any(pn.BENCH in p for p in n.pending) and e["tg.womd.registered.B.or"] == main["odds_ratios"]["womd"]["registered"]["completed_unweighted"]["B"]["value"]
    for setting in ("womd", "published"):
        assert e[f"tg.{setting}.beside.left.ci"] == main["statements"][setting]["main"]["womd_over_B"]["ci95"]
        assert e[f"tg.{setting}.registered.left.or"] == pytest.approx(n.entries["step.conf.out.registered.along.or"]["value"] / e[f"tg.{setting}.registered.B.or"], abs=2e-3)
    assert e["tg.made.H3.b"] == main["statements"]["H3"]["made_by_measurement"] and set(e) >= {"tg.made.H2.ci", "tg.n.windows", "tg.womd.lane.try.B.or"}


def test_what_the_plan_reports_beside_the_external_results_is_among_the_numbers(numbers: pn.Numbers) -> None:
    if not (pn.RESULTS / pn.BENCH).exists() or not (pn.RESULTS / pn.NUPLAN).exists():
        pytest.skip("the external plan has not been run")
    e, bench, nu = {k: v["value"] for k, v in numbers.entries.items()}, *(json.loads((pn.RESULTS / f).read_text()) for f in (pn.BENCH, pn.NUPLAN))
    for k, name in (("all", "all_sites"), ("dev", "6a6e-vfvi"), ("one", "9uas-hf8b")):
        x = bench["other_sets"][name]["odds_ratios"]["womd"]
        assert e[f"tg.{k}.womd.beside.B.ci"] == x["beside_sdc"]["completed"]["B"]["ci95"] and e[f"tg.{k}.womd.registered.B.or"] == x["registered"]["completed_unweighted"]["B"]["value"]
    assert e["tg.n.cutins.one"] == 271 and e["tg.n.cutins"] == 312
    assert e["nu.se.days.refit"] == nu["taken_apart"]["without_one_day_of_a_vehicle"]["se_by_refits"] and e["nu.se.stretches"] == nu["first_question"]["N1"]["se_over_stretches"]
    assert e["nu.met.clusters"] == 23
    if "nu.N1.over.street.ci" in e:                                              # WOMD's counterpart with the larger error that deviation D6 gives it
        assert e["nu.N1.over.street.ci"] == pytest.approx([0.7729, 1.2555], abs=1e-4) and e["nu.N1.over.street.ci"][1] > e["nu.N1.over.ci"][1]


def test_the_external_table_has_every_number_once_both_results_exist(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results)
    for name, dry_run in ((pn.NUPLAN, "nuplan_h1_blind.json"), (pn.BENCH, "tgsim_bench.json")):
        shutil.copy(pn.RESULTS / "external" / "dev" / dry_run, results / name)
    entries = pn.build(results).entries
    keys = {k for r in (*tables.OUTSIDE, *tables.VIEWS) for c in r[1:] for k in tables.KEY.findall(tables.nv(c))}
    assert len(keys) == 30 and keys <= set(entries) and all(entries[f"nu.{h}.decision"]["text"] in ("difference", "equivalent", "inconclusive") for h in ("N1", "N1.try", "H2", "H3", "H4"))
    words = {"caption": "c", "label": "l", "wide": False, "columns": ["", "a", "b", "c"], "columns_tgsim": ["d", "e", "f"], "rows": {r[0]: r[0] for r in (*tables.OUTSIDE, *tables.VIEWS)}}
    lines = [x for x in tables.table_external(words).splitlines() if x.endswith(r"\\")]
    assert len(lines) == 9 and all(x.count("&") == 3 for x in lines)


def test_the_tables_of_the_supplement_say_where_nuplan_has_too_few_cut_ins(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results)
    before = pn.build(results)
    for name, dry_run in ((pn.NUPLAN, "nuplan_h1_blind.json"), (pn.BENCH, "tgsim_bench.json")):
        shutil.copy(pn.RESULTS / "external" / "dev" / dry_run, results / name)
    n = pn.build(results)
    words = {"caption": "c", "label": "l", "wide": True, "columns": ["a", "b", "c", "d"], "pairs": "p", "kept": {d: d for d in tables.KEPT},
             "rows": {x[0]: x[0] for t in (tables.NUPLAN, tables.DIFFERENCES, tables.BENCH) for x in t if x is not tables.RULE}}
    made = {f: f(words) for f in (tables.table_nuplan, tables.table_responses, tables.table_bench)}
    if pn.NUPLAN not in {str(p.relative_to(pn.RESULTS)) for p in pn.RESULTS.rglob("nuplan_h1.json")}:
        assert all(tables.left_out(t, before, "too few") == t for t in made.values())                                    # nothing is said before the results are there
    done = {f: tables.left_out(t, n, "too few") for f, t in made.items()}
    met = {f"nu.apart.{k}.{e}" for k in ("nevermet", "metasone") for e in ("nsdc", "nbeside", "nelse")}            # the dry run does not know who met
    sites = {f"tg.{k}.{v}.{d}.B.{e}" for k in ("all", "dev") for v in tables.SEEN for d in tables.KEPT for e in ("or", "ci")}                 # and has one site
    assert {k for t in done.values() for k in tables.KEY.findall(t)} - set(n.entries) <= met | sites
    first = [x.split(" & ") for x in done[tables.table_nuplan].splitlines() if " & " in x][1:]
    assert len(first) == sum(x is not tables.RULE for x in tables.NUPLAN) and all(len(x) == 5 for x in first)
    for x, cells in zip((x for x in tables.NUPLAN if x is not tables.RULE), first, strict=True):
        if x[4] == "places" and f"{x[1]}.nsdc" not in met:
            few = min(n.entries[f"{x[1]}.{k}"]["value"] for k in ("nsdc", "nbeside", *(("nelse",) if "beside" not in x[1] else ()))) < pn.MIN_EVENTS
            assert (cells[1] == "too few") == (few and x[0] != "main") and (not few or x[2] != "change" or cells[4].strip(" \\") == ""), x[0]
    assert any(c[1] == "too few" for c in first)


def test_every_number_of_the_two_tables_of_d6_is_there_once_it_is_run(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results)
    for s in ("conf", "val"):
        if not (results / pn.FILES[s]["streets"]).exists():                  # the development subset stands in for a sample that has not been read
            shutil.copy(pn.RESULTS / pn.FILES["dev"]["streets"], results / pn.FILES[s]["streets"])
    n = pn.build(results)
    words = {"caption": "c", "label": "l", "wide": True, "columns": ["a", "b", "c", "d", "e"], "samples": ["x", "y"],
             "rows": {k: k for k in (*(x[0] for x in tables.HELD if x is not tables.RULE), *pn.STREETS.values())}}
    for f, columns in ((tables.table_left, 6), (tables.table_streets, 11)):
        made = f(words)
        assert not set(tables.KEY.findall(made)) - set(n.entries)
        rows = [x for x in made.splitlines() if " & " in x and "multicolumn" not in x]
        assert len(rows) > 10 and all(x.count(" & ") == columns - 1 for x in rows)
    assert all(pn.is_post_hoc(k) for k in tables.KEY.findall(tables.table_left(words) + tables.table_streets(words)) if not k.startswith("H"))


def test_an_interval_with_degrees_of_freedom_is_that_of_t(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(pn.RESULTS, results)
    shutil.copy(pn.RESULTS / "external" / "dev" / "nuplan_h1_blind.json", results / pn.NUPLAN)
    raw, e = json.loads((results / pn.NUPLAN).read_text()), pn.build(results).entries
    for h, r in raw["second_question"].items():                              # s62 gives the 90% interval of these by t, and no 95% one
        low, high = e[f"nu.{h}.ci"]["value"]
        assert r["df"] < 40 and low < r["ci90"][0] < r["estimate"] < r["ci90"][1] < high and (high - low) / 2 / r["se"] == pytest.approx(pn.student.ppf(0.975, r["df"]))
        assert (high - low) / 2 / r["se"] > 2.0
    r = raw["taken_apart"]["at_equal_speeds"]["attempts"][raw["first_question"]["estimate"]]
    if "nu.pace.try.change.ci" in e:
        low, high = (math.log(v) for v in e["nu.pace.try.change.ci"]["value"])
        assert (high - low) / 2 / r["above_the_one_without"]["se"] == pytest.approx(pn.student.ppf(0.975, r["df"]))
