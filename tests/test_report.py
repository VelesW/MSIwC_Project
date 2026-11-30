"""The report's generated LaTeX fragments must match the current result tables (no stale numbers in the PDF)."""
import re

import pytest

from src.reporting.report_tables import OUT_DIR, TABLES, dec, integer, pct, render_all


def test_polish_number_formatting():
    assert dec(0.83566) == "0,836"
    assert dec(1414.77, 1) == "1\\,414,8"
    assert integer(2070882) == "2\\,070\\,882"
    assert pct(0.8208) == "82,1\\pct"


@pytest.fixture(scope="module")
def rendered():
    if not TABLES.is_dir():
        pytest.skip("results/tables not generated")
    return render_all()


def test_generated_fragments_up_to_date(rendered):
    for name, text in rendered.items():
        path = OUT_DIR / name
        assert path.exists(), f"{path} missing - run `python -m src.reporting.report_tables`"
        assert path.read_text(encoding="utf-8") == text, f"{name} is stale - run `python -m src.reporting.report_tables`"


def test_report_uses_only_defined_macros(rendered):
    """Every generated-number macro used in report_pl.tex is defined (a typo would break the build)."""
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", rendered["liczby.tex"]))
    tex = (OUT_DIR.parent / "report_pl.tex").read_text(encoding="utf-8")
    used = set(re.findall(r"\\((?:RF|AE|Swp|EThree|NTest|Rule|Attack)[A-Za-z]*)", tex))
    assert used <= defined, f"undefined: {sorted(used - defined)}"


def test_macros_never_swallow_a_space(rendered):
    """A macro directly followed by whitespace loses the space in LaTeX ('20z' instead of '20 z')."""
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", rendered["liczby.tex"])
    tex = (OUT_DIR.parent / "report_pl.tex").read_text(encoding="utf-8")
    bad = re.findall(r"\\(" + "|".join(sorted(names, key=len, reverse=True)) + r")(?![A-Za-z])[ \n]", tex)
    assert not bad, f"use \\Macro{{}} or '\\Macro\\ ' for: {sorted(set(bad))}"
