"""docs/options.md, the register of options, must name every flag of scripts/generate_pf.py, every
keyword of solve() and every flag of the ledger scripts, so that no option comes in without a
status.  A new option: add a line to the register (status, what decides it)."""
import inspect
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REGISTER = (REPO / "docs" / "options.md").read_text(encoding="utf-8")


def _named(name: str) -> bool:
    """`name` in backticks, not as the prefix of a longer name (--chart is not --charts)."""
    return re.search("`" + re.escape(name) + r"(?![\w-])", REGISTER) is not None


def _flags(script: str) -> list:
    src = (REPO / "scripts" / script).read_text(encoding="utf-8")
    return sorted(set(re.findall(r'add_argument\(\s*"(--[\w-]+)"', src)))


def test_generate_pf_flags_are_registered():
    flags = _flags("generate_pf.py")
    assert len(flags) > 20                                   # the pattern still finds them
    missing = [f for f in flags if not _named(f)]
    assert not missing, f"generate_pf.py flags missing from docs/options.md: {missing}"


def test_solve_keywords_are_registered():
    from toricpf.driver import solve
    names = [p.name for p in inspect.signature(solve).parameters.values()
             if p.kind is p.KEYWORD_ONLY]
    assert len(names) > 30
    missing = [n for n in names if not _named(n)]
    assert not missing, f"solve() keywords missing from docs/options.md: {missing}"


LEDGER_SCRIPTS = ("merge_ledgers.py", "verify_records.py", "audit_proofs.py")


def _in_backticks(name: str) -> bool:
    """`name` anywhere inside a backticked span, whole (`verify_records.py --cores` names
    --cores)."""
    return re.search(r"`[^`]*?(?<![\w-])" + re.escape(name) + r"(?![\w-])[^`]*`", REGISTER) is not None


def test_ledger_script_flags_are_registered():
    """Each flag of the ledger scripts inside some backticked span of the register -- a plain
    mention in prose does not count."""
    missing = {s: gone for s in LEDGER_SCRIPTS if (gone := [f for f in _flags(s) if not _in_backticks(f)])}
    assert not missing, f"flags missing from docs/options.md: {missing}"


def test_the_matchers():
    assert _named("--mum-chart") and not _named("--mum-char")
    assert _named("lattice_step") and not _named("lattice_ste")
    assert _in_backticks("--cores") and not _in_backticks("--no-such-flag")


def test_notebook_outputs_carry_no_paths():
    """Review D, D7.1: the stored outputs of the examples' notebooks are published with the
    repository, and three of them held the author's paths (the 4ti2 banner of the time).  Clear
    or re-run them before a release; the banner prints no paths since 1.0.0rc1."""
    import json
    for nb in sorted((REPO / "examples").glob("*.ipynb")):
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        text = json.dumps([c.get("outputs", []) for c in cells])
        for bad in ("/Users/", "/home/", "\\\\Users\\\\", "miniforge", "miniconda", "anaconda3"):
            assert bad not in text, f"{nb.name}: a stored output names a path ({bad})"
