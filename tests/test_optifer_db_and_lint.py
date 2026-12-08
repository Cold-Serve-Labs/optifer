"""Tests for scripts/optifer.py (SQLite FTS5 L0-L3 DB, CLI subcommands, and R01..R16 linter).

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import ceiling_calc  # noqa: E402
import check_uma_env  # noqa: E402
import optifer  # noqa: E402
import verify_ab  # noqa: E402
import verify_kld  # noqa: E402


def _run_cli(*args: str, repo_root: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(SCRIPTS_DIR / "optifer.py"), "--repo-root", str(repo_root), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _clone_minimal_repo(tmp_path: Path) -> Path:
    dst = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "reference", dst / "reference")
    shutil.copytree(REPO_ROOT / "scripts", dst / "scripts")
    shutil.copy2(REPO_ROOT / "WRITING_RULES.md", dst / "WRITING_RULES.md")
    return dst


def test_fresh_checkout_search_and_get_without_prebuilt_db(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    assert not (repo / "build").exists()

    # Search auto-builds the DB cleanly on a fresh checkout
    res = _run_cli("search", "turbo6", "--scope", "kv_codec", "--json", "--max-bytes", "2048", repo_root=repo)
    assert res.returncode == 0, res.stderr
    assert len(res.stdout.encode("utf-8")) <= 2048
    data = json.loads(res.stdout)
    assert isinstance(data["results"], list) and len(data["results"]) > 0
    # Retracted facts must be excluded by default
    assert all(item["status"] != "retracted" for item in data["results"])


def test_build_and_deterministic_queries(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    r1 = optifer.build_database(repo, write_queries=True)
    q1 = {p.name: p.read_text(encoding="utf-8") for p in (repo / "queries").glob("*.md")}
    r2 = optifer.build_database(repo, write_queries=True)
    q2 = {p.name: p.read_text(encoding="utf-8") for p in (repo / "queries").glob("*.md")}

    assert r1["rules"] == 56
    assert r1["dead_ends"] >= 30
    assert r1["facts"] >= 500
    assert r1["generation_hash"] == r2["generation_hash"]
    assert set(q1.keys()) == {"by-hardware.md", "by-bottleneck.md", "by-symptom.md"}
    assert q1 == q2


def test_search_max_bytes_floor_and_valid_json(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    optifer.build_database(repo, write_queries=False)

    # Below MIN_MAX_BYTES must fail closed
    bad = _run_cli("search", "decode", "--max-bytes", "16", "--json", repo_root=repo)
    assert bad.returncode == 2

    # Tight valid budget (128 bytes) must stay <= 128 bytes and parse as valid JSON
    tight = _run_cli("search", "decode", "--max-bytes", "128", "--json", repo_root=repo)
    assert tight.returncode == 0, tight.stderr
    assert len(tight.stdout.strip().encode("utf-8")) <= 128
    parsed = json.loads(tight.stdout)
    assert "results" in parsed and "truncated" in parsed

    # --limit 0 returns empty list cleanly
    assert optifer.search_db(repo, "decode", limit=0) == []


def test_search_scope_sql_no_starvation_for_rare_scopes(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    optifer.build_database(repo, write_queries=False)

    hits_10 = optifer.search_db(repo, "decode", scope="nvidia_cuda", limit=10)
    hits_500 = optifer.search_db(repo, "decode", scope="nvidia_cuda", limit=500)
    assert len(hits_500) >= 3
    assert len(hits_10) == min(10, len(hits_500))
    assert all("nvidia_cuda" in h["scope"] for h in hits_10)


def test_stale_db_auto_rebuilds_and_full_doc_body_indexed_past_16kb(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    optifer.build_database(repo, write_queries=False)

    # Add a > 20 KB Markdown document with a unique sentinel beyond 16,000 bytes
    big_doc = repo / "core" / "99_long_body_test.md"
    big_doc.parent.mkdir(parents=True, exist_ok=True)
    padding = ("memory bandwidth ceiling analysis paragraph text.\n" * 400)
    assert len(padding) > 18000
    big_doc.write_text(
        "# Long Body Test\n\n" + padding + "\nTAIL_SENTINEL_XYZZY_98765\n",
        encoding="utf-8",
    )

    # Do NOT call build_database manually; _open_or_build_db must detect staleness and auto-rebuild
    hits = optifer.search_db(repo, "TAIL_SENTINEL_XYZZY_98765", limit=5)
    assert any(h["id"] == "doc:core/99_long_body_test.md" for h in hits)

    # Mutate file again and verify auto-rebuild reflects updated text immediately
    big_doc.write_text(
        "# Long Body Test\n\n" + padding + "\nSECOND_EDIT_SENTINEL_43210\n",
        encoding="utf-8",
    )
    hits2 = optifer.search_db(repo, "SECOND_EDIT_SENTINEL_43210", limit=5)
    assert any(h["id"] == "doc:core/99_long_body_test.md" for h in hits2)


def test_search_include_retracted_flag(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    optifer.build_database(repo, write_queries=False)

    default_hits = optifer.search_db(repo, "RETRACTED 253", include_retracted=False)
    assert all(h["status"] != "retracted" for h in default_hits)

    hist_hits = optifer.search_db(repo, "RETRACTED 253", include_retracted=True)
    assert any(h["status"] == "retracted" for h in hist_hits)


def test_get_trace_source_lines_gate_lookup_fact_and_dead_ends_cli(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    optifer.build_database(repo, write_queries=False)

    # get rule OPT-42 checks real 1-based YAML line number (NOT list index 42!)
    g42 = _run_cli("get", "OPT-42", "--json", repo_root=repo)
    assert g42.returncode == 0
    g42_obj = json.loads(g42.stdout)
    assert g42_obj["id"] == "OPT-42" and g42_obj["type"] == "rule"
    assert g42_obj["source_line"] > 100

    # trace OPT-42 resolves gate_ref scripts/check_uma_env.py on disk (NOT missing!)
    t42 = _run_cli("trace", "OPT-42", "--json", repo_root=repo)
    assert t42.returncode == 0
    t42_obj = json.loads(t42.stdout)
    gate_edges = [e for e in t42_obj["edges_walked"] if e["rel"] == "verified_by"]
    assert len(gate_edges) == 1
    assert gate_edges[0]["to"] == "scripts/check_uma_env.py"
    assert gate_edges[0]["exists_on_disk"] is True
    assert gate_edges[0]["source"] == "scripts/check_uma_env.py:1"

    # Human trace output must print real script path, NOT '(missing)' for existing gate script
    t42_txt = _run_cli("trace", "OPT-42", repo_root=repo)
    assert t42_txt.returncode == 0
    assert "scripts/check_uma_env.py (scripts/check_uma_env.py:1)" in t42_txt.stdout
    assert "scripts/check_uma_env.py (missing)" not in t42_txt.stdout

    # trace OPT-48 walks to facts and DEAD-04
    t = _run_cli("trace", "OPT-48", "--json", repo_root=repo)
    assert t.returncode == 0
    t_obj = json.loads(t.stdout)
    targets = {e["to"] for e in t_obj["edges_walked"]}
    assert "PWR-direct-dispatch-neg-1202" in targets
    assert "DEAD-04" in targets

    # fact subcommand
    f = _run_cli("fact", "PWR-fan-plateau-1202", "--json", repo_root=repo)
    assert f.returncode == 0
    f_obj = json.loads(f.stdout)
    assert f_obj["id"] == "PWR-fan-plateau-1202" and f_obj["wrong_if"]

    # dead-ends filter + invalid --scope fails closed
    de = _run_cli("dead-ends", "--category", "energy_thermal", "--json", repo_root=repo)
    assert de.returncode == 0
    de_list = json.loads(de.stdout)
    assert len(de_list) >= 4 and all(x["category"] == "energy_thermal" for x in de_list)

    de_bad_scope = _run_cli("dead-ends", "--scope", "bogus_typo_scope", repo_root=repo)
    assert de_bad_scope.returncode == 2


@pytest.mark.parametrize("symptom,expected_id", [
    ("T1", "T1"),
    ("decode_slow", "T1"),
    ("prefill_slow", "T2"),
    ("spec_regression", "T3"),
    ("kld_fail", "T4"),
    ("oom", "T5"),
    ("spinner", "T6"),
    ("thermal", "T6"),
    ("decode bandwidth stall", "T1"),
    ("gpu fan pumping noise", "T6"),
])
def test_triage_routing(symptom: str, expected_id: str) -> None:
    res = optifer.triage_symptom(REPO_ROOT, symptom)
    assert res["symptom_id"] == expected_id
    assert len(res["rules"]) >= 3
    assert len(res["dead_ends"]) >= 1
    assert len(res["gate_refs"]) >= 1


@pytest.mark.parametrize("bad_symptom", ["a", "no", "in", "x", "completely_unknown_xyz_symptom"])
def test_triage_rejects_short_substrings_and_unknown_symptoms(bad_symptom: str) -> None:
    with pytest.raises(ValueError):
        optifer.triage_symptom(REPO_ROOT, bad_symptom)


def test_triage_invalid_scope_fails_closed() -> None:
    with pytest.raises(ValueError):
        optifer.triage_symptom(REPO_ROOT, "T1", scope="bogus_typo_scope")


def test_real_repo_full_and_phase1_lint_is_zero_violations() -> None:
    viols_p1 = optifer.lint_repo(REPO_ROOT, strict=True, phase1_only=True)
    assert viols_p1 == [], f"Unexpected phase1 lint violations: {viols_p1}"
    viols_full = optifer.lint_repo(REPO_ROOT, strict=True, phase1_only=False)
    assert viols_full == [], f"Unexpected full-repo lint violations: {viols_full}"


def test_standard_yaml_safety_rejects_unquoted_colon_in_rules_and_gates(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    rules_p = repo / "reference" / "rules.yaml"
    rules_p.write_text(
        rules_p.read_text(encoding="utf-8")
        + "\n- id: OPT-98\n"
        + "  title: Unquoted colon test\n"
        + "  tier: T1:UNIV\n"
        + "  scope: [any]\n"
        + "  doc_path: core/01_hardware_ceilings.md\n"
        + "  rule: Never leave an unquoted colon: inside a plain scalar value.\n"
        + "  wrong_if: Always invalid YAML.\n"
        + "  evidence_ids: [PEAK-paper]\n",
        encoding="utf-8",
    )
    viols = optifer.lint_repo(repo, strict=True, phase1_only=True)
    assert any(v.rule == "R01" and "Invalid standard YAML" in v.message for v in viols)

    with pytest.raises(optifer.YAMLParseError):
        optifer.parse_yaml_subset("rule: bad colon: value\n", strict_yaml=True)

    # Also verify gates.yaml rejects invalid YAML
    repo2 = _clone_minimal_repo(tmp_path / "g2")
    gates_p = repo2 / "reference" / "gates.yaml"
    gates_p.write_text(gates_p.read_text(encoding="utf-8") + "\nbad_gate:\n  note: unquoted: colon\n", encoding="utf-8")
    viols2 = optifer.lint_repo(repo2, strict=True, phase1_only=True)
    assert any(v.rule == "R09" and "Invalid standard YAML" in v.message for v in viols2)


def test_r14_path_traversal_and_r06_missing_doc_path_caught(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    (repo / "traversal.md").write_text(
        "# Traversal Test\n\n"
        "Abs: [etc](/etc/passwd)\n"
        "Rel: [rel](../../../../../../etc/passwd)\n"
        "Img: ![imgescape](../../../../../../etc/passwd)\n"
        "File: [fileuri](file:///etc/passwd)\n",
        encoding="utf-8",
    )
    viols = optifer.lint_repo(repo, strict=True, phase1_only=True)
    r14_msgs = [v.message for v in viols if v.rule == "R14" and v.path == "traversal.md"]
    assert len(r14_msgs) == 4
    assert any("Absolute" in m for m in r14_msgs)
    assert sum("Path traversal" in m for m in r14_msgs) == 2
    assert any("file://" in m for m in r14_msgs)

    # R14 source_chapter, gate_ref, and script_ref traversal checks
    facts_p = repo / "reference" / "facts.jsonl"
    facts_p.write_text(
        facts_p.read_text(encoding="utf-8")
        + json.dumps({
            "id": "T-trav-src",
            "kind": "measured",
            "scope": ["any"],
            "strength": "medium",
            "claim": "Traversal test fact.",
            "wrong_if": "Always invalid traversal test.",
            "source_chapter": "../../../../../../../etc/passwd",
            "date": "2026-12-08",
        })
        + "\n",
        encoding="utf-8",
    )
    rules_p = repo / "reference" / "rules.yaml"
    rules_p.write_text(
        rules_p.read_text(encoding="utf-8")
        + "\n- id: OPT-97\n"
        + "  title: Ghost doc test\n"
        + "  tier: T1:UNIV\n"
        + "  scope: [any]\n"
        + "  doc_path: core/99_ghost_missing.md\n"
        + "  gate_ref: ../../../../../../etc/passwd\n"
        + "  rule: Verify missing doc_path and gate_ref traversal fail lint.\n"
        + "  wrong_if: Test only.\n"
        + "  evidence_ids: [PEAK-paper]\n",
        encoding="utf-8",
    )
    gates_p = repo / "reference" / "gates.yaml"
    gates_p.write_text(
        gates_p.read_text(encoding="utf-8")
        + "\ntrav_gate:\n"
        + "  script_ref: ../../../../../../etc/passwd\n",
        encoding="utf-8",
    )
    full_viols = optifer.lint_repo(repo, strict=True, phase1_only=False)
    assert any(v.rule == "R06" and "core/99_ghost_missing.md" in v.message for v in full_viols)
    assert any(v.rule == "R14" and v.path == "reference/facts.jsonl" and "escapes repository root" in v.message for v in full_viols)
    assert any(v.rule == "R14" and v.path == "reference/rules.yaml" and "gate_ref escapes repository root" in v.message for v in full_viols)
    assert any(v.rule == "R14" and v.path == "reference/gates.yaml" and "script_ref escapes repository root" in v.message for v in full_viols)


def test_yaml_space_plus_tab_indent_rejected_across_all_parsers(tmp_path: Path) -> None:
    with pytest.raises(optifer.YAMLParseError, match="Tabs not allowed"):
        optifer.parse_yaml_subset("kld_gate:\n  \tmax_mean_kld: 0.0005\n", strict_yaml=True)
    bad_gates = tmp_path / "tab_gates.yaml"
    bad_gates.write_text("roofline_gate:\n  \tmin_last_round_fill: 0.85\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tabs not allowed"):
        ceiling_calc.load_gates_section_fail_closed("roofline_gate", bad_gates)


def test_lint_catches_widened_hygiene_leaks_without_false_positives(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    # Construct planted leak strings dynamically so test source itself contains zero literal leaks
    leaks = [
        "/" + "mnt/" + "ssd/private_dir/log.txt",
        "LLM" + "-999",
        "$" + "499.00",
        "Opus" + " MAX",
        "review after " + "Sol",
        "Fable" + " 5.2",
        "Claude" + " Code plugin hook",
        "Hel" + "ium browser",
        "Hyp" + "rland compositor",
        "gufo" + "-wt-lae",
        "night_" + "1124b",
        "BRIEF" + ".md",
        "THE " + "TABLE",
        "prev_" + "1113",
        "Subagents " + "should return",
        "sums " + "are mine",
        "my " + "caveat",
        "dar" + "ling",
    ]
    bad_agent = "internal_" + "agent_x"
    (repo / "notes.md").write_text(
        "# Temp\n\n" + "\n".join(f"Line {i}: {s}" for i, s in enumerate(leaks)) + f"\nAgent: {bad_agent}\n",
        encoding="utf-8",
    )
    # Clean prose containing benign words that must NOT false-positive
    (repo / "clean_prose.md").write_text(
        "# Clean Prose\n\n"
        "A solid solution on the console resolves isolated problems in the table below.\n"
        "Cold I$ 0.33 ms overhead on L1 instruction cache.\n"
        "Load into " + "Claude" + " Code, Codex, Gemini CLI, Cursor, or Pi.\n",
        encoding="utf-8",
    )
    denylist = tmp_path / "deny.txt"
    denylist.write_text(f"custom_agent::{bad_agent}\n", encoding="utf-8")

    viols = optifer.lint_repo(repo, strict=True, phase1_only=True, private_denylist=denylist)
    notes_r12 = [v for v in viols if v.rule == "R12" and v.path == "notes.md"]
    clean_r12 = [v for v in viols if v.rule == "R12" and v.path == "clean_prose.md"]
    assert clean_r12 == [], f"False-positive R12 leaks on clean_prose.md: {clean_r12}"
    assert len(notes_r12) >= len(leaks) + 1


def test_lint_strict_vs_non_strict_advisory_exit_code(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    # Remove optional reference docs that link to chapters omitted in _clone_minimal_repo
    for opt_md in ("glossary.md", "bibliography.md"):
        p = repo / "reference" / opt_md
        if p.is_file():
            p.unlink()
    # Plant a > 600-char advisory bullet (warning in non-strict, failure in --strict)
    (repo / "long_bullet.md").write_text(
        "# Advisory Test\n\n- " + ("word " * 140) + "\n",
        encoding="utf-8",
    )
    r_nonstrict = _run_cli("lint", "--phase1-only", repo_root=repo)
    assert r_nonstrict.returncode == 0, r_nonstrict.stdout + r_nonstrict.stderr
    assert "WARN" in r_nonstrict.stdout

    r_strict = _run_cli("lint", "--phase1-only", "--strict", repo_root=repo)
    assert r_strict.returncode == 1


def test_gates_yaml_parity_across_all_four_gate_scripts() -> None:
    gates = optifer.load_gates(REPO_ROOT)
    assert set(gates.keys()) == {"ab_gate", "kld_gate", "uma_thermal_memory_gate", "roofline_gate"}
    assert verify_ab.load_gates_section_fail_closed("ab_gate")["temp_abort_c"] == 95.0
    assert verify_kld.load_gates_section_fail_closed("kld_gate")["allow_lossy_as_default"] is False
    assert check_uma_env.load_gates_section_fail_closed("uma_thermal_memory_gate")["require_clean_klog"] is True
    assert ceiling_calc.load_gates_section_fail_closed("roofline_gate")["min_last_round_fill"] == 0.85


def test_lint_catches_retracted_rule_citation_and_dangling_id(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    rules_p = repo / "reference" / "rules.yaml"
    rules_p.write_text(
        rules_p.read_text(encoding="utf-8")
        + "\n- id: OPT-99\n"
        + "  title: Bad test rule\n"
        + "  tier: T1:UNIV\n"
        + "  scope: [any]\n"
        + "  doc_path: core/01_hardware_ceilings.md\n"
        + "  rule: Never cite retracted facts or missing IDs.\n"
        + "  wrong_if: Test only.\n"
        + "  evidence_ids: [RETRACT-253, NONEXISTENT-ID-42]\n",
        encoding="utf-8",
    )
    viols = optifer.lint_repo(repo, strict=True, phase1_only=True)
    rules_hit = {v.rule for v in viols}
    assert "R12" in rules_hit
    assert "R14" in rules_hit


def test_lint_catches_missing_schema_pandoc_anchor_and_unescaped_pipe(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    (repo / "scripts" / "schemas" / "kld_report.schema.json").unlink()
    (repo / "sample.md").write_text(
        "# Title {#pandoc-bad}\n\n| Col A | Col B |\n|---|---|\n| `a|b` | ok |\n",
        encoding="utf-8",
    )
    viols = optifer.lint_repo(repo, strict=True, phase1_only=True)
    rules_hit = {v.rule for v in viols}
    assert "R16" in rules_hit
    assert "R13" in rules_hit
    assert "R15" in rules_hit


def test_lint_enforces_rules_ssot_parity_when_prose_present(tmp_path: Path) -> None:
    repo = _clone_minimal_repo(tmp_path)
    ch = repo / "core" / "01_hardware_ceilings.md"
    ch.parent.mkdir(parents=True, exist_ok=True)
    ch.write_text(
        "---\ndoc_id: core-01\ntier: T1:UNIV\nscope: [any]\nlast_verified: 2026-12-08\n---\n"
        "# Hardware Ceilings\n"
        "## 1. Crux & Routing\nOPT-01 only.\n"
        "## 2. Mental Model & Invariants\nText.\n"
        "## 3. Decision Flowchart / Table\nText.\n"
        "## 4. What to Do\nOPT-01\n"
        "## 5. What NOT to Do\nDEAD-05\n"
        "## 6. What to Check\n`scripts/ceiling_calc.py`\n"
        "## 7. Common Traps & Symptom Hooks\nT1\n",
        encoding="utf-8",
    )
    viols = optifer.lint_repo(repo, strict=True, phase1_only=True)
    r06 = [v for v in viols if v.rule == "R06"]
    assert len(r06) == 1 and "OPT-02" in r06[0].message
