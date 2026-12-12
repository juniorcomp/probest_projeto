from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.data import PROJECT_ROOT, RAW_CSV_PATH
from src.pipeline import run_pipeline

EXPECTED_CSV_TABLES: set[str] = {
    "eda_cleaning_audit",
    "eda_overall_si",
    "eda_overall_display",
    "eda_by_client_si",
    "eda_by_client_display",
    "eda_by_server_si",
    "eda_by_server_display",
    "eda_client_server_summary",
    "eda_temporal_split_selected",
    "eda_spearman_selected",
    "mle_estimates_si",
    "mle_estimates_display",
    "bayes_posterior_display",
    "bayes_posterior_si",
    "bayes_sensitivity_summary",
    "lrt_results_display",
    "lrt_results_si",
}

EXPECTED_LATEX_TABLES: set[str] = {
    "tab_eda_overall",
    "tab_eda_servers_throughput",
    "tab_eda_servers_rtt_loss",
    "tab_eda_clients_throughput",
    "tab_eda_clients_rtt_loss",
    "tab_eda_selected",
    "tab_eda_temporal_split",
    "tab_mle_estimates",
    "tab_bayes_posterior_weak",
    "tab_bayes_sensitivity",
    "tab_lrt_results",
}


def test_run_pipeline_skip_figures_end_to_end(tmp_path: Path) -> None:
    proc_path = tmp_path / "processed" / "ndt_tests_clean.csv"
    tables_dir = tmp_path / "tables"
    latex_dir = tables_dir / "latex"
    figures_dir = tmp_path / "figures"

    artifacts = run_pipeline(
        raw_path=RAW_CSV_PATH,
        processed_path=proc_path,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        latex_tables_dir=latex_dir,
        skip_figures=True,
    )

    assert artifacts.processed_csv.exists()
    clean_df = pd.read_csv(artifacts.processed_csv)
    assert len(clean_df) == 7087

    assert set(artifacts.tables.keys()) == EXPECTED_CSV_TABLES
    for path in artifacts.tables.values():
        assert path.exists()
        assert path.stat().st_size > 0

    assert set(artifacts.latex_tables.keys()) == EXPECTED_LATEX_TABLES
    for tex_path in artifacts.latex_tables.values():
        assert tex_path.exists()
        text = tex_path.read_text(encoding="utf-8")
        assert text.strip()
        assert r"\begin{tabular}" in text
        assert r"\end{tabular}" in text
        assert not re.search(r"\bnan\b", text, flags=re.IGNORECASE)

    assert artifacts.figures == {}


def test_pipeline_determinism(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    art_a = run_pipeline(
        raw_path=RAW_CSV_PATH,
        processed_path=dir_a / "ndt_tests_clean.csv",
        tables_dir=dir_a / "tables",
        figures_dir=dir_a / "figures",
        skip_figures=True,
    )
    art_b = run_pipeline(
        raw_path=RAW_CSV_PATH,
        processed_path=dir_b / "ndt_tests_clean.csv",
        tables_dir=dir_b / "tables",
        figures_dir=dir_b / "figures",
        skip_figures=True,
    )

    assert art_a.processed_csv.read_bytes() == art_b.processed_csv.read_bytes()
    for name in EXPECTED_CSV_TABLES:
        assert art_a.tables[name].read_bytes() == art_b.tables[name].read_bytes()
    for name in EXPECTED_LATEX_TABLES:
        assert (
            art_a.latex_tables[name].read_bytes()
            == art_b.latex_tables[name].read_bytes()
        )


def test_notebooks_valid_and_clean() -> None:
    nb_dir = PROJECT_ROOT / "notebooks"
    nb_files = sorted(nb_dir.glob("*.ipynb"))
    if not nb_files:
        pytest.skip("Notebooks not created yet.")

    assert len(nb_files) >= 4
    for nb_path in nb_files:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4
        cells = data.get("cells", [])
        assert cells, f"Notebook {nb_path.name} has no cells."
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        assert code_cells, f"Notebook {nb_path.name} has no code cells."
        for cell in code_cells:
            source = "".join(cell.get("source", []))
            ast.parse(source, filename=nb_path.name)
            assert cell.get("outputs", []) == [], (
                f"Notebook {nb_path.name} contains non-empty cell outputs."
            )
            assert cell.get("execution_count") is None, (
                f"Notebook {nb_path.name} contains execution_count."
            )


def test_report_references_exist() -> None:
    latex_dir = PROJECT_ROOT / "reports" / "latex"
    main_tex = latex_dir / "main.tex"
    md_report = PROJECT_ROOT / "reports" / "markdown" / "relatorio_completo.md"
    if not main_tex.exists() or not md_report.exists():
        pytest.skip("Final reports not created yet.")

    tex_files = [main_tex, *sorted((latex_dir / "sections").glob("*.tex"))]
    input_pattern = re.compile(r"\\input\{([^}]+)\}")
    graphics_pattern = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
    figures_dir = PROJECT_ROOT / "reports" / "figures"

    for tex_file in tex_files:
        content = tex_file.read_text(encoding="utf-8")
        for rel in input_pattern.findall(content):
            resolved = (latex_dir / rel).resolve()
            if not resolved.exists() and not rel.endswith(".tex"):
                resolved = (latex_dir / f"{rel}.tex").resolve()
            assert resolved.exists(), (
                f"Missing \\input target '{rel}' referenced in {tex_file.name}"
            )
        for img in graphics_pattern.findall(content):
            fig_path = (figures_dir / img).resolve()
            if not fig_path.exists():
                fig_path = (latex_dir / img).resolve()
            assert fig_path.exists(), (
                f"Missing figure '{img}' referenced in {tex_file.name}"
            )

    md_text = md_report.read_text(encoding="utf-8")
    md_img_pattern = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    md_images = md_img_pattern.findall(md_text)
    assert len(md_images) >= 18
    for rel in md_images:
        resolved = (md_report.parent / rel).resolve()
        assert resolved.exists(), f"Missing Markdown image '{rel}' in {md_report.name}"
