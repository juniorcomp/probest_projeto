from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import PROJECT_ROOT, RAW_CSV_PATH
from src.pipeline import run_pipeline
from src.report_tables import (
    _escape_tex,
    _fmt_pt,
    _fmt_pvalue_tex,
    _fmt_sci_tex,
    _fmt_signed_pct,
)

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

EDA_VARIANCE_TABLES: set[str] = {
    "tab_eda_overall",
    "tab_eda_servers_throughput",
    "tab_eda_servers_rtt_loss",
    "tab_eda_clients_throughput",
    "tab_eda_clients_rtt_loss",
    "tab_eda_selected",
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
    for name, tex_path in artifacts.latex_tables.items():
        assert tex_path.exists()
        text = tex_path.read_text(encoding="utf-8")
        assert text.strip()
        assert r"\begin{tabular}" in text
        assert r"\end{tabular}" in text
        assert not re.search(r"\bnan\b", text, flags=re.IGNORECASE)
        assert not re.search(r"-0,0+(?![0-9])", text), f"Negative zero found in {name}"
        if name in EDA_VARIANCE_TABLES:
            assert "Var." in text, f"Missing Var. column in {name}"

    assert artifacts.figures == {}


def test_run_pipeline_with_figures_synthetic(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    servers = ("server01", "server04", "server07")
    for client in ("client01", "client10", "client13"):
        for idx in range(30):
            rows.append(
                {
                    "timestamp": f"2025-08-{(idx % 28) + 1:02d} {idx % 24:02d}:00:00.000 +0000",
                    "download_throughput_bps": float(rng.gamma(4.0, 120e6)),
                    "upload_throughput_bps": float(rng.gamma(3.5, 60e6)),
                    "rtt_download_sec": max(0.002, float(rng.normal(0.03, 0.008))),
                    "rtt_upload_sec": max(0.002, float(rng.normal(0.025, 0.007))),
                    "packet_loss_percent": float(rng.uniform(0.5, 8.0)),
                    "client": client,
                    "server": servers[idx % len(servers)],
                }
            )
    raw_csv = tmp_path / "raw.csv"
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    artifacts = run_pipeline(
        raw_path=raw_csv,
        processed_path=tmp_path / "processed" / "clean.csv",
        tables_dir=tmp_path / "tables",
        figures_dir=tmp_path / "figures",
        latex_tables_dir=tmp_path / "tables" / "latex",
        skip_figures=False,
    )

    assert len(artifacts.figures) == 18
    for fig_path in artifacts.figures.values():
        assert fig_path.exists()
        assert fig_path.suffix == ".png"
        assert fig_path.stat().st_size > 1000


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


def test_report_table_formatters_and_edge_cases() -> None:
    assert _escape_tex(r"a_b % & $ #") == r"a\_b \% \& \$ \#"
    assert _fmt_pt(-0.004, 2) == "0,00"
    assert _fmt_pt(1234.567, 2) == "1.234,57"
    assert _fmt_signed_pct(-0.03956, 1) == r"0,0\%"
    assert _fmt_signed_pct(0.0, 1) == r"0,0\%"
    assert _fmt_signed_pct(1.24, 1) == r"+1,2\%"
    assert _fmt_signed_pct(-1.24, 1) == r"-1,2\%"

    assert _fmt_pvalue_tex(0.0) == r"$< 10^{-300}$"
    assert r"\times 10^{-61}" in _fmt_pvalue_tex(5.89e-61)
    with pytest.raises(ValueError, match="Invalid p-value"):
        _fmt_pvalue_tex(-0.1)
    with pytest.raises(ValueError, match="Invalid p-value"):
        _fmt_pvalue_tex(1.5)

    with pytest.raises(ValueError, match="non-finite"):
        _fmt_sci_tex(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        _fmt_sci_tex(float("inf"))


def test_notebooks_valid_and_clean() -> None:
    nb_dir = PROJECT_ROOT / "notebooks"
    nb_files = sorted(nb_dir.glob("*.ipynb"))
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
    assert main_tex.exists(), f"Missing {main_tex}"
    assert md_report.exists(), f"Missing {md_report}"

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
