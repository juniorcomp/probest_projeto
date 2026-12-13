from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.bayes import run_bayes_tables
from src.data import PROCESSED_CSV_PATH, PROJECT_ROOT, RAW_CSV_PATH
from src.eda import run_eda_tables
from src.lrt import run_lrt_tables
from src.mle import run_mle_tables
from src.plots import (
    FIGURES_DIR,
    generate_bayes_figures,
    generate_eda_figures,
    generate_lrt_figures,
    generate_mle_figures,
)
from src.report_tables import export_latex_tables

SEED: int = 42
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"


@dataclass(frozen=True)
class PipelineArtifacts:
    """Paths to all processed datasets, summary tables, LaTeX tables, and figures."""

    processed_csv: Path
    tables: dict[str, Path]
    latex_tables: dict[str, Path]
    figures: dict[str, Path]


def run_pipeline(
    raw_path: Path | str = RAW_CSV_PATH,
    processed_path: Path | str = PROCESSED_CSV_PATH,
    tables_dir: Path | str = TABLES_DIR,
    figures_dir: Path | str = FIGURES_DIR,
    latex_tables_dir: Path | str | None = None,
    seed: int = SEED,
    skip_figures: bool = False,
) -> PipelineArtifacts:
    """Execute the deterministic end-to-end pipeline from raw CSV to tables and figures."""
    np.random.seed(seed)

    proc_target = Path(processed_path)
    out_tables_dir = Path(tables_dir)
    out_figures_dir = Path(figures_dir)

    eda_tables = run_eda_tables(
        raw_path=raw_path, processed_path=proc_target, tables_dir=out_tables_dir
    )
    mle_tables = run_mle_tables(clean_path=proc_target, tables_dir=out_tables_dir)
    bayes_tables = run_bayes_tables(clean_path=proc_target, tables_dir=out_tables_dir)
    lrt_tables = run_lrt_tables(clean_path=proc_target, tables_dir=out_tables_dir)

    table_names = [
        *eda_tables.keys(),
        *mle_tables.keys(),
        *bayes_tables.keys(),
        *lrt_tables.keys(),
    ]
    tables: dict[str, Path] = {
        name: out_tables_dir / f"{name}.csv" for name in table_names
    }

    latex_tables = export_latex_tables(
        tables_dir=out_tables_dir, latex_tables_dir=latex_tables_dir
    )

    figures: dict[str, Path] = {}
    if not skip_figures:
        clean_df = pd.read_csv(proc_target)
        clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"], utc=True)
        figures.update(generate_eda_figures(df=clean_df, figures_dir=out_figures_dir))
        figures.update(generate_mle_figures(df=clean_df, figures_dir=out_figures_dir))
        figures.update(generate_bayes_figures(df=clean_df, figures_dir=out_figures_dir))
        figures.update(generate_lrt_figures(df=clean_df, figures_dir=out_figures_dir))

    return PipelineArtifacts(
        processed_csv=proc_target,
        tables=tables,
        latex_tables=latex_tables,
        figures=figures,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate clean NDT dataset, CSV/LaTeX tables, and publication figures."
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip regenerating PNG figures (useful for fast table-only checks).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    artifacts = run_pipeline(skip_figures=args.skip_figures)
    print(f"Processed CSV: {artifacts.processed_csv}")
    print(f"Exported CSV tables: {len(artifacts.tables)}")
    print(f"Exported LaTeX tables: {len(artifacts.latex_tables)}")
    print(f"Exported PNG figures: {len(artifacts.figures)}")
