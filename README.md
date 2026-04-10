# Capstone Thesis Repository

This repository contains the code, processed outputs, and final figures used for the thesis analysis.

## Contents

- `capstone_pipeline.py`: end-to-end data preparation, model training, evaluation, statistical testing, and inventory/LCA simulation.
- `category_mapping.json`: category mapping and keyword configuration used in feature construction.
- `requirements.txt`: Python dependencies.
- `outputs/`: generated CSV outputs and final thesis figures/tables.

## Data

Raw source datasets are not versioned in this repository because of file size constraints.
Place the required datasets under `data/` before running the pipeline.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Analysis

```bash
python3 capstone_pipeline.py --data-dir data --output-dir outputs
```

Optional arguments:

- `--mapping-path category_mapping.json`
- `--service-level 0.95`
- `--sample-amazon-rows -1`

## Key Output Files

- `outputs/master_panel.csv`
- `outputs/m5_lightgbm_metrics.csv`
- `outputs/weekly_predictions.csv`
- `outputs/wilcoxon_results.csv`
- `outputs/inventory_lca_summary.csv`
- `outputs/service_level_tuning.csv`
- `outputs/tables/model_comparison_test.csv`
- `outputs/tables/inventory_impact_table.csv`
- `outputs/figures/ablation_rmse.png`
- `outputs/figures/inventory_overstock_by_model.png`
- `outputs/figures/sustainability_co2_normalized.png`

## Notes

- Evaluation uses chronological train/validation/test splits.
- Random seeds are fixed for reproducibility.
- Figures in `outputs/figures` are the final thesis visuals corresponding to the current output CSV files.
