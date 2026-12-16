Sn aqueous-battery ML dataset

I0_database.csv: Molecular descriptors and measured exchange current densities (i0) for 20 additives.
ML_model_training_pipeline.py: Runs leave-one-out cross-validation, fixed 80:20 linear regression, Spearman correlation, and PSA–gap Pareto analysis.
requirements.txt: Python dependencies.
Result CSVs: Model metrics, sample-level predictions, correlation matrix, and Pareto results.

Run from the repository root:
  python -m pip install -r requirements.txt
  python ML_model_training_pipeline.py

New outputs are written to ML_outputs/.
