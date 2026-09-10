Sn aqueous-battery ML upload package
====================================

Files
-----
1. I0_database.csv
   Current 20-additive descriptor–kinetics database from Table S1.

2. ML_model_training_pipeline.py
   Reproducible workflow for:
   - LOOCV comparison of Dummy/LR/Ridge/PLS/SVR/RF/XGB
   - fixed 80:20 LR validation (random_state = 42)
   - PSA + Gap two-descriptor LR
   - Spearman correlation matrix
   - PSA–Gap Pareto screening

3. model_comparison_reported_in_manuscript.csv
   Metrics currently reported in the manuscript/SI.

4. model_comparison_recomputed.csv
   Metrics recomputed from the included implementation and current package versions.

5. LOOCV_fold_predictions_recomputed.csv
   Per-fold OOF predictions for the compared models.

6. LR_80_20_predictions.csv
   Sample-level predictions for Figure 1c-type fixed 80:20 validation.

7. LR_PSA_Gap_80_20_predictions.csv
   Sample-level predictions for the two-descriptor model.

8. Spearman_correlation_matrix.csv
   Full correlation matrix.

9. Pareto_screening.csv
   PSA–Gap screening table. Pareto objective: maximize PSA, minimize Gap.

10. Sn_ML_training_tables.xlsx
    Consolidated upload-ready workbook.
