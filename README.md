# Migration_Analysis
- syntheticcode.py → Generates synthetic CDR data
- CDR_migration_analysis.py → Performs migration analysis, modelling and visualization

1. Ensure Python 3.8 or higher is installed.

2. Place both scripts in the same directory:
   - syntheticcode.py
   - CDR_migration_analysis.py

3. Run the synthetic data generator first:
   python syntheticcode.py

   This will generate:
   synthetic_cdr_generated.csv

4. Ensure the following folders/files exist:
   - ZWE_adm/ (contains shapefiles: adm0, adm1, adm2)
   - output/ (will be created automatically)

5. Run the analysis script:
   python CDR_migration_analysis.py

6. Outputs will be saved in:
   - output/tables/
   - output/figures/
