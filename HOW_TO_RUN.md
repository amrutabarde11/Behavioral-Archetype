# How to run this project

## 1. Install dependencies
    pip install -r requirements.txt

## 2. (Optional) Regenerate data + retrain everything from scratch
    python3 src/pipeline.py
This regenerates the synthetic dataset, re-runs density estimation,
clustering, the decision tree, and the SVM, and re-saves every model
into models/ and every plot into plots/. All paths are relative to
this project folder, so it works no matter where you extract it.

## 3. Launch the Streamlit app
    streamlit run app.py
Open the local URL Streamlit prints (usually http://localhost:8501).
Fill in the sidebar with recent usage patterns and click
"Predict my archetype".

## Swapping in the real Kaggle dataset
Download "Mobile App Usage & Screen Time (2022-2024)" from Kaggle and
place it at data/mobile_usage.csv, matching (or remapping to) the
column names used in src/features.py, then re-run src/pipeline.py.

## Folder guide
- src/            all pipeline source code (one file per build-plan step)
- data/           the synthetic dataset used for this submission
- models/         trained models (joblib), rules, classification reports
- plots/          every figure used in the report + app screenshots
- app.py          the Streamlit deliverable
- CA3_Report_Amruta_Barde.docx   the final written report
