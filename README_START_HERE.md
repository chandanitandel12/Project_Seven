# Disaster Intelligence | Company Demo Package

## Open the demo
1. Open `01_Interactive_Dashboard.html` in a modern browser. It includes interactive charts and a local in-browser tweet classifier.
2. Present `02_Company_Presentation.pptx` to explain the business objective, data, model, results, and deployment limits.
3. See `03_Project_Report.md` for the full method and evaluation.
4. `Project/` includes the Streamlit app, model, CSV, training script, and Windows launch file. Extracted project steps are in `Project/README.md`.

## Measured result
Stratified holdout accuracy is 81.2%. Disaster precision is 82.5%, recall is 71.4%, and F1 is 76.6%. These results do not meet 90%; the material reports the measured result without inflating it.

## Scope
This is a prototype using a fixed historical dataset. It is not connected to a live Twitter/X feed and does not issue alerts. Predictions require human verification.
