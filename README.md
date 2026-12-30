# Mall Customer Intelligence

A Google Colab + Gradio customer segmentation project with a visible, executable ML training notebook.

## Files
- `Mall_Customer_Intelligence.ipynb`: step-by-step Colab notebook covering data inspection, cleaning, scaling, K selection, K-Means centroid updates, evaluation and dashboard launch.
- `app.py`: Gradio dashboard for overview, model training, single and batch customer categorisation, and customer insights.
- `requirements.txt`: dashboard dependencies.
- `render.yaml`: Render deployment configuration.

## Required CSV fields
- `Age`
- `Annual Income (k$)` (or `Annual_Income_k`)
- `Spending Score (1-100)` (or `Spending_Score`)

Optional fields such as `CustomerID` and `Gender` are retained where possible and are not used as K-Means features.

## Data handling
Exact duplicate rows are removed; missing model features are median-imputed; invalid age, income and spending-score rows are removed; potential IQR outliers are reported but retained. Duplicate CustomerIDs are deduplicated during training.

## Training trace
The notebook displays iteration snapshots from the Lloyd K-Means assignment/update process on the uploaded scaled dataset. The final estimator is a scikit-learn Pipeline with StandardScaler and KMeans.

## Deploy to Render
This repository includes `render.yaml`. In Render, create a Blueprint from this repository and review the proposed free web service before applying it. The service starts with `python app.py` and listens on Render's assigned `PORT`.

On first launch, open **Train model**, upload historical customer CSV files and train the model before using categorisation. The hosted demo stores model and customer-register files in local service storage. Free instances may sleep and their filesystem is ephemeral, so retrain after a restart. Configure a persistent disk or external database for durable storage. Do not upload sensitive customer data to a public demo.

Offer suggestions are heuristic and should be validated against margins, redemption and conversion results.
