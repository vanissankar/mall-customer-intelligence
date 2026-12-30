import os
from pathlib import Path
import uuid

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(os.getenv("MALL_APP_DATA_DIR", "/tmp/mall_customer_intelligence_data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = DATA_DIR / "model.joblib"
TRAINING_FILE = DATA_DIR / "training.csv"
REGISTER_FILE = DATA_DIR / "customer_register.csv"
FEATURES = ["Age", "Annual_Income_k", "Spending_Score"]
ALIASES = {"Annual Income (k$)": "Annual_Income_k", "Annual Income": "Annual_Income_k",
           "Spending Score (1-100)": "Spending_Score", "Spending Score": "Spending_Score",
           "Customer ID": "CustomerID"}

def load_csv(file):
    if file is None:
        raise gr.Error("Upload a CSV file first.")
    path = file if isinstance(file, str) else file.name
    return pd.read_csv(path)

def clean(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df.rename(columns=ALIASES).drop_duplicates()
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise gr.Error("Missing required columns: " + ", ".join(missing))
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].notna().sum() == 0:
            raise gr.Error(f"Column {c} has no usable numeric values.")
        df[c] = df[c].fillna(df[c].median())
    bad = (df.Age <= 0) | (df.Annual_Income_k < 0) | (~df.Spending_Score.between(1, 100))
    df = df.loc[~bad].copy()
    if len(df) < 20:
        raise gr.Error("At least 20 valid customer rows are required.")
    return df.reset_index(drop=True)

def offer(row, means):
    inc, spend = row["Annual_Income_k"], row["Spending_Score"]
    if inc >= means[0] and spend >= means[1]:
        return "Premium / high-value", "VIP previews, premium bundles and loyalty multipliers"
    if inc >= means[0]:
        return "High-income opportunity", "Personalised recommendations and premium demos"
    if spend >= means[1]:
        return "Active value shopper", "Bundle savings, loyalty stamps and referral rewards"
    return "Growth opportunity", "Welcome coupon, product discovery and seasonal offers"

def get_register():
    if REGISTER_FILE.exists():
        return pd.read_csv(REGISTER_FILE)
    return pd.DataFrame(columns=["CustomerID", "Name", *FEATURES, "Cluster", "Segment", "Suggested_Offer"])

def save_register(df):
    df.to_csv(REGISTER_FILE, index=False)

def overview():
    if not TRAINING_FILE.exists():
        return ("<h2>Welcome to Mall Customer Intelligence</h2><p>Upload historical customer CSV files in Train model to build your first segmentation model.</p>",
                go.Figure(), go.Figure(), go.Figure(), go.Figure(), pd.DataFrame())
    df = pd.read_csv(TRAINING_FILE)
    if "Cluster" not in df:
        return ("<h2>Training data loaded</h2><p>Train the model to view segment analytics.</p>",) + (go.Figure(),)*4 + (pd.DataFrame(),)
    counts = df.Cluster.value_counts().sort_index()
    kpi = f"<div style='display:flex;gap:14px;flex-wrap:wrap'><div><b>Customers</b><h2>{len(df):,}</h2></div><div><b>Segments</b><h2>{df.Cluster.nunique()}</h2></div><div><b>Avg. spend score</b><h2>{df.Spending_Score.mean():.1f}</h2></div></div>"
    density = px.density_heatmap(df, x="Annual_Income_k", y="Spending_Score", nbinsx=18, nbinsy=18, title="Customer density")
    scatter = px.scatter(df, x="Annual_Income_k", y="Spending_Score", color=df.Cluster.astype(str), hover_data=["Age"], title="Customer clusters")
    age_heat = px.density_heatmap(df, x="Age", y="Spending_Score", nbinsx=16, nbinsy=16, title="Age × spending score")
    corr = df[FEATURES].corr()
    correlation = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, zmid=0,
                                       colorscale="RdBu", text=np.round(corr.values, 2), texttemplate="%{text}"))
    correlation.update_layout(title="Feature correlation")
    profile = df.groupby("Cluster")[FEATURES].mean().round(1).reset_index()
    profile.insert(1, "Customers", df.groupby("Cluster").size().values)
    return kpi, density, scatter, age_heat, correlation, profile

def train(files, kmin, kmax):
    if not files:
        raise gr.Error("Upload at least one historical CSV.")
    raw = pd.concat([load_csv(f) for f in files], ignore_index=True, sort=False)
    df = clean(raw)
    if "CustomerID" in df:
        df = df.drop_duplicates(subset=["CustomerID"])
    if len(df) < 20:
        raise gr.Error("Fewer than 20 unique customers remain.")
    results = []
    best = None
    for k in range(int(kmin), min(int(kmax), len(df)-1) + 1):
        pipe = Pipeline([("scale", StandardScaler()), ("kmeans", KMeans(n_clusters=k, random_state=42, n_init=20))])
        labels = pipe.fit_predict(df[FEATURES])
        score = silhouette_score(pipe.named_steps["scale"].transform(df[FEATURES]), labels)
        results.append({"K": k, "Silhouette": round(float(score), 4), "Inertia": round(float(pipe.named_steps["kmeans"].inertia_), 2)})
        if best is None or score > best[0]:
            best = (score, pipe, labels)
    if best is None:
        raise gr.Error("No valid model could be trained. Check the K range.")
    df["Cluster"] = best[2]
    means = (df.Annual_Income_k.mean(), df.Spending_Score.mean())
    names, offers = [], []
    for _, r in df.iterrows():
        n, o = offer(r, means); names.append(n); offers.append(o)
    df["Segment"], df["Suggested_Offer"] = names, offers
    df.to_csv(TRAINING_FILE, index=False)
    import joblib
    joblib.dump({"model": best[1], "income_mean": means[0], "spending_mean": means[1]}, MODEL_FILE)
    kpi, den, sc, ah, co, profile = overview()
    return f"Training complete. {len(df)} customers, {df.Cluster.nunique()} segments, selected K={df.Cluster.nunique()}, silhouette={best[0]:.3f}.", pd.DataFrame(results), profile, den, sc, kpi, ah, co

def categorise(age, income, spending, name, customer_id):
    import joblib
    if not MODEL_FILE.exists():
        raise gr.Error("Train a model first.")
    if age <= 0 or income < 0 or not 1 <= spending <= 100:
        raise gr.Error("Enter valid age, income and spending score.")
    bundle = joblib.load(MODEL_FILE)
    cluster = int(bundle["model"].predict(pd.DataFrame([[age, income, spending]], columns=FEATURES))[0])
    row = {"CustomerID": customer_id or str(uuid.uuid4())[:8], "Name": name or "Guest",
           "Age": age, "Annual_Income_k": income, "Spending_Score": spending, "Cluster": cluster}
    n, o = offer(row, (bundle["income_mean"], bundle["spending_mean"]))
    row.update({"Segment": n, "Suggested_Offer": o})
    reg = get_register()
    reg = pd.concat([reg[reg.CustomerID.astype(str) != str(row["CustomerID"])], pd.DataFrame([row])], ignore_index=True)
    save_register(reg)
    return f"Assigned to segment {cluster}: {n}\nSuggested offer: {o}", reg

def batch(file):
    import joblib
    if not MODEL_FILE.exists():
        raise gr.Error("Train a model first.")
    df = clean(load_csv(file))
    bundle = joblib.load(MODEL_FILE)
    df["Cluster"] = bundle["model"].predict(df[FEATURES])
    names, offers = [], []
    for _, r in df.iterrows():
        n, o = offer(r, (bundle["income_mean"], bundle["spending_mean"])); names.append(n); offers.append(o)
    df["Segment"], df["Suggested_Offer"] = names, offers
    reg = pd.concat([get_register(), df.assign(CustomerID=df.get("CustomerID", pd.Series(range(len(df)))).astype(str), Name="Batch")], ignore_index=True)
    reg = reg.drop_duplicates(subset=["CustomerID"], keep="last")
    save_register(reg)
    out = DATA_DIR / "categorised_customers.csv"; df.to_csv(out, index=False)
    return f"Categorised {len(df)} customers.", df, px.histogram(df, x="Segment", title="Batch segment distribution"), str(out), reg

def register():
    df = get_register()
    path = DATA_DIR / "customer_register.csv"
    if df.empty:
        return df, None
    return df, str(path)

with gr.Blocks(theme=gr.themes.Soft(primary_hue="violet", secondary_hue="slate")) as demo:
    gr.Markdown("# Mall Customer Intelligence\n### Customer segmentation and offer recommendations")
    with gr.Tab("Overview"):
        kpi = gr.HTML()
        with gr.Row():
            density = gr.Plot()
            cluster = gr.Plot()
        with gr.Row():
            ageheat = gr.Plot()
            corr = gr.Plot()
        profile = gr.Dataframe(label="Segment profile", interactive=False)
        refresh = gr.Button("Refresh overview")
        refresh.click(overview, outputs=[kpi, density, cluster, ageheat, corr, profile])
        demo.load(overview, outputs=[kpi, density, cluster, ageheat, corr, profile])
    with gr.Tab("Train model"):
        files = gr.File(label="Historical customer CSV files", file_count="multiple", file_types=[".csv"], type="filepath")
        with gr.Row():
            kmin = gr.Slider(2, 4, value=2, step=1, label="Minimum K")
            kmax = gr.Slider(3, 12, value=8, step=1, label="Maximum K")
        btn = gr.Button("Train / update model", variant="primary")
        summary = gr.Textbox(label="Training result")
        metrics = gr.Dataframe(label="K evaluation", interactive=False)
        trained_profile = gr.Dataframe(label="Cluster profile", interactive=False)
        with gr.Row():
            tdensity = gr.Plot(label="Customer density")
            tcluster = gr.Plot(label="Cluster map")
        with gr.Row():
            theat = gr.Plot(label="Age heatmap")
            tcorr = gr.Plot(label="Feature correlation")
        btn.click(train, [files, kmin, kmax], [summary, metrics, trained_profile, tdensity, tcluster, kpi, theat, tcorr])
    with gr.Tab("Categorise customer"):
        with gr.Row():
            age = gr.Number(label="Age", value=30, minimum=1)
            income = gr.Number(label="Annual income (k$)", value=60, minimum=0)
            spending = gr.Number(label="Spending score", value=50, minimum=1, maximum=100)
        name = gr.Textbox(label="Customer name (optional)")
        cid = gr.Textbox(label="Customer ID (optional)")
        one = gr.Button("Categorise", variant="primary")
        result = gr.Textbox(label="Result", lines=3)
        regtable = gr.Dataframe(label="Customer insights register", interactive=False)
        one.click(categorise, [age, income, spending, name, cid], [result, regtable])
    with gr.Tab("Categorise CSV"):
        batchfile = gr.File(label="New customers CSV", file_types=[".csv"], type="filepath")
        batchbtn = gr.Button("Categorise batch", variant="primary")
        batchsummary = gr.Textbox()
        batchtable = gr.Dataframe(interactive=False)
        batchplot = gr.Plot()
        download = gr.File(label="Download categorised CSV")
        batchreg = gr.Dataframe(label="Customer insights register", interactive=False)
        batchbtn.click(batch, [batchfile], [batchsummary, batchtable, batchplot, download, batchreg])
    with gr.Tab("Customer insights"):
        register_table = gr.Dataframe(interactive=False)
        register_btn = gr.Button("Refresh register")
        register_download = gr.File(label="Download register")
        register_btn.click(register, outputs=[register_table, register_download])
        demo.load(register, outputs=[register_table, register_download])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), share=False, show_error=True)
