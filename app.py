import os
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
import uuid

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(os.getenv("MALL_APP_DATA_DIR", "/tmp/mall_customer_intelligence_data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = DATA_DIR / "model.joblib"
TRAINING_FILE = DATA_DIR / "training.csv"
REGISTER_FILE = DATA_DIR / "customer_register.csv"
META_FILE = DATA_DIR / "model_metadata.json"
STORAGE_BUCKET = os.getenv("SUPABASE_BUCKET", "mall-customer-intelligence")
_STORAGE_LOCK = threading.RLock()
_SUPABASE = None

def get_supabase():
    global _SUPABASE
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        return None
    if _SUPABASE is None:
        from supabase import create_client
        _SUPABASE = create_client(url, key)
    return _SUPABASE

def storage_download(remote_path, local_path):
    client = get_supabase()
    if not client:
        return False
    try:
        payload = client.storage.from_(STORAGE_BUCKET).download(remote_path)
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_bytes(payload)
        return True
    except Exception as exc:
        if "not found" not in str(exc).lower() and "nosuchkey" not in str(exc).lower():
            print(f"Supabase restore warning for {remote_path}: {exc}")
        return False

def storage_upload(local_path, remote_path, content_type="application/octet-stream"):
    client = get_supabase()
    if not client:
        return False
    with open(local_path, "rb") as stream:
        client.storage.from_(STORAGE_BUCKET).upload(
            remote_path, stream.read(),
            file_options={"content-type": content_type, "upsert": "true"}
        )
    return True

def restore_persisted_data():
    client = get_supabase()
    if not client:
        print("Supabase persistence is not configured; using local storage.")
        return
    try:
        raw = client.storage.from_(STORAGE_BUCKET).download("model/metadata.json")
        metadata = json.loads(raw.decode("utf-8"))
        model_path = metadata.get("model_path")
        training_path = metadata.get("training_path")
        if model_path:
            storage_download(model_path, MODEL_FILE)
        if training_path:
            storage_download(training_path, TRAINING_FILE)
        storage_download("data/customer_register.csv", REGISTER_FILE)
        META_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Restored model version {metadata.get('version', 'unknown')} from Supabase.")
    except Exception as exc:
        print(f"No persisted model found or restore failed: {exc}")

def persist_register():
    if REGISTER_FILE.exists():
        storage_upload(REGISTER_FILE, "data/customer_register.csv", "text/csv")

def persist_model(model_version, customer_count, selected_k, silhouette, davies_bouldin, inertia):
    timestamp = datetime.now(timezone.utc).isoformat()
    model_remote = f"models/model-{model_version}.joblib"
    training_remote = f"datasets/training-{model_version}.csv"
    storage_upload(MODEL_FILE, model_remote)
    storage_upload(TRAINING_FILE, training_remote, "text/csv")
    metadata = {
        "version": model_version,
        "trained_at": timestamp,
        "customer_count": int(customer_count),
        "selected_k": int(selected_k),
        "silhouette_score": float(silhouette),
        "davies_bouldin_index": float(davies_bouldin),
        "inertia": float(inertia),
        "model_path": model_remote,
        "training_path": training_remote
    }
    temp_meta = DATA_DIR / "metadata.tmp.json"
    temp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    storage_upload(temp_meta, "model/metadata.json", "application/json")
    META_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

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
    with _STORAGE_LOCK:
        df.to_csv(REGISTER_FILE, index=False)
        persist_register()

def overview():
    if not TRAINING_FILE.exists():
        return ("<h2>Welcome to Mall Customer Intelligence</h2><p>Upload historical customer CSV files in Train model to build your first segmentation model.</p>",
                go.Figure(), go.Figure(), go.Figure(), go.Figure(), pd.DataFrame())
    df = pd.read_csv(TRAINING_FILE)
    if "Cluster" not in df:
        return ("<h2>Training data loaded</h2><p>Train the model to view segment analytics.</p>",) + (go.Figure(),)*4 + (pd.DataFrame(),)
    counts = df.Cluster.value_counts().sort_index()
    metadata = {}
    if META_FILE.exists():
        try:
            metadata = json.loads(META_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
    try:
        scaled = StandardScaler().fit_transform(df[FEATURES])
        labels = df["Cluster"].to_numpy()
        silhouette = metadata.get("silhouette_score")
        if silhouette is None and df.Cluster.nunique() > 1:
            silhouette = float(silhouette_score(scaled, labels))
        db_index = metadata.get("davies_bouldin_index")
        if db_index is None and df.Cluster.nunique() > 1:
            db_index = float(davies_bouldin_score(scaled, labels))
        inertia = metadata.get("inertia")
        if inertia is None:
            inertia = float("nan")
    except Exception as exc:
        print(f"Model metric calculation warning: {exc}")
        silhouette, db_index, inertia = None, None, None
    def metric(value, digits=3):
        return f"{float(value):.{digits}f}" if value is not None and np.isfinite(float(value)) else "N/A"
    trained_at = metadata.get("trained_at", "Not recorded")
    version = metadata.get("version", "Local / legacy model")
    kpi = f"""
    <div style='display:flex;gap:14px;flex-wrap:wrap'>
      <div><b>Customers</b><h2>{len(df):,}</h2></div>
      <div><b>Segments</b><h2>{df.Cluster.nunique()}</h2></div>
      <div><b>Avg. spend score</b><h2>{df.Spending_Score.mean():.1f}</h2></div>
      <div><b>Silhouette score</b><h2>{metric(silhouette)}</h2><small>Higher is better</small></div>
      <div><b>Davies-Bouldin</b><h2>{metric(db_index)}</h2><small>Lower is better</small></div>
      <div><b>Inertia</b><h2>{metric(inertia, 1)}</h2><small>Within-cluster SSE</small></div>
    </div>
    <p style='opacity:.7;font-size:12px'>Model version: {version} · Trained: {trained_at} · K={df.Cluster.nunique()}</p>
    <p style='opacity:.7;font-size:12px'>These are clustering quality metrics, not supervised prediction accuracy.</p>
    """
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

def train(files, kmin, kmax, admin_password):
    expected_password = os.getenv("ADMIN_PASSWORD")
    if not expected_password:
        raise gr.Error("Model training is locked. Configure ADMIN_PASSWORD in Render first.")
    if not admin_password or not __import__("hmac").compare_digest(str(admin_password), expected_password):
        raise gr.Error("Incorrect administrator password.")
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
    model_version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    temp_model = DATA_DIR / "model.tmp.joblib"
    joblib.dump({"model": best[1], "income_mean": means[0], "spending_mean": means[1]}, temp_model)
    temp_model.replace(MODEL_FILE)
    db_index = davies_bouldin_score(StandardScaler().fit_transform(df[FEATURES]), best[2])
    persist_model(model_version, len(df), df.Cluster.nunique(), best[0], db_index, best[1].named_steps["kmeans"].inertia_)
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

BRAND_HEAD = """
<div style="display:flex;align-items:center;gap:18px;padding:20px 22px;margin:4px 0 20px;border:1px solid rgba(139,92,246,.28);border-radius:18px;background:linear-gradient(120deg,#10152b 0%,#17143a 55%,#101d36 100%);color:#f8fafc;box-shadow:0 12px 34px rgba(30,27,75,.18)">
  <div style="flex:0 0 74px;width:74px;height:74px">
    <svg viewBox="0 0 100 100" role="img" aria-label="Mall Customer Intelligence abstract M analytics logo" style="width:100%;height:100%">
      <defs><linearGradient id="mciGrad" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#c4b5fd"/><stop offset=".55" stop-color="#8b5cf6"/><stop offset="1" stop-color="#38bdf8"/></linearGradient></defs>
      <path d="M12 72 L28 25 Q31 17 38 25 L51 48 L65 20 Q70 11 76 23 L91 72 L75 72 L67 45 L54 67 Q51 73 47 67 L34 45 L27 72Z" fill="url(#mciGrad)"/>
      <rect x="37" y="57" width="6" height="13" rx="2" fill="#fff"/><rect x="48" y="49" width="6" height="21" rx="2" fill="#fff"/><rect x="59" y="40" width="6" height="30" rx="2" fill="#fff"/>
      <path d="M17 79 Q51 92 84 70" fill="none" stroke="#a5b4fc" stroke-width="3" stroke-linecap="round"/>
    </svg>
  </div>
  <div style="min-width:0">
    <div style="font-size:clamp(23px,3vw,34px);font-weight:850;line-height:1.08;letter-spacing:-.03em">Mall Customer <span style="color:#c4b5fd">Intelligence</span></div>
    <div style="margin-top:8px;font-size:12px;font-weight:700;letter-spacing:.13em;color:#cbd5e1;text-transform:uppercase">AI-powered customer segmentation</div>
    <div style="margin-top:5px;font-size:13px;color:#a5b4fc">Understand customers. Discover segments. Personalise offers.</div>
  </div>
</div>
"""
FAVICON_HEAD = """
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Crect width='100' height='100' rx='22' fill='%2310152b'/%3E%3Cpath d='M12 72L28 25Q31 17 38 25L51 48L65 20Q70 11 76 23L91 72H75L67 45L54 67Q51 73 47 67L34 45L27 72Z' fill='%238b5cf6'/%3E%3C/svg%3E">
"""

APP_CSS = """
.gradio-container{max-width:1450px!important;background:#090b1b!important;color:#f8fafc!important}
body{background:#090b1b!important}footer{display:none!important}
.tab-nav{gap:8px!important;border:0!important;padding:8px 0 16px!important}
.tab-nav button{border:1px solid #292747!important;border-radius:12px!important;background:#14172d!important;color:#e2e8f0!important;padding:12px 18px!important}
.tab-nav button.selected{background:linear-gradient(110deg,#713ce8,#4930ad)!important;color:white!important;border-color:#a78bfa!important}
.mci-hero{display:flex;align-items:center;gap:18px;padding:22px;border:1px solid #30265d;border-radius:20px;background:linear-gradient(110deg,#10142c,#21164a 60%,#10243b);margin-bottom:14px;color:white}
.mci-logo{width:72px;height:72px;flex-shrink:0}.mci-title{font-size:clamp(25px,3vw,38px);font-weight:850;line-height:1.08}.mci-title span{color:#c4b5fd}
.mci-sub{margin-top:8px;color:#cbd5e1;font-size:14px}
.result-card{padding:20px;border:1px solid #8b5cf6;border-radius:16px;background:linear-gradient(135deg,rgba(91,48,190,.25),#111832)}
.result-card h2{margin:8px 0;color:#d8c8ff}.result-eyebrow{font-size:11px;letter-spacing:.14em;font-weight:800;color:#a78bfa}
.offer-box{margin-top:14px;padding:13px;border-radius:12px;background:rgba(139,92,246,.14);line-height:1.65}
@media(max-width:700px){.mci-hero{padding:14px;gap:10px}.mci-logo{width:52px;height:52px}}
"""
BRAND_HEAD = """
<div class="mci-hero">
<svg class="mci-logo" viewBox="0 0 100 100" role="img" aria-label="Mall Customer Intelligence logo">
<defs><linearGradient id="mciGrad2" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#ddd6fe"/><stop offset=".55" stop-color="#8b5cf6"/><stop offset="1" stop-color="#38bdf8"/></linearGradient></defs>
<path d="M8 74L25 25Q29 15 38 27L51 49L65 20Q70 10 77 25L94 74H76L67 46L54 69Q51 75 46 68L33 46L25 74Z" fill="url(#mciGrad2)"/>
<path d="M15 82Q52 94 87 70" fill="none" stroke="#a5b4fc" stroke-width="4" stroke-linecap="round"/></svg>
<div><div class="mci-title">Mall Customer <span>Intelligence</span></div><div class="mci-sub">AI-powered customer segmentation and personalised marketing</div></div></div>
"""
FAVICON_HEAD = """
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Crect width='100' height='100' rx='22' fill='%2310152b'/%3E%3Cpath d='M8 74L25 25Q29 15 38 27L51 49L65 20Q70 10 77 25L94 74H76L67 46L54 69Q51 75 46 68L33 46L25 74Z' fill='%238b5cf6'/%3E%3C/svg%3E">
"""
with gr.Blocks(title="Mall Customer Intelligence | Customer insights", head=FAVICON_HEAD, css=APP_CSS,
theme=gr.themes.Soft(primary_hue="violet",secondary_hue="slate")) as demo:
    gr.HTML(BRAND_HEAD)
    with gr.Tabs():
        with gr.Tab("Overview",id="overview"):
            kpi=gr.HTML()
            with gr.Row():
                density=gr.Plot(label="Customer activity")
                cluster=gr.Plot(label="Customer groups")
            with gr.Row():
                ageheat=gr.Plot(label="Age and spending")
                corr=gr.Plot(label="Feature relationships")
            profile=gr.Dataframe(label="Customer group summary",interactive=False)
            refresh=gr.Button("Refresh dashboard",variant="primary")
            refresh.click(overview,outputs=[kpi,density,cluster,ageheat,corr,profile])
            demo.load(overview,outputs=[kpi,density,cluster,ageheat,corr,profile])
        with gr.Tab("Try the model",id="try-model"):
            gr.Markdown("## Try it with a sample customer")
            gr.Markdown("Enter a few details to see which customer group they may belong to and get a simple offer idea. You can use sample details.")
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown("### Customer details")
                    name=gr.Textbox(label="Customer name (optional)",placeholder="Example: Alex")
                    age=gr.Number(label="Age",value=28,minimum=1,maximum=110,precision=0,info="Age in years.")
                    income=gr.Number(label="Annual income (thousands)",value=60,minimum=0,info="Example: 60 means 60 thousand, using the training data's units.")
                    spending=gr.Slider(label="Spending score",value=65,minimum=1,maximum=100,step=1,info="A score from 1 to 100. Higher means a stronger spending pattern.")
                    cid=gr.Textbox(label="Customer ID (optional)",placeholder="Leave blank for a demo")
                    one=gr.Button("Find customer group",variant="primary",size="lg")
                with gr.Column(scale=5):
                    gr.Markdown("### Your result")
                    result=gr.HTML("<div class='result-card'><div class='result-eyebrow'>READY WHEN YOU ARE</div><h2>Your result will appear here</h2><p>Fill in the details and select <b>Find customer group</b>.</p></div>")
                    gr.Markdown("We use age, annual income and spending score to find the closest customer group. No technical knowledge needed.")
            regtable=gr.Dataframe(label="Recently tested customers",interactive=False,wrap=True)
            one.click(categorise,[age,income,spending,name,cid],[result,regtable])
        with gr.Tab("Customer analysis",id="analysis"):
            gr.Markdown("## Explore customer patterns")
            profile_analysis=gr.Dataframe(label="Customer group profile",interactive=False)
            analysis_refresh=gr.Button("Load customer analysis",variant="primary")
            analysis_refresh.click(overview,outputs=[kpi,density,cluster,ageheat,corr,profile_analysis])
        with gr.Tab("Batch categorisation",id="batch"):
            gr.Markdown("## Analyse a customer list")
            gr.Markdown("Upload a CSV file to group many customers at once. Include Age, Annual Income and Spending Score.")
            batchfile=gr.File(label="Choose customer CSV",file_types=[".csv"],type="filepath")
            batchbtn=gr.Button("Analyse customer list",variant="primary")
            batchsummary=gr.Textbox(label="Progress")
            batchtable=gr.Dataframe(label="Customer results",interactive=False)
            batchplot=gr.Plot(label="Customer group distribution")
            download=gr.File(label="Download results")
            batchreg=gr.Dataframe(label="Customer register",interactive=False)
            batchbtn.click(batch,[batchfile],[batchsummary,batchtable,batchplot,download,batchreg])
        with gr.Tab("Train model",id="train"):
            gr.Markdown("## Update the AI model")
            gr.Markdown("Administrator area. Upload historical customer data and enter the admin password.")
            files=gr.File(label="Historical customer CSV files",file_count="multiple",file_types=[".csv"],type="filepath")
            with gr.Row():
                kmin=gr.Slider(2,4,value=2,step=1,label="Minimum number of groups")
                kmax=gr.Slider(3,12,value=8,step=1,label="Maximum number of groups")
            admin_password=gr.Textbox(label="Administrator password",type="password")
            btn=gr.Button("Train / update model",variant="primary")
            summary=gr.Textbox(label="Training result")
            metrics=gr.Dataframe(label="Group-count evaluation",interactive=False)
            trained_profile=gr.Dataframe(label="Customer group profile",interactive=False)
            with gr.Row():
                tdensity=gr.Plot(label="Customer density")
                tcluster=gr.Plot(label="Customer groups")
            with gr.Row():
                theat=gr.Plot(label="Age and spending")
                tcorr=gr.Plot(label="Feature relationships")
            btn.click(train,[files,kmin,kmax,admin_password],[summary,metrics,trained_profile,tdensity,tcluster,kpi,theat,tcorr])
        with gr.Tab("Customer register",id="register"):
            gr.Markdown("## Saved customer tests")
            register_table=gr.Dataframe(interactive=False,wrap=True)
            register_btn=gr.Button("Refresh customer register",variant="primary")
            register_download=gr.File(label="Download customer register")
            register_btn.click(register,outputs=[register_table,register_download])
            demo.load(register,outputs=[register_table,register_download])

restore_persisted_data()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), share=False, show_error=True)
