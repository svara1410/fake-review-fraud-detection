import gradio as gr
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ── Load model ────────────────────────────────────────────────────────────────
model    = joblib.load("review_model.pkl")
model_lr = joblib.load("review_model_lr.pkl")

# ── Feature extraction for display ───────────────────────────────────────────
def extract_features(text):
    return {
        "Length":           len(text),
        "Word count":       len(text.split()),
        "Avg word length":  round(np.mean([len(w) for w in text.split()]) if text.split() else 0, 2),
        "Exclamations":     text.count("!"),
        "Capital ratio":    round(sum(1 for c in text if c.isupper()) / (len(text) + 1), 3),
    }

# ── Single review prediction ──────────────────────────────────────────────────
def predict_review(review_text):
    if not review_text.strip():
        return "Please enter a review.", "", None

    rf_proba  = model.predict_proba([review_text])[0][1] * 100
    lr_proba  = model_lr.predict_proba([review_text])[0][1] * 100
    rf_pred   = model.predict([review_text])[0]

    label = "FAKE REVIEW DETECTED" if rf_pred == 1 else "Looks Genuine"

    features = extract_features(review_text)
    feat_str  = "\n".join([f"  {k}: {v}" for k, v in features.items()])

    result = (
        f"Verdict:               {label}\n\n"
        f"Model confidence:\n"
        f"  Random Forest:       {rf_proba:.1f}% fake\n"
        f"  Logistic Regression: {lr_proba:.1f}% fake\n\n"
        f"Review features:\n{feat_str}"
    )

    # Gauge chart
    fig, ax = plt.subplots(figsize=(5, 3))
    models  = ["Random Forest", "Logistic Regression"]
    probas  = [rf_proba, lr_proba]
    colors  = ["crimson" if p > 50 else "steelblue" for p in probas]
    bars    = ax.barh(models, probas, color=colors)
    ax.set_xlim(0, 100)
    ax.axvline(50, color="gray", linestyle="--", linewidth=1, label="50% threshold")
    ax.set_xlabel("Fake probability %")
    ax.set_title(f"Prediction: {label}")
    for bar, p in zip(bars, probas):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{p:.1f}%", va="center", fontsize=11)
    plt.tight_layout()
    chart_path = "prediction_chart.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    return result, chart_path


# ── Bulk CSV analysis ─────────────────────────────────────────────────────────
def analyse_csv(file):
    if file is None:
        return "Please upload a CSV file.", None, None

    df = pd.read_csv(file.name)

    text_col = None
    for col in ["text", "review", "text_", "review_text", "content"]:
        if col in df.columns:
            text_col = col
            break

    if text_col is None:
        return f"Could not find text column. Columns found: {df.columns.tolist()}", None, None

    df["text_clean"] = df[text_col].fillna("").astype(str)
    preds  = model.predict(df["text_clean"])
    probas = model.predict_proba(df["text_clean"])[:, 1]

    fake_count = int(preds.sum())
    total      = len(preds)

    summary = (
        f"Total reviews:    {total}\n"
        f"Fake detected:    {fake_count}\n"
        f"Genuine:          {total - fake_count}\n"
        f"Fake rate:        {fake_count/total*100:.1f}%\n"
        f"Avg fake prob:    {probas.mean()*100:.1f}%"
    )

    df["Prediction"]        = ["FAKE" if p == 1 else "Genuine" for p in preds]
    df["Fake Probability %"] = (probas * 100).round(2)
    out_df = df[[text_col, "Prediction", "Fake Probability %"]].sort_values(
        "Fake Probability %", ascending=False
    ).head(50)

    # Distribution chart
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(probas[preds==0]*100, bins=30, alpha=0.7, color="steelblue", label="Genuine")
    ax.hist(probas[preds==1]*100, bins=30, alpha=0.7, color="crimson",   label="Fake")
    ax.set_xlabel("Fake Probability %")
    ax.set_ylabel("Count")
    ax.set_title("Fake vs Genuine Distribution")
    ax.legend()
    plt.tight_layout()
    dist_path = "distribution.png"
    plt.savefig(dist_path, dpi=150)
    plt.close()

    return summary, out_df, dist_path


# ── Build UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(title="Fake Review Detector") as app:

    gr.Markdown("""
    # Fake Review Fraud Detection
    **TF-IDF + Random Forest | Trained on real Amazon-style reviews**
    """)

    with gr.Tabs():

        with gr.Tab("Check a Review"):
            gr.Markdown("Paste any product review and the model will check if it's fake.")
            gr.Examples(
                examples=[
                    ["This product is absolutely amazing! Best purchase ever! Highly recommend to everyone!!!"],
                    ["The build quality is decent but the battery life could be better. Works fine for basic tasks."],
                    ["WOW WOW WOW!! Changed my life completely!! Buy this NOW you will not regret!!!!!"],
                    ["Arrived on time. Packaging was good. Product matches the description. Would buy again."],
                ],
                inputs=gr.Textbox(visible=False),
                label="Try these examples"
            )
            review_input = gr.Textbox(
                label="Paste review here",
                placeholder="e.g. This product is amazing! Best purchase ever!",
                lines=4
            )
            check_btn  = gr.Button("Check Review", variant="primary")
            with gr.Row():
                result_out = gr.Textbox(label="Result", lines=10)
                chart_out  = gr.Image(label="Confidence Chart")
            check_btn.click(predict_review,
                            inputs=[review_input],
                            outputs=[result_out, chart_out])

        with gr.Tab("Analyse CSV"):
            gr.Markdown("Upload a CSV with a `text` or `review` column to scan all reviews.")
            file_input  = gr.File(label="Upload CSV", file_types=[".csv"])
            analyse_btn = gr.Button("Analyse", variant="primary")
            with gr.Row():
                summary_out = gr.Textbox(label="Summary", lines=8)
                dist_out    = gr.Image(label="Distribution Chart")
            table_out = gr.Dataframe(label="Results (top 50 by fake probability)", wrap=True)
            analyse_btn.click(analyse_csv,
                              inputs=[file_input],
                              outputs=[summary_out, table_out, dist_out])

        with gr.Tab("How It Works"):
            gr.Markdown("""
            ## How the model detects fake reviews

            **Step 1 — TF-IDF Vectorization**
            Converts review text into numerical features based on word frequency.
            Bigrams (two-word phrases) are included to capture patterns like "highly recommend" or "best ever".

            **Step 2 — What signals a fake review?**
            - Excessive exclamation marks
            - Overly positive language with no specific details
            - Short, generic phrases like "best product ever"
            - High capital letter ratio

            **Step 3 — Two models compared**
            - Random Forest: better overall accuracy
            - Logistic Regression: faster, more interpretable

            **Step 4 — Threshold**
            Reviews with >50% fake probability are flagged as fake.
            """)

app.launch()