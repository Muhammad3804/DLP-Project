# Streamlit app: predicts the emotion of every clip in an Urdu podcast episode.
# Input: a CSV with at least the columns start_s (seconds) and transcript.
# Model: mpnet sentence encoder + our small PyTorch MLP (trained in Step 5).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Urdu Podcast Emotions", layout="wide")


# Same network as in the notebook. The layer sizes must match the saved weights.
class EmotionMLP(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 512), nn.GELU(), nn.Dropout(0.4), nn.Linear(512, n_classes))

    def forward(self, x):
        return self.net(x)


# @st.cache_resource = load the models only ONCE, not every time the user clicks something
@st.cache_resource
def load_models():
    saved = torch.load("emotion_model.pt", map_location="cpu", weights_only=False)
    model = EmotionMLP(saved["input_dim"], len(saved["classes"]))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    encoder = SentenceTransformer(saved["encoder"], device="cpu")
    encoder.max_seq_length = saved["max_seq_length"]
    return encoder, model, saved


st.title("Emotion trends in Urdu podcasts")
st.write("Upload a CSV of a transcribed episode with at least the columns **start_s** (seconds from the "
         "start) and **transcript** (Urdu text). Each row is one clip.")

uploaded = st.file_uploader("Episode CSV", type="csv")
if uploaded is None:
    st.stop()

df = pd.read_csv(uploaded)

# Our project CSVs call the corrected text 'human_transcript'; accept it if 'transcript' is missing
if "transcript" not in df.columns and "human_transcript" in df.columns:
    df["transcript"] = df["human_transcript"]
    st.info("No 'transcript' column, so the 'human_transcript' column is used instead.")

# Check the required columns and show a clear error if one is missing
missing = [col for col in ["start_s", "transcript"] if col not in df.columns]
if missing:
    st.error(f"Your CSV is missing the column(s): {', '.join(missing)}. "
             f"It has: {', '.join(df.columns)}. Please add them and upload again.")
    st.stop()

df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
df = df.dropna(subset=["start_s"]).sort_values("start_s").reset_index(drop=True)
df["transcript"] = df["transcript"].fillna("").astype(str)
st.write(f"{len(df)} clips found.")

with st.spinner("Loading the model (first time only, about a minute)..."):
    encoder, model, saved = load_models()

# Embed the clips in small batches so we can show a progress bar
progress = st.progress(0.0, text="Reading the clips...")
texts = df["transcript"].tolist()
vectors = []
batch_size = 16
for start in range(0, len(texts), batch_size):
    vectors.append(encoder.encode(texts[start:start + batch_size]))
    done = min(start + batch_size, len(texts)) / len(texts)
    progress.progress(done, text=f"Reading the clips... {int(done * 100)}%")
X = np.vstack(vectors)

# Standardise exactly like in training, then predict
X = (X - saved["scaler_mean"]) / saved["scaler_scale"]
with torch.no_grad():
    probs = torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()
classes = saved["classes"]
df["predicted_emotion"] = [classes[i] for i in probs.argmax(axis=1)]
df["confidence"] = probs.max(axis=1).round(3)
progress.progress(1.0, text="Done")

# 1) Table + download
st.subheader("Predicted emotion for every clip")
df["minute"] = (df["start_s"] / 60).round(2)
st.dataframe(df[["minute", "transcript", "predicted_emotion", "confidence"]], width="stretch")
st.download_button("Download predictions as CSV", df.to_csv(index=False).encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")

# 2) Emotion trends: share of each emotion in each 5-minute bin
st.subheader("Emotion trends over the podcast (share per 5-minute bin)")
df["bin_start"] = (df["minute"] // 5).astype(int) * 5
shares = pd.crosstab(df["bin_start"], df["predicted_emotion"], normalize="index")
fig, ax = plt.subplots(figsize=(11, 4))
shares.plot(ax=ax, marker="o")
ax.set_xlabel("minute (start of 5-minute bin)")
ax.set_ylabel("share of clips")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
st.pyplot(fig)

# 3) Per-clip timeline: one dot per clip, at its time, on the row of its emotion
st.subheader("Per-clip emotion timeline")
present = [e for e in classes if e in set(df["predicted_emotion"])]
fig, ax = plt.subplots(figsize=(11, 0.45 * len(present) + 1.5))
for row, emotion in enumerate(present):
    clips = df[df["predicted_emotion"] == emotion]
    ax.scatter(clips["minute"], [row] * len(clips), s=25)
ax.set_yticks(range(len(present)))
ax.set_yticklabels(present)
ax.set_xlabel("minute in episode")
st.pyplot(fig)

st.caption(f"Model: {saved['variant']} MLP on {saved['encoder'].split('/')[-1]} embeddings.")
