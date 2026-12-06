# Streamlit app (Task 5): emotion and genre of every clip in an Urdu podcast episode.
# Input: a CSV with at least the columns start_s (seconds) and transcript.
# Models: mpnet sentence encoder + our small PyTorch MLPs
#   - emotion_model.pt (Step 5, 12 human emotions)   required
#   - genre_model.pt   (Step 3, 11 genres)            optional: the app still works without it

import hashlib
import html
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Urdu Podcast Moods", page_icon="🎙️", layout="wide")

# ----------------------------------------------------------------------------------------------
# Look and feel: warm paper background, ink text, serif headings, earthy emotion colours
# ----------------------------------------------------------------------------------------------
PAPER, CARD, INK, MUTED, LINE = "#FAF6EE", "#FFFDF8", "#2B2620", "#6F675C", "#E6DDCC"

# Emotions are grouped into 5 families. Each family has one hue (checked for colour-blind safety);
# emotions inside a family are lighter/darker shades of it.
FAMILIES = {
    "heated": {"color": "#C0482F", "emotions": ["anger", "contempt", "sarcastic", "disgust"]},
    "heavy": {"color": "#2563A6", "emotions": ["sad", "fear"]},
    "bright": {"color": "#D4930F", "emotions": ["happy", "excited", "surprise"]},
    "warm": {"color": "#1F9A8A", "emotions": ["sympathetic", "hopeful"]},
    "neutral": {"color": "#8A8378", "emotions": ["neutral"]},
}
EMOTION_COLORS = {
    "anger": "#9E3A22", "contempt": "#C0482F", "sarcastic": "#DB7556", "disgust": "#6E2A1A",
    "sad": "#2563A6", "fear": "#163F70",
    "happy": "#D4930F", "excited": "#A86F06", "surprise": "#E6B347",
    "sympathetic": "#1F9A8A", "hopeful": "#11665B",
    "neutral": "#8A8378",
}
FAMILY_OF = {e: f for f, info in FAMILIES.items() for e in info["emotions"]}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=IBM+Plex+Sans:wght@400;500;600&family=Noto+Nastaliq+Urdu&display=swap');
html, body, .stMarkdown, p, label, li {{ font-family: 'IBM Plex Sans', sans-serif; }}
.stApp {{ background: {PAPER}; color: {INK}; }}
h1, h2, h3 {{ font-family: 'Fraunces', serif !important; color: {INK}; letter-spacing: -0.01em; }}
section[data-testid="stSidebar"] {{ background: #F2ECE0; border-right: 1px solid {LINE}; }}
.block-container {{ padding-top: 3.6rem; max-width: 1250px; }}
.eyebrow {{ font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: {MUTED}; margin-bottom: .2rem; }}
.hero {{ font-family: 'Fraunces', serif; font-size: 2.6rem; font-weight: 650; line-height: 1.1; margin: 0 0 .4rem 0; color: {INK}; }}
.hero em {{ color: #C0482F; font-style: italic; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; max-width: 720px; margin-bottom: 1.4rem; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: .4rem 0 1.4rem 0; }}
.card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; padding: 14px 16px; }}
.card .label {{ font-size: .74rem; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; }}
.card .value {{ font-family: 'Fraunces', serif; font-size: 1.45rem; font-weight: 650; margin-top: 4px; line-height: 1.15; color: {INK}; }}
.card .sub {{ font-size: .82rem; color: {MUTED}; margin-top: 2px; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}
.clip {{ background: {CARD}; border: 1px solid {LINE}; border-left: 5px solid var(--c); border-radius: 10px; padding: 16px 20px; }}
.clip .meta {{ font-size: .85rem; color: {MUTED}; margin-bottom: 8px; }}
.clip .urdu {{ font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right; font-size: 1.15rem; line-height: 2.3; color: {INK}; }}
.chip {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem; font-weight: 500; color: {INK};
         background: color-mix(in srgb, var(--c) 14%, white); border: 1px solid color-mix(in srgb, var(--c) 45%, white); margin-right: 6px; }}
.legend {{ font-size: .85rem; color: {MUTED}; margin: -.3rem 0 .6rem 0; line-height: 1.8; }}
div[data-testid="stButtonGroup"] button {{ font-weight: 500; padding: 6px 18px; }}
div[data-testid="stFileUploader"] section {{ background: {CARD}; border: 1.5px dashed #CBBFA8; border-radius: 12px; }}
</style>
""", unsafe_allow_html=True)


def plot_style(fig, height):
    """Shared Plotly style: transparent background, quiet grid, our fonts."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
        hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font=dict(color=INK, family="IBM Plex Sans")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE, tickfont=dict(color=MUTED))
    return fig


PLOT_CONFIG = {"displaylogo": False}


def mmss(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


# ----------------------------------------------------------------------------------------------
# Models (loaded only ONCE thanks to @st.cache_resource)
# ----------------------------------------------------------------------------------------------
class MLP(nn.Module):
    # Same network as in the notebooks (Step 3 and Step 5). Layer sizes must match the saved weights.
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 512), nn.GELU(), nn.Dropout(0.4), nn.Linear(512, n_classes))

    def forward(self, x):
        return self.net(x)


def load_head(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(saved["input_dim"], len(saved["classes"]))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


@st.cache_resource(show_spinner=False)
def load_models():
    emotion_head = load_head("emotion_model.pt")
    encoder = SentenceTransformer(emotion_head[1]["encoder"], device="cpu")
    encoder.max_seq_length = emotion_head[1]["max_seq_length"]
    genre_head = load_head("genre_model.pt") if os.path.exists("genre_model.pt") else None
    return encoder, emotion_head, genre_head


def predict(head, X):
    model, info = head
    X = (X - info["scaler_mean"]) / info["scaler_scale"]    # standardise exactly like in training
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()


def smooth(probs, window):
    """Average each clip's probabilities with its neighbours (centred window), so one odd clip
    does not flip the label. window=1 means no smoothing."""
    if window <= 1:
        return probs
    return pd.DataFrame(probs).rolling(window, center=True, min_periods=1).mean().values


# ----------------------------------------------------------------------------------------------
# Header, sidebar, upload
# ----------------------------------------------------------------------------------------------
st.markdown('<div class="eyebrow">Urdu podcast analysis · Task 5</div>'
            '<div class="hero">How does this episode <em>feel</em>?</div>'
            '<div class="lede">Upload a transcribed episode. Every clip gets an emotion'
            ' and a genre, and you can see how the mood moves through the episode.</div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Settings")
    smoothing = st.toggle("Smooth predictions", value=False,
                          help="Predictions can flicker from clip to clip. Smoothing averages each clip's "
                               "probabilities with its neighbours before picking the label.")
    window = st.slider("Smoothing window (clips)", 3, 9, 5, step=2) if smoothing else 1
    bin_minutes = st.select_slider("Trend bin size (minutes)", options=[1, 2, 3, 5, 10], value=5)
    st.markdown("---")
    st.markdown("**CSV format**  \nOne row per clip, with columns `start_s` (seconds from the start) "
                "and `transcript` (Urdu text). `human_transcript` also works.")

uploaded = st.file_uploader("Drop your episode CSV here", type="csv", help="Columns needed: start_s and transcript")
if uploaded is None:
    st.markdown(
        '<div class="cards">'
        '<div class="card"><div class="label">Step 1</div><div class="value">Upload</div>'
        '<div class="sub">a CSV with start_s and transcript</div></div>'
        '<div class="card"><div class="label">Step 2</div><div class="value">Wait ~1 min</div>'
        '<div class="sub">the model reads every clip</div></div>'
        '<div class="card"><div class="label">Step 3</div><div class="value">Explore</div>'
        '<div class="sub">trends, timeline, transcripts, download</div></div></div>',
        unsafe_allow_html=True)
    st.stop()

raw_bytes = uploaded.getvalue()
try:
    df = pd.read_csv(uploaded)
except Exception as err:
    st.error(f"Could not read this file as a CSV ({err}). Please upload a .csv file.")
    st.stop()

# Our project CSVs call the corrected text 'human_transcript'; accept it if 'transcript' is missing
if "transcript" not in df.columns and "human_transcript" in df.columns:
    df["transcript"] = df["human_transcript"]
    st.info("No 'transcript' column, so the 'human_transcript' column is used instead.")

# Check the required columns and show a clear error if one is missing
missing = [col for col in ["start_s", "transcript"] if col not in df.columns]
if missing:
    st.error(f"Your CSV is missing the column(s): **{', '.join(missing)}**. "
             f"It has: {', '.join(map(str, df.columns))}. Please add them and upload again.")
    st.stop()

df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
df = df.dropna(subset=["start_s"]).sort_values("start_s").reset_index(drop=True)
df["transcript"] = df["transcript"].fillna("").astype(str)
if df.empty:
    st.error("No usable rows: the start_s column has no numbers.")
    st.stop()

# ----------------------------------------------------------------------------------------------
# Run the models once per uploaded file (kept in session_state, so clicking around is instant)
# ----------------------------------------------------------------------------------------------
file_key = hashlib.md5(raw_bytes).hexdigest()
if st.session_state.get("file_key") != file_key:
    with st.spinner("Loading the model (first time only, about a minute)..."):
        encoder, emotion_head, genre_head = load_models()
    progress = st.progress(0.0, text="Reading the clips...")
    texts = df["transcript"].tolist()
    vectors, batch_size = [], 16
    for start in range(0, len(texts), batch_size):
        vectors.append(encoder.encode(texts[start:start + batch_size]))
        done = min(start + batch_size, len(texts))
        progress.progress(done / len(texts), text=f"Reading the clips... {done} / {len(texts)}")
    X = np.vstack(vectors)
    st.session_state.update(
        file_key=file_key, clip_idx=0,
        emotion_probs=predict(emotion_head, X), emotion_classes=list(emotion_head[1]["classes"]),
        emotion_variant=emotion_head[1].get("variant", ""),
        genre_probs=predict(genre_head, X) if genre_head else None,
        genre_classes=list(genre_head[1]["classes"]) if genre_head else None,
    )
    progress.empty()

emotion_classes = st.session_state["emotion_classes"]
emotion_probs = smooth(st.session_state["emotion_probs"], window)
df["predicted_emotion"] = np.array(emotion_classes)[emotion_probs.argmax(axis=1)]
df["confidence"] = emotion_probs.max(axis=1).round(3)
df["family"] = df["predicted_emotion"].map(FAMILY_OF).fillna("neutral")
df["minute"] = (df["start_s"] / 60).round(2)
df["time"] = df["start_s"].map(mmss)

has_genre = st.session_state["genre_probs"] is not None
if has_genre:
    genre_classes = st.session_state["genre_classes"]
    raw_genre = st.session_state["genre_probs"]
    genre_probs = smooth(raw_genre, window)
    df["predicted_genre"] = np.array(genre_classes)[genre_probs.argmax(axis=1)]
    df["genre_confidence"] = genre_probs.max(axis=1).round(3)
    # Episode genre = average the clip probabilities, take the highest (same as Step 3)
    episode_genre_probs = pd.Series(raw_genre.mean(axis=0), index=genre_classes).sort_values(ascending=False)
    episode_genre, episode_conf = episode_genre_probs.index[0], episode_genre_probs.iloc[0]

# ----------------------------------------------------------------------------------------------
# Summary cards
# ----------------------------------------------------------------------------------------------
counts = df["predicted_emotion"].value_counts()
top_emotion = counts.index[0]
non_neutral = counts.drop("neutral", errors="ignore")
df["bin_start"] = (df["minute"] // bin_minutes).astype(int) * bin_minutes
bin_neutral = df.groupby("bin_start")["predicted_emotion"].apply(lambda s: (s == "neutral").mean())
hot_bin = bin_neutral.idxmin()


def card(label, value, sub="", color=None):
    dot = f'<span class="dot" style="background:{color}"></span>' if color else ""
    return (f'<div class="card"><div class="label">{label}</div><div class="value">{dot}{html.escape(str(value))}</div>'
            f'<div class="sub">{sub}</div></div>')


cards = [
    card("Clips", len(df), f"about {df['minute'].max():.0f} minutes"),
    card("Most common", top_emotion, f"{counts.iloc[0] / len(df):.0%} of clips", EMOTION_COLORS.get(top_emotion)),
]
if len(non_neutral):
    e = non_neutral.index[0]
    cards.append(card("Top non-neutral", e, f"{non_neutral.iloc[0]} clips", EMOTION_COLORS.get(e)))
cards.append(card("Most emotional stretch", f"{hot_bin}–{hot_bin + bin_minutes}",
                  f"minutes in, {1 - bin_neutral[hot_bin]:.0%} of clips not neutral"))
if has_genre:
    cards.append(card("Episode genre", episode_genre, f"confidence {episode_conf:.0%}"))
cards.append(card("Avg confidence", f"{df['confidence'].mean():.0%}", "emotion model, per clip"))
st.markdown('<div class="cards">' + "".join(cards) + "</div>", unsafe_allow_html=True)

# A segmented control (not st.tabs) so the chosen view survives reruns, e.g. after clicking a dot
section = st.segmented_control("View", ["Mood over time", "Clip timeline", "All clips"],
                               default="Mood over time", key="section", label_visibility="collapsed")
section = section or "Mood over time"

# ----------------------------------------------------------------------------------------------
# Tab 1: emotion trends per bin (+ mood mix + genre)
# ----------------------------------------------------------------------------------------------
if section == "Mood over time":
    st.markdown(f"### Emotion trends: share of clips per {bin_minutes}-minute bin")
    view = st.radio("Show", ["Emotion families", "Single emotions"], horizontal=True, label_visibility="collapsed")
    if view == "Emotion families":
        legend_html = " &nbsp;&nbsp; ".join(
            f'<span class="dot" style="background:{info["color"]}"></span><b>{f}</b> = {", ".join(info["emotions"])}'
            for f, info in FAMILIES.items())
        st.markdown(f'<div class="legend">{legend_html}</div>', unsafe_allow_html=True)
        shares = pd.crosstab(df["bin_start"], df["family"], normalize="index")
        series = [(f, FAMILIES[f]["color"]) for f in FAMILIES if f in shares.columns]
    else:
        present = [e for e in emotion_classes if e in counts.index]
        default = [e for e in counts.index if e != "neutral"][:4] or present[:1]
        chosen = st.multiselect("Emotions to show", present, default=default)
        shares = pd.crosstab(df["bin_start"], df["predicted_emotion"], normalize="index")
        series = [(e, EMOTION_COLORS.get(e, MUTED)) for e in chosen]

    fig = go.Figure()
    for name, color in series:
        fig.add_trace(go.Scatter(
            x=shares.index, y=shares[name], name=name, mode="lines+markers",
            line=dict(color=color, width=2.5),
            marker=dict(size=9, color=color, line=dict(color=PAPER, width=2)),
            hovertemplate=f"{name}: %{{y:.0%}}<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title=f"minute (start of {bin_minutes}-minute bin)")
    fig.update_yaxes(title="share of clips", tickformat=".0%", rangemode="tozero")
    st.plotly_chart(plot_style(fig, 400), width="stretch", config=PLOT_CONFIG)

    cols = st.columns(2) if has_genre else [st.container()]
    with cols[0]:
        st.markdown("### Mood mix")
        mix = counts.sort_values()
        fig = go.Figure(go.Bar(
            x=mix.values, y=mix.index, orientation="h",
            marker=dict(color=[EMOTION_COLORS.get(e, MUTED) for e in mix.index]),
            text=[f"{v / len(df):.0%}" for v in mix.values], textposition="outside", cliponaxis=False,
            textfont=dict(color=MUTED), hovertemplate="<b>%{y}</b>: %{x} clips<extra></extra>"))
        fig.update_xaxes(title="clips", showgrid=False, range=[0, mix.max() * 1.15])
        st.plotly_chart(plot_style(fig, 60 + 30 * len(mix)), width="stretch", config=PLOT_CONFIG)
    if has_genre:
        with cols[1]:
            st.markdown("### Genre")
            top = episode_genre_probs.head(6).sort_values()
            fig = go.Figure(go.Bar(
                x=top.values, y=top.index, orientation="h",
                marker=dict(color=[INK if g == episode_genre else "#CBBFA8" for g in top.index]),
                text=[f"{v:.0%}" for v in top.values], textposition="outside", cliponaxis=False,
                textfont=dict(color=MUTED), hovertemplate="<b>%{y}</b>: %{x:.1%} average probability<extra></extra>"))
            fig.update_xaxes(title="average probability over all clips", tickformat=".0%", showgrid=False,
                             range=[0, top.max() * 1.18])
            st.plotly_chart(plot_style(fig, 260), width="stretch", config=PLOT_CONFIG)
            clip_share = (df["predicted_genre"] == episode_genre).mean()
            st.caption(f"Episode genre = highest average probability across all clips. "
                       f"{clip_share:.0%} of single clips also say {episode_genre}.")

# ----------------------------------------------------------------------------------------------
# Tab 2: per-clip timeline, click a dot to read the clip
# ----------------------------------------------------------------------------------------------
if section == "Clip timeline":
    st.markdown("### Every clip, in order")
    st.caption("One dot per clip, on the row of its emotion. Bigger dot = more confident. "
               "Hover for a preview, click a dot to read the full transcript below.")
    present = [e for e in emotion_classes if e in counts.index]
    order = sorted(present, key=lambda e: (list(FAMILIES).index(FAMILY_OF.get(e, "neutral")), e))
    preview = df["transcript"].str.slice(0, 90) + np.where(df["transcript"].str.len() > 90, "…", "")
    genre_txt = df["predicted_genre"] if has_genre else pd.Series([""] * len(df))
    fig = go.Figure(go.Scatter(
        x=df["minute"], y=df["predicted_emotion"], mode="markers",
        marker=dict(size=8 + 14 * df["confidence"], color=[EMOTION_COLORS.get(e, MUTED) for e in df["predicted_emotion"]],
                    opacity=0.9, line=dict(color=PAPER, width=1.5)),
        customdata=np.stack([df.index.astype(str), df["time"], df["confidence"].map("{:.0%}".format),
                             genre_txt, preview], axis=1),
        hovertemplate="<b>%{y}</b> · %{customdata[1]} · %{customdata[2]}"
                      + (" · %{customdata[3]}" if has_genre else "") + "<br>%{customdata[4]}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], title=None)
    fig.update_xaxes(title="minute in episode")
    fig.update_layout(dragmode="pan")
    event = st.plotly_chart(plot_style(fig, 80 + 34 * len(order)), width="stretch",
                            on_select="rerun", selection_mode="points", key="timeline", config=PLOT_CONFIG)
    try:
        points = event.selection.points
    except AttributeError:
        points = []
    if points:
        st.session_state["clip_idx"] = int(points[0]["point_index"])

    idx = min(int(st.session_state.get("clip_idx", 0)), len(df) - 1)
    labels = [f"{df.at[i, 'time']} · {df.at[i, 'predicted_emotion']}" for i in df.index]
    idx = st.selectbox("Or pick a clip", list(df.index), index=idx, format_func=lambda i: labels[i])
    st.session_state["clip_idx"] = int(idx)
    row = df.loc[idx]
    color = EMOTION_COLORS.get(row["predicted_emotion"], MUTED)
    top3 = np.argsort(emotion_probs[idx])[::-1][:3]
    chips = "".join(f'<span class="chip" style="--c:{EMOTION_COLORS.get(emotion_classes[j], MUTED)}">'
                    f'{emotion_classes[j]} {emotion_probs[idx][j]:.0%}</span>' for j in top3)
    genre_line = (f" · genre: <b>{html.escape(row['predicted_genre'])}</b> ({row['genre_confidence']:.0%})"
                  if has_genre else "")
    text = html.escape(row["transcript"]) or "<i>(empty transcript)</i>"
    st.markdown(
        f'<div class="clip" style="--c:{color}"><div class="meta">Clip {idx + 1} of {len(df)} · starts at '
        f'<b>{row["time"]}</b>{genre_line}</div><div style="margin-bottom:10px">{chips}</div>'
        f'<div class="urdu">{text}</div></div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------------------------
# Tab 3: table with filters + CSV download
# ----------------------------------------------------------------------------------------------
if section == "All clips":
    st.markdown("### Predicted emotion for every clip")
    c1, c2 = st.columns([3, 1])
    keep = c1.multiselect("Filter by emotion", [e for e in emotion_classes if e in counts.index],
                          placeholder="All emotions")
    min_conf = c2.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
    mask = df["confidence"] >= min_conf
    if keep:
        mask &= df["predicted_emotion"].isin(keep)
    view_df = df[mask]
    show = ["time", "minute", "transcript", "predicted_emotion", "confidence"]
    if has_genre:
        show += ["predicted_genre", "genre_confidence"]
    st.dataframe(
        view_df[show], hide_index=True, width="stretch", height=460,
        column_config={
            "time": st.column_config.TextColumn("time", width="small"),
            "minute": st.column_config.NumberColumn("minute", format="%.2f", width="small"),
            "transcript": st.column_config.TextColumn("transcript", width="large"),
            "confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
            "genre_confidence": st.column_config.ProgressColumn("genre conf.", min_value=0, max_value=1, format="%.2f"),
        })
    st.caption(f"Showing {len(view_df)} of {len(df)} clips.")
    out_cols = [c for c in df.columns if c not in ("family", "bin_start")]
    st.download_button("Download all predictions (CSV)", df[out_cols].to_csv(index=False).encode("utf-8-sig"),
                       file_name="podcast_predictions.csv", mime="text/csv", type="primary")

note = f"Emotion: {st.session_state['emotion_variant']} MLP on mpnet embeddings (12 classes)."
note += (" Genre: weighted MLP on the same embeddings (11 genres)." if has_genre
         else " Genre model not found, so genre is hidden (add genre_model.pt to show it).")
if smoothing:
    note += f" Smoothing on: {window}-clip window."
st.caption(note)
