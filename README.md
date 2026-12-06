# Urdu Podcast Emotion App (Task 5)

Upload a CSV of a transcribed podcast episode (columns `start_s` and `transcript`). The app predicts the
emotion of every clip, shows the emotion trends per 5-minute bin and a per-clip timeline, and lets you
download the predictions.

Model: `paraphrase-multilingual-mpnet-base-v2` sentence embeddings + a small PyTorch MLP trained with
focal loss and a class-balanced sampler on human emotion labels (12 classes).

This repository holds **only code and trained model weights**. No project data, audio or labels.

---

## How to deploy (about 15 minutes)

### 1. Get the model file
In Google Drive, open `MyDrive/DLP/work/app_model/` (Step 5 of the notebook made it) and download
`emotion_model.pt`. Also download `demo_test_episode.csv` and keep it on your computer for testing.
**Do not** put the demo CSV in GitHub (it is project data).

### 2. Make a GitHub repository
1. On github.com, click **New repository**, name it e.g. `urdu-emotion-app`, choose **Public**
   (Streamlit's free plan needs public, or connect a private repo with Streamlit's GitHub permission),
   then **Create repository**.
2. Click **Add file > Upload files** and upload exactly these 4 files:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `emotion_model.pt`
3. Click **Commit changes**.

### 3. Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app > Deploy a public app from GitHub**.
3. Repository: your repo. Branch: `main`. Main file path: `app.py`.
4. Click **Advanced settings** and choose **Python 3.11** or **3.12**.
5. Click **Deploy**. The first build takes 5 to 10 minutes (it installs PyTorch and downloads mpnet).
6. You get a public link like `https://urdu-emotion-app.streamlit.app`. Put it in your report.

### 4. Test it (needed for the report)
Upload `demo_test_episode.csv` (a test episode the model never saw, about 150 clips). The first run is
slower because the model loads; after that it is cached. Take a **screenshot** of the table and the graphs
for the report.

---

## If something goes wrong
- **"This app has gone over its resource limits"**: the free server ran out of memory. Reboot the app from
  the "Manage app" menu. If it keeps happening, use the backup plan below.
- **Build fails while installing torch**: open "Manage app > logs", copy the last lines and send them.
- **Missing column error**: the CSV needs `start_s` and `transcript` (the app also accepts
  `human_transcript`).

### Backup plan: run the app from Colab with a free tunnel (the manual allows this)
In a new Colab notebook:
```python
!pip install -q streamlit sentence-transformers
# upload app.py and emotion_model.pt with the Files panel on the left, then:
!npm install -q localtunnel
!streamlit run app.py &>/content/log.txt &
!curl -s https://loca.lt/mytunnelpassword   # this prints the password the tunnel page asks for
!npx localtunnel --port 8501
```
Open the `https://...loca.lt` link it prints and enter the password. The link only works while the Colab
cell is running.
