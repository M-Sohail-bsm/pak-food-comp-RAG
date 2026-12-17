# Pakistan Food Composition Assistant (RAG)

Ask questions about the Food Composition Table for Pakistan.
Stack: Python, Gradio, FAISS, FastEmbed (local embeddings), Groq.

## How it works
On startup the app reads the PDF, splits each page into chunks (repeating the
column headings), embeds them and stores them in FAISS. Each question retrieves
the best chunks and Groq answers from them only.

## Files
`app.py`, `requirements.txt`, `readme.md`, plus your food table PDF
(any name ending in `.pdf`). Get a free API key at https://console.groq.com/keys

## Run on Google Colab
1. Upload `app.py`, `requirements.txt` and the PDF in the Files panel.
2. Add `GROQ_API_KEY` under Secrets (key icon) and allow notebook access.
3. Run in one cell:

```python
!pip install -q -r requirements.txt
import os
from google.colab import userdata
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
!python app.py
```

Open the `gradio.live` link. If pip asks you to restart the runtime, restart and run again.

## Upload to GitHub (web UI)
1. github.com > **New repository** > name it `pak-food-rag` > **Create**.
2. Click **uploading an existing file**, drag in the 3 files and the PDF, then **Commit changes**.

The web uploader accepts files up to 25 MB. Never upload your API key.

## Deploy on Render
1. render.com > **New** > **Web Service** > connect the GitHub repository.
2. Settings:
   - Language: `Python 3`
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `python app.py`
   - Instance Type: **Free**
3. Environment variables:
   - `GROQ_API_KEY` = your key
   - `PYTHON_VERSION` = `3.11.11`
4. Click **Deploy Web Service**.

The page opens before indexing finishes. On the free CPU, indexing can take
several minutes; until then the app replies with its status.

## Free-tier limits
- Render's free service sleeps when idle and re-creates the embeddings when it wakes.
- Render free has 512 MB RAM. A very large PDF may exceed it.
- Groq limits requests and tokens. Each question uses 2 requests.
  To change model, set `GROQ_MODEL` (default `openai/gpt-oss-20b`).

## Answer accuracy
- A scanned (image-only) PDF needs OCR first.
- Table extraction can misalign columns, so check important values on the cited page.
- "Highest/lowest" questions only compare the retrieved chunks, not the whole table.
- Not medical or dietary advice.
