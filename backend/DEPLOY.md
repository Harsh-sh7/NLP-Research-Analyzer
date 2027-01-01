# Deployment

The frontend runs on Vercel, the backend on Render (or Railway), and the data lives in MongoDB Atlas. All three have free tiers.

## 1. Database: MongoDB Atlas

1. Create a free cluster and a database user.
2. Under **Network Access**, allow `0.0.0.0/0`. Render's free tier has no fixed IP address.
3. Copy the `mongodb+srv://...` connection string.

Atlas pauses free clusters that have been idle for a long time. If `/health` reports `"database": "unreachable"`, open Atlas and press **Resume**.

## 2. Backend: Render

Create a **Web Service** from the repository with these settings:

| Setting | Value |
|---|---|
| Root directory | *(leave empty: the repository root)* |
| Build command | `pip install -r backend/requirements.txt && python -m backend.download_models` |
| Start command | `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/` |

Use `/` for Render's own health check, not `/health`. `/health` returns 503 when the database is down, and restarting the server cannot fix that.

Environment variables:

| Variable | Value |
|---|---|
| `MONGODB_URI` | the Atlas connection string |
| `SECRET_KEY` | output of `python -c "import secrets; print(secrets.token_hex(32))"` |
| `GROQ_API_KEY` | from [console.groq.com](https://console.groq.com/) |
| `TAVILY_API_KEY` | from [app.tavily.com](https://app.tavily.com/) |
| `FRONTEND_URL` | the Vercel URL, for CORS |
| `PYTHON_VERSION` | `3.11.11` |
| `RETRIEVAL_MODE` | `tfidf` on the free tier (see below) |

**Choosing `RETRIEVAL_MODE`:** `hybrid` is the default and the most accurate, but it runs an embedding model. The backend then uses about 490 MB of RAM, against about 390 MB with `tfidf` (both measured on macOS after document analyses). Use `tfidf` on a 512 MB server and `hybrid` with 1 GB or more. With `tfidf`, the document workspace's semantic mode uses TF-IDF + SVD instead of MiniLM.

`railway.json` holds the same commands for Railway.

## 3. Frontend: Vercel

Import the repository, set the root directory to `frontend`, and add `VITE_API_URL=https://<your-backend>/api`.

## 4. Check it

```bash
curl https://<your-backend>/health
```

Expect `{"status":"ok","database":"ok"}`. Free Render services sleep when idle, so the first request can take about a minute.

## Limits to know about

- Uploaded files are stored on the server's disk, which free hosts wipe on every deploy. The extracted text is in MongoDB, so analysis keeps working.
- Research jobs run inside the web process. A restart stops any job in progress.
