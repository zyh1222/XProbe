# Emotion Prompt Lab - Server Reproduction Guide

This guide helps you reproduce the project on a Linux server (GPU preferred).

## 1) System Requirements

- OS: Ubuntu 20.04+ or similar Linux distro
- Python: 3.10+ (3.11 recommended)
- Node.js: 18+ (20+ recommended)
- CUDA (optional but recommended for speed)
- Disk: at least 25GB free (model + cache + outputs)

## 2) Clone and Enter Project

```bash
git clone <your-repo-url> emotion-lab
cd emotion-lab
```

## 3) Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 4) Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

## 5) Build Emotion Vectors (Model-Aligned)

The analyzer should use vectors built from the same model.

### Option A: Full 12-emotion vectors (slower, more complete)

```bash
.venv/bin/python scripts/build_vectors.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --stories-per-topic 2 \
  --neutral-samples 80 \
  --output outputs/emotion_vectors_1p5b.npz \
  --meta outputs/emotion_vectors_1p5b.meta.json
```

### Option B: 4-emotion vectors (faster bootstrap)

```bash
.venv/bin/python - <<'PY'
from emotion_repro.config import BuildConfig
from emotion_repro.vector_builder import EmotionVectorBuilder

cfg = BuildConfig(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    stories_per_topic=2,
    neutral_samples=80,
    max_new_tokens=220,
    emotions=["happy", "calm", "loving", "proud"],
    output_npz="outputs/emotion_vectors_1p5b_4emo.npz",
    output_meta="outputs/emotion_vectors_1p5b_4emo.meta.json",
)
EmotionVectorBuilder(cfg).build()
print("saved:", cfg.output_npz)
PY
```

## 6) Start Backend (Flask)

```bash
source .venv/bin/activate
python api.py
```

Backend listens on `127.0.0.1:8000`.

## 7) Start Frontend (Vite)

In another shell:

```bash
cd frontend
npm run dev
```

Frontend default URL:

```text
http://localhost:5173
```

## 8) Verify Backend Quickly

```bash
curl -s http://127.0.0.1:8000/api/cases | head
```

## 9) Runtime Logs

The project writes runtime logs to:

- `logs/api_runtime.log`
- `logs/analysis_runtime.log`

These logs include generation duration, token count, and phase timing.

## 10) Common Issues

1. Response is very short:
   Check `logs/analysis_runtime.log` for `reply_tokens` and generation time; if generation hits timeout or is too slow, reduce model size or use stronger GPU.

2. Model/vector mismatch warning:
   Ensure vectors were built with the same model used by API inference.

3. Port already in use:
   ```bash
   lsof -nP -iTCP:8000 -sTCP:LISTEN
   lsof -nP -iTCP:5173 -sTCP:LISTEN
   ```

4. Hugging Face download/auth problems:
   Set token if needed:
   ```bash
   export HF_TOKEN=<your_token>
   huggingface-cli login
   ```

## 11) Stop All Related Processes

```bash
pkill -f "python api.py" || true
pkill -f "uvicorn api:app" || true
pkill -f "vite --host" || true
pkill -f "npm run dev" || true
pkill -f "build_vectors.py" || true
```
