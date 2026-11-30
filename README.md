# SafeSpeak — Cyberbullying Message Detection

The project now has a React/Vite frontend and a FastAPI backend. The classifier uses TF-IDF features with a regularized, class-balanced Logistic Regression model.

## Run locally

From the project root:

```powershell
pip install -r requirements.txt
python -m uvicorn app.app:app --host 127.0.0.1 --port 8001
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

To retrain after changing the dataset:

```powershell
python -m scripts.train_model
```

The retraining step removes duplicate normalized messages before the split, uses `C=0.5`, `class_weight="balanced"`, and stores evaluation results in `models/metrics.json`.
