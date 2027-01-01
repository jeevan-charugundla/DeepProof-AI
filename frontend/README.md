# DeepProof AI — Frontend

React + Vite + Tailwind CSS frontend for the DeepProof AI image-forensics MVP.

## Local development

```powershell
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite (usually `http://localhost:5173`).

## Environment

The API client defaults to `http://127.0.0.1:8000/api`. To point it at another backend, create a local `.env` file in this folder:

```text
VITE_API_URL=http://127.0.0.1:8000/api
```

The health endpoint is derived from the same host at `/health`.

## Scripts

| Command | Purpose |
|---|---|
| `npm run dev` | Start the development server |
| `npm run build` | Create an offline production build in `dist/` |
| `npm run lint` | Run the linter |
| `npm run preview` | Preview the production build locally |

## Honesty rules

- Scores are displayed as raw **model scores**, never as percentages or probabilities.
- Detectors are shown separately and are never combined into one overall percentage.
- Unavailable detectors show the backend's reason.
- Predictions are probabilistic and do not prove authenticity.
