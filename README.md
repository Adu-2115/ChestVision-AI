# ChestVision AI

Upload a chest X-ray and two models score it for five common findings. The result shows each score against its review threshold, a heatmap of where the model looked, where the models disagree, and a written summary.

**Research preview, not a diagnosis.** This is not a medical device and has not been validated for clinical use. Scores can be wrong. A qualified clinician must review any image and result.

- Site: https://chestvision.advaitgujar.com
- API: https://adu2115-chessvision-api.hf.space ([interactive docs](https://adu2115-chessvision-api.hf.space/docs))

## What it does

| Feature | Detail |
|---|---|
| Five conditions | Atelectasis, cardiomegaly, consolidation, edema, pleural effusion. Nothing else is assessed. |
| Two scored models | EfficientNet-B0 and MobileNetV2, trained here on CheXpert from the image alone and calibrated per condition. Their scores are averaged with equal weight. Age and sex do not change the scores. |
| One reference model | TorchXRayVision's pretrained DenseNet121 is shown beside them for comparison. It is not part of the score or the flag. |
| Review thresholds | Each condition has its own threshold, chosen on validation data to catch 80% of labelled cases. A score at or above it is "flagged for review". |
| Disagreement shown | The response carries each model's score. The page marks a finding "Models split" when one scored model is above the threshold and the other below, and "Models disagree" when their scores are far apart. |
| Heatmaps | Grad-CAM from EfficientNet-B0 for each flagged finding, described in terms of 7 chest zones. A heatmap shows what influenced the score; it is not an outline of disease. |
| Written summary | Drafted by a language model (`llama-3.3-70b-versatile` through Groq) from the scores and heatmap zones, with a rule-based template when the model is unavailable. It can contain mistakes. |
| File types | JPG, PNG and DICOM (`.dcm`), up to 15 MB. |
| Image checks | Uploads are checked for type, size and content, and a MobileCLIP-S1 check plus image-statistics checks reject images that do not look like a chest X-ray. |
| PDF | The written summary can be downloaded as a PDF. |
| Limits on use | 5 analyses per minute per address and a daily cap (200 by default) to protect the shared language-model quota. |

The uploaded image file is deleted from the server when the analysis finishes. Scores and the written summary may be stored when a database is configured.

## How accurate is it?

Measured once, on 2026-12-31, on a held-out test set of 18,891 front-view CheXpert images from 6,454 patients. No patient in the test set appears in training or validation. The figures are for the two-model average in this repository (version `final-v1-2026-10-19`).

| Condition | AUC (95% interval) | Sensitivity | Specificity | Share of images flagged | Flags that match the label |
|---|---|---|---|---|---|
| Atelectasis | 0.699 (0.691 to 0.709) | 0.795 | 0.489 | 59.8% | 41% |
| Cardiomegaly | 0.867 (0.858 to 0.878) | 0.788 | 0.801 | 27.3% | 36% |
| Consolidation | 0.738 (0.723 to 0.755) | 0.810 | 0.542 | 48.2% | 12% |
| Edema | 0.854 (0.848 to 0.861) | 0.815 | 0.739 | 43.9% | 60% |
| Pleural effusion | 0.877 (0.871 to 0.884) | 0.805 | 0.786 | 45.3% | 72% |

Mean AUC is 0.807 (95% interval 0.803 to 0.811, resampling patients). Each model alone scores 0.802 and 0.800. Calibration error (ECE) is 0.012.

By group, mean AUC is 0.809 for men and 0.804 for women; 0.835 under 40, 0.814 for 40 to 64, and 0.788 for 65 and over.

How to read this:

- **The thresholds favour catching cases over avoiding false flags.** Atelectasis is flagged on about 6 images in 10 and consolidation on about half, and most consolidation flags do not match the label. A flag is a prompt to look, not a finding.
- **The labels are not a radiologist's reading.** CheXpert labels were extracted automatically from report text and contain errors and "uncertain" entries. On images with certain labels only, mean AUC is 0.814.
- **One hospital.** Training and test images come from the same source. Nothing has been checked on other hospitals, scanners or patient groups, where results are usually worse.
- **Scores are not exactly repeatable.** The contrast step applied before scoring has a random element, so the same image can score slightly differently on two runs (about 0.01 on average).
- **TorchXRayVision is not an independent check.** It was itself trained on CheXpert, which is one reason it is kept out of the score.
- The models read a single front-view image and know nothing else about the person.

An earlier version of this project reported validation AUCs from a split where most validation patients were also in the training set. Those models and numbers have been replaced. The split lists (`splits/`) and the scripts that produced every figure above (`src/train_exp.py`, `src/calibrate.py`, `src/evaluate.py`, `src/evaluate_ensemble.py`) are in this repository.

## How it fits together

```
Browser (React, Vercel)
   |  upload image, age, sex
   v
FastAPI backend (Hugging Face Space, CPU)
   |-- validate the upload (type, size, content, "is this a chest X-ray?")
   |-- run the models; average the two calibrated scores per condition
   |-- compare each average with that condition's review threshold
   |-- Grad-CAM heatmaps for flagged findings
   |-- written summary (language model, or template fallback)
   v
JSON: scores, thresholds, per-model scores, disagreement, heatmaps, summary
```

## Repository layout

```
src/                     model and training code
  splits.py              patient-level train/validation/test split
  exp_data.py            CheXpert loader for the final training runs
  train_exp.py           config-driven training (both models)
  calibrate.py           per-condition calibration, fitted on validation
  evaluate.py            test metrics with patient-level intervals
  evaluate_ensemble.py   two-model weight choice and test evaluation
  export_serving.py      builds the versioned checkpoints the API serves
  dataset.py, train.py, train_mobilenet.py   earlier training code
  gradcam.py             Grad-CAM and the 7-zone description
  report.py              written summary (language model and rule-based)
  models/                the two trained models, the TorchXRayVision wrapper,
                         ensemble averaging, serving rules and thresholds,
                         out-of-distribution check
splits/                  which CheXpert patients are in each split
scripts/sync_hf_space.py copies the backend into the Hugging Face Space clone
backend/                 FastAPI application
  app/main.py            app entry, CORS, rate-limit registration
  app/routers/           predict, report (PDF), feedback
  app/services/          model loading and inference
  app/db.py              optional result cache and audit log (PostgreSQL)
  tests/                 pytest suite
frontend/                React + TypeScript + Tailwind
  src/App.tsx            screen switching (landing, upload, results)
  src/api.ts             API calls and response types
  src/components/        Landing, UploadScreen, Results, Viewer, FindingRow,
                         ConditionDrawer, Feedback, Header, shared UI parts
Dockerfile               backend image
```

The backend is deployed from a separate, smaller repository whose git remote is the Hugging Face Space. It is kept in a git-ignored `hf-space/` folder and filled by `scripts/sync_hf_space.py`. The frontend deploys to Vercel from this repository's `main` branch.

## Run it locally

You need Python 3.10+, Node.js 18+, and the two trained checkpoints. A Groq API key is optional; without it the written summary uses the template.

### Backend

```bash
git clone https://github.com/Adu-2115/ChestVision-AI.git
cd ChestVision-AI
pip install -r backend/requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_key_here
CHECKPOINT_PATH=/path/to/efficientnet_b0_final-v1-2026-10-19.pth
MOBILENET_CHECKPOINT_PATH=/path/to/mobilenet_v2_final-v1-2026-10-19.pth
REPORT_TOKEN_SECRET=any_long_random_string   # signs PDF links
FRONTEND_URL=http://localhost:3000
DAILY_REQUEST_LIMIT=200
# DATABASE_URL=postgresql://...   optional: result cache, audit log, feedback
```

Start the server from the `backend` folder with the project root on `PYTHONPATH`:

```bash
cd backend
PYTHONPATH=.. uvicorn app.main:app --reload --port 8000
```

On Windows PowerShell, set the variable first: `$env:PYTHONPATH = ".."`.

### Frontend

```bash
cd frontend
npm install
npm start
```

The page opens at http://localhost:3000 and calls the hosted API by default. To use your local backend, create `frontend/.env.development.local` containing `REACT_APP_API_URL=http://localhost:8000`.

### Tests

```bash
cd backend && pytest          # backend
cd frontend && npm test       # frontend
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Whether the models are loaded, and analyses left today |
| `POST` | `/api/predict` | Analyse one image. Form fields: `file`, `age`, `sex` |
| `GET` | `/api/scans/{id}/report.pdf?token=...` | PDF built on the server from the stored result (needs a database) |
| `POST` | `/api/feedback` | Record whether a result was useful (needs a database) |

Shortened example of a `/api/predict` response:

```json
{
  "scan_id": "8f6d05b2-...",
  "predictions": [
    {
      "disease": "Edema",
      "probability": 0.48,
      "threshold": 0.329,
      "positive": true,
      "scored_models": ["efficientnet_b0", "mobilenet_v2"],
      "model_scores": { "efficientnet_b0": 0.41, "mobilenet_v2": 0.55, "torchxrayvision": 0.64 },
      "disagreement": 0.14,
      "split_decision": false,
      "threshold_validation": { "sensitivity": 0.8, "specificity": 0.736 },
      "n_models_used": 2
    }
  ],
  "heatmaps": { "Edema": "<base64 PNG>" },
  "original": "<base64 PNG>",
  "report": { "llm_generated": false, "findings": "...", "impression": "...", "recommendations": ["..."] },
  "daily_requests_remaining": 187
}
```

`positive` is true when the two-model average is at or above that condition's `threshold`. The page words this as "flagged for review", never as a diagnosis.

## Frontend design

Light page, one deep-teal accent, and a dark panel only around the X-ray. Colours, fonts and corner sizes are defined once in `frontend/tailwind.config.js`.

- **Landing page:** what the tool does, what it cannot do, and one button to start.
- **Upload:** one column; age and sex are optional; two confirmations before the first upload (it is a research preview, and the image carries no names or ID numbers). The confirmation is remembered in the browser only.
- **Results:** the X-ray stays in view beside the findings. Selecting a finding shows its heatmap and each model's score. The written summary, the PDF button and background notes on a condition are on the same page.
- Status is always shown with an icon and a word as well as colour: "Flagged for review", "Below threshold", "Models split", "Models disagree".

## Not built yet

- Accounts, saved history and an About page with validation results
- Checks on data from another hospital, and against radiologist-read labels
- More than five conditions; side-view images
- Server-side record of consent

## Acknowledgements

- [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert) (Stanford ML Group) for the training data
- [TorchXRayVision](https://github.com/mlmed/torchxrayvision) (Cohen et al.)
- [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) (Jacob Gildenblat)
- [Groq](https://groq.com) for language-model inference

Built by Advait Gujar.
