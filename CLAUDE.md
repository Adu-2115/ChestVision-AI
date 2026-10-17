# ChestVision AI: working rules for Claude Code

Chest X-ray clinical decision-support research preview. Solo builder. Not a medical device; never claim diagnosis.

## Layout
- `backend/` FastAPI (`app/main.py`, `routers/`, `services/model_service.py`, `db.py`, `rate_limit.py`), tests in `backend/tests/`
- `frontend/` React + Tailwind (Vercel)
- `src/` model training/eval code; `experiments/` run scripts; `splits/` patient-level splits
- Project vault (specs, decisions, status): `D:\Placements\Adu's Company\ChestVisionAI` (page specs in `Pages/P01`-`P19`). The vault is the source of truth for requirements; read the relevant page note before building a page.

## Workflow (every change)
1. Plan first (`/ecc:plan`, in plan mode): read the vault page note + existing code (search before adding anything), list files to change, acceptance criteria, risks. Wait for approval.
2. Tests first for backend logic (pytest, `backend/tests/`; use the `tdd-guide` agent, there is no `/tdd` command). Run the full test suite before saying done.
3. Small vertical slices; one concern per commit/PR.
4. Before finishing: run a separate review pass (`/ecc:code-review` and the built-in `/security-review`), then report what was verified and what was not.
5. After an approved change: update the vault (page status, API contracts, decisions) so docs never claim unbuilt features.

## Security and privacy rules
- Never log or commit patient data, images, tokens, or `.env` values. No secrets in code.
- Every non-public endpoint must verify the Supabase JWT and check ownership (no scan access by guessable id).
- Reports/PDFs are generated server-side from stored results, never from client-supplied objects.
- Validate all uploads (type, size, magic bytes); keep existing validation.
- CORS: explicit methods/headers; rate-limit and daily-cap state must survive restarts/multiple workers.
- LLM output is untrusted: urgency is rule-derived, not free text; never show LLM text unchecked.

## Concurrency rules
- Never call blocking code (model inference, psycopg2, file IO) directly inside `async def`; use a bounded threadpool/executor.
- Cap concurrent inferences and return 429/503 with Retry-After when busy.
- Load test before claiming capacity.

## Frontend rules
- Follow the vault `01 Design System` and page notes; no `alert()`, no emoji in clinical UI, WCAG AA contrast, colour-blind-safe heatmaps (not `jet`).
- Split `App.tsx` into components as pages are rebuilt; keep results payload light (no base64 for every disease).

## Medical/ML honesty
- Report only metrics produced by `src/evaluate.py` on the held-out patient-level test split. TorchXRayVision was trained on CheXpert, so ensemble numbers on CheXpert are contaminated; say so.
- Wording must follow vault `04 Copy and Safety Language`. Anything clinical or legal needs human review.

## Don't
- Don't run destructive git commands, force-push, or delete files without asking.
- Don't add dependencies without saying why.
- Don't send diffs or data to external services. Never use `ecc:astra-review`, `santa-*`, `council-multi-model` or `multi-*` (they call Codex/OpenAI); they are also denied in user settings.
- Don't paste patient data or real images into sessions; ECC transcript hooks are disabled but assume nothing is private.
