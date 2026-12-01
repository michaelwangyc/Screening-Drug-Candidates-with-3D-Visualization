# Screening application

A two-process application: a FastAPI service that loads the committed models,
and a Vite/React interface that talks to it.

## What it does

Given a list of SMILES strings and a target protein, it returns for every
molecule:

- a predicted binding affinity against the chosen protein (KIBA score),
- twelve Tox21 endpoint probabilities, calibrated using the shipped validation-fold
  isotonic curves,
- the nearest-neighbour Tanimoto similarity to the training set, and a verdict
  on whether the prediction should be trusted at all,
- RDKit descriptors, which are computed rather than predicted and are marked as
  such in the payload.

Molecules that fail to parse keep their row with `error` set. The row order of
the response always matches the order of the request, so a caller can line
results up against its own input.

## Why applicability is a first-class column

`results/abstention.json` records that the model's own confidence is useless as
a guide to when it is wrong: abstaining on the molecules whose predicted
probability is closest to 0.5 scored PR-AUC 0.2079, which is *worse* than
abstaining at random (0.3983). Abstaining on the molecules furthest from the
training set scored 0.4904, the best of the four signals tested.

The service checks applicability separately for toxicity and affinity before
running either model. It returns null scores for withheld tasks and preserves
the original input rows. The table identifies which tasks were withheld.
Molecule details withhold toxicity attribution at the same request threshold.

## Setup

The backend needs the committed models. From the repository root:

```bash
python src/38_export_models.py        # writes models/ if it is not there yet
python -m uvicorn app.backend.main:app --port 8000
```

In a second terminal:

```bash
cd app/frontend
npm install
npm run dev                            # http://localhost:5173
```

`VITE_API_BASE` overrides the API origin; it defaults to
`http://127.0.0.1:8000`.

### What a fresh clone has and does not have

| Needed for | Shipped in the repository? |
|---|---|
| Toxicity, affinity and multi-task predictions | yes — `models/*.pt` |
| Protein embeddings for 229 targets | yes — `models/protein_embeddings.npz` |
| Applicability-domain reference | yes — `models/applicability_reference.npz` |
| 3D co-crystal structures | yes — `receptors/` |
| Isotonic calibration of toxicity scores | yes — `models/toxicity_calibration.json` |

The portable calibration curves were fitted on the scaffold seed-0 validation
fold and are bound to the shipped toxicity model by SHA-256. The API exposes
the calibration status through `GET /api/models`. If the artifact is absent, a
local raw-data installation can fit curves as a fallback. Without either source
the application labels toxicity scores as uncalibrated.

## Course demo

1. Start both processes above and select UniProt target `P00533` (human EGFR).
2. Run the prefilled examples. The result table contains binding scores in KIBA
   units, toxicity scores and applicability flags. Ethanol demonstrates an
   out-of-domain result with withheld scores. The final invalid input retains its
   row with a parse error.
3. Open the aspirin row to show the twelve endpoint scores and the EGFR reference
   co-crystal (1M17 or 4HJO). The structure is the experimental receptor and
   its native ligand. Predictions for the input molecule are provided by
   the screening models; offline docking results are documented separately. The numbered 2D depiction
   highlights up to five atoms with the largest positive single-atom masking
   effects in amber. The accompanying table uses the same indices.
4. Open the [submission PDF](../docs/report/report.pdf) and the
   [EGFR evaluation data](../results/egfr_formal_evaluation/). The report
   describes 20 structures and the known-pocket Vina and blind DiffDock conditions.

To verify the archived prediction, paste the ligand SMILES recorded in
[`receptors/benchmark_v2/3POZ.json`](../receptors/benchmark_v2/3POZ.json),
screen against `P00533`, and open that row. The 3D panel loads the actual
rank-1 DiffDock prediction and reports 27/27 non-RMSD PoseBusters checks passed.
The checked-in SDF is the RTX 3080 output, SHA-256
`b4f054ef0fef5f4b5acf21a7696d7a4d825ec71dbb7a6aabf6c1d928bc40cbaf`.
See the [pilot archive](../results/egfr_three_complex_archive/) for scoring.
Selecting an unrelated molecule shows that no prediction is available.

## Generated SMILES batch

Use **Load generated candidates** to load the seven valid, distinct molecules
absent from both training subsets, then select a target and click **Screen**.
The application uses the existing screening and applicability rules for those
molecules. In the 256-sequence batch, 8 sequences parsed in RDKit (3.125%),
all 8 were distinct, and 7 were absent from the training subsets. The low
parse rate is a limitation of this small language-model run. The application
loads the frozen batch, so viewing or screening it needs no training or GPU.

The 3080 run used a two-layer character GRU. Initial language-model training
and fine-tuning used disjoint subsets of de-duplicated KIBA molecule strings;
affinity, target and toxicity labels were not training objectives.
[`models/smiles_generated_batch.json`](../models/smiles_generated_batch.json)
records configuration, provenance and the validated rows.

## New EGFR docking jobs

On the RTX 3080 host, run the backend in a Python environment with the screening
dependencies and PoseBusters. Start Docker Desktop with its Linux GPU engine
and the fixed DiffDock image and two caches used for the evaluation. Set
`SCREENING_DOCKER` to the path to the local Docker executable before starting
Uvicorn. For example, in PowerShell:

```powershell
$env:SCREENING_DOCKER = (Get-Command docker.exe).Source
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Select human EGFR (`P00533`), then use **Predict pose** on a row without an
archived prediction. One local job can run at a time. The viewer displays the
top-ranked prediction and its PoseBusters dock-mode checks. Dock mode assesses
geometry without a native pose and reports no RMSD. The archived example
remains available when the worker is disabled. Job records and pose files are
held in memory and are cleared by a backend restart.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | models loaded, reference sizes |
| GET | `/api/targets` | the 229 proteins with embeddings |
| GET | `/api/models` | registry, sha256 per model, calibration status |
| POST | `/api/screen` | submit a batch, returns `job_id` |
| GET | `/api/screen/{job_id}` | poll; `status` is `running`, `done` or `error` |
| GET | `/api/molecule?smiles=` | 2D SVG, atom attribution, nearest neighbour |
| GET | `/api/generated-candidates` | validated generated batch and count summary |
| GET | `/api/structures` | co-crystal structures available for the 3D view |
| GET | `/api/predicted-pose?smiles=…&target_id=…` | archived pose and validation status for an exact molecule–target match |

Jobs are held in a dictionary and are lost when the server restarts; the 404
response says so instead of pretending the job never existed. Batches larger
than 2000 molecules are refused rather than truncated, so the caller keeps
track of which rows ran.

## Deliberate omissions

- **No queue, no database.** The design sketch had Redis-RQ and PostgreSQL.
  Neither earns its place here: inference is a few seconds for a few hundred
  molecules, and persistence would add operational surface without changing any
  answer the tool gives.
- **Docking uses a local worker.** The viewer loads the archived 3POZ prediction
  for its exact molecule and EGFR. New predictions require the configured
  local GPU worker described above.
- **Plotly replaced by hand-written SVG.** The only interactions needed are
  hover and rectangle selection, and a dependency-free plot was worth more than
  a configurable one.

## Units

The affinity number is a **KIBA score** (median 11.50, interquartile range
11.20–11.95; 75% of measured values lie within ±0.6 of the median),
not a pKd and not a binding constant. The API labels it on every response and
the interface repeats the label on the axis, because a reader who assumes pKd
will be wrong by orders of magnitude.
