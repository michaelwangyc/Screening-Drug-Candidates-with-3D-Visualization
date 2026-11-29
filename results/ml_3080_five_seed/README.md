# RTX 3080 five-seed ML results

This delivery contains 30 formal test runs (six groups, seeds 0–4) and the
20 validation-only candidates used to choose the adjusted C loss weight.
Historical result files are unchanged. Base revision: `f36719d59e970a8ef4b5965aa660a5310c92c754`,
branch `Michael`, plus the reviewed changes to `src/20_shared_encoder_ablation.py`
and `src/39_multitask_fix.py`. Source, input and split hashes and package versions
are recorded in `protocol.json`. No datasets, model caches or local logs are bundled.

## Results and paired comparisons

All summaries use sample SD (`ddof=1`), five seeds, and unrounded input values.
`summary.csv` contains all six groups; `formal_per_seed.csv` contains exactly
30 formal rows, validation-selection metrics, timing and PyTorch peak memory in bytes.
Blank metrics are distinguished by `not_applicable` (A affinity / B toxicity) and
`not_recorded` (Joint/PCGrad Spearman), never treated as zero.

Differences below are treatment minus control, paired by seed. The SD is the
sample SD of the five differences, not the difference between group SDs.

| Metric | Adjusted C − default C | PCGrad − Joint |
| --- | ---: | ---: |
| Tox21 macro ROC-AUC | +0.030069 ± 0.021932 | −0.006886 ± 0.018986 |
| Tox21 macro PR-AUC | +0.019058 ± 0.024051 | −0.012164 ± 0.036279 |
| KIBA Pearson r | +0.021223 ± 0.079568 | −0.004547 ± 0.023119 |
| KIBA RMSE | −0.003524 ± 0.142893 | +0.013328 ± 0.034397 |
| KIBA concordance index | +0.011022 ± 0.027443 | +0.000116 ± 0.006201 |

Higher is better except RMSE. `paired_differences.csv` and `paired_summary.csv`
provide full precision, including C Spearman. These are descriptive results,
not significance tests. Adjusted C improves the mean toxicity score relative to
default C but remains below A; PCGrad does not show a mean improvement over Joint
on the main toxicity and affinity metrics in these five runs.

## Protocol and early stopping

All runs use batch 256, at most 60 epochs, patience 10, the committed Tox21 scaffold
and KIBA random splits where applicable, and the same CUDA environment.
GIN is initialized from scratch. AdamW, learning rate 0.001, weight decay 1e-5,
gradient clipping 5 and bfloat16 autocast follow the reviewed source.
A stops on validation macro ROC-AUC; B on validation Pearson r; both-task groups
on their unweighted sum. Best validation improvement must exceed 1e-6.
`epochs_run` is a count; `best_epoch_zero_based` is a zero-based index. The best
validation checkpoint is restored before test evaluation. Neither stopping nor
weight selection uses test scores.

Joint and PCGrad use the simultaneous paired-batch implementation in script 39;
C uses script 20's sequential toxicity batches followed by affinity batches with
separate optimizer steps. Thus C is not an alias for Joint. Default and adjusted
C use exactly the same entry point, budget and protocol, differing only in loss
weight (1 versus 0.5) and output filenames. The weight multiplies affinity loss.

Selection evaluated weights 0.1, 0.5, 2 and 5 on all five seeds, maximizing the
mean best validation objective. Means were 1.398279, 1.409573, 1.322450 and 1.256834,
respectively; **0.5 was locked before formal testing**. The selection table has
no test fields. Actual execution wrapped the original `select_c_loss_weight`
function to atomically save each successful `run_one` result and permit resume.
It used `evaluate_test=False`, `epochs=60`, `batch_size=256`,
`patience_override=10`, `affinity_split='random'`, and disabled checkpoints.
All 20 candidates succeeded without retries. Original model objects were released,
so five new formal models were trained at the locked weight, as authorized.

## Reproducibility limitation

Same-seed retraining did not reproduce the candidate validation trajectory exactly.
The selected candidate versus formal run epoch counts were 60→34, 53→60, 40→60,
55→40 and 47→28. Differences in best validation objective (formal minus candidate)
were −0.085455, +0.022044, +0.073447, +0.006586 and −0.030123. Both source tables
retain the precise validation values, so these differences can be recalculated.
Source, data, configuration and environment checks passed. The source sets RNG
seeds and cuDNN deterministic flags but does not enable global deterministic
algorithms. The cause of the observed differences was not established; do not
claim exact reproducibility or identify a specific kernel as the proven cause.
No weight was reselected and no formal result was rerun in response.

## Recompute statistics without training

From the repository root, with Python 3.11+ (standard library only):

```console
python results/ml_3080_five_seed/verify.py
```

This checks 30 unique formal cells, 20 unique validation candidates, missing-value
semantics, validation objectives, the locked weight, exact derived CSV contents,
and package file hashes. It never imports PyTorch or starts training. To regenerate
the four derived tables, run with `--write-derived`, then run the default check.
`SHA256.json` covers every delivery file except itself, hashing exact file bytes.

## Training commands for a future authorized reproduction

These commands train models; they are not required for the statistics check.
Use a separate clean output directory/checkout to avoid overwriting measurements.
Prepare the project data and verify the input/split hashes in `protocol.json` first.
For each `N` in 0, 1, 2, 3, 4:

```console
python src/39_multitask_fix.py --mode joint --seed N --device cuda
python src/39_multitask_fix.py --mode pcgrad --seed N --device cuda
python src/20_shared_encoder_ablation.py --trial-config A --seed N --device cuda
python src/20_shared_encoder_ablation.py --trial-config B --seed N --device cuda
python src/20_shared_encoder_ablation.py --trial-config C --seed N --loss-weight 1.0 --device cuda
```

Run validation selection once, then all five formal adjusted C seeds with the
selected weight. The commands corresponding to this completed delivery are:

```console
python src/20_shared_encoder_ablation.py --select-c-loss-weight --device cuda
python src/20_shared_encoder_ablation.py --trial-config C --seed N --loss-weight 0.5 --device cuda
```

The native selection entry point writes its aggregate files only at the end;
a resumable reproduction must persist each original `run_one` validation result
without changing its arguments or invoking test evaluation. Selection cost was
10494.5 training seconds for 20 cells. Formal adjusted C cost 2351.8 training
seconds and 2478.62 entry-wall seconds. `train_seconds` measures the training
routine (including its validation). Entry-wall timing surrounds `main()` with
CUDA synchronization, including data preparation and test evaluation. Wrapper
wall timing additionally includes imports. Peak memory was reset before `main()`
and measured with PyTorch allocated/reserved counters, not whole-GPU `nvidia-smi`.
The released models are not included; timing and peak counters are observations,
not claims that a new run will exactly reproduce those values.

## Review scope

The proposed change is the two reviewed training scripts plus the files in this
directory. Existing per-run CSV/JSON/Markdown artifacts outside this directory
are local audit material and are not part of this delivery. Do not stage all
untracked `results/` files. `source_result_sha256` identifies each original local
result without including personal filesystem paths. This package neither updates
the historical report claims nor includes raw datasets, embeddings or logs.
