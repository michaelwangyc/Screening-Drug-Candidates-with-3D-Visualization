# Unconditional SMILES generation: reproducibility assets

This small character language model was actually trained from random initialization,
then fine-tuned by loading the initial checkpoint and training on a disjoint molecule
subset. Both subsets come from KIBA: this is continued training on different molecules,
not cross-domain adaptation or a large pretrained foundation model.

## Recorded experiment

- Source: [TDC KIBA](https://tdcommons.ai/multi_pred_tasks/dti/), cached tab-separated
  `kiba.tab`. Only `ID1` and `X1` were read; no toxicity, affinity, or target labels
  entered the generation objective. Source SHA256 is recorded in `run_01/config.json`.
- Fixed filtering: one fragment; elements C/N/O/F/P/S/Cl/Br/I; 10–50 heavy atoms;
  molecular weight 150–600; canonical SMILES length at most 120. InChIKey deduplication.
  Of 2,068 distinct source strings, 1,938 molecules qualified.
- Seed 6140; disjoint pretraining/fine-tuning/holdout counts: 1,356 / 388 / 194.
  Molecular partition fingerprint is recorded; partition contents are excluded.
- Two-layer causal GRU, embedding 48, hidden size 128, 184,593 parameters,
  fixed 97-token ASCII vocabulary, batch 128. Initial training: 40 epochs at 0.002.
  Fine-tuning: 20 epochs at 0.0003, reloaded initial weights and a new AdamW optimizer.
  Fixed final epochs were used; holdout loss and generated validity did not select checkpoints.
- Sampling: seed 6141, temperature 0.8, four batches of 64, 121 token steps.
  256/256 reached EOS; 8/256 were RDKit valid (3.125%); all 8 were canonical unique;
  7 were exact-novel against the union of the two training subsets.

Novelty is exact canonical/InChIKey non-membership, not scaffold or biological novelty.
KIBA is kinase-enriched. RDKit validity establishes neither safety, efficacy,
synthesizability nor drug-likeness. The low validity makes this a reproducibility
demonstration, not a production candidate generator. The application batch is stored
separately in the repository's `models/smiles_generated_batch.json`.

## Files and provenance

`train.py` is the byte-identical original training/sampling implementation.
`run_01/pretrain.pt` and `finetune.pt` are the unchanged actual state dictionaries,
not complete Python model objects or optimizer checkpoints. `tokens.json`,
`config.json`, `training.json`, and `summary.json` are unchanged original artifacts.
`training_console.txt` contains the original console metrics. `provenance.json`
records original source/script/data fingerprints. `SHA256.json` covers every delivered
file except itself.

`verify_and_sample.py` is a portable adaptation of the original verifier. It checks
both checkpoint hashes and shapes, loads with `weights_only=True`, and reruns the exact
CUDA sampling loop. `replay_fingerprints.json` stores one SHA256 per raw generated string,
including invalid strings, rather than distributing raw training/partition molecules.
`verification.json` records the new successful replay and locally recomputed novelty.

No original KIBA molecule list, source dataset, private filesystem path, or unrelated
benchmark data is included. Source data must be obtained separately by the reproducer.

## Replay without training or source data

Use Python 3.11 and the versions in `requirements.txt`; the recorded PyTorch build
is `2.14.1+cu126` on an RTX 3080. A working CUDA PyTorch installation is required.
The requirements file records package versions; it does not install a GPU driver.
Exact string replay is asserted rather than assumed across different environments.

From the repository root:

```sh
python experiments/smiles_generation/verify_and_sample.py --output data/processed/smiles_replay.json
```

Choose a new output filename: the verifier refuses overwrites. This checks weights,
all 256 sequence fingerprints, EOS, validity, and canonical uniqueness. Without local
splits it explicitly reports `novelty_recomputed: false` and does not claim to verify novelty.

To additionally verify novelty, supply your locally reproduced partition:

```sh
python experiments/smiles_generation/verify_and_sample.py --splits data/processed/new_smiles_run/data_splits.json --output data/processed/smiles_replay_with_novelty.json
```

The exact partition SHA256 and zero overlaps across all three splits are checked.

## Reproduce training (not required for checkpoint replay)

```sh
python experiments/smiles_generation/train.py --source data/raw/kiba.tab --out data/processed/new_smiles_run
```

The output directory must not exist. Compare input source hash to the recorded one
before interpreting a rerun as the same experiment. This generates the partition locally,
trains both stages, and samples/validates the final model. It writes local raw/derived
molecule files under the chosen output directory; do not add those datasets to Git.
Training times and peak memory are in `training.json`; they are hardware-specific.

This delivery only replays existing weights. No retraining, commit, or push was performed
during review preparation.
