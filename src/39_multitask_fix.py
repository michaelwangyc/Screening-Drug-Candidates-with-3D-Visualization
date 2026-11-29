"""Phase 5 Task 1 - why the shared encoder hurts toxicity, and what repairs it.

Configuration C of the Phase 3 ablation loses 0.0869 macro ROC-AUC on toxicity
against the single-task control A. The reviewer asked for repair techniques
rather than an observation, naming gradient projection (PCGrad), soft parameter
sharing, and task-specific layers.

Reading the trainer first changed what this experiment should be. The Phase 3
loop never summed the two task losses: it iterated the toxicity loader, then the
affinity loader, taking a separate optimiser step per batch, with affinity last
and contributing ~18x more batches. So the two gradients never coexisted and
PCGrad was not applicable to it at all. Three diagnostic arms therefore come
before the three repairs, to establish what the mechanism actually is:

    sequential_affinity_last   reference: the Phase 3 path
    sequential_toxicity_last   swaps task order only
    sequential_balanced        equalises batches per epoch only
    joint                      both gradients in one step (PCGrad's prerequisite)
    pcgrad                     + gradient surgery
    soft                       two encoders, L2-coupled
    adapter                    shared encoder, per-task bottleneck adapters

Every arm reports the cosine between the two task gradients on the shared
encoder, so the "gradient conflict" hypothesis is measured rather than assumed.

    python src/39_multitask_fix.py --smoke          # 1 seed, 2 epochs, all arms
    python src/39_multitask_fix.py --stage sweep    # soft-sharing lambda, seed 0
    python src/39_multitask_fix.py --stage main     # all arms x 3 seeds
    python src/39_multitask_fix.py --mode pcgrad --seed 0 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tox21lib import (  # noqa: E402
    ablation_data as adata,
    models,
    multitask,
    paths,
    protein_embed,
    train,
)

TOX_SPLIT = "scaffold"
AFFINITY_SPLIT = "random"
SEEDS = (0, 1, 2)
#: Same budget as configuration C so the arms are comparable with it.
EPOCHS, PATIENCE = 60, 10
SOFT_LAMBDAS = (0.001, 0.01, 0.1)
DEFAULT_LOSS_WEIGHT = 1.0

OUT_CSV = paths.RESULTS / "multitask_fix.csv"
OUT_JSON = paths.RESULTS / "multitask_fix.json"
OUT_MD = paths.RESULTS / "multitask_fix.md"


def result_paths(loss_weight: float, trial_tag: str | None = None) -> tuple[Path, Path, Path]:
    """Keep historical defaults; isolate reweighted and single-cell trials."""
    if loss_weight == DEFAULT_LOSS_WEIGHT:
        paths = (OUT_CSV, OUT_JSON, OUT_MD)
        suffix = ""
    else:
        tag = f"{loss_weight:.12g}".replace("-", "m").replace(".", "p").replace("+", "")
        paths = (OUT_CSV, OUT_JSON, OUT_MD)
        suffix = f"_lossw{tag}"
    if trial_tag:
        suffix += f"_{trial_tag}"
    return tuple(p.with_name(f"{p.stem}{suffix}{p.suffix}") for p in paths)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("main", "sweep", "all"), default="all")
    p.add_argument("--smoke", action="store_true",
                   help="1 seed, 2 epochs; proves the wiring, not the result")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument(
        "--loss-weight", type=float, default=DEFAULT_LOSS_WEIGHT,
        help="KIBA affinity loss multiplier relative to Tox21; default preserves prior runs",
    )
    p.add_argument("--mode", choices=multitask.MODES,
                   help="run exactly one experiment arm; pair with --seed")
    p.add_argument("--seed", type=int,
                   help="run exactly one seed; pair with --mode")
    p.add_argument("--soft-lambda", type=float,
                   help="preset soft-sharing lambda; otherwise select by validation only")
    return p.parse_args()


def load_bundle(device: str) -> dict:
    """Graphs, labels, splits and frozen protein embeddings, built once.

    Deliberately the same construction as ``src/20_shared_encoder_ablation.py``
    so configurations A and C remain the reference points for this table. Only
    the GIN encoder is used here: configuration D already shows that a
    pretrained ChemBERTa encoder does not suffer the interference, so the repair
    arms only need to be tested where the problem exists.
    """
    print("Building molecular graphs...")
    t0 = time.time()
    tox_graphs, clean = adata.tox21_graph_dataset()
    pairs, kiba_clean = adata.kiba_pairs()

    cache = protein_embed.cache_path(paths.DATA_PROCESSED)
    matrix, protein_rows, model_name = protein_embed.load_cache(cache)
    protein_emb = torch.from_numpy(matrix).to(device)
    kiba_graphs = adata.kiba_graph_dataset(pairs, kiba_clean, protein_rows)

    print(f"  Tox21 {len(tox_graphs)} graphs, KIBA {len(kiba_graphs)} pairs "
          f"({len(protein_rows)} proteins, {model_name} {matrix.shape[1]}-d) "
          f"in {time.time() - t0:.0f}s")
    return {
        "tox_graphs": tox_graphs,
        "kiba_graphs": kiba_graphs,
        "n_pairs": len(kiba_graphs),
        "protein_emb": protein_emb,
        "protein_dim": matrix.shape[1],
        "pos_weight": adata.positive_weights(clean),
    }


def run_one(mode: str, seed: int, bundle: dict, *, device: str, batch_size: int,
            epochs: int, soft_lambda: float,
            loss_weight: float = DEFAULT_LOSS_WEIGHT,
            evaluate_test: bool = True) -> dict:
    """Train and evaluate one (arm, seed) cell on the committed splits."""
    train.set_seed(seed)

    tox_subsets = adata.tox21_subsets(TOX_SPLIT, seed)
    tox = adata.loaders_for(bundle["tox_graphs"], tox_subsets,
                            batch_size=batch_size, seed=seed)
    aff_subsets = adata.kiba_subsets(AFFINITY_SPLIT, seed, bundle["n_pairs"])
    aff = adata.loaders_for(bundle["kiba_graphs"], aff_subsets,
                            batch_size=batch_size, seed=seed)

    model = multitask.build_model(
        mode,
        lambda: models.GINEncoder(out_dim=256),
        protein_dim=bundle["protein_dim"],
    )
    cfg = multitask.ShareConfig(
        mode=mode, epochs=epochs, patience=PATIENCE, batch_size=batch_size,
        soft_lambda=soft_lambda, loss_weight=loss_weight,
    )
    outcome = multitask.train_shared(
        model,
        tox_loaders=(tox["train"], tox["valid"]),
        affinity_loaders=(aff["train"], aff["valid"]),
        protein_emb=bundle["protein_emb"],
        cfg=cfg,
        device=device,
        pos_weight=bundle["pos_weight"].to(device),
        verbose=False,
    )

    best_record = next(r for r in outcome["history"]
                       if r["epoch"] == outcome["best_epoch"])
    test_tox = (train.evaluate_toxicity(model, tox["test"], device)
                if evaluate_test else {})
    test_aff = (train.evaluate_affinity(model, aff["test"], bundle["protein_emb"], device)
                if evaluate_test else {})

    return {
        "mode": mode,
        "seed": seed,
        "loss_weight": float(cfg.loss_weight),
        "soft_lambda": soft_lambda if mode == "soft" else float("nan"),
        "n_parameters": models.count_parameters(model),
        "epochs_run": outcome["epochs_run"],
        "best_epoch": outcome["best_epoch"],
        "train_seconds": round(outcome["train_seconds"], 1),
        "valid_tox_macro_roc_auc": best_record["valid_macro_roc_auc"],
        "valid_affinity_pearson_r": best_record["valid_pearson"],
        "valid_objective": best_record["objective"],
        "tox_macro_roc_auc": test_tox.get("macro_roc_auc"),
        "tox_macro_pr_auc": test_tox.get("macro_pr_auc"),
        "affinity_pearson_r": test_aff.get("pearson_r"),
        "affinity_rmse": test_aff.get("rmse"),
        "affinity_ci": test_aff.get("ci"),
        "grad_cosine_mean": outcome["grad_cosine_mean"],
        "grad_cosine_std": outcome["grad_cosine_std"],
        "grad_conflict_rate": outcome["grad_conflict_rate"],
        "n_gradient_pairs_measured": outcome["n_gradient_pairs_measured"],
        "n_tox_batches_per_epoch": outcome["n_tox_batches_per_epoch"],
        "n_affinity_batches_per_epoch": outcome["n_affinity_batches_per_epoch"],
        "batch_ratio_affinity_over_tox": round(
            outcome["batch_ratio_affinity_over_tox"], 2),
    }


def experiment_config(args: argparse.Namespace, seeds: tuple[int, ...],
                      epochs: int, chosen_lambda: float,
                      out_paths: tuple[Path, Path, Path]) -> dict:
    """Capture the effective run configuration without loading data or training."""
    cfg = multitask.ShareConfig(
        mode="joint", epochs=epochs, patience=PATIENCE,
        batch_size=args.batch_size, loss_weight=args.loss_weight,
    )
    out_csv, out_json, out_md = out_paths
    return {
        "stage": args.stage,
        "device": args.device,
        "tox_split": TOX_SPLIT,
        "affinity_split": AFFINITY_SPLIT,
        "seeds": list(seeds),
        "epochs": cfg.epochs,
        "patience": cfg.patience,
        "batch_size": cfg.batch_size,
        "loss_weight": float(cfg.loss_weight),
        "optimizer": "AdamW",
        "lr": cfg.lr,
        "encoder_lr": cfg.encoder_lr,
        "weight_decay": cfg.weight_decay,
        "grad_clip": cfg.grad_clip,
        "amp_configured": bool(cfg.amp),
        "amp_enabled": bool(cfg.amp and args.device == "cuda"),
        "validation_objective": "Tox21 macro ROC-AUC + KIBA Pearson r",
        "model": "GINEncoder(out_dim=256)",
        "smoke": bool(args.smoke),
        "selected_mode": args.mode,
        "selected_seed": args.seed,
        "soft_lambda_chosen": chosen_lambda,
        "soft_lambda_grid": list(SOFT_LAMBDAS),
        "result_files": {
            "csv": str(out_csv),
            "json": str(out_json),
            "markdown": str(out_md),
        },
    }


def single_task_reference() -> dict:
    """Configuration A and C from the Phase 3 table, for the penalty column.

    Read from the committed metrics rather than retrained: these are the numbers
    the proposal and the report already quote, and recomputing them here would
    risk publishing two slightly different values for the same quantity.
    """
    m = pd.read_csv(paths.RESULTS / "shared_encoder_metrics.csv")
    tox = m[m["tox_macro_roc_auc"].notna()]
    a = tox[tox["config"] == "A"]["tox_macro_roc_auc"]
    c = tox[(tox["config"] == "C") & (tox["loss_weight"] == 1.0)]["tox_macro_roc_auc"]
    d = tox[(tox["config"] == "D") & (tox["loss_weight"] == 1.0)]["tox_macro_roc_auc"]
    e = tox[tox["config"] == "E"]["tox_macro_roc_auc"]
    return {
        "config_A_tox_only_gin": {"mean": float(a.mean()), "std": float(a.std()),
                                  "n": int(a.size)},
        "config_C_shared_gin": {"mean": float(c.mean()), "std": float(c.std()),
                                "n": int(c.size)},
        "config_D_shared_chemberta": {"mean": float(d.mean()), "std": float(d.std()),
                                      "n": int(d.size)},
        "config_E_tox_only_chemberta": {"mean": float(e.mean()), "std": float(e.std()),
                                        "n": int(e.size)},
        "gin_sharing_penalty": float(a.mean() - c.mean()),
        "chemberta_sharing_penalty": float(e.mean() - d.mean()),
    }


def write_report(df: pd.DataFrame, ref: dict, chosen_lambda: float,
                 output_path: Path = OUT_MD) -> None:
    baseline = ref["config_A_tox_only_gin"]["mean"]
    lines: list[str] = []
    add = lines.append

    add("# Multi-task interference: diagnosis and repairs")
    add("")
    add("Generated by `src/39_multitask_fix.py`. Toxicity is the Tox21 scaffold "
        "split, affinity the KIBA random split - the same committed folds "
        "configurations A-F used.")
    add("")
    weights = (sorted(float(x) for x in df["loss_weight"].dropna().unique())
               if "loss_weight" in df.columns else [DEFAULT_LOSS_WEIGHT])
    add("Affinity loss weight (relative to Tox21): "
        + ", ".join(f"{x:g}" for x in weights) + ".")
    add("")
    add("## 1. What the Phase 3 result actually measured")
    add("")
    add(f"Configuration A (GIN, toxicity only) reaches "
        f"{baseline:.4f} macro ROC-AUC; configuration C (same encoder shared "
        f"with affinity) reaches {ref['config_C_shared_gin']['mean']:.4f}, a "
        f"penalty of {ref['gin_sharing_penalty']:.4f}. The same sharing costs "
        f"ChemBERTa {ref['chemberta_sharing_penalty']:+.4f}, i.e. nothing.")
    add("")
    add("That asymmetry is explained by the trainer rather than by the tasks. "
        "`tox21lib.train.train_model` iterates the two task loaders in sequence, "
        "taking a separate optimiser step per batch, so the two task gradients "
        "never coexist. Affinity runs last and, as the table below records, "
        "supplies far more batches per epoch, so the shared encoder ends every "
        "epoch updated almost entirely by affinity while toxicity is validated "
        "on it. A from-scratch GIN forgets under that treatment; ChemBERTa is "
        "pretrained and runs at a 50x lower encoder learning rate, so it does not.")
    add("")

    ratio = df["batch_ratio_affinity_over_tox"].dropna()
    if len(ratio):
        add(f"Batches per epoch: {int(df['n_tox_batches_per_epoch'].iloc[0])} "
            f"toxicity vs {int(df['n_affinity_batches_per_epoch'].iloc[0])} "
            f"affinity, a ratio of {ratio.iloc[0]:.2f}.")
        add("")

    add("## 2. Arms")
    add("")
    add("| arm | toxicity ROC-AUC | vs single-task | affinity Pearson r | "
        "grad cosine | conflict rate | seeds |")
    add("|---|---|---|---|---|---|---|")
    for mode in multitask.MODES:
        sub = df[df["mode"] == mode]
        if mode == "soft":
            sub = sub[sub["soft_lambda"] == chosen_lambda]
        if sub.empty:
            continue
        tox_mean, tox_std = sub["tox_macro_roc_auc"].mean(), sub["tox_macro_roc_auc"].std()
        aff_mean = sub["affinity_pearson_r"].mean()
        cos = sub["grad_cosine_mean"].mean()
        conflict = sub["grad_conflict_rate"].mean()
        cos_s = "n/a (gradients never coexist)" if pd.isna(cos) else f"{cos:+.4f}"
        con_s = "n/a" if pd.isna(conflict) else f"{conflict:.1%}"
        label = mode if mode != "soft" else f"soft (lambda={chosen_lambda:g})"
        add(f"| {label} | {tox_mean:.4f} ± {tox_std:.4f} | "
            f"{tox_mean - baseline:+.4f} | {aff_mean:.4f} | {cos_s} | {con_s} | "
            f"{len(sub)} |")
    add("")
    add(f"`vs single-task` is against configuration A ({baseline:.4f}). "
        "Negative means sharing still costs toxicity.")
    add("")

    add("## 3. Reading")
    add("")
    cos_all = df["grad_cosine_mean"].dropna()
    if len(cos_all):
        conflict_all = df["grad_conflict_rate"].dropna()
        add(f"Measured over {int(df['n_gradient_pairs_measured'].sum())} gradient "
            f"pairs, the cosine between the two task gradients on the shared "
            f"encoder averages {cos_all.mean():+.4f} and is negative on "
            f"{conflict_all.mean():.1%} of steps.")
        add("")
    add("The conclusions the numbers support, and the ones they do not, are "
        "written up in `ML_REPORT.md`; this file is the generated record.")
    add("")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")


def select_soft_lambda(validation_rows: list[dict]) -> float:
    """Choose lambda by validation objective only; candidate rows have no test metrics."""
    if not validation_rows:
        raise ValueError("soft lambda selection needs validation rows")
    return float(max(validation_rows, key=lambda row: row["valid_objective"])["soft_lambda"])


def validate_args(args: argparse.Namespace) -> None:
    if not np.isfinite(args.loss_weight) or args.loss_weight < 0:
        raise SystemExit("--loss-weight must be a finite, non-negative number")
    if (args.mode is None) != (args.seed is None):
        raise SystemExit("--mode and --seed must be provided together")
    if args.seed is not None and args.seed < 0:
        raise SystemExit("--seed must be non-negative")
    if args.soft_lambda is not None:
        if args.mode != "soft":
            raise SystemExit("--soft-lambda requires --mode soft --seed")
        if not np.isfinite(args.soft_lambda) or args.soft_lambda <= 0:
            raise SystemExit("--soft-lambda must be finite and positive")


def soft_validation_sweep(seed: int, bundle: dict, *, device: str,
                          batch_size: int, epochs: int, loss_weight: float) -> list[dict]:
    """Train lambda candidates on one seed and evaluate validation only."""
    return [run_one("soft", seed, bundle, device=device, batch_size=batch_size,
                    epochs=epochs, soft_lambda=lam, loss_weight=loss_weight,
                    evaluate_test=False)
            for lam in SOFT_LAMBDAS]


def trial_output_tag(args: argparse.Namespace, chosen_lambda: float) -> str | None:
    if args.mode is None:
        return None
    tag = f"trial_{args.mode}_seed{args.seed}"
    if args.mode == "soft":
        lam = f"{chosen_lambda:.12g}".replace("-", "m").replace(".", "p").replace("+", "")
        tag += f"_lambda{lam}"
    return tag


def main() -> int:
    args = parse_args()
    validate_args(args)
    seeds = (0,) if args.smoke else SEEDS
    epochs = 2 if args.smoke else EPOCHS
    if args.mode is not None:
        seeds = (args.seed,)

    bundle = load_bundle(args.device)
    rows: list[dict] = []

    if args.mode is not None:
        mode = args.mode
        if mode == "soft":
            if args.soft_lambda is None:
                candidates = soft_validation_sweep(
                    args.seed, bundle, device=args.device, batch_size=args.batch_size,
                    epochs=epochs, loss_weight=args.loss_weight)
                chosen_lambda = select_soft_lambda(candidates)
                print(f"soft-sharing lambda selected by validation: {chosen_lambda:g}")
            else:
                chosen_lambda = args.soft_lambda
        else:
            chosen_lambda = SOFT_LAMBDAS[1]
        rows.append(run_one(
            mode, args.seed, bundle, device=args.device, batch_size=args.batch_size,
            epochs=epochs, soft_lambda=chosen_lambda if mode == "soft" else 0.0,
            loss_weight=args.loss_weight, evaluate_test=True))
    else:
        if args.soft_lambda is not None:
            raise SystemExit("--soft-lambda requires --mode soft --seed")

        jobs: list[tuple[str, int, float]] = []
        if args.stage in ("sweep", "all") and not args.smoke:
            validation_rows = soft_validation_sweep(
                0, bundle, device=args.device, batch_size=args.batch_size,
                epochs=epochs, loss_weight=args.loss_weight)
            chosen_lambda = select_soft_lambda(validation_rows)
            print(f"soft-sharing lambda selected by validation: {chosen_lambda:g}")
            jobs += [("soft", seed, chosen_lambda) for seed in seeds]
        if args.stage in ("main", "all"):
            for mode in multitask.MODES:
                if mode == "soft":
                    continue
                jobs += [(mode, seed, float("nan")) for seed in seeds]
        if args.smoke:
            chosen_lambda = SOFT_LAMBDAS[1]
            jobs += [("soft", 0, chosen_lambda)]
        elif args.stage == "main":
            chosen_lambda = SOFT_LAMBDAS[1]

        print(f"\n{len(jobs)} runs on {args.device}")
        for i, (mode, seed, lam) in enumerate(jobs, 1):
            tag = f"{mode} seed={seed}" + (f" lambda={lam:g}" if mode == "soft" else "")
            print(f"[{i}/{len(jobs)}] {tag}")
            row = run_one(mode, seed, bundle, device=args.device,
                          batch_size=args.batch_size, epochs=epochs,
                          soft_lambda=lam if mode == "soft" else 0.0,
                          loss_weight=args.loss_weight, evaluate_test=True)
            print(f"      tox {row['tox_macro_roc_auc']:.4f}  "
                  f"affinity {row['affinity_pearson_r']:.4f}  "
                  f"{row['train_seconds']:.0f}s")
            rows.append(row)

    out_paths = result_paths(args.loss_weight, trial_output_tag(args, chosen_lambda))
    out_csv, out_json, out_md = out_paths

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df)} rows)")

    ref = single_task_reference()
    summary = {
        "experiment_config": experiment_config(args, seeds, epochs,
                                                chosen_lambda, out_paths),
        "tox_split": TOX_SPLIT,
        "affinity_split": AFFINITY_SPLIT,
        "seeds": list(seeds),
        "epochs_budget": epochs,
        "soft_lambda_grid": list(SOFT_LAMBDAS),
        "soft_lambda_chosen": chosen_lambda,
        "smoke": bool(args.smoke),
        "phase3_reference": ref,
        "by_mode": {},
    }
    for mode in multitask.MODES:
        sub = df[df["mode"] == mode]
        if mode == "soft":
            sub = sub[sub["soft_lambda"] == chosen_lambda]
        if sub.empty:
            continue
        summary["by_mode"][mode] = {
            "tox_mean": float(sub["tox_macro_roc_auc"].mean()),
            "tox_std": float(sub["tox_macro_roc_auc"].std()),
            "affinity_pearson_mean": float(sub["affinity_pearson_r"].mean()),
            "affinity_pearson_std": float(sub["affinity_pearson_r"].std()),
            "penalty_vs_config_A": float(ref["config_A_tox_only_gin"]["mean"]
                                         - sub["tox_macro_roc_auc"].mean()),
            "grad_cosine_mean": (None if sub["grad_cosine_mean"].isna().all()
                                 else float(sub["grad_cosine_mean"].mean())),
            "grad_conflict_rate": (None if sub["grad_conflict_rate"].isna().all()
                                   else float(sub["grad_conflict_rate"].mean())),
            "n_runs": int(len(sub)),
        }

    # Pairwise Welch tests, computed here and stored, so no consumer has to
    # hardcode a p-value next to a mean it recomputes. Welch rather than
    # Student: the arms have visibly unequal variance (0.019 to 0.032) at
    # three seeds each. Three seeds is few, which is the point of reporting the
    # p-value rather than asserting a difference.
    from scipy import stats

    def arm(mode: str) -> np.ndarray:
        sub = df[df["mode"] == mode]
        if mode == "soft":
            sub = sub[sub["soft_lambda"] == chosen_lambda]
        return sub["tox_macro_roc_auc"].to_numpy(dtype=float)

    comparisons = {}
    for a, b in (("sequential_affinity_last", "sequential_toxicity_last"),
                 ("sequential_affinity_last", "sequential_balanced"),
                 ("sequential_affinity_last", "joint"),
                 ("joint", "pcgrad"), ("joint", "soft"), ("joint", "adapter")):
        xa, xb = arm(a), arm(b)
        if len(xa) < 2 or len(xb) < 2:
            continue
        t, p = stats.ttest_ind(xa, xb, equal_var=False)
        comparisons[f"{b}_minus_{a}"] = {
            "delta_tox": float(xb.mean() - xa.mean()),
            "p_value": float(p),
            "n_a": int(len(xa)), "n_b": int(len(xb)),
        }
    summary["pairwise_tox_tests"] = comparisons

    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")

    write_report(df, ref, chosen_lambda, output_path=out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
