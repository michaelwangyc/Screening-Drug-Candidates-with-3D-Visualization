# Three-complex EGFR structure archive

Frozen add-only archive for base commit `679229c0d686044e33116cbe7cdba506758bef82`. It contains structure evidence only; it does not edit the published ML report or claim a new inference run.

## Inputs and scope

All three are human EGFR (UniProt P00533, TaxID 9606) public co-crystals: 3POZ ligand 03P/A1023, 3W33 W19/A1101, and 8A27 KY9/A1102. Receptor and reference-ligand SHA-256 values are recorded in `three_complex_summary.csv` as CRLF-normalized bytes; the corresponding tracked LF files are in `receptors/benchmark_v2/`. The ligand InChIKeys identify the unique ligand structures. Deduplicate by PDB ID, normalized receptor SHA-256, normalized ligand SHA-256, and canonical InChIKey; these three are distinct on all four keys.

## Paired evaluation

Vina figures are the existing seed-0 known-pocket rows from `results/self_docking.csv`; no Vina run was performed for this archive. The 3POZ seed-0 benchmark row is top1/best-of-9 1.019 Å. That historical row uses `seed=0` as its run index and `vina_seed=1`. A separate Application CPU Vina run (tool seed 1) is 1.012238 Å (118.776 s); these are different runs and must not be conflated. Its cognate ligand defines the search box. DiffDock is blind whole-protein inference without pocket or native ligand coordinates. Use RMSD after symmetry-corrected heavy-atom `CalcRMS` in the original coordinate frame, without alignment; report rank 1 and best-of-available common k, with <=2.0 Å as the success threshold. The available Vina modes are 9, 8, and 9, so common k is 9, 8, and 9 respectively. DiffDock rank 10 is supplemental. Vina energies and DiffDock confidence are not directly comparable.

PoseBusters 0.6.5 validity is the conjunction of non-RMSD checks; RMSD is shown separately. The supplied thresholds are relative VDW distance 0.75 and volume overlap 0.075 (VDW scale 0.8). Across 30 reported DiffDock pose slots, 19 pass and 11 fail. Complex-level denominator is 3 eligible for each method; inference completed 3/3.

## Interpretation

3W33: top1 0.486236 Å, best-of-9 0.455951 Å (rank 2); paired best-of-8 is the same value because rank 2 is within the first eight; PB 10/10.

8A27: reference self-control passes all checks; predicted poses are displaced from the experimental pose and collision-invalid (PB 0/10). Do not infer an alternative true pocket from this result.

3POZ: independently accepted archive has 10 readable unique ranked poses plus a byte-identical rank1 alias deduplicated; DiffDock runtime 65.44360489991959 s from the hash-verified `inference_execution.json`; top1 0.510328 Å; rank 2 is the minimum among ranks 1–9 (best-of-9 0.448776 Å), also the best-of-10; PB 9/10.

## Audit gaps

The coordinator has now verified every member SHA-256 in `poses.zip` (SHA-256 `875b538c3bc3953989decfcfcd4d6c15c2234b12137e135c67d6af344bc6333f`; 20 source SDF members, ranks 1–10 for 3W33 and 8A27), `evidence.zip` (SHA-256 `af903e3a522180542be12840aa82aac52d8022e07134e5d9016f98077a250907`), and `logs.zip` (SHA-256 `2979131843af525a95f87f19ed21021ef355f196628eaa2c786545169bca7388`). The per-pose CSV records the SHA-256 of every original SDF. The 3POZ `inference_execution.json` SHA-256 is `91d0b3a76904aafc6417d80ce4a09a39f834766818be0b7cf2315769e31ffb8e`; it records 65.44360489991959 s wall clock. Exact launch/scoring commands remain in the verified logs archive; this patch does not duplicate those log contents.

## Files

- `three_complex_summary.csv`: one row per complex, including the Vina seed-0 comparison and DiffDock summary.
- `diffdock_per_pose.csv`: 30 per-rank records, each with a verified raw pose hash.
- `evidence_manifest.json`: scope, hashes, controls, methods, denominators, limitations.

## Next human-EGFR batch preflight (not run)

The formal remaining batch is the 17 records not already represented by 3POZ, 3W33, and 8A27: `4I22, 5CAS, 5CAU, 5HG5, 5HG8, 5UG8, 5UG9, 5UGC, 5XDK, 6JRX, 6LUB, 6LUD, 7ZYN, 8A2D, 8F1X, 8SC7, 9BY4`. The 17-row review sheet records ligand instance, InChIKey, receptor/ligand LF SHA-256, and existing Vina seed-0 mode count/RMSDs; it is a separate handoff attachment and is not part of the four-file project patch. Local preflight found all 17 receptor, ligand, metadata and Vina seed-0 records; all 17 IDs, receptor hashes, ligand hashes, and exact InChIKeys are unique. RCSB entry pages map their protein to human EGFR/P00533; these include mutant constructs, so outcomes should be stratified by mutation/state and related ligand series rather than described as 17 independent chemotypes. No new inference is launched in this plan.

For a later DiffDock run, freeze `N_eligible=17` before start and keep one outcome per entry: `preparation_failed`, `runtime_failed`, `no_pose`, `unreadable_pose`, or `scored`. No failure may be dropped. Existing Vina seed-0 coverage is 17/17; paired RMSD success counts remain over denominator 17, with the paired-readable numerator shown separately. PoseBusters uses its own generated-pose attempted/evaluable/unevaluable/valid denominator.
