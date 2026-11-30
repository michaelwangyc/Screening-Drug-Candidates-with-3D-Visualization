/**
 * Detail panel: 2D depiction with atom attribution, and the 3D pocket view.
 *
 * The nearest training neighbour is shown next to the prediction on purpose, so
 * a user can judge the extrapolation distance themselves rather than taking the
 * in-domain flag on faith.
 */

import { useEffect, useRef, useState } from "react";
import { createViewer } from "3dmol";
import {
  getMolecule,
  getPredictedPose,
  getStructures,
  structureUrl,
  type MoleculeDetail as Detail,
  type ScreenRow,
  type PredictedPose,
} from "./api";

interface Props {
  row: ScreenRow | null;
  endpoints: string[];
  threshold: number;
  targetId: string | null;
}

export function MoleculeDetail({ row, endpoints, threshold, targetId }: Props) {
  const [detail, setDetail] = useState<Detail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!row || row.error) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setDetail(null);
    setBusy(true);
    setError(null);
    getMolecule(row.smiles, threshold)
      .then((d) => {
        if (!cancelled) setDetail(d);
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message);
      })
      .finally(() => {
        if (!cancelled) setBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [row, threshold]);

  if (!row) {
    return (
      <aside className="detail detail-empty">
        Select a row to see its structure, per-atom attribution and distance to
        the training set.
      </aside>
    );
  }

  const applicability = row.applicability_toxicity;

  return (
    <aside className="detail">
      <h2>Molecule detail</h2>
      <code className="smiles">{row.smiles}</code>

      {busy && <p className="muted">rendering…</p>}
      {error && <p className="error">{error}</p>}

      {detail && (
        <>
          <div
            className="depiction"
            // The SVG comes from our own RDKit call on localhost, not from user
            // input, and RDKit emits markup rather than a parsable structure.
            dangerouslySetInnerHTML={{ __html: detail.svg }}
          />

          <h3>Distance to the training set</h3>
          <p className={applicability.in_domain ? "ok" : "warn"}>
            Nearest training molecule: Tanimoto{" "}
            <strong>
              {applicability.nn_tanimoto === null
                ? "n/a"
                : applicability.nn_tanimoto.toFixed(3)}
            </strong>{" "}
            over {detail.nearest_training_neighbour.reference_size} molecules in
            the {detail.nearest_training_neighbour.reference_split} training
            fold.
          </p>
          <p className="muted small">{applicability.advice}</p>

          <h3>Atom attribution</h3>
          {"error" in detail.attribution ? (
            <p className="error small">{detail.attribution.error}</p>
          ) : (
            <AttributionTable
              perAtom={detail.attribution.max_per_atom}
              method={detail.attribution.method}
              alerts={detail.structural_alerts}
            />
          )}

          <h3>Toxicity endpoints</h3>
          <EndpointTable row={row} endpoints={endpoints} />

          <PocketView key={JSON.stringify([row.smiles, targetId])} smiles={row.smiles} targetId={targetId} />
        </>
      )}
    </aside>
  );
}

function AttributionTable({
  perAtom,
  method,
  alerts,
}: {
  perAtom: number[];
  method: string;
  alerts: Record<string, number[]>;
}) {
  const ranked = perAtom
    .map((value, atom) => ({ atom, value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 5);
  const alertAtoms = new Set(Object.values(alerts).flat());
  const max = Math.max(...perAtom.map(Math.abs), 1e-9);

  return (
    <>
      <table className="mini">
        <thead>
          <tr>
            <th>atom</th>
            <th>largest drop</th>
            <th />
            <th>alert</th>
          </tr>
        </thead>
        <tbody>
          {ranked.map(({ atom, value }) => (
            <tr key={atom}>
              <td>{atom}</td>
              <td className="num">{value.toFixed(4)}</td>
              <td>
                <span
                  className="bar"
                  style={{ width: `${(Math.abs(value) / max) * 60}px` }}
                />
              </td>
              <td>{alertAtoms.has(atom) ? "yes" : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">{method}</p>
      {Object.keys(alerts).length > 0 && (
        <p className="muted small">
          Structural alerts matched: {Object.keys(alerts).join(", ")}
        </p>
      )}
      <p className="muted small">
        Single-atom masking understates groups: removing one atom of a
        three-atom epoxide leaves a near-identical environment. Treat these as a
        hint, not an explanation.
      </p>
    </>
  );
}

function EndpointTable({ row, endpoints }: { row: ScreenRow; endpoints: string[] }) {
  return (
    <table className="mini">
      <thead>
        <tr>
          <th>endpoint</th>
          <th>calibrated</th>
          <th>raw</th>
        </tr>
      </thead>
      <tbody>
        {endpoints.map((endpoint) => {
          const calibrated = row.toxicity_calibrated[endpoint];
          const raw = row.toxicity_raw[endpoint];
          return (
            <tr key={endpoint}>
              <td>{endpoint}</td>
              <td className="num">
                {calibrated === null || calibrated === undefined
                  ? "—"
                  : calibrated.toFixed(3)}
              </td>
              <td className="num muted">
                {raw === null || raw === undefined ? "—" : raw.toFixed(3)}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** 3Dmol.js viewer for exact archived predictions and reference co-crystals. */
function PocketView({ smiles, targetId }: { smiles: string; targetId: string | null }) {
  const [prediction, setPrediction] = useState<PredictedPose | null>(null);
  const [predictionStatus, setPredictionStatus] = useState(targetId ? "Checking archived predictions…" : "Select a target to look up predicted poses.");

  const host = useRef<HTMLDivElement>(null);
  const [structures, setStructures] = useState<{ pdb_id: string; receptor: string; ligand: string }[]>(
    [],
  );
  const [chosen, setChosen] = useState<string>("");
  const [note, setNote] = useState<string>("");

  useEffect(() => {
    if (!targetId) return;
    let cancelled = false;
    getPredictedPose(smiles, targetId)
      .then(({ pose }) => {
        if (cancelled) return;
        setPrediction(pose);
        setPredictionStatus(pose ? "" : "No archived predicted pose for this molecule and target.");
      })
      .catch((error: Error) => {
        if (!cancelled) setPredictionStatus(`Prediction lookup failed: ${error.message}`);
      });
    return () => { cancelled = true; };
  }, [smiles, targetId]);

  useEffect(() => {
    getStructures()
      .then((r) => {
        setStructures(r.structures);
        if (r.structures.length > 0) setChosen(r.structures[0].pdb_id);
        if (r.structures.length === 0) setNote("no prepared receptors found");
      })
      .catch((e: Error) => setNote(e.message));
  }, []);

  useEffect(() => {
    if (!host.current) return;
    const entry = prediction ?? structures.find((s) => s.pdb_id === chosen);
    if (!entry) return;
    let viewer: { clear: () => void } | null = null;
    let cancelled = false;

    (async () => {
      const [receptor, ligand] = await Promise.all([
        fetch(structureUrl(entry.receptor)).then(readStructure),
        fetch(structureUrl(entry.ligand)).then(readStructure),
      ]);
      if (cancelled || !host.current) return;
      host.current.innerHTML = "";
      const v = createViewer(host.current, { backgroundColor: "white" });
      viewer = v;
      v.addModel(receptor, "pdb");
      v.setStyle({}, { cartoon: { color: "spectrum" } });
      v.addModel(ligand, "sdf");
      v.setStyle({ model: 1 }, { stick: { radius: 0.18, colorscheme: "greenCarbon" } });
      v.zoomTo({ model: 1 });
      v.render();
    })().catch((e: Error) => setNote(e.message));

    return () => {
      cancelled = true;
      viewer?.clear();
    };
  }, [chosen, prediction, structures]);

  return (
    <>
      <h3>{prediction ? "Predicted binding pose" : "Binding site (reference co-crystal)"}</h3>
      {predictionStatus && <p aria-live="polite">{predictionStatus}</p>}
      {prediction && (
        <p>{prediction.method} · rank {prediction.rank} · {prediction.pdb_id} · PoseBusters {prediction.posebusters_valid ? "passed" : "failed"} ({prediction.posebusters_checks_passed}/{prediction.posebusters_checks_total} non-RMSD checks)</p>
      )}
      {!prediction && structures.length > 0 && (
        <select value={chosen} onChange={(e) => setChosen(e.target.value)}>
          {structures.map((s) => (
            <option key={s.pdb_id} value={s.pdb_id}>
              {s.pdb_id}
            </option>
          ))}
        </select>
      )}
      <div ref={host} className="viewer3d" />
      {note && <p className="muted small">{note}</p>}
      <p className="muted small">
        {prediction
          ? "Archived offline prediction for this exact molecule and target. The receptor is experimental."
          : "Receptor plus its own experimental crystal ligand. This reference is separate from candidate predictions."}
      </p>
    </>
  );
}


function readStructure(response: Response): Promise<string> {
  if (!response.ok) throw new Error(`Could not load structure (${response.status}).`);
  return response.text();
}
