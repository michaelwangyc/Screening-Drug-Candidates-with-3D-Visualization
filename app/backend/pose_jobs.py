"""Bounded, local EGFR DiffDock jobs for the screening application."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from rdkit import Chem

router = APIRouter(prefix="/api/pose-jobs")
RECEPTOR = Path(__file__).resolve().parents[2] / "receptors/benchmark_v2/3POZ_receptor.pdb"
IMAGE = "rbgcsail/diffdock@sha256:1b7bb3adb332fdc9648a0ec53dec2f790cfbb816d7478d2bd93f1cdea3b269f0"
POOL = ThreadPoolExecutor(max_workers=1)
LOCK = Lock()
JOBS: dict[str, dict] = {}


class PoseRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=512)
    target_id: str


def _run(job_id: str, smiles: str) -> None:
    import logging

    try:
        pose, sdf = _dock(smiles)
        with LOCK:
            JOBS[job_id].update(status="done", pose={
                **pose,
                "receptor": "/api/predicted-pose/3POZ/receptor",
                "ligand": f"/api/pose-jobs/{job_id}/ligand",
            }, sdf=sdf)
    except Exception as exc:
        logging.getLogger(__name__).exception("Docking job %s failed", job_id)
        detail = "Docking timed out." if isinstance(exc, subprocess.TimeoutExpired) else (
            "Docking or PoseBusters validation failed. See the local server log.")
        with LOCK:
            JOBS[job_id].update(status="failed", error=detail)


def _dock(smiles: str) -> tuple[dict, bytes]:
    from posebusters import PoseBusters

    docker = os.environ["SCREENING_DOCKER"]
    with tempfile.TemporaryDirectory(prefix="egfr-dock-") as tmp:
        work = Path(tmp)
        batch, out, inputs = work / "batch", work / "out", work / "inputs"
        for directory in (batch, out, inputs):
            directory.mkdir()
        shutil.copyfile(RECEPTOR, inputs / RECEPTOR.name)
        with (batch / "complexes.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["complex_name", "protein_path", "ligand_description", "protein_sequence"])
            writer.writerow(["candidate", "/inputs/3POZ_receptor.pdb", smiles, ""])
        name = f"cs6140-{uuid4().hex}"
        argv = [docker, "run", "--rm", "--pull", "never", "--name", name, "--gpus", "all",
                "--mount", f"type=bind,src={inputs},dst=/inputs,readonly",
                "--mount", f"type=bind,src={batch},dst=/batch,readonly",
                "--mount", f"type=bind,src={out},dst=/out",
                "--mount", "type=volume,src=cs6140_diffdock_workdir,dst=/home/appuser/DiffDock/workdir,readonly",
                "--mount", "type=volume,src=cs6140_diffdock_torch_cache,dst=/home/appuser/.cache/torch,readonly",
                IMAGE, "micromamba", "run", "-n", "diffdock", "python", "-m", "inference",
                "--config", "/home/appuser/DiffDock/default_inference_args.yaml",
                "--protein_ligand_csv", "/batch/complexes.csv", "--out_dir", "/out",
                "--samples_per_complex", "10", "--batch_size", "10"]
        try:
            subprocess.run(argv, check=True, timeout=900)
        except subprocess.TimeoutExpired:
            subprocess.run([docker, "rm", "-f", name], check=False, timeout=30,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raise

        top = out / "candidate" / "rank1.sdf"
        predicted = Chem.MolFromMolFile(str(top)) if top.is_file() else None
        if predicted is None or Chem.MolToInchiKey(predicted) != Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)):
            raise ValueError("Rank-1 SDF missing, unreadable, or wrong compound")
        report = PoseBusters(config="dock").bust(
            mol_pred=str(top), mol_cond=str(RECEPTOR), full_report=False)
        if len(report) != 1 or report.empty or report.isna().any().any():
            raise ValueError("Missing PoseBusters check results")
        checks = report.iloc[0]
        if not all(str(value) in ("True", "False") for value in checks):
            raise ValueError("Unexpected PoseBusters check results")
        passed = sum(bool(value) for value in checks)
        return {
            "pdb_id": "3POZ", "method": "DiffDock", "rank": 1,
            "posebusters_valid": passed == len(checks),
            "posebusters_checks_passed": passed, "posebusters_checks_total": len(checks),
            "source": "job",
        }, top.read_bytes()


@router.get("/availability")
def availability() -> dict:
    return {"enabled": bool(os.environ.get("SCREENING_DOCKER"))}


@router.post("", status_code=202)
def submit(request: PoseRequest) -> dict:
    if request.target_id != "P00533":
        raise HTTPException(422, "New docking jobs are available for human EGFR (P00533).")
    if not availability()["enabled"]:
        raise HTTPException(503, "This server is not configured to run docking.")
    molecule = Chem.MolFromSmiles(request.smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1 or molecule.GetNumHeavyAtoms() > 100:
        raise HTTPException(422, "Provide one valid molecule with at most 100 heavy atoms.")
    smiles = Chem.MolToSmiles(molecule)
    with LOCK:
        if any(job["status"] == "running" for job in JOBS.values()):
            raise HTTPException(409, "The docking worker is busy. Try again when the active job ends.")
        if len(JOBS) >= 32:
            JOBS.pop(next(iter(JOBS)))
        job_id = uuid4().hex
        JOBS[job_id] = {"job_id": job_id, "status": "running"}
    POOL.submit(_run, job_id, smiles)
    return {"job_id": job_id, "status": "running"}


@router.get("/{job_id}")
def status(job_id: str) -> dict:
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "Docking job not found.")
        return {key: value for key, value in job.items() if key != "sdf"}


@router.get("/{job_id}/ligand")
def ligand(job_id: str) -> Response:
    with LOCK:
        sdf = JOBS.get(job_id, {}).get("sdf")
    if sdf is None:
        raise HTTPException(404, "Predicted pose is unavailable.")
    return Response(content=sdf, media_type="chemical/x-mdl-sdfile")
