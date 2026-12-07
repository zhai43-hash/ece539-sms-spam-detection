"""Prepare (or run) an isolated reproduction without changing existing results.

Default: copy the necessary code, restore the checksum-locked pilot data/reference,
reuse the pinned encoder if available, and write an exact execution plan.
`--run` additionally executes the final train/development/freeze/test pipeline.
This helper never installs packages or modifies an existing Python environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def command_text(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def checked_destination(path: Path) -> Path:
    destination = path.expanduser().resolve()
    source = ROOT.resolve()
    if destination == source or source.is_relative_to(destination):
        raise ValueError("Destination must not be this project or an ancestor of it.")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Destination must be NEW or completely EMPTY; existing outputs are never overwritten.")
    return destination


def copy_inputs(destination: Path) -> dict[str, str]:
    names = ["pilot_artifacts.zip", "restore_pilot.py", "train_cnn.py", "demo.py", "reproduce_final.py"]
    files = [ROOT / name for name in names]
    files += sorted(ROOT.glob("requirements*.txt"))
    files += sorted((ROOT / "src").glob("*.py"))
    files += sorted((ROOT / "tests").glob("*.py"))
    if (ROOT / "web").exists():
        files += [path for path in sorted((ROOT / "web").rglob("*")) if path.is_file()]
    hashes = {}
    for source in files:
        if not source.is_file():
            raise FileNotFoundError(f"Required project input is missing: {source}")
        name = source.relative_to(ROOT)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[name.as_posix()] = sha256(target)
    notebook = ROOT / "final_notebook.ipynb"
    if notebook.exists():
        # A reproduction must not display the original run's results as its own.
        content = json.loads(notebook.read_text(encoding="utf-8"))
        for cell in content["cells"]:
            if cell["cell_type"] == "code":
                cell["outputs"], cell["execution_count"] = [], None
        target = destination / notebook.name
        write_json(target, content)
        hashes[notebook.name] = sha256(target)
    return hashes


def copy_encoder(destination: Path) -> dict:
    source = ROOT / "models/retrieval_encoder"
    manifest_path = source / "encoder_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != ENCODER_ID or manifest.get("revision") != ENCODER_REVISION:
        raise ValueError("Local encoder does not match the recorded immutable model revision.")
    if not manifest.get("frozen") or manifest.get("embedding_dimension") != 384:
        raise ValueError("Local encoder does not match the frozen 384-D protocol.")
    target_root = destination / "models/retrieval_encoder"
    for name, expected in manifest["files_sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe model manifest path.")
        original = (source / relative).resolve()
        if not original.is_relative_to(source.resolve()) or sha256(original) != expected:
            raise ValueError(f"Encoder input checksum mismatch: {name}")
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        if sha256(target) != expected:
            raise RuntimeError(f"Copied encoder checksum mismatch: {name}")
    shutil.copy2(manifest_path, target_root / "encoder_manifest.json")
    return {"mode": "copied_verified_assets", "model_id": ENCODER_ID, "revision": ENCODER_REVISION,
            "manifest_sha256": sha256(manifest_path), "files": len(manifest["files_sha256"])}


def planned_commands(python: str, download_encoder: bool) -> list[dict]:
    commands = []
    if download_encoder:
        commands.append({"name": "download_pinned_encoder",
                         "argv": [python, "-m", "src.retrieval", "download-model", "--revision", ENCODER_REVISION]})
    commands.extend([
        {"name": "classifier_train_dev", "argv": [python, "-m", "src.train_final", "train", "--seeds", "539", "540", "541"]},
        {"name": "training_only_retrieval_index", "argv": [python, "-m", "src.retrieval", "build"]},
        {"name": "retrieval_development_diagnostics", "argv": [python, "-m", "src.evaluate_retrieval"]},
        {"name": "freeze_system_and_logistic_reference", "argv": [python, "-m", "src.finalize_system", "freeze"]},
        {"name": "classifier_heldout", "argv": [python, "-m", "src.train_final", "evaluate-test", "--selection", "artifacts/final/classification/frozen_selection.json"]},
        {"name": "logistic_reference_heldout", "argv": [python, "-m", "src.finalize_system", "evaluate-reference"]},
        {"name": "retrieval_heldout_diagnostics", "argv": [python, "-m", "src.evaluate_retrieval", "--partition", "test", "--freeze-manifest", "artifacts/final/frozen_system.json", "--output-dir", "artifacts/final/retrieval_test"]},
        {"name": "verify_frozen_system", "argv": [python, "-m", "src.finalize_system", "verify"]},
    ])
    return commands


def run_logged(command: list[str], destination: Path, log_path: Path) -> None:
    print(command_text(command), flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=destination, stdout=handle, stderr=subprocess.STDOUT,
                                text=True, check=False, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); inspect {log_path}")


def prepare(destination: Path, python: str, encoder_mode: str, run: bool) -> dict:
    destination = checked_destination(destination)
    # Preserve a venv's executable path even when it is a symlink on Unix.
    executable = Path(python).expanduser().absolute()
    if not executable.is_file():
        raise FileNotFoundError(f"Python executable does not exist: {executable}")
    if not re.fullmatch(r"[a-f0-9]{40}", ENCODER_REVISION):
        raise ValueError("Encoder revision must be an immutable commit, never 'main'.")
    destination.mkdir(parents=True, exist_ok=True)
    hashes = copy_inputs(destination)
    log_dir = destination / "reproduction_logs"
    log_dir.mkdir()
    # The archive restores audited partitions and the immutable pilot baseline;
    # reproducing final experiments does NOT overwrite or retrain the old pilot.
    run_logged([str(executable), "restore_pilot.py"], destination, log_dir / "00_restore_pilot.log")
    local_encoder = ROOT / "models/retrieval_encoder/encoder_manifest.json"
    reuse = encoder_mode == "copy" or (encoder_mode == "auto" and local_encoder.exists())
    encoder = copy_encoder(destination) if reuse else {
        "mode": "download_exact_revision_when_run", "model_id": ENCODER_ID, "revision": ENCODER_REVISION}
    commands = planned_commands(str(executable), download_encoder=not reuse)
    manifest = {
        "format": "g22_isolated_reproduction_v1", "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prepared", "source_project": str(ROOT), "destination": str(destination),
        "python": str(executable), "copied_input_sha256": hashes, "encoder": encoder,
        "baseline_policy": "Restore the same archived TF-IDF logistic weights and pilot predictions; do not retrain the November reference.",
        "data_policy": "Restore and verify the archived deduplicated, stratified split; never create a new split.",
        "environment_policy": "No package installs or existing-environment changes. Use a compatible isolated environment with requirements-final.txt.",
        "commands": commands, "completed_commands": [],
        "artifact_policy": "All fresh results are generated only in this newly prepared destination; source results are unchanged.",
    }
    manifest_path = destination / "reproduction_manifest.json"
    write_json(manifest_path, manifest)
    plan_lines = ["# Isolated final-project reproduction", "", f"Working directory: `{destination}`", "",
                  "The archived pilot data and logistic reference are already restored. No final training or test evaluation has run during preparation.", "",
                  "Use the Python executable shown below with requirements-final.txt already installed in a separate environment. The helper never installs packages.", "",
                  "Run these commands **once, in this order**, from this directory. Do not rerun freeze/test commands into existing output folders.", "", "```text"]
    plan_lines += [command_text(entry["argv"]) for entry in commands]
    plan_lines += ["```", "", "The notebook only reads completed artifacts. Its original outputs were cleared when copied.", "",
                   "Reproduction means the same protocol/data/model revision. Timing varies by machine; exact floating-point results can vary with libraries and hardware.", ""]
    (destination / "REPRODUCTION_PLAN.md").write_text("\n".join(plan_lines), encoding="utf-8")
    if run:
        try:
            run_logged([str(executable), "-c", "import torch, sklearn, numpy, pandas, matplotlib, transformers, huggingface_hub, safetensors"],
                       destination, log_dir / "00_dependency_check.log")
            manifest["status"] = "running"
            write_json(manifest_path, manifest)
            for i, entry in enumerate(commands, 1):
                run_logged(entry["argv"], destination, log_dir / f"{i:02d}_{entry['name']}.log")
                manifest["completed_commands"].append(entry["name"])
                write_json(manifest_path, manifest)
            manifest["status"] = "completed"
            manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        except Exception as error:
            manifest["status"] = "failed"
            manifest["error"] = str(error)
            raise
        finally:
            write_json(manifest_path, manifest)
    print(json.dumps({"status": manifest["status"], "destination": str(destination),
                      "plan": str(destination / "REPRODUCTION_PLAN.md"), "encoder": encoder}, indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True, help="New directory, or an existing completely empty directory")
    parser.add_argument("--python", default=sys.executable, help="Existing compatible interpreter; no packages are installed")
    parser.add_argument("--encoder", choices=("auto", "copy", "download"), default="auto",
                        help="auto reuses verified local assets if available; download pins the exact recorded revision")
    parser.add_argument("--run", action="store_true", help="After preparation, run the complete protocol once inside the destination")
    args = parser.parse_args()
    prepare(args.destination, args.python, args.encoder, args.run)


if __name__ == "__main__":
    main()
