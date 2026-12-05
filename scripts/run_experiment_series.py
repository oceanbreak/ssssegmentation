import argparse
import csv
import fcntl
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = [
    ("baseline", "Baseline", "intensity", False, False),
    ("baseline_scheduler", "Baseline + Scheduler", "intensity", True, False),
    ("baseline_scheduler_augment", "Baseline + Scheduler + Augmentation", "intensity", True, True),
    ("slant_scheduler_augment", "Slant + Scheduler + Augmentation", "slant", True, True),
    ("ground_scheduler_augment", "Ground + Scheduler + Augmentation", "ground", True, True),
    ("both_scheduler_augment", "Both + Scheduler + Augmentation", "both", True, True),
]
REQUIRED_FILES = (
    "run_config.json", "history.csv", "loss.png", "metrics.png", "best_loss.pt",
    "best_dice.pt", "last.pt", "best_metrics.json", "prediction.png",
)
HISTORY_COLUMNS = ("epoch", "train_loss", "val_loss", "macro_dice", "macro_iou", "lr")


def save_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_run(path, expected):
    for filename in REQUIRED_FILES:
        file = path / filename
        if not file.is_file() or file.stat().st_size == 0:
            raise ValueError(f"{path}: missing or empty required output {filename}.")
    config = read_json(path / "run_config.json")
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{path}: run_config.json differs for {key}.")

    with (path / "history.csv").open(newline="", encoding="utf-8") as file:
        history = [{key: float(row[key]) for key in HISTORY_COLUMNS} for row in csv.DictReader(file)]
    if [row["epoch"] for row in history] != list(range(1, expected["epochs"] + 1)):
        raise ValueError(f"{path}: incomplete or unordered history.csv.")
    if not all(math.isfinite(value) for row in history for value in row.values()):
        raise ValueError(f"{path}: non-finite value in history.csv.")

    metrics = read_json(path / "best_metrics.json")
    best_dice = max(history, key=lambda row: row["macro_dice"])
    best_loss = min(history, key=lambda row: row["val_loss"])
    if (
        metrics["best_dice_epoch"] != best_dice["epoch"] or metrics["best_loss_epoch"] != best_loss["epoch"]
        or metrics["macro_dice"] != best_dice["macro_dice"] or metrics["macro_iou"] != best_dice["macro_iou"]
        or set(metrics["per_class"]) != {"1", "2", "3", "4"}
    ):
        raise ValueError(f"{path}: best_metrics.json does not match the recorded history.")
    for scores in metrics["per_class"].values():
        for key in ("dice", "iou"):
            value = scores[key]
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{path}: invalid class metric {key}.")
    return config, history, metrics


def train_command(settings, expected, output):
    command = [sys.executable, "-u", str(ROOT / "scripts/train_geometry.py")]
    for key in ("config", "split", "geometry_mode", "epochs", "seed", "device", "brightness_max_delta",
                "batch_size", "lr", "base_channels"):
        command.extend((f"--{key.replace('_', '-')}", str(expected[key])))
    command.extend(("--output", str(output)))
    for key in ("scheduler", "augment"):
        if expected[key]:
            command.append(f"--{key}")
    if settings["check_only"]:
        command.append("--check-only")
    return command


def run_series(root, settings, resume, lock_fd):
    path = root / "manifest.json"
    common = {key: value for key, value in settings.items() if key not in ("check_only", "config_sha256")}
    manifest = {
        "settings": settings,
        "experiments": [
            {
                "name": name, "title": title,
                "parameters": common | {"geometry_mode": mode, "scheduler": scheduler, "augment": augment},
                "status": "pending", "attempts": [],
            }
            for name, title, mode, scheduler, augment in EXPERIMENTS
        ],
    }
    if resume:
        saved = read_json(path)
        keys = ("name", "title", "parameters")
        if saved["settings"] != settings or (
            [{key: entry[key] for key in keys} for entry in saved["experiments"]]
            != [{key: entry[key] for key in keys} for entry in manifest["experiments"]]
        ):
            raise ValueError("Series settings differ from manifest.json. Use a new --output directory.")
        manifest = saved
    else:
        save_manifest(path, manifest)

    results = []
    for entry in manifest["experiments"]:
        name, expected = entry["name"], entry["parameters"]
        if entry["status"] == "completed":
            try:
                output = root / entry["attempts"][-1]["path"]
                result = verified_run(output, expected)
            except (OSError, ValueError, KeyError) as error:
                entry["attempts"][-1]["status"] = "invalid"
                print(f"{name}: prior attempt failed verification ({error}). Starting a new attempt.")
            else:
                print(f"{name}: verified; skipping completed attempt.")
                results.append((entry, output, *result))
                continue

        if entry["status"] == "running":
            entry["attempts"][-1]["status"] = "interrupted"
        attempt_root = root / name
        attempt_root.mkdir(exist_ok=True)
        attempt = Path(mkdtemp(prefix="attempt_", dir=attempt_root))
        output = attempt / "run"
        log = attempt / "train.log"
        entry["attempts"].append({"path": str(output.relative_to(root)), "log": str(log.relative_to(root))})
        entry["status"] = entry["attempts"][-1]["status"] = "running"
        save_manifest(path, manifest)
        print(f"{name}: started. Log: {log}", flush=True)
        try:
            with log.open("x", encoding="utf-8") as file:
                subprocess.run(train_command(settings, expected, output), cwd=ROOT, stdout=file,
                               stderr=subprocess.STDOUT, pass_fds=(lock_fd,), check=True)
            result = None if settings["check_only"] else verified_run(output, expected)
        except (KeyboardInterrupt, OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            entry["status"] = entry["attempts"][-1]["status"] = status
            save_manifest(path, manifest)
            raise RuntimeError(f"{name}: {status}. See {log}. {error}") from error

        status = "checked" if settings["check_only"] else "completed"
        entry["status"] = entry["attempts"][-1]["status"] = status
        save_manifest(path, manifest)
        print(f"{name}: {status}.", flush=True)
        if result is not None:
            results.append((entry, output, *result))
    return manifest, results


def main():
    parser = argparse.ArgumentParser(description="Run the six soil-segmentation experiments sequentially.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=ROOT / "configs/split_v1.json")
    parser.add_argument("--output", type=Path, help="Series directory (required for resuming).")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--brightness-max-delta", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume-series", action="store_true")
    args = parser.parse_args()
    if args.resume_series and args.output is None:
        parser.error("--resume-series requires --output.")
    if args.epochs < 1 or not 0 <= args.seed < 2**32 or not 0 <= args.brightness_max_delta <= 255:
        parser.error("Expected positive --epochs, a uint32 --seed and --brightness-max-delta in [0, 255].")
    try:
        config, split = args.config.resolve(), args.split.resolve()
        settings = {
            "config": str(config), "split": str(split),
            "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
            "epochs": args.epochs, "seed": args.seed, "device": args.device,
            "brightness_max_delta": args.brightness_max_delta, "check_only": args.check_only,
            "batch_size": 1, "lr": 0.0002, "base_channels": 16, "num_classes": 4, "ignore_index": -100,
            "eta_min": 0.00002,
        }
        if args.output is None:
            parent = ROOT / "outputs/experiment_series"
            parent.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix=f"series_{datetime.now():%Y%m%d_%H%M%S}_", dir=parent))
        else:
            root = args.output.resolve()
            if not args.resume_series:
                root.mkdir(parents=True, exist_ok=False)
        print(f"Series directory: {root}", flush=True)
        with (root / ".series.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest, results = run_series(root, settings, args.resume_series, lock.fileno())
            if not args.check_only:
                if __package__:
                    from .experiment_series_summary import summarize
                else:
                    from experiment_series_summary import summarize
                manifest["summary"] = summarize(root, manifest, results, settings)
                save_manifest(root / "manifest.json", manifest)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
