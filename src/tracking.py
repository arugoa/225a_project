"""Thin wrapper over the experiment tracker (Weights & Biases / CoreWeave Forge) so no
other module imports it directly.

API: init(cfg, name, out_dir), log(dict, step=None), log_figure(name, path), finish().
If wandb is missing, disabled, or fails to start, everything falls back to printing and
appending to <out_dir>/log.jsonl, so runs never depend on the tracker.
"""
import json
from pathlib import Path

_run = None
_jsonl = None


def init(cfg, name, out_dir, enabled=True):
    global _run, _jsonl
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _jsonl = out_dir / "log.jsonl"
    _run = None
    tcfg = cfg.get("tracker", {})
    if enabled and tcfg.get("enabled", True):
        try:
            import wandb

            _run = wandb.init(project=tcfg.get("project", "patch-bayes"), name=name, config=cfg)
        except Exception as e:  # missing package, no login, offline...
            print(f"[tracking] wandb unavailable ({type(e).__name__}); logging locally only")


def log(metrics, step=None):
    flat = {k: (float(v) if hasattr(v, "item") else v) for k, v in metrics.items()}
    print("[log]", {k: round(v, 4) if isinstance(v, float) else v for k, v in flat.items()})
    if _jsonl is not None:
        with open(_jsonl, "a") as f:
            f.write(json.dumps({"step": step, **flat}) + "\n")
    if _run is not None:
        _run.log(flat, step=step)


def log_figure(name, path):
    if _run is not None:
        import wandb

        _run.log({name: wandb.Image(str(path))})


def finish():
    global _run
    if _run is not None:
        _run.finish()
        _run = None
