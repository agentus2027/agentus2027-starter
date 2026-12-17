"""Submission entry point: ``route``, ``execute`` and ``run``.

    python -m baseline.agent run     --input data/val_inputs --output runs/val
    python -m baseline.agent route   --input /input --output /output
    python -m baseline.agent execute --input /input --output /output \
        [--routing PATH] [--reports-name NAME] [--artifacts-dir artifacts/SUB] [--models runs/tools]

* ``route`` reads ``<input>/requests.jsonl`` (instruction + input) and writes ``routing.jsonl``.
* ``execute`` reads the requests WITHOUT their instruction plus the tool calls of ``--routing``
  (default ``<output>/routing.jsonl``) and writes ``reports.jsonl`` and the masks under ``artifacts/``.
* ``run`` = ``route`` then ``execute``.
* ``--models DIR`` (``execute`` / ``run``): use the trained task tools in ``DIR/<task_id>/best.pt``
  (``tools/train.py``); tasks without a checkpoint keep the stubs. Default: ``$AGENT_MODELS`` if set
  (so an image can enable its trained tools for every command the organisers run).

Both JSONL files get exactly one line per request, in request order, flushed one at a time. On
SIGTERM (time limit) the remaining requests are written as ``failed`` with error code ``timeout``.
The task catalogue is read from ``--tasks`` (default: ``<input>/tasks.json``, else
``$AGENT_TASKS``, else ``/opt/agent/tasks.json``).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from .report import write_report
from .router import OUT_OF_SCOPE, ZeroShotRouter
from .taskids import canonical_task_id
from .tools import STUB_WARNING, ToolError, run_tool

SCHEMA_VERSION = "1.0"
_STOP = {"flag": False}


def _on_sigterm(signum, frame):
    _STOP["flag"] = True


def load_requests(path: Path) -> list[dict]:
    """One JSON object per newline-terminated line. Not str.splitlines(): it also splits on U+2028, U+0085, ...,
    which may appear unescaped inside an instruction."""
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def find_tasks(input_root: Path, explicit: str | None) -> dict:
    for cand in (explicit, input_root / "tasks.json", os.environ.get("AGENT_TASKS"), "/opt/agent/tasks.json"):
        if cand and Path(cand).is_file():
            return json.loads(Path(cand).read_text(encoding="utf-8"))
    raise SystemExit("tasks.json not found (use --tasks; it is in every data package)")


def _case_id(req: dict) -> str:
    return req.get("case_id") or req["request_id"]


def route_all(requests, catalogue, input_root: Path, out_path: Path, router=None) -> int:
    router = router or ZeroShotRouter(catalogue)
    with open(out_path, "w", encoding="utf-8") as f:
        for req in requests:
            rec = {"schema_version": SCHEMA_VERSION, "request_id": req["request_id"], "case_id": _case_id(req),
                   "input_kind": (req.get("input") or {}).get("modality", "image")}
            if _STOP["flag"]:
                rec.update(router=router.name, resolved_task_id=None, declined=False, reason="timeout", score=None,
                           error={"code": "timeout", "message": "time limit reached before routing"})
            else:
                try:
                    rec.update(router.route(req, input_root))
                except Exception as e:  # never lose a line
                    rec.update(router=router.name, resolved_task_id=None, declined=False, reason="error",
                               score=None, error={"code": "router_error", "message": str(e)[:500]})
            f.write(json.dumps(rec) + "\n")
            f.flush()
    return len(requests)


def execute_all(requests, catalogue, input_root: Path, output_root: Path, routing_path: Path,
                reports_name: str = "reports.jsonl", artifacts_dir: str = "artifacts", tool=None) -> dict:
    """``tool(task, spec, request, input_root, output_root, artifacts_dir)`` returns (prediction, present
    labels) or (prediction, present labels, warnings); default: the stubs of ``baseline/tools.py``."""
    routes = {r["request_id"]: r for r in load_requests(routing_path)}
    counts = {}
    with open(output_root / reports_name, "w", encoding="utf-8") as f:
        for req in requests:
            req = {k: v for k, v in req.items() if k != "instruction"}  # tools never see the instruction
            route = routes.get(req["request_id"], {})
            task = canonical_task_id(route.get("resolved_task_id"), catalogue)  # old IDs still work
            modality = (req.get("input") or {}).get("modality", "image")
            spec = catalogue.get(task, {})
            rec = {"schema_version": SCHEMA_VERSION, "request_id": req["request_id"], "case_id": _case_id(req),
                   "task_id": task if task in catalogue else None, "modality": modality,
                   "task_type": spec.get("output_type"), "status": "failed", "prediction": None,
                   "report": None, "warnings": [],
                   "routing": {"mode": "agent", "router": route.get("router"), "reason": route.get("reason"),
                               "score": route.get("score")}}
            if _STOP["flag"]:
                rec["error"] = {"code": "timeout", "message": "time limit reached"}
            elif task == OUT_OF_SCOPE:
                rec["status"] = "declined"
            elif task not in catalogue:
                rec["error"] = {"code": "no_route", "message": f"no executable task for {task!r}"}
            else:
                try:
                    res = (tool or run_tool)(task, spec, req, input_root, output_root, artifacts_dir)
                    pred, present = res[0], res[1]
                    warns = list(res[2]) if len(res) > 2 else [STUB_WARNING]
                    rec.update(status="completed", prediction=pred, warnings=warns,
                               report=write_report(task, spec, modality, "completed", pred, present))
                except ToolError as e:
                    rec["error"] = {"code": e.code, "message": str(e)}
                except Exception as e:
                    rec["error"] = {"code": "tool_error", "message": str(e)[:500]}
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            f.write(json.dumps(rec) + "\n")
            f.flush()
    return counts


def _tool(models_dir):
    if models_dir is None:
        return None
    from tools.predict import ModelZoo  # needs torch; imported only when trained tools are used
    return ModelZoo(models_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["route", "execute", "run"])
    ap.add_argument("--input", type=Path, default=Path("/input"))
    ap.add_argument("--output", type=Path, default=Path("/output"))
    ap.add_argument("--tasks")
    ap.add_argument("--routing", type=Path)
    ap.add_argument("--reports-name", default="reports.jsonl")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--models", type=Path, default=os.environ.get("AGENT_MODELS") or None,
                    help="trained task tools: DIR/<task_id>/best.pt (tools/train.py); default $AGENT_MODELS")
    a = ap.parse_args(argv)
    if not a.artifacts_dir.startswith("artifacts"):
        ap.error("--artifacts-dir must be artifacts or artifacts/<sub>")
    signal.signal(signal.SIGTERM, _on_sigterm)
    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    catalogue = find_tasks(a.input, a.tasks)
    requests = load_requests(a.input / "requests.jsonl")
    summary = {"command": a.command, "requests": len(requests)}
    if a.command in ("route", "run"):
        route_all(requests, catalogue, a.input, a.output / "routing.jsonl")
    if a.command in ("execute", "run"):
        summary["status_counts"] = execute_all(requests, catalogue, a.input, a.output,
                                               a.routing or a.output / "routing.jsonl",
                                               a.reports_name, a.artifacts_dir, tool=_tool(a.models))
    summary["seconds"] = round(time.time() - t0, 2)
    summary["stopped_by_sigterm"] = _STOP["flag"]
    (a.output / "run_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
