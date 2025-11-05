#!/usr/bin/env python3
"""
IBCS Title Rule Checker (deterministic)

Where it fits:
- YOLOv8 detects the title bounding box on the full chart image.
- OCR reads text from that box (title text).
- This Rule Checker evaluates compliance using the extracted fields (who/what/when, unit/scenario relevance) and geometry.

This file intentionally avoids depending on any specific LLM. You can pass in
fields from your own extractor. A CSV mode is provided to validate on a labeled
set that already includes title text and fields.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------- Data models ----------------
@dataclass
class TitleBox:
    x1: int
    y1: int
    x2: int
    y2: int
    W: int
    H: int

    @property
    def cx_frac(self) -> float:
        return (self.x1 + self.x2) / 2.0 / max(1, self.W)

    @property
    def cy_frac(self) -> float:
        return (self.y1 + self.y2) / 2.0 / max(1, self.H)


@dataclass
class Fields:
    who: str = ""
    what: str = ""
    when: str = ""
    unit: str = ""
    unit_relevant: bool = False
    scenario: str = ""
    scenario_relevant: bool = False
    evaluative_words: List[str] = None

    def __post_init__(self):
        if self.evaluative_words is None:
            self.evaluative_words = []

@dataclass
class Config:
    eval_words: List[str]
    unit_tokens: List[str]
    scenario_tokens: List[str]
    top_max_frac: float
    left_max_frac: float


DEFAULT_CONFIG = Config(
    eval_words=[
        "amazing", "awesome", "terrible", "awful", "best", "worst", "great",
        "fantastic", "horrible", "wow", "incredible", "poor", "rainbow",
    ],
    unit_tokens=[
        "$", "€", "£", "usd", "eur", "gbp", "%", "percent", "pcs", "units",
        "kg", "k€", "keur", "meur", "m€", "bn", "k", "m",
    ],
    scenario_tokens=[
        "ac", "actual", "budget", "plan", "pl", "forecast", "fcst", "py", "prior year",
        "vs", "yoy", "mom"
    ],
    top_max_frac=0.40,
    left_max_frac=0.60,
)


def infer_unit_relevance(title_text: str, unit_value: str, cfg: Config) -> bool:
    t = title_text.lower()
    if unit_value and unit_value.strip():
        return True
    return any(tok.lower() in t for tok in cfg.unit_tokens)


def infer_scenario_relevance(title_text: str, scenario_value: str, cfg: Config) -> bool:
    t = title_text.lower()
    if scenario_value and scenario_value.strip():
        return True
    return any(re.search(fr"\b{re.escape(tok.lower())}\b", t) for tok in cfg.scenario_tokens)


def find_evaluative_words(title_text: str, cfg: Config) -> List[str]:
    t = title_text.lower()
    found = []
    for w in cfg.eval_words:
        if re.search(fr"\b{re.escape(w)}\b", t):
            found.append(w)
    return found


# ---------------- Rule evaluation ----------------

REASON_SUGGESTIONS = {
    "RC_MISSING_WHO": "Add the subject/owner (e.g., company/region/segment).",
    "RC_MISSING_WHAT": "Clarify the metric or object of measurement.",
    "RC_MISSING_WHEN": "Specify the time period (e.g., Q1 2025).",
    "RC_UNIT_MISSING_WHEN_RELEVANT": "Include a unit ($, €, mEUR, %, pcs, etc.) when needed.",
    "RC_SCENARIO_MISSING_WHEN_RELEVANT": "Add scenario labels when applicable (Actual, Budget, Plan, Forecast).",
    "RC_EVALUATIVE_LANGUAGE_PRESENT": "Remove subjective words from the title (e.g., amazing, terrible, best).",
    "RC_TITLE_NOT_TOP_LEFT": "Place the title near the top-left area of the chart/page.",
}


def evaluate_rules(fields: Fields, title_text: str, box: Optional[TitleBox], cfg: Config = DEFAULT_CONFIG) -> Tuple[bool, List[str], List[str]]:
    reasons: List[str] = []

    if not fields.who.strip():
        reasons.append("RC_MISSING_WHO")
    if not fields.what.strip():
        reasons.append("RC_MISSING_WHAT")
    if not fields.when.strip():
        reasons.append("RC_MISSING_WHEN")

    unit_rel = infer_unit_relevance(title_text, fields.unit, cfg)
    if unit_rel and not fields.unit.strip():
        reasons.append("RC_UNIT_MISSING_WHEN_RELEVANT")

    scen_rel = infer_scenario_relevance(title_text, fields.scenario, cfg)
    if scen_rel and not fields.scenario.strip():
        reasons.append("RC_SCENARIO_MISSING_WHEN_RELEVANT")

    eval_words = fields.evaluative_words or find_evaluative_words(title_text, cfg)
    if any(w.strip() for w in eval_words):
        reasons.append("RC_EVALUATIVE_LANGUAGE_PRESENT")

    if box is not None:
        if not (box.cy_frac <= cfg.top_max_frac and box.cx_frac <= cfg.left_max_frac):
            reasons.append("RC_TITLE_NOT_TOP_LEFT")

    passed = len(reasons) == 0
    suggestions = [REASON_SUGGESTIONS[r] for r in reasons if r in REASON_SUGGESTIONS]
    return passed, reasons, suggestions


# ---------------- CSV runner ----------------
def run_from_csv(csv_path: Path, out_path: Path, cfg: Config = DEFAULT_CONFIG) -> Dict[str, Any]:
    """Use ground-truth CSV columns to build Fields and evaluate (location check skipped)."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    results: List[Dict[str, Any]] = []
    code_counts: Dict[str, int] = {}
    n_pass = 0
    for r in rows:
        title_text = (r.get("title_gt") or "").strip()
        who = (r.get("who_gt") or "").strip()
        what = (r.get("what_gt") or "").strip()
        when = (r.get("when_gt") or "").strip()
        unit = (r.get("unit_gt") or "").strip()
        scenario = (r.get("scenario_gt") or "").strip()

        fields = Fields(
            who=who,
            what=what,
            when=when,
            unit=unit,
            scenario=scenario,
        )
        passed, reasons, suggestions = evaluate_rules(fields, title_text, box=None, cfg=cfg)
        if passed:
            n_pass += 1
        for c in reasons:
            code_counts[c] = code_counts.get(c, 0) + 1

        results.append({
            "image_path": r.get("image_path"),
            "title_text": title_text,
            "fields": asdict(fields),
            "passed": passed,
            "reason_codes": reasons,
            "suggestions": suggestions,
        })

    summary = {
        "total": len(rows),
        "passed": n_pass,
        "pass_rate": (n_pass / len(rows)) if rows else 0.0,
        "reason_code_counts": code_counts,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    return summary


def _read_json_any(path: Path) -> List[Dict[str, Any]]:
    """Read JSON file that can be:
    - a JSON array of items
    - an object with an 'items' array
    - NDJSON (one JSON object per line)
    Returns a list of item dicts.
    """
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        return []
    # NDJSON detection: multiple lines starting with '{'
    if "\n" in txt and all((ln.strip().startswith("{") or not ln.strip()) for ln in txt.splitlines()):
        items: List[Dict[str, Any]] = []
        for ln in txt.splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            items.append(obj)
        return items

    data = json.loads(txt)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("items"), list):
            return data["items"]
        # If it's a report produced by this checker, accept 'results' as input
        if isinstance(data.get("results"), list):
            return data["results"]
    raise ValueError("Unsupported JSON structure. Expect array, {items: [...]}, or NDJSON.")


def run_from_json(json_path: Path, out_path: Path, cfg: Config = DEFAULT_CONFIG) -> Dict[str, Any]:
    """Evaluate rules from a JSON input with optional geometry.
    Expected per-item fields (flexible):
      - image_path: str
      - title_text or title_gt: str
      - fields: {who, what, when, unit, scenario, evaluative_words?} OR top-level keys
      - box: {x1,y1,x2,y2,W,H} (optional)
    """
    raw_items = _read_json_any(json_path)

    def to_fields(item: Dict[str, Any]) -> Tuple[str, Fields, Optional[TitleBox]]:
        # title
        title_text = (item.get("title_text") or item.get("title") or item.get("title_gt") or "").strip()

        # fields from nested object or top-level
        fobj = item.get("fields") or {}
        who = (fobj.get("who") if isinstance(fobj, dict) else None) or item.get("who") or ""
        what = (fobj.get("what") if isinstance(fobj, dict) else None) or item.get("what") or ""
        when = (fobj.get("when") if isinstance(fobj, dict) else None) or item.get("when") or ""
        unit = (fobj.get("unit") if isinstance(fobj, dict) else None) or item.get("unit") or ""
        scenario = (fobj.get("scenario") if isinstance(fobj, dict) else None) or item.get("scenario") or ""
        eval_words = (fobj.get("evaluative_words") if isinstance(fobj, dict) else None) or item.get("evaluative_words") or []

        fields = Fields(
            who=str(who).strip(),
            what=str(what).strip(),
            when=str(when).strip(),
            unit=str(unit).strip(),
            scenario=str(scenario).strip(),
            evaluative_words=[str(w).strip() for w in eval_words] if isinstance(eval_words, list) else [],
        )

        # geometry box optional
        b = item.get("box") or item.get("title_box")
        box: Optional[TitleBox] = None
        if isinstance(b, dict):
            try:
                box = TitleBox(
                    x1=int(b.get("x1")),
                    y1=int(b.get("y1")),
                    x2=int(b.get("x2")),
                    y2=int(b.get("y2")),
                    W=int(b.get("W")),
                    H=int(b.get("H")),
                )
            except Exception:
                box = None

        return title_text, fields, box

    results: List[Dict[str, Any]] = []
    code_counts: Dict[str, int] = {}
    n_pass = 0
    for item in raw_items:
        try:
            title_text, fields, box = to_fields(item)
        except Exception:
            # Skip malformed item
            continue

        passed, reasons, suggestions = evaluate_rules(fields, title_text, box, cfg=cfg)
        if passed:
            n_pass += 1
        for c in reasons:
            code_counts[c] = code_counts.get(c, 0) + 1

        results.append({
            "image_path": item.get("image_path") or item.get("image") or item.get("path"),
            "title_text": title_text,
            "fields": asdict(fields),
            "passed": passed,
            "reason_codes": reasons,
            "suggestions": suggestions,
        })

    summary = {
        "total": len(results),
        "passed": n_pass,
        "pass_rate": (n_pass / len(results)) if results else 0.0,
        "reason_code_counts": code_counts,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="IBCS Rule Checker")
    ap.add_argument("--csv", type=Path, help="CSV with columns: image_path,title_gt,who_gt,what_gt,unit_gt,when_gt,scenario_gt")
    ap.add_argument("--json", type=Path, help="JSON items or NDJSON with objects having: image_path, title_text (or title_gt), optional fields{who,what,when,unit,scenario,evaluative_words}, optional box{x1,y1,x2,y2,W,H}")
    ap.add_argument("--config", type=Path, help="Optional JSON config to override tokens and thresholds")
    ap.add_argument("--out", type=Path, default=Path("runs/ibcs_rule_checker_report.json"))
    args = ap.parse_args(argv)

    # Load runtime config if provided
    cfg = DEFAULT_CONFIG
    if args.config and args.config.exists():
        try:
            raw = json.loads(args.config.read_text(encoding="utf-8"))
            cfg = Config(
                eval_words=list(raw.get("eval_words", cfg.eval_words)),
                unit_tokens=list(raw.get("unit_tokens", cfg.unit_tokens)),
                scenario_tokens=list(raw.get("scenario_tokens", cfg.scenario_tokens)),
                top_max_frac=float(raw.get("top_max_frac", cfg.top_max_frac)),
                left_max_frac=float(raw.get("left_max_frac", cfg.left_max_frac)),
            )
        except Exception as e:
            print(f"[WARN] Failed to load config {args.config}: {e}. Using defaults.")

    if args.json and args.json.exists():
        summary = run_from_json(args.json, args.out, cfg=cfg)
        print(json.dumps(summary, indent=2))
        print(f"[OK] Wrote report → {args.out}")
        return 0

    if args.csv and args.csv.exists():
        summary = run_from_csv(args.csv, args.out, cfg=cfg)
        print(json.dumps(summary, indent=2))
        print(f"[OK] Wrote report → {args.out}")
        return 0

    print("Provide --json or --csv path.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
