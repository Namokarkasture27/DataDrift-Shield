"""
Self-healing pipeline for DataDrift-Shield (Modules 2 to 5 in one command).

Steps:
  1. Compare new data with the training data (KS-test for numbers, chi-square for text).
  2. If drift is found: explain it with SHAP and write a plain-language report.
  3. Train a challenger model on old data + part of the new data.
  4. Test champion and challenger on held-out NEW data and on the ORIGINAL test data.
  5. Replace the champion only if the challenger passes both safety rules.
     The old model is archived first, so every change can be undone.
  6. Save the result to outputs/pipeline_log.csv.

Usage:
  python src/self_heal.py                          # demo: simulate +20% drift on MonthlyCharges
  python src/self_heal.py --shift MonthlyCharges=1.3
  python src/self_heal.py --shift MonthlyCharges=1.2 --concept-drift MonthlyCharges   # pattern changes too
  python src/self_heal.py --new-data data/incoming/new_batch.csv
  python src/self_heal.py --new-data new.csv --dry-run     # check only, change nothing
  python src/self_heal.py --watch                  # heal automatically when a CSV lands in data/incoming/
  python src/self_heal.py --demo-file              # drop a drifted demo CSV into data/incoming/
  python src/self_heal.py --restore                # bring back the previous model
  python src/self_heal.py --config other_project.yaml      # use on another dataset
"""

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import yaml
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare(df, cfg):
    """Return X (features) and y (0/1 label or None if the label is missing)."""
    df = df.copy()
    drop = [c for c in [cfg.get("id_column"), cfg["target"]] if c and c in df.columns]
    X = df.drop(columns=drop)
    # numbers stored as text (like TotalCharges with blank spaces) become numbers
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().mean() > 0.95:
                X[col] = converted
    y = None
    if cfg["target"] in df.columns:
        y = (df[cfg["target"]].astype(str) == str(cfg["positive_label"])).astype(int)
    return X, y


def build_model(X, seed):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), cat),
    ])
    clf = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=-1,
    )
    return Pipeline([("preprocessor", pre), ("classifier", clf)])


def detect_drift(ref, new, features, alpha):
    """Return one row per feature: test used, statistic, p-value, drift yes/no."""
    rows = []
    for col in features:
        if col not in new.columns:
            continue
        if pd.api.types.is_numeric_dtype(ref[col]):
            a, b = ref[col].dropna(), pd.to_numeric(new[col], errors="coerce").dropna()
            res = ks_2samp(a, b)
            rows.append(dict(feature=col, test="KS", statistic=float(res.statistic),
                             p_value=float(res.pvalue), drift=bool(res.pvalue < alpha)))
        else:
            table = pd.concat([ref[col].value_counts(), new[col].value_counts()], axis=1).fillna(0)
            if table.shape[0] < 2:
                continue
            chi2, p, _, _ = chi2_contingency(table.values)
            rows.append(dict(feature=col, test="Chi-square", statistic=float(chi2),
                             p_value=float(p), drift=bool(p < alpha)))
    return pd.DataFrame(rows)


def shap_top(model, X, n=8):
    """Top features by mean |SHAP| (returns {} if SHAP is not available)."""
    try:
        import shap
        sample = X.sample(n=min(200, len(X)), random_state=0)
        pre, clf = model.named_steps["preprocessor"], model.named_steps["classifier"]
        Z = pre.transform(sample)
        if hasattr(Z, "toarray"):
            Z = Z.toarray()
        Z = pd.DataFrame(Z, columns=pre.get_feature_names_out())
        vals = abs(shap.TreeExplainer(clf)(Z).values).mean(axis=0)
        s = pd.Series(vals, index=Z.columns).sort_values(ascending=False).head(n)
        return {str(k): round(float(v), 4) for k, v in s.items()}
    except Exception as exc:  # explanation must never stop the pipeline
        print(f"  (SHAP skipped: {exc})")
        return {}


def write_report(evidence, use_llm):
    """Gemini report if possible, otherwise a simple template report."""
    if use_llm:
        try:
            from dotenv import load_dotenv
            from google import genai
            load_dotenv(ROOT / ".env")
            key = os.getenv("GEMINI_API_KEY")
            if key:
                prompt = (
                    "You write for NON-technical managers. Use short, simple English.\n"
                    "Using ONLY the facts below, explain: 1) what changed, 2) why it matters, "
                    "3) what the system did and why. Do not invent numbers. "
                    "SHAP shows model influence, not cause.\n\n" + json.dumps(evidence, indent=2)
                )
                resp = genai.Client(api_key=key).models.generate_content(
                    model="gemini-3.5-flash", contents=prompt)
                if resp.text:
                    return resp.text, "Gemini"
        except Exception as exc:
            print(f"  (Gemini unavailable, using template report: {exc})")
    d = evidence["drifted_features"]
    lines = ["# DataDrift-Shield report (template)", "",
             "## What changed",
             *[f"- **{x['feature']}**: new data is different from training data "
               f"({x['test']}, p = {x['p_value']:.2e})." for x in d], "",
             "## Why it matters",
             "- Top columns the model relies on: " + (", ".join(evidence["top_shap_features"]) or "n/a") + ".",
             "- If a drifted column is also an important column, the model may now be less reliable.", "",
             "## What the system did", evidence["decision_text"]]
    return "\n".join(lines), "template"



# ----------------------------------------------------------------------
# Live status, model versions, restore, demo file, watch mode
# ----------------------------------------------------------------------
STATUS_PATH = ROOT / "outputs" / "status.json"
INFO_PATH = ROOT / "models" / "model_info.json"
STEPS = ["detect", "explain", "retrain", "test", "decide", "report"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path, data):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_status():
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "idle", "headline": "Idle: no run yet", "steps": {k: "waiting" for k in STEPS},
                "updated_at": None, "watcher_seen": None, "last_result": None}


def set_status(steps=None, headline=None, state=None, reset=False, **extra):
    s = read_status()
    if reset:
        s["steps"] = {k: "waiting" for k in STEPS}
    if steps:
        s["steps"].update(steps)
    if headline:
        s["headline"] = headline
    if state:
        s["state"] = state
    s.update(extra)
    s["updated_at"] = _now()
    _write_json(STATUS_PATH, s)


def get_model_info(model_path=None):
    """Version info of the current champion (created on first use)."""
    try:
        return json.loads(INFO_PATH.read_text(encoding="utf-8"))
    except Exception:
        mp = Path(model_path) if model_path else ROOT / "models" / "baseline_xgboost.joblib"
        when = datetime.fromtimestamp(mp.stat().st_mtime, timezone.utc).isoformat(timespec="seconds") if mp.exists() else _now()
        info = {"version": 1, "updated_at": when, "auc_new": None, "note": "first model"}
        _write_json(INFO_PATH, info)
        return info


def _bump_version(auc_new, note):
    info = get_model_info()
    info.update(version=info["version"] + 1, updated_at=_now(), auc_new=auc_new, note=note)
    _write_json(INFO_PATH, info)
    return info


def restore_previous(cfg=None):
    """Bring back the most recently archived model. Returns a message."""
    cfg = cfg or load_config()
    model_path = ROOT / cfg["model_path"]
    archive = ROOT / "models" / "archive"
    files = sorted(archive.glob("champion_*.joblib")) if archive.exists() else []
    if not files:
        return "There is no archived model to restore."
    last = files[-1]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(model_path, archive / f"champion_{stamp}.joblib")  # keep the current one too
    shutil.copy2(last, model_path)
    last.unlink()
    _bump_version(None, f"restored from {last.name}")
    set_status(headline="Previous model restored", state="idle")
    return f"Restored {last.name}."


def make_demo_file(cfg=None, path=None):
    """Write a drifted + pattern-changed batch (with labels) into data/incoming/."""
    cfg = cfg or load_config()
    full = pd.read_csv(ROOT / cfg["dataset"])
    X_all, _ = prepare(full, cfg)
    ref_idx = X_all.sample(frac=cfg["reference_fraction"], random_state=cfg.get("random_state", 42)).index
    batch = full.drop(ref_idx).copy()
    col = "MonthlyCharges" if "MonthlyCharges" in batch.columns else next(
        c for c in batch.columns if pd.api.types.is_numeric_dtype(batch[c]))
    batch[col] = pd.to_numeric(batch[col], errors="coerce") * 1.2
    high = batch[col] > batch[col].quantile(0.70)
    flip = high & pd.Series([((i * 2654435761) % 100) < 60 for i in range(len(batch))], index=batch.index)
    batch.loc[flip, cfg["target"]] = cfg["positive_label"]
    path = Path(path) if path else ROOT / "data" / "incoming" / f"demo_drift_{datetime.now():%H%M%S}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(path, index=False)
    return path


def process_file(path, cfg=None, use_llm=True, dry_run=False):
    """Run the loop on one file, then move it to data/processed or data/failed."""
    cfg = cfg or load_config()
    path = Path(path)
    try:
        result = run(cfg, str(path), None, dry_run, use_llm, verbose=False)
        dest = ROOT / "data" / "processed"
    except Exception as exc:  # a bad file must never stop the watcher
        result, dest = None, ROOT / "data" / "failed"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / (path.name + ".error.txt")).write_text(str(exc), encoding="utf-8")
        set_status(headline=f"Error in {path.name}: {str(exc)[:80]}", state="idle")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest / f"{datetime.now():%Y%m%d_%H%M%S}_{path.name}"))
    return result


def watch(cfg=None, interval=3, use_llm=True, dry_run=False):
    """Watch data/incoming/ and heal automatically when a new CSV appears."""
    cfg = cfg or load_config()
    inc = ROOT / "data" / "incoming"
    inc.mkdir(parents=True, exist_ok=True)
    print(f"Watching {inc} (check every {interval}s). Press Ctrl+C to stop.")
    get_model_info(ROOT / cfg["model_path"])
    while True:
        set_status(watcher_seen=_now())
        for f in sorted(inc.glob("*.csv")):
            if time.time() - f.stat().st_mtime < 1:  # still being written
                continue
            print(f"New file: {f.name}")
            res = process_file(f, cfg, use_llm, dry_run)
            print("  ->", (res or {}).get("action", "error"), "| promoted:", (res or {}).get("promoted"))
        time.sleep(interval)


# ----------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------
def run(cfg=None, new_data=None, shift=None, dry_run=False, use_llm=True, verbose=True, concept=None, track=True):
    cfg = cfg or load_config()
    say = print if verbose else (lambda *a, **k: None)
    S = set_status if track else (lambda *a, **k: None)
    S(reset=True, state="running", steps={"detect": "running"}, headline="Checking for drift")
    seed = cfg.get("random_state", 42)
    model_path = ROOT / cfg["model_path"]
    out_dir, rep_dir = ROOT / "outputs", ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    rep_dir.mkdir(exist_ok=True)

    # --- data -----------------------------------------------------------
    full = pd.read_csv(ROOT / cfg["dataset"])
    X_all, y_all = prepare(full, cfg)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=0.2, random_state=seed, stratify=y_all)

    if new_data:
        new_raw = pd.read_csv(new_data)
        X_new, y_new = prepare(new_raw, cfg)
        source = f"file {Path(new_data).name}"
    else:  # demo: a held-back slice of the same data, optionally shifted on purpose
        ref_idx = X_all.sample(frac=cfg["reference_fraction"], random_state=seed).index
        X_new, y_new = X_all.drop(ref_idx).copy(), y_all.drop(ref_idx).copy()
        source = "demo batch (held-back 30% of the dataset)"
    if shift:
        for item in shift:
            col, factor = item.split("=")
            X_new[col] = pd.to_numeric(X_new[col], errors="coerce") * float(factor)
        source += " with shift " + ", ".join(shift)
    if concept and y_new is not None:  # demo: the real-world pattern changes (concept drift)
        thr = pd.to_numeric(X_new[concept], errors="coerce").quantile(0.70)
        high = pd.to_numeric(X_new[concept], errors="coerce") > thr
        flip = high & (pd.Series(range(len(X_new)), index=X_new.index).map(
            lambda i: ((i * 2654435761) % 100) < 60))
        y_new = y_new.copy()
        y_new[flip.values] = 1
        source += f" with pattern change on {concept}"
    ref_for_drift = X_all.sample(frac=cfg["reference_fraction"], random_state=seed)

    # --- champion -------------------------------------------------------
    if model_path.exists():
        champion = joblib.load(model_path)
    else:
        say("No champion found. Training the first model...")
        model_path.parent.mkdir(exist_ok=True)
        champion = build_model(X_tr, seed).fit(X_tr, y_tr)
        joblib.dump(champion, model_path)

    # --- step 1: detect drift ------------------------------------------
    say(f"\n[1/5] Checking drift. New data: {source} ({len(X_new)} rows)")
    feats = cfg.get("monitor_features") or list(X_all.columns)
    drift = detect_drift(ref_for_drift, X_new, feats, cfg["alpha"])
    for _, r in drift.iterrows():
        say(f"   {r['feature']:<18} {r['test']:<10} p={r['p_value']:.3e}  "
            f"{'DRIFT' if r['drift'] else 'ok'}")
    drifted = drift[drift["drift"]]
    result = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  source=source, rows=len(X_new), drifted=";".join(drifted["feature"]),
                  action="none", champion_auc_new="", challenger_auc_new="",
                  champion_auc_old="", challenger_auc_old="", promoted=False, report="")

    if len(drifted) < cfg["min_drifted_features"]:
        say("\nNo drift. The model is healthy. Nothing to do.")
        S(steps={"detect": "done", **{k: "skipped" for k in STEPS[1:]}})
        result["action"] = "healthy"
        return _log(result, out_dir, track)

    # --- step 2: explain + report --------------------------------------
    say("\n[2/5] Drift found. Explaining with SHAP and writing the report...")
    S(steps={"detect": "done", "explain": "running"}, headline="Drift found: explaining")
    top = shap_top(champion, X_tr)
    S(steps={"explain": "done"})
    evidence = dict(
        new_data=source, alpha=cfg["alpha"],
        drifted_features=drifted.to_dict("records"),
        all_features=drift.to_dict("records"),
        top_shap_features=top,
        limits=["Drift is a change in data, not proof that accuracy dropped.",
                "SHAP shows influence on the model, not cause."])
    evidence["decision_text"] = "(decision added below)"

    # --- step 3: challenger --------------------------------------------
    if y_new is None:
        say("\nNew data has no labels, so we cannot train or test a new model yet.")
        evidence["decision_text"] = ("Drift was found but the new data has no labels, so retraining "
                                     "must wait until labels arrive. The old model stays.")
        S(steps={k: "skipped" for k in ("retrain", "test", "decide")}, headline="Drift found: writing report")
        text, how = write_report(evidence, use_llm)
        S(steps={"report": "done"})
        (rep_dir / "pipeline_report.md").write_text(text, encoding="utf-8")
        result.update(action="drift_waiting_for_labels", report=how)
        return _log(result, out_dir, track)

    say("\n[3/5] Training a challenger on old data + half of the new data...")
    S(steps={"retrain": "running"}, headline="Healing: training a new model")
    X_adapt, X_hold, y_adapt, y_hold = train_test_split(
        X_new, y_new, test_size=0.5, random_state=seed,
        stratify=y_new if y_new.nunique() > 1 else None)
    challenger = build_model(X_tr, seed).fit(
        pd.concat([X_tr, X_adapt]), pd.concat([y_tr, y_adapt]))

    S(steps={"retrain": "done", "test": "running"}, headline="Healing: testing both models")
    # --- step 4: fair test ---------------------------------------------
    say("[4/5] Testing both models on the NEW held-out data and the ORIGINAL test data...")
    def auc(m, X, y):
        return float(roc_auc_score(y, m.predict_proba(X)[:, 1]))
    c_new, h_new = auc(champion, X_hold, y_hold), auc(challenger, X_hold, y_hold)
    c_old, h_old = auc(champion, X_te, y_te), auc(challenger, X_te, y_te)
    say(f"   On NEW data      champion {c_new:.4f}   challenger {h_new:.4f}")
    say(f"   On ORIGINAL data champion {c_old:.4f}   challenger {h_old:.4f}")

    S(steps={"test": "done", "decide": "running"}, headline="Healing: deciding")
    # --- step 5: decide ------------------------------------------------
    better_new = h_new > c_new + cfg["min_improvement"]
    safe_old = h_old >= c_old - cfg["max_old_regression"]
    promote = better_new and safe_old
    if promote:
        why = "The challenger is better on new data and still good on the original data."
    elif not better_new:
        why = "The challenger is not better on new data, so the old model stays."
    else:
        why = "The challenger forgot too much about the original data, so the old model stays."
    say(f"\n[5/5] Decision: {'PROMOTE challenger' if promote else 'KEEP champion'}. {why}")

    if promote and not dry_run:
        archive = ROOT / "models" / "archive"
        archive.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(model_path, archive / f"champion_{stamp}.joblib")
        joblib.dump(challenger, model_path)
        if track:
            _bump_version(round(h_new, 4), "self-healing: challenger promoted")
        say(f"   Old model archived to models/archive/champion_{stamp}.joblib")
    elif dry_run:
        say("   (dry run: nothing was changed)")

    evidence["decision_text"] = (
        f"Challenger AUC on new data {h_new:.4f} vs champion {c_new:.4f}; on original data "
        f"{h_old:.4f} vs {c_old:.4f}. {why} "
        + ("The model was replaced." if promote and not dry_run else "The model was not replaced."))
    S(steps={"decide": "done", "report": "running"}, headline="Writing report")
    text, how = write_report(evidence, use_llm)
    (rep_dir / "pipeline_report.md").write_text(text, encoding="utf-8")
    S(steps={"report": "done"})
    say(f"   Report saved to reports/pipeline_report.md ({how})")

    result.update(action="retrained", champion_auc_new=round(c_new, 4),
                  challenger_auc_new=round(h_new, 4), champion_auc_old=round(c_old, 4),
                  challenger_auc_old=round(h_old, 4),
                  promoted=bool(promote and not dry_run), report=how)
    result["reason"] = why
    return _log(result, out_dir, track)


def _log(result, out_dir, track=True):
    if not track:
        return result
    path = out_dir / "pipeline_log.csv"
    row = pd.DataFrame([result])
    if path.exists():
        try:
            old_cols = list(pd.read_csv(path, nrows=0).columns)
        except Exception:
            old_cols = []
        if old_cols != list(row.columns):  # old log from an earlier version: keep it aside
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            os.replace(path, out_dir / f"pipeline_log_old_{stamp}.csv")
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    if result["action"] == "healthy":
        head = "Healthy: no drift"
    elif result["action"] == "drift_waiting_for_labels":
        head = "Drift found: waiting for labels"
    elif result["promoted"]:
        head = f"Model replaced (now v{get_model_info()['version']})"
    else:
        head = "Drift found: old model kept"
    st = read_status()
    steps = {k: ("done" if v == "running" else v) for k, v in st["steps"].items()}
    set_status(steps=steps, headline=head, state="idle", last_result=result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DataDrift-Shield self-healing pipeline")
    ap.add_argument("--config", help="path to a config yaml (default: config.yaml)")
    ap.add_argument("--new-data", help="CSV with new data (same columns as the training data)")
    ap.add_argument("--shift", nargs="*", help="demo only: shift a column, e.g. MonthlyCharges=1.2")
    ap.add_argument("--concept-drift", metavar="COLUMN",
                    help="demo only: change the real-world pattern (high COLUMN values now churn more)")
    ap.add_argument("--watch", action="store_true", help="watch data/incoming/ and heal automatically")
    ap.add_argument("--demo-file", action="store_true", help="write a drifted demo CSV into data/incoming/")
    ap.add_argument("--restore", action="store_true", help="restore the previous (archived) model")
    ap.add_argument("--dry-run", action="store_true", help="check only; never replace the model")
    ap.add_argument("--no-llm", action="store_true", help="skip Gemini and use a template report")
    a = ap.parse_args()
    if a.restore:
        print(restore_previous(load_config(a.config)))
        raise SystemExit
    if a.demo_file:
        print("Written:", make_demo_file(load_config(a.config)))
        raise SystemExit
    if a.watch:
        watch(load_config(a.config), use_llm=not a.no_llm, dry_run=a.dry_run)
        raise SystemExit
    shift = a.shift if a.shift is not None else (None if (a.new_data or a.concept_drift) else ["MonthlyCharges=1.2"])
    run(load_config(a.config), a.new_data, shift, a.dry_run, not a.no_llm, concept=a.concept_drift)
