/* static/js/pyodide_worker.js — Autolysis v3 (Phase 3)
 * Dedicated Web Worker for opt-in desktop statistical hypothesis testing via Pyodide.
 * Never loaded on initial page load. Uses CDN indexURL + CSP 'wasm-unsafe-eval' only
 * (never broad 'unsafe-eval').
 */
'use strict';

let pyodide = null;
let loadedBaseUrl = null;

async function ensurePyodide(indexUrl) {
  if (pyodide) return pyodide;
  loadedBaseUrl = indexUrl;
  importScripts(`${indexUrl}pyodide.js`);
  self.postMessage({ type: 'status', message: 'Initializing Python runtime (SciPy)…' });
  pyodide = await self.loadPyodide({ indexURL: indexUrl });
  await pyodide.loadPackage(['numpy', 'scipy']);
  return pyodide;
}

const PY_STATS_CODE = `
import csv, io, json, math
import numpy as np
from scipy import stats

def _clean_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None

def _read_rows(csv_text):
    reader = csv.DictReader(io.StringIO(csv_text))
    return list(reader)

def _run(csv_text, test_kind, col_a, col_b):
    rows = _read_rows(csv_text)
    if len(rows) < 3:
        raise ValueError("Dataset needs at least 3 rows for statistical testing.")

    if test_kind in ("welch_t", "mannwhitney"):
        groups = {}
        for r in rows:
            g = str(r.get(col_a, "")).strip()
            v = _clean_float(r.get(col_b))
            if g and v is not None:
                groups.setdefault(g, []).append(v)
        keys = sorted(groups.keys())
        if len(keys) != 2:
            raise ValueError(f"Expected exactly 2 groups in '{col_a}', found {len(keys)}.")
        a = np.asarray(groups[keys[0]], dtype=float)
        b = np.asarray(groups[keys[1]], dtype=float)
        if len(a) < 2 or len(b) < 2:
            raise ValueError("Each group needs at least 2 numeric observations.")
        if test_kind == "welch_t":
            res = stats.ttest_ind(a, b, equal_var=False)
            pooled_sd = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
            eff = float((np.mean(a) - np.mean(b)) / pooled_sd) if pooled_sd > 0 else 0.0
            return {
                "test": "Welch's t-test",
                "statistic": round(float(res.statistic), 6),
                "p_value": float(res.pvalue),
                "effect_size": {"name": "Cohen's d", "value": round(eff, 4)},
                "n": int(len(a) + len(b)),
                "groups": {keys[0]: len(a), keys[1]: len(b)},
                "assumption_note": "Does not assume equal variances. Check for extreme outliers on small samples.",
                "summary": f"Comparing '{col_b}' between '{keys[0]}' (n={len(a)}) and '{keys[1]}' (n={len(b)}): p={float(res.pvalue):.4g}.",
            }
        else:
            res = stats.mannwhitneyu(a, b, alternative="two-sided")
            eff = float(1.0 - (2.0 * float(res.statistic)) / (len(a) * len(b)))
            return {
                "test": "Mann-Whitney U test",
                "statistic": round(float(res.statistic), 6),
                "p_value": float(res.pvalue),
                "effect_size": {"name": "Rank-biserial r", "value": round(eff, 4)},
                "n": int(len(a) + len(b)),
                "groups": {keys[0]: len(a), keys[1]: len(b)},
                "assumption_note": "Non-parametric (no normality required); compares rank distributions.",
                "summary": f"Rank comparison of '{col_b}' across '{keys[0]}' and '{keys[1]}': p={float(res.pvalue):.4g}.",
            }

    if test_kind == "chi_square":
        table = {}
        rows_used = 0
        for r in rows:
            va = str(r.get(col_a, "")).strip()
            vb = str(r.get(col_b, "")).strip()
            if va and vb:
                table.setdefault(va, {})[vb] = table.get(va, {}).get(vb, 0) + 1
                rows_used += 1
        r_keys = sorted(table.keys())
        c_keys = sorted({c for d in table.values() for c in d.keys()})
        if len(r_keys) < 2 or len(c_keys) < 2:
            raise ValueError("Chi-square needs at least 2 categories in each selected column.")
        mat = np.asarray([[table[rk].get(ck, 0) for ck in c_keys] for rk in r_keys], dtype=float)
        chi2, p, dof, expected = stats.chi2_contingency(mat)
        min_dim = max(1, min(mat.shape[0] - 1, mat.shape[1] - 1))
        cramers_v = math.sqrt(float(chi2) / max(1.0, rows_used * min_dim))
        low_exp = int(np.sum(expected < 5))
        return {
            "test": "Chi-square test of independence",
            "statistic": round(float(chi2), 6),
            "p_value": float(p),
            "effect_size": {"name": "Cramer's V", "value": round(cramers_v, 4)},
            "n": int(rows_used),
            "dof": int(dof),
            "assumption_note": f"{low_exp} cell(s) have expected count < 5." if low_exp else "All expected cell counts >= 5.",
            "summary": f"Association between '{col_a}' and '{col_b}' (n={rows_used}, dof={dof}): p={float(p):.4g}.",
        }

    if test_kind == "anova":
        groups = {}
        for r in rows:
            g = str(r.get(col_a, "")).strip()
            v = _clean_float(r.get(col_b))
            if g and v is not None:
                groups.setdefault(g, []).append(v)
        arrays = [np.asarray(vs, dtype=float) for vs in groups.values() if len(vs) >= 2]
        if len(arrays) < 2:
            raise ValueError("ANOVA needs at least 2 groups with >= 2 numeric rows each.")
        f_stat, p = stats.f_oneway(*arrays)
        all_vals = np.concatenate(arrays)
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(a) * ((np.mean(a) - grand_mean) ** 2) for a in arrays)
        ss_total = float(np.sum((all_vals - grand_mean) ** 2))
        eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
        return {
            "test": "One-way ANOVA",
            "statistic": round(float(f_stat), 6),
            "p_value": float(p),
            "effect_size": {"name": "Eta-squared", "value": round(eta_sq, 4)},
            "n": int(len(all_vals)),
            "groups_count": int(len(arrays)),
            "assumption_note": "Assumes approximate normality and similar group variances.",
            "summary": f"Mean differences in '{col_b}' across {len(arrays)} '{col_a}' groups (n={len(all_vals)}): p={float(p):.4g}.",
        }

    if test_kind == "ols":
        xs, ys = [], []
        for r in rows:
            xv = _clean_float(r.get(col_a))
            yv = _clean_float(r.get(col_b))
            if xv is not None and yv is not None:
                xs.append(xv)
                ys.append(yv)
        if len(xs) < 3:
            raise ValueError("OLS regression needs at least 3 paired numeric observations.")
        reg = stats.linregress(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
        r_sq = float(reg.rvalue ** 2)
        return {
            "test": "Simple OLS Regression",
            "statistic": round(float(reg.slope), 6),
            "p_value": float(reg.pvalue),
            "effect_size": {"name": "R-squared", "value": round(r_sq, 4)},
            "n": int(len(xs)),
            "intercept": round(float(reg.intercept), 6),
            "std_err": round(float(reg.stderr), 6),
            "assumption_note": "Assumes linear relationship and homoscedastic residuals; inspect scatter plot.",
            "summary": f"'{col_b}' = {reg.intercept:.4g} + {reg.slope:.4g} * '{col_a}' (R^2={r_sq:.3f}, p={float(reg.pvalue):.4g}).",
        }

    raise ValueError(f"Unsupported statistical test: {test_kind}")

json.dumps(_run(csv_text, test_kind, col_a, col_b))
`;

self.onmessage = async (event) => {
  const { id, type, indexUrl, csvText, testKind, colA, colB } = event.data || {};
  if (type !== 'run_test') return;
  try {
    const rt = await ensurePyodide(indexUrl);
    self.postMessage({ type: 'status', id, message: `Running ${testKind} locally…` });
    rt.globals.set('csv_text', String(csvText || ''));
    rt.globals.set('test_kind', String(testKind || ''));
    rt.globals.set('col_a', String(colA || ''));
    rt.globals.set('col_b', String(colB || ''));
    const rawJson = await rt.runPythonAsync(PY_STATS_CODE);
    const result = JSON.parse(rawJson);
    self.postMessage({ type: 'result', id, result });
  } catch (err) {
    self.postMessage({ type: 'error', id, error: err?.message || String(err) });
  }
};
