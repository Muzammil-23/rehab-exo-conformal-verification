"""Patient envelope statistics. Seed uncertainty conditions on the common banks.

Bootstrap whole training seeds within controller strata, keeping all levels,
methods and test patients paired by using identical draws on sorted seed IDs.
Classical controllers have point estimates only. Rates are fractions unless
named *_pct. Undefined rates are None and excluded from seed means.
"""
from collections import defaultdict

import numpy as np

from eval.conformal import Prediction, constraint_breakdown, diagnostics
from eval.datasets import tag_patient_coords

BOOTSTRAP_SEED = 20261205
PRIMARY = "heteroscedastic"
LEVELS = ("strict", "nominal", "lenient")
SCORES = ("homoscedastic", "heteroscedastic")
SHELL_KEYS = ("certified_safe_fraction", "coverage", "false_cert_rate_given_certified",
              "false_cert_rate_overall")


def numeric(value):
    return float("nan") if value is None else float(value)


def display(value, digits=3, missing="—"):
    return missing if np.isnan(numeric(value)) else f"{numeric(value):.{digits}f}"


def _iqm(values):
    # Integrate the empirical quantile function over [0.25, 0.75].
    n = values.shape[-1]
    edges = np.clip(np.arange(n + 1), n / 4, 3 * n / 4)
    return np.sum(np.sort(values, axis=-1) * np.diff(edges), axis=-1) / (n / 2)


def iqm(values):
    """Fractionally trim both quartiles, including when n is not divisible by 4."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite vector")
    return float(_iqm(x))


def seed_summary(values, resamples=10000, seed=BOOTSTRAP_SEED):
    """95% percentile intervals for a single controller stratum, PCG64 seed 20261205."""
    x = np.asarray(values, dtype=float)
    result = {"iqm": iqm(x), "median": float(np.median(x)), "n_seeds": len(x)}
    if resamples < 1:
        raise ValueError("Need positive resamples")
    if len(x) == 1:
        return dict(result, iqm_low=None, iqm_high=None, median_low=None, median_high=None)
    samples = np.random.default_rng(seed).choice(x, (resamples, len(x)))
    for key, draws in (("iqm", _iqm(samples)), ("median", np.median(samples, axis=1))):
        low, high = np.percentile(draws, [2.5, 97.5])
        result.update({key + "_low": float(low), key + "_high": float(high)})
    return result


class CommandStats:
    """Online pooled statistics across ticks and patients, without inter-task jumps.

    Reversal rate is the fraction of adjacent increments with opposite signs
    (a high-frequency direction change even on a gravity-biased command).
    Also count actual raw command zero crossings. Zeros do not count as flips.
    """
    def __init__(self, dt=0.005):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid control interval")
        self.dt = dt
        self.squares = self.changes = self.steps = self.pairs = self.crossings = 0
        self.reset_task()

    def reset_task(self):
        self.previous = self.delta = None

    def update(self, command):
        u = np.asarray(command, dtype=float)
        if not np.isfinite(u).all():
            raise ValueError("Nonfinite torque")
        if self.previous is not None:
            diff = u - self.previous
            self.squares += float(np.sum(diff ** 2))
            self.steps += u.size
            self.crossings += np.count_nonzero(u * self.previous < 0)
            if self.delta is not None:
                self.changes += np.count_nonzero(diff * self.delta < 0)
                self.pairs += u.size
            self.delta = diff
        self.previous = u.copy()

    def summary(self):
        return {
            "rms_du_dt": float(np.sqrt(self.squares / self.steps) / self.dt) if self.steps else None,
            "reversal_rate": self.changes / self.pairs if self.pairs else None,
            "zero_crossing_rate": self.crossings / self.steps if self.steps else None,
        }


def smoothness(commands, dt=0.005):
    """Accept time-first raw command arrays of shape (ticks,) or (ticks, patients)."""
    stats = CommandStats(dt)
    for row in commands:
        stats.update(row)
    return stats.summary()


def shell_metrics(coords, y, prediction):
    tags = tag_patient_coords(coords)["region_labels"]
    out = {}
    for region in ("ID", "OOD"):
        mask = tags == region
        out[region + "_n"] = int(mask.sum())
        metrics = {}
        if mask.any():
            p = Prediction(prediction.predictions[mask], prediction.lower_bounds[mask],
                           prediction.upper_bounds[mask])
            metrics = diagnostics(coords[mask], y.margin[mask], p)
        out.update({region + "_" + k: metrics.get(k) for k in SHELL_KEYS})
    inside, outside = (out[r + "_certified_safe_fraction"] for r in ("ID", "OOD"))
    out["retention_ratio"] = outside / inside if inside and outside is not None else None
    return out


def method_metrics(coords, y, prediction):
    """Flatten full diagnostics for one score/partition, level and seed."""
    d = diagnostics(coords, y.margin, prediction)
    groups = d.pop("coverage_by_stratum")
    d.pop("coverage_by_region")
    d.update({"coverage_" + k: v for k, v in groups.items()})
    d["worst_group_coverage"] = min((v for v in groups.values() if v is not None), default=None)
    return {**d, **shell_metrics(coords, y, prediction)}


def constraint_row(margins):
    d = constraint_breakdown(margins)
    return {"n_failures": d["n_failures"], "overlap_pct": d["overlap_pct"],
            **{name + "_" + key: v for name in ("primary_pct", "any_violation_pct")
               for key, v in d[name].items()}}


def grouped_means(rows, keys, metrics):
    """Equal weight per row. Preserve infinities and omit undefined rates."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for values, group in groups.items():
        record = dict(zip(keys, values))
        for key in metrics:
            defined = [numeric(r[key]) for r in group if r[key] is not None]
            record[key] = float(np.mean(defined)) if defined else None
        result.append(record)
    return result


def comparison_table(rows, resamples=10000):
    """All levels and methods. Volume intervals resample seeds within each controller."""
    keys = ("controller", "level", "score", "mondrian")
    metrics = [k for k in rows[0] if k not in (*keys, "seed")]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    table = grouped_means(rows, keys, metrics)
    for record, group in zip(table, groups.values()):
        ordered = sorted(group, key=lambda r: r["seed"])
        record.update(seed_summary([r["certified_safe_fraction"] for r in ordered], resamples))
    return table


def sweep_tables(rows):
    """Return calibration at largest N and convergence at 95%, averaged over seeds/repeats."""
    keys = ("controller", "level", "score", "mondrian", "n_cal", "confidence")
    means = grouped_means(rows, keys, ("coverage", "certified_safe_fraction", "uncertain_fraction"))
    largest = max(row["n_cal"] for row in means)
    return ([r for r in means if r["n_cal"] == largest],
            [r for r in means if r["confidence"] == 0.95])
