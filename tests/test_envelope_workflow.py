"""Exercise the real CLI entry points on short prefixes, without training."""
import numpy as np
import pytest
import torch

from eval import conformal as cp, harness, stats
from eval.spec_margin import MarginResult
from plant.patient import sample_batch
from scripts import make_figures as figures, run_envelopes as env, run_shifts


def test_trim_bootstrap_display():
    assert stats.iqm([2]) == 2
    assert stats.iqm([2, 4]) == 3
    assert stats.iqm([0, 1, 3, 200]) == 2
    assert stats.iqm([0, 3, 12]) == 4
    assert stats.seed_summary([1])["iqm_low"] is None
    a = stats.seed_summary(np.linspace(0, 1, 10))
    assert a == stats.seed_summary(np.linspace(0, 1, 10))
    for k in ("iqm", "median"):
        assert 0 <= a[k+"_low"] <= a[k] <= a[k+"_high"] <= 1
    assert np.isnan(stats.numeric(None))
    assert stats.display(None) == "—"
    assert stats.display(None, missing="--") == "--"
    assert stats.display(0) == "0.000"


def test_command_accumulator():
    smooth = stats.smoothness(np.arange(100)*.005)
    jitter = stats.smoothness(3 + (-1.)**np.arange(100))
    assert smooth["rms_du_dt"] == pytest.approx(1)
    assert smooth["reversal_rate"] == 0
    assert jitter["rms_du_dt"] == pytest.approx(400)
    assert jitter["reversal_rate"] == 1
    assert jitter["zero_crossing_rate"] == 0
    acc = stats.CommandStats()
    for z in (1, 200):
        acc.reset_task()
        for _ in range(4):
            acc.update(np.full(4, z))
    assert acc.summary()["rms_du_dt"] == 0


def test_summaries_and_undefined_rates():
    coords = np.tile([.5, 1., .02, .7, .1], (4, 1))
    coords[:, 3] = [.06, .7, .7, 1.45]
    parts = np.array([[-2, -1, 0], [0, 0, 0], [1, 1, 1], [1, 1, -1]])
    y = MarginResult(*parts.T, parts.min(axis=1))
    summary = stats.constraint_row(y)
    assert summary["primary_pct_m_rom"] == summary["overlap_pct"] == 50
    p = cp.Prediction(np.zeros(4), np.zeros(4), np.ones(4))
    d = stats.method_metrics(coords, y, p)
    assert d["worst_group_coverage"] == 0
    assert d["retention_ratio"] == 1
    assert d["ID_false_cert_rate_overall"] == 0
    assert d["OOD_false_cert_rate_given_certified"] == 1
    assert d["false_unsafe_rate_given_unsafe"] is None
    rows = [dict(controller="sac_dr", seed=i, level="nominal", score=s, mondrian=m, **d)
            for s in stats.SCORES for m in (True, False) for i in (0, 1)]
    table = stats.comparison_table(rows, resamples=200)
    assert len(table) == 4 and all(r["iqm"] == 1 for r in table)
    curves, convergence = stats.sweep_tables(
        [dict(row, n_cal=n, confidence=c) for row in rows
         for n in cp.CALIBRATION_SIZES for c in cp.CONFIDENCE_LEVELS])
    assert len(curves) == 20 and len(convergence) == 16
    assert {r["n_cal"] for r in curves} == {1000}
    assert all(r["coverage"] == .5 for r in curves)


def test_rescoring_matches_harness():
    controller = env.policy("smc", None)
    assert isinstance(controller, env.SMC)
    gains = env.read(env.config_path("smc"))["gains"]
    assert all(getattr(controller, k) == v for k, v in gains.items())
    batch = sample_batch(7, 40)
    task = env.tasks(True)["sine_04hz"]
    raw = env.task_metrics(controller, batch, task)
    for level in stats.LEVELS:
        direct = harness.run_rollout(controller, batch, task, level).margins
        rescored = env.margins_from_metrics(*raw, level=level)
        for key in vars(direct):
            assert np.array_equal(getattr(direct, key), getattr(rescored, key))


def stamps(root):
    return {p: p.stat().st_mtime_ns for p in (root / "cache").rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def workflow(tmp_path_factory):
    root = tmp_path_factory.mktemp("workflow")
    e, s, f = (root / name for name in ("envelopes", "shifts", "figures"))
    common = ["--smoke", "--torch-threads", "6"]
    eargs = [*common, "--output-dir", str(e)]
    sargs = [*common, "--envelopes-dir", str(e), "--output-dir", str(s)]
    fargs = ["--envelopes-dir", str(e), "--shifts-dir", str(s), "--output-dir", str(f)]
    threads = torch.get_num_threads()
    try:
        env.main(eargs)
        before = stamps(e)
        run_shifts.main(sargs)
        assert before == stamps(e)
        yield e, s, f, eargs, sargs, fargs
    finally:
        torch.set_num_threads(threads)


def test_real_envelope_and_shift_smoke(workflow):
    e, s, _, *_ = workflow
    meta = env.read(e/"manifest.json")
    assert meta["complete"] and meta["smoke"] and meta["resamples"] == 200
    assert list(meta["seeds"]) == list(env.NAMES)
    assert meta["seeds"]["residual_sac"] == meta["seeds"]["sac_dr"] == [0, 1]
    assert len(list(e.rglob("*.joblib"))) == 42
    assert len(list(e.rglob("*.npz"))) == 35
    assert len(env.read(e/"comparison.json")) == 60
    assert len(env.read(e/"calibration.json")) == 300
    assert len(env.read(e/"efficiency.json")) == 240
    for path in e.rglob("grid_*.npz"):
        with np.load(path) as g:
            assert g["decision_labels"].shape == (4, 4)
            assert np.isin(g["decision_labels"], figures.LABELS).all()
            assert np.isin(g["region_labels"], ("ID", "OOD")).all()
    assert len(list(s.rglob("shift_test.npz"))) == len(list(s.rglob("*.npz"))) == 7
    data = env.read(s/"shifts.json")
    assert len(data) == 7*3*2*2*2
    assert {(r["shift"], r["split"]) for r in data} == {
        ("severe_spasticity_tertile", "shift_test"), ("smooth_severe_tilt", "test")}
    assert all(0 <= r["ess"] <= 32 for r in data)
    assert any(r["false_cert_rate_given_certified"] is None for r in data)


def test_resume_and_protection(workflow, monkeypatch):
    e, s, _, eargs, sargs, _ = workflow

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected evaluation during resume")

    monkeypatch.setattr(env, "policy", unexpected)
    monkeypatch.setattr(env, "envelope_seed", unexpected)
    monkeypatch.setattr(run_shifts, "shift_seed", unexpected)
    for root, fn, args in ((e, env.main, eargs), (s, run_shifts.main, sargs)):
        original = stamps(root)
        with pytest.raises(FileExistsError):
            fn(args)
        with pytest.raises(ValueError, match="Incompatible"):
            fn(args + ["--resume", "--repeats", "2"])
        fn(args + ["--resume"])
        assert stamps(root) == original


def test_smoke_render(workflow):
    _, _, out, _, _, argv = workflow
    figures.main(argv)
    assert env.read(out/"manifest.json")["backend"].lower() == "agg"
    for name in figures.FILES:
        for ext in ("pdf", "png"):
            assert (out / f"{name}.{ext}").stat().st_size > 1000
    assert (out/"tables/summary_metrics.csv").stat().st_size > 100
    tex = (out/"tables/summary_metrics.tex").read_text(encoding="utf-8")
    assert "None" not in tex and "--" in tex and r"\toprule" in tex
