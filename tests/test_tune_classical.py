"""Bank isolation, objective aggregation, and optional Optuna audit integration."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from eval.spec_margin import MarginResult
from tuning.make_tune_bank import make_tune_bank
from tuning.tune_classical import load_tune_bank, summarize_results, tune_controller


def test_objective_equal_weights_and_patient_standard_deviation():
    patient = np.linspace(-1, 1, 200)
    results = {str(i): SimpleNamespace(margins=MarginResult(patient + i, patient + 2*i,
                                                          patient + 3*i, patient + i))
               for i in range(4)}
    stats = summarize_results(results)
    assert stats["objective"] == pytest.approx(1.5)
    assert stats["std_patient_margin"] == pytest.approx(patient.std())
    assert stats["mean_m_rom"] == pytest.approx(1.5)
    assert stats["mean_m_track"] == pytest.approx(3.)
    assert stats["mean_m_int"] == pytest.approx(4.5)
    assert stats["pass_rate"] == pytest.approx(np.mean([r.margins.margin >= 0 for r in results.values()]))


@pytest.mark.parametrize("corrupt", ["regime", "k_p", "m_f", "T_d_steps"])
def test_tuning_rejects_wrong_bank(tmp_path, corrupt):
    path = tmp_path / "bank.npz"
    original = make_tune_bank(path)
    loaded = load_tune_bank(path)
    np.testing.assert_array_equal(original.patient_matrix(), loaded.patient_matrix())
    with np.load(path) as data:
        fields = {name: data[name].copy() for name in data.files}
    if corrupt == "regime":
        fields[corrupt] = "full"
    elif corrupt == "T_d_steps":
        fields[corrupt] = fields[corrupt].astype(float) + .5
    else:
        fields[corrupt][0] = 100
    np.savez(path, **fields)
    with pytest.raises(ValueError):
        load_tune_bank(path)


def test_optuna_budget_failures_audit_and_gain_export(tmp_path, monkeypatch):
    pytest.importorskip("optuna", reason="Optuna must be installed to exercise real TPE")
    import tuning.tune_classical as tuning
    bank = tmp_path / "bank.npz"
    make_tune_bank(bank)
    calls = []

    def evaluate(controller, params):
        assert params.n_envs == 200
        calls.append(controller.get_config())
        if len(calls) == 2:
            raise ValueError("synthetic numerical failure")
        score = np.full(200, -abs(controller.kp - 50))
        return {str(i): SimpleNamespace(margins=MarginResult(score, score, score, score)) for i in range(4)}

    monkeypatch.setattr(tuning, "evaluate_controller", evaluate)
    out = tmp_path / "audit"
    study = tune_controller("pid_gc", bank, out)
    assert len(study.trials) == 100 and len(calls) == 100
    with (out / "pid_gc_optuna.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 100 and rows[1]["state"] == "FAIL"
    assert [int(r["trial_id"]) for r in rows] == list(range(1, 101))
    audit = json.loads((out / "pid_gc_optuna.json").read_text())
    assert len(audit["trials"]) == 100
    assert audit["trials"][1]["error"] == "ValueError: synthetic numerical failure"
    best = json.loads((out / "pid_gc_best.json").read_text())
    assert best["objective"] == study.best_value
    assert best["gains"]["kp"] == study.best_params["kp"]
    with pytest.raises(FileExistsError):
        tune_controller("pid_gc", bank, out)


def test_smc_optuna_audit_and_gain_export(tmp_path, monkeypatch):
    pytest.importorskip("optuna", reason="Optuna must be installed to exercise real TPE")
    import tuning.tune_classical as tuning
    bank = tmp_path / "bank.npz"
    make_tune_bank(bank)
    calls = []

    def evaluate(controller, params):
        assert params.n_envs == 200
        calls.append(controller.get_config())
        score = np.full(200, -abs(controller.lam - 10))
        return {str(i): SimpleNamespace(margins=MarginResult(score, score, score, score))
                for i in range(4)}

    monkeypatch.setattr(tuning, "evaluate_controller", evaluate)
    monkeypatch.setattr(tuning, "N_TRIALS", 12)
    out = tmp_path / "audit"
    study = tune_controller("smc", bank, out)
    assert len(study.trials) == len(calls) == 12
    with (out / "smc_optuna.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit = json.loads((out / "smc_optuna.json").read_text())
    best = json.loads((out / "smc_best.json").read_text())
    assert len(rows) == len(audit["trials"]) == 12
    assert [int(row["trial_id"]) for row in rows] == list(range(1, 13))
    assert all(row["state"] == "COMPLETE" for row in rows)
    assert all(set(json.loads(row["gains"])) == {"lam", "k_sw", "phi", "inertia_feedforward"}
               for row in rows)
    assert all(type(call["inertia_feedforward"]) is bool for call in calls)
    assert audit["search_bounds"]["lam"] == [1., 30.]
    assert audit["search_bounds"]["inertia_feedforward"] == [True, False]
    assert best["objective"] == study.best_value
    assert best["gains"] == study.best_trial.user_attrs["gains"]
    with pytest.raises(FileExistsError):
        tune_controller("smc", bank, out)
