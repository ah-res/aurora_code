import math
from types import SimpleNamespace

import torch
from torch import nn

from py_scripts import nevergrad_nqs_search as ngs
from aurora_mkct.nqs import _base
from aurora_mkct.nqs.optimizer.utils import LogKey


def test_energy_probe_dipole_series_falls_back_to_empty_list(monkeypatch):
    import aurora_mkct.nqs.utils.system as system

    def exits(*args, **kwargs):
        raise SystemExit(1)

    monkeypatch.setattr(system, "load_dipole_series", exits)

    assert ngs.load_energy_probe_dipole_series("missing") == []


def _model():
    model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index != 1)
    return model


def test_main_and_lut_learning_rates_are_applied_to_param_groups():
    model = _model()
    parameters = list(model.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": [parameters[0]], "lr": 1e-3},
            {"params": [parameters[2]], "lr": 1e-2},
        ]
    )

    ngs.set_optimizer_learning_rates(optimizer, lr=0.003, lr_lut=0.007)

    assert ngs.optimizer_learning_rates(optimizer) == [0.003, 0.007]


def test_missing_lut_learning_rate_sets_all_groups_to_main_rate():
    model = _model()
    parameters = list(model.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": [parameters[0]], "lr": 1e-3},
            {"params": [parameters[2]], "lr": 1e-2},
        ]
    )

    ngs.set_optimizer_learning_rates(optimizer, lr=0.004, lr_lut=None)

    assert ngs.optimizer_learning_rates(optimizer) == [0.004, 0.004]


def test_relative_global_norm_perturbation_is_reproducible_and_trainable_only():
    torch.manual_seed(123)
    model_a = _model()
    model_b = _model()
    model_b.load_state_dict(model_a.state_dict())
    frozen_before = model_a[0].bias.detach().clone()

    info_a = ngs.relative_global_norm_perturbation(model_a, 1e-3, seed=77)
    info_b = ngs.relative_global_norm_perturbation(model_b, 1e-3, seed=77)

    for param_a, param_b in zip(model_a.parameters(), model_b.parameters()):
        torch.testing.assert_close(param_a, param_b)
    torch.testing.assert_close(model_a[0].bias, frozen_before)
    assert math.isclose(info_a["relative_delta_norm"], 1e-3, rel_tol=1e-10)
    assert info_a["relative_delta_norm"] == info_b["relative_delta_norm"]


def test_resolve_sampling_defaults_scales_with_sector_size():
    assert ngs.resolve_sampling_defaults(4) == {
        "n_samps": 1000,
        "n_samps_max": 10000,
        "n_unq_samps_min": 2,
        "n_unq_samps_max": 4,
    }
    assert ngs.resolve_sampling_defaults(36) == {
        "n_samps": 1800,
        "n_samps_max": 18000,
        "n_unq_samps_min": 18,
        "n_unq_samps_max": 36,
    }
    assert ngs.resolve_sampling_defaults(400) == {
        "n_samps": 20000,
        "n_samps_max": 200000,
        "n_unq_samps_min": 200,
        "n_unq_samps_max": 400,
    }


def test_resolve_sampling_defaults_preserves_explicit_overrides():
    assert ngs.resolve_sampling_defaults(
        400,
        n_samps=123,
        n_samps_max=456,
        n_unq_samps_min=7,
        n_unq_samps_max=89,
    ) == {
        "n_samps": 123,
        "n_samps_max": 456,
        "n_unq_samps_min": 7,
        "n_unq_samps_max": 89,
    }


def test_failed_trial_metrics_and_best_selection():
    failed = ngs.failed_trial_metrics("boom", trial_index=3, repeat_index=1)
    assert failed["status"] == "failed"
    assert failed["loss"] == ngs.FAILED_TRIAL_LOSS

    best = ngs.select_best_trial(
        [
            failed,
            {"status": "success", "loss": -1.0, "candidate": {"lr": 1e-3}},
            {"status": "success", "loss": -2.0, "candidate": {"lr": 2e-3}},
        ]
    )
    assert best["candidate"] == {"lr": 2e-3}


def test_write_summary_pdf_handles_success_and_failed_trials(tmp_path):
    records = [
        {
            "status": "success",
            "trial_index": 0,
            "loss": -2.1,
            "evaluated_mean_energy": -2.1,
            "evaluated_energy_standard_error": 0.01,
            "local_energy_variance": 1e-4,
            "minimum_training_energy": -2.2,
            "final_training_energy": -2.15,
            "training_curve": [
                {"step": 1, "value": -2.0},
                {"step": 2, "value": -2.15},
            ],
            "repeat_loss_std": 0.0,
            "candidate": {
                "lr": 1e-3,
                "lr_lut": 2e-3,
                "reset_optimizer": False,
                "noise_scale": 1e-4,
                "probe_epochs": 100,
            },
        },
        {
            "status": "failed",
            "trial_index": 1,
            "loss": ngs.FAILED_TRIAL_LOSS,
            "candidate": {
                "lr": 3e-3,
                "lr_lut": 4e-3,
                "reset_optimizer": True,
                "noise_scale": 0.0,
                "probe_epochs": 200,
            },
            "error": "boom",
        },
    ]
    summary = {
        "best": records[0],
        "num_trials": 2,
        "num_successful": 1,
        "failed_trial_loss": ngs.FAILED_TRIAL_LOSS,
    }
    args = SimpleNamespace(
        molecule="molecules/H2_2_sto3g_4_4_pyscf",
        base_checkpoint="base.pth",
        out=tmp_path,
        optimizer="NGOpt",
        budget=2,
        base_seed=111,
        repeats_per_candidate=1,
        uncertainty_weight=0.0,
    )
    report = tmp_path / "summary.pdf"

    assert ngs.write_summary_pdf(report, records, summary, args) == str(report)
    assert report.exists()
    assert report.stat().st_size > 0


def test_training_metrics_records_full_local_energy_curve():
    opt = SimpleNamespace(
        log={
            LogKey.E_LOC: [(1, -2.0), (2, -2.2), (3, -2.1)],
            LogKey.E_LOC_VAR: [(1, 0.3), (2, 0.2), (3, 0.1)],
            LogKey.N_UNIQUE_SAMP: [(1, 10), (2, 11), (3, 12)],
        }
    )

    metrics = ngs.training_metrics(opt)

    assert metrics["minimum_training_energy"] == -2.2
    assert metrics["final_training_energy"] == -2.1
    assert metrics["training_curve"] == [
        {"step": 1, "value": -2.0},
        {"step": 2, "value": -2.2},
        {"step": 3, "value": -2.1},
    ]
    assert metrics["training_variance_curve"][-1] == {"step": 3, "value": 0.1}
    assert metrics["training_unique_samples_curve"][-1] == {"step": 3, "value": 12.0}


def test_report_pdf_cli_defaults_can_be_disabled_or_customized():
    parser = ngs.build_arg_parser()

    disabled = parser.parse_args(
        [
            "--base-checkpoint",
            "base.pth",
            "-m",
            "mol",
            "--no-report-pdf",
        ]
    )
    custom = parser.parse_args(
        [
            "--base-checkpoint",
            "base.pth",
            "-m",
            "mol",
            "--report-pdf",
            "custom/report.pdf",
        ]
    )

    assert disabled.no_report_pdf is True
    assert custom.report_pdf == "custom/report.pdf"


def test_normal_nqs_parser_maps_nevergrad_options_to_search_args():
    parser = _base.get_parser()
    args = parser.parse_args(
        [
            "--nevergrad",
            "--nevergrad_from_scratch",
            "--nevergrad_budget",
            "3",
            "--nevergrad_base_seed",
            "222",
            "--nevergrad_eval_batches",
            "2",
            "--nevergrad_no_report_pdf",
            "--nevergrad_no_baseline_eval",
            "-m",
            "molecules/H2_2_sto3g_4_4_pyscf",
            "-o",
            "ng_out",
            "-n_samps",
            "100",
            "-n_unq_samps_min",
            "10",
            "-n_hid",
            "64",
            "-no_amp_sym",
        ]
    )

    mapped = _base._build_nevergrad_args(args, "ng_out", save_freq=None)

    assert mapped.base_checkpoint is None
    assert mapped.from_scratch is True
    assert mapped.budget == 3
    assert mapped.base_seed == 222
    assert mapped.eval_batches == 2
    assert mapped.no_report_pdf is True
    assert mapped.no_baseline_eval is True
    assert mapped.molecule == "molecules/H2_2_sto3g_4_4_pyscf"
    assert mapped.out == "ng_out"
    assert mapped.n_samps == 100
    assert mapped.n_unq_samps_min == 10
    assert mapped.n_hid == 64
    assert mapped.no_amp_sym is True


def test_copy_checkpoint_bundle_rewrites_wavefunction_sidecar(tmp_path):
    source_wavefunction = tmp_path / "source_naqs.pth"
    source_checkpoint = tmp_path / "source.pt"
    target_checkpoint = tmp_path / "best" / "checkpoint.pt"
    torch.save({"model:state_dict": {"x": torch.tensor([1.0])}}, source_wavefunction)
    torch.save(
        {
            "optimizer:state_dict": {"state": {}},
            "wavefunction:fname": str(source_wavefunction),
        },
        source_checkpoint,
    )

    copied = ngs.copy_checkpoint_bundle(source_checkpoint, target_checkpoint)

    assert copied["checkpoint"] == str(target_checkpoint)
    assert copied["wavefunction_checkpoint"] == str(
        target_checkpoint.with_suffix("")
    ) + "_naqs.pth"
    checkpoint = torch.load(target_checkpoint, weights_only=False)
    assert checkpoint["wavefunction:fname"] == copied["wavefunction_checkpoint"]
    assert torch.load(copied["wavefunction_checkpoint"], weights_only=False)[
        "model:state_dict"
    ]["x"].item() == 1.0
