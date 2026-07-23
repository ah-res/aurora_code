import torch
from torch import nn

from snqs_kpm.nqs.optimizer.energy import OptimizerBase


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Linear(2, 1, bias=False)
        self.lut = nn.Linear(2, 1, bias=False)

    def forward(self, x):
        return self.main(x) + self.lut(x)


class _ToyWavefunction:
    def __init__(self):
        self.model = _ToyModel()

    def parameters(self, group_idx=None):
        if group_idx is None or group_idx == -1:
            return self.model.parameters()
        if group_idx == 0:
            return list(self.model.main.parameters())
        if group_idx == 1:
            return list(self.model.lut.parameters())
        raise NotImplementedError()


class _OptimizerResetHarness(OptimizerBase):
    def __init__(self, wavefunction):
        self.wavefunction = wavefunction
        self.optimizer_callable = torch.optim.Adam
        self.optimizer_args = [
            {
                "lr": 0.1,
                "betas": (0.9, 0.99),
                "weight_decay": 0,
                "eps": 1e-15,
                "amsgrad": False,
            },
            {"lr": 0.01},
        ]
        self.scheduler_callable = None
        self.scheduler_args = None
        self.grad_clip_memory_length = 50
        self.reset_optimizer()

    def solve_H(self, states_idx=None):
        raise NotImplementedError()

    def pre_train(self):
        raise NotImplementedError()

    def run(self):
        raise NotImplementedError()


def _all_parameters(wavefunction):
    return list(wavefunction.model.parameters())


def _training_step(harness):
    x = torch.tensor([[1.0, -2.0], [0.5, 1.0]])
    target = torch.tensor([[0.25], [-0.75]])
    harness.optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(harness.wavefunction.model(x), target)
    loss.backward()
    harness.optimizer.step()
    return loss.item()


def _adam_steps(optimizer):
    steps = []
    for state in optimizer.state.values():
        step = state["step"]
        steps.append(step.item() if torch.is_tensor(step) else step)
    return steps


def test_reset_optimizer_preserves_parameters_and_clears_adam_state():
    torch.manual_seed(20260723)
    wavefunction = _ToyWavefunction()
    harness = _OptimizerResetHarness(wavefunction)

    _training_step(harness)
    assert harness.optimizer.state
    assert all(step > 0 for step in _adam_steps(harness.optimizer))

    parameters = _all_parameters(wavefunction)
    parameter_ids = [id(parameter) for parameter in parameters]
    parameter_values = [parameter.detach().clone() for parameter in parameters]
    old_optimizer = harness.optimizer

    harness.reset_optimizer()

    reset_parameters = _all_parameters(wavefunction)
    assert [id(parameter) for parameter in reset_parameters] == parameter_ids
    for before, after in zip(parameter_values, reset_parameters):
        torch.testing.assert_close(after, before, rtol=0, atol=0)

    assert harness.optimizer is not old_optimizer
    assert len(harness.optimizer.state) == 0

    _training_step(harness)
    updated_parameters = _all_parameters(wavefunction)
    assert any(
        not torch.equal(after, before)
        for before, after in zip(parameter_values, updated_parameters)
    )
    assert harness.optimizer.state
    assert all(step == 1 for step in _adam_steps(harness.optimizer))
