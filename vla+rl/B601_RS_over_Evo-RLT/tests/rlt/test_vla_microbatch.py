from contextlib import contextmanager, nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from evo_rlt.cli.train_vla import update_policy_microbatched


class ToyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 2, dtype=torch.float64)

    def forward(self, batch):
        per_dim = (self.layer(batch["input"]) - batch["action"]).square().mean(dim=0)
        loss = per_dim.mean()
        return loss, {"loss": loss.item(), "loss_per_dim": per_dim.detach().tolist()}


class CPUAccelerator:
    gradient_accumulation_steps = 1

    def __init__(self):
        self.no_sync_calls = 0

    @contextmanager
    def no_sync(self, policy):
        self.no_sync_calls += 1
        yield

    def autocast(self):
        return nullcontext()

    def backward(self, loss):
        loss.backward()

    def clip_grad_norm_(self, parameters, norm):
        return torch.nn.utils.clip_grad_norm_(parameters, norm)

    def unwrap_model(self, policy, **kwargs):
        return policy


@pytest.mark.parametrize("microbatch_size", [1, 3, 4, 8, 12])
@pytest.mark.parametrize("clip_norm", [0, 0.1])
def test_microbatches_match_full_batch_update_and_schedule(microbatch_size, clip_norm):
    torch.manual_seed(42)
    reference = ToyPolicy()
    policy = deepcopy(reference)
    batch = {"input": torch.randn(8, 3, dtype=torch.float64),
             "action": torch.randn(8, 2, dtype=torch.float64)}
    full_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    accelerator = CPUAccelerator()

    for _ in range(2):
        full_loss, full_outputs = reference(batch)
        full_loss.backward()
        if clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(reference.parameters(), clip_norm)
        full_optimizer.step()
        full_optimizer.zero_grad()
        metrics = SimpleNamespace()
        metrics, outputs = update_policy_microbatched(
            metrics, policy, batch, optimizer, clip_norm, accelerator,
            lr_scheduler=scheduler, microbatch_size=microbatch_size,
        )
        assert metrics.loss == pytest.approx(full_loss.item(), abs=1e-7)
        assert outputs["loss"] == pytest.approx(full_outputs["loss"], abs=1e-12)
        assert outputs["loss_per_dim"] == pytest.approx(full_outputs["loss_per_dim"], abs=1e-12)
        for actual, expected in zip(policy.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        full_optimizer.param_groups[0]["lr"] *= 0.5

    assert scheduler.last_epoch == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0025)
    assert accelerator.no_sync_calls == 2 * ((7 // microbatch_size))


def test_external_accumulation_is_rejected_to_avoid_double_scaling():
    accelerator = CPUAccelerator()
    accelerator.gradient_accumulation_steps = 2
    with pytest.raises(ValueError, match="external Accelerator"):
        update_policy_microbatched(
            None, None, None, None, 1, accelerator, microbatch_size=2
        )
