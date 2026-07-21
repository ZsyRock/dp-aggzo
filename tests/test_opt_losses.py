from pathlib import Path
from types import SimpleNamespace
import sys

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "opt"))

from src.utils import forward_wrap_with_option_len_dpzero  # noqa: E402


class _FakeCausalLM:
    def __init__(self, logits: torch.Tensor):
        self._logits = logits
        self.config = SimpleNamespace(pad_token_id=0, vocab_size=logits.shape[-1])

    def original_forward(self, input_ids, **kwargs):
        return CausalLMOutputWithPast(logits=self._logits)


def test_variable_option_groups_return_one_private_loss_per_example() -> None:
    input_ids = torch.tensor(
        [
            [1, 2, 3],
            [1, 2, 4],
            [1, 2, 3],
            [1, 2, 4],
            [1, 2, 5],
        ]
    )
    logits = torch.arange(5 * 3 * 7, dtype=torch.float32).reshape(5, 3, 7) / 20
    model = _FakeCausalLM(logits)

    output = forward_wrap_with_option_len_dpzero(
        model,
        input_ids=input_ids,
        labels=torch.tensor([1, 1, 2, 2, 2]),
        option_len=[1, 1, 1, 1, 1],
        num_options=[2, 2, 3, 3, 3],
        return_dict=True,
        dpzero=True,
    )

    assert output.loss.shape == (2,)
    assert bool(torch.isfinite(output.loss).all())
