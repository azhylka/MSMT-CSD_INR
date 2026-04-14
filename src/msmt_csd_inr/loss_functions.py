from typing import Callable
from functools import partial
import torch.nn


def neg_con_mse_loss(
    output: torch.Tensor,
    labels: torch.Tensor,
    neg_values: torch.Tensor,
    _lambda: torch.Tensor,
    *args,
    **kwargs
) -> torch.Tensor:
    loss = ((output - labels) ** 2).sum(dim=1).mean()
    loss += (neg_values**2).sum(dim=1).mean() * 1
    return loss


def neg_con_mse_loss_ms(
    output: torch.Tensor,
    labels: torch.Tensor,
    neg_values: torch.Tensor,
    _lambda: torch.Tensor,
    *args,
    n_non_b0_shells: int = 2,
    **kwargs
) -> torch.Tensor:
    # Weight b0 so it contributes equally to the loss as one average non-b0 shell.
    # n_non_b0_shells must be passed at construction time via functools.partial.
    n_non_b0_grads = labels.shape[-1] - 1          # total non-b0 columns
    n_grads = n_non_b0_grads / n_non_b0_shells      # average directions per shell
    loss = (output - labels) ** 2
    loss[:, -1] = loss[:, -1] * n_grads             # upweight the single b0 column
    loss = loss.sum(dim=1).mean()
    loss += (neg_values**2).sum(dim=1).mean() * 1
    return loss


def create_neg_con_mse_loss(cfg: dict, *args, **kwargs) -> Callable:
    _lambda = torch.tensor(cfg["train_cfg"]["lambda"], dtype=torch.float)
    return partial(neg_con_mse_loss, _lambda=_lambda)


def create_neg_con_mse_loss_ms(cfg: dict, *args, **kwargs) -> Callable:
    _lambda = torch.tensor(cfg["train_cfg"]["lambda"], dtype=torch.float)
    bval_delta = cfg.get("bval_delta", 100)
    n_non_b0_shells = sum(1 for s in cfg["shells"] if s >= bval_delta)
    if n_non_b0_shells == 0:
        raise ValueError("No non-b0 shells found in config['shells']. "
                         "Check 'shells' and 'bval_delta' settings.")
    return partial(neg_con_mse_loss_ms, _lambda=_lambda, n_non_b0_shells=n_non_b0_shells)


LOSS_FUNCTIONS = {
    "singleshell_csd_loss": create_neg_con_mse_loss,
    "multishell_csd_loss": create_neg_con_mse_loss_ms,
}


def get_loss_function(cfg: dict, *args, **kwargs) -> Callable:
    constructor = LOSS_FUNCTIONS.get(cfg["loss_function_name"], None)
    if constructor is None:
        raise Exception("Loss function name not recognized")
    return constructor(cfg, args, kwargs)
