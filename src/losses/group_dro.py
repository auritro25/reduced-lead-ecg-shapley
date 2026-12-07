from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn


@dataclass
class DROState:
    weights: torch.Tensor
    ema_losses: torch.Tensor
    seen: torch.Tensor


class AdaptiveGroupDRO(nn.Module):
    """
    Adaptive Group Distributionally Robust Optimization.

    IMPORTANT:
    DRO state is updated ONLY while this module is in
    training mode.

    objective.train()  -> updates weights / EMA
    objective.eval()   -> frozen weights / EMA

    This prevents validation/test leakage into training.
    """

    def __init__(
        self,
        num_groups: int,
        eta: float = 0.01,
        ema: float = 0.9,
        device: torch.device | str = "cpu",
    ):
        super().__init__()

        num_groups = int(num_groups)

        if num_groups <= 0:
            raise ValueError(
                "num_groups must be positive."
            )

        if eta < 0:
            raise ValueError(
                "eta must be >= 0."
            )

        if not (
            0.0 <= ema < 1.0
        ):
            raise ValueError(
                "ema must satisfy "
                "0 <= ema < 1."
            )

        self.num_groups = (
            num_groups
        )

        self.eta = float(
            eta
        )

        self.ema = float(
            ema
        )

        self.register_buffer(
            "weights",
            torch.ones(
                num_groups,
                device=device,
                dtype=torch.float32,
            )
            / float(
                num_groups
            ),
        )

        self.register_buffer(
            "ema_losses",
            torch.zeros(
                num_groups,
                device=device,
                dtype=torch.float32,
            ),
        )

        self.register_buffer(
            "seen",
            torch.zeros(
                num_groups,
                dtype=torch.bool,
                device=device,
            ),
        )

    @torch.no_grad()
    def reset_state(
        self,
    ) -> None:
        """
        Reset DRO weights to uniform initialization.
        """

        self.weights.fill_(
            1.0
            / float(
                self.num_groups
            )
        )

        self.ema_losses.zero_()
        self.seen.zero_()

    @torch.no_grad()
    def _update_state(
        self,
        group_losses: torch.Tensor,
        present: torch.Tensor,
    ) -> None:
        """
        Update EMA group losses and adversarial group weights.

        Called ONLY during training.
        """

        group_losses = (
            group_losses
            .detach()
            .float()
        )

        # Groups encountered for the first time.
        first = (
            present
            & (~self.seen)
        )

        self.ema_losses[
            first
        ] = group_losses[
            first
        ]

        # Previously observed groups.
        old = (
            present
            & self.seen
        )

        self.ema_losses[
            old
        ] = (
            self.ema
            * self.ema_losses[
                old
            ]
            + (
                1.0
                - self.ema
            )
            * group_losses[
                old
            ]
        )

        self.seen |= present

        # Only currently present groups receive a new
        # multiplicative update.
        update = torch.zeros_like(
            self.weights
        )

        update[
            present
        ] = self.ema_losses[
            present
        ]

        self.weights.mul_(
            torch.exp(
                self.eta
                * update
            )
        )

        self.weights.div_(
            self.weights
            .sum()
            .clamp_min(
                1e-12
            )
        )

    def forward(
        self,
        per_sample_loss: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:

        if (
            per_sample_loss.ndim
            != 1
        ):
            raise ValueError(
                "per_sample_loss must "
                "be one-dimensional."
            )

        if (
            group_ids.ndim
            != 1
        ):
            raise ValueError(
                "group_ids must be "
                "one-dimensional."
            )

        if (
            per_sample_loss.shape[0]
            != group_ids.shape[0]
        ):
            raise ValueError(
                "per_sample_loss and "
                "group_ids must have "
                "the same length."
            )

        if (
            per_sample_loss.numel()
            == 0
        ):
            raise ValueError(
                "Empty loss batch."
            )

        group_ids = (
            group_ids
            .long()
        )

        min_group = int(
            group_ids.min().item()
        )

        max_group = int(
            group_ids.max().item()
        )

        if min_group < 0:
            raise ValueError(
                f"Negative group ID: "
                f"{min_group}"
            )

        if (
            max_group
            >= self.num_groups
        ):
            raise ValueError(
                f"Group ID "
                f"{max_group} exceeds "
                f"num_groups="
                f"{self.num_groups}."
            )

        device = (
            per_sample_loss.device
        )

        group_losses = (
            torch.zeros(
                self.num_groups,
                device=device,
                dtype=(
                    per_sample_loss.dtype
                ),
            )
        )

        present = torch.zeros(
            self.num_groups,
            dtype=torch.bool,
            device=device,
        )

        # Calculate mean loss for every group represented
        # in the current mini-batch.
        for g in torch.unique(
            group_ids
        ):

            gi = int(
                g.item()
            )

            mask = (
                group_ids
                == gi
            )

            group_losses[
                gi
            ] = (
                per_sample_loss[
                    mask
                ]
                .mean()
            )

            present[
                gi
            ] = True

        # ====================================================
        # CRITICAL:
        # Update DRO state ONLY during training.
        # ====================================================

        if self.training:

            self._update_state(
                group_losses,
                present,
            )

        # Use only groups represented in this batch.
        active_weights = (
            self.weights
            * present.float()
        )

        denominator = (
            active_weights.sum()
        )

        if (
            denominator.item()
            <= 0
        ):

            loss = (
                per_sample_loss
                .mean()
            )

        else:

            active_weights = (
                active_weights
                / denominator
            )

            loss = torch.sum(
                active_weights
                * group_losses
            )

        stats = {
            "group_losses": (
                group_losses
                .detach()
            ),
            "group_weights": (
                self.weights
                .detach()
                .clone()
            ),
            "ema_losses": (
                self.ema_losses
                .detach()
                .clone()
            ),
            "seen": (
                self.seen
                .detach()
                .clone()
            ),
            "present": (
                present
                .detach()
            ),
        }

        return (
            loss,
            stats,
        )