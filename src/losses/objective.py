from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .group_dro import (
    AdaptiveGroupDRO,
)


class TrainingObjective(nn.Module):
    """
    Unified objective supporting:

        ERM
        DomainDRO
        LeadDRO
        Joint Domain x Lead DRO

    Joint group index:

        group =
            domain_id * num_lead_groups
            + lead_group_id
    """

    def __init__(
        self,
        num_domains: int,
        num_lead_groups: int,
        dro_mode: str = "joint",
        dro_eta: float = 0.01,
        dro_ema: float = 0.9,
        reliability_weight: float = 0.25,
        device: torch.device | str = "cpu",
    ):
        super().__init__()

        valid = {
            "erm",
            "domain",
            "lead",
            "joint",
        }

        if dro_mode not in valid:

            raise ValueError(
                "dro_mode must be one of "
                f"{sorted(valid)}"
            )

        if num_domains <= 0:

            raise ValueError(
                "num_domains must "
                "be positive."
            )

        if num_lead_groups <= 0:

            raise ValueError(
                "num_lead_groups must "
                "be positive."
            )

        self.num_domains = int(
            num_domains
        )

        self.num_lead_groups = int(
            num_lead_groups
        )

        self.dro_mode = str(
            dro_mode
        )

        self.reliability_weight = float(
            reliability_weight
        )

        num_groups = {
            "erm": 1,
            "domain": (
                self.num_domains
            ),
            "lead": (
                self.num_lead_groups
            ),
            "joint": (
                self.num_domains
                * self.num_lead_groups
            ),
        }[
            self.dro_mode
        ]

        self.dro = None

        if (
            self.dro_mode
            != "erm"
        ):

            self.dro = (
                AdaptiveGroupDRO(
                    num_groups=(
                        num_groups
                    ),
                    eta=(
                        dro_eta
                    ),
                    ema=(
                        dro_ema
                    ),
                    device=device,
                )
            )

    def _group_ids(
        self,
        domain_ids: torch.Tensor,
        lead_group_ids: torch.Tensor,
    ) -> torch.Tensor:

        domain_ids = (
            domain_ids.long()
        )

        lead_group_ids = (
            lead_group_ids.long()
        )

        if (
            self.dro_mode
            == "domain"
        ):

            return domain_ids

        if (
            self.dro_mode
            == "lead"
        ):

            return (
                lead_group_ids
            )

        if (
            self.dro_mode
            == "joint"
        ):

            return (
                domain_ids
                * self.num_lead_groups
                + lead_group_ids
            )

        return torch.zeros_like(
            domain_ids
        )

    def forward(
        self,
        diagnosis_logits: torch.Tensor,
        reliability_logits: torch.Tensor,
        targets: torch.Tensor,
        domain_ids: torch.Tensor,
        lead_group_ids: torch.Tensor,
        threshold: float = 0.5,
        train_reliability: bool = True,
    ) -> Tuple[
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:

        if (
            diagnosis_logits.shape
            != targets.shape
        ):

            raise ValueError(
                "diagnosis_logits and "
                "targets must have "
                "identical shapes."
            )

        # ====================================================
        # MULTI-LABEL DIAGNOSIS LOSS
        # ====================================================

        per_label = (
            F.binary_cross_entropy_with_logits(
                diagnosis_logits,
                targets,
                reduction="none",
            )
        )

        # One scalar diagnosis loss per ECG.
        per_sample = (
            per_label.mean(
                dim=1
            )
        )

        stats: Dict[
            str,
            torch.Tensor,
        ] = {}

        # ====================================================
        # ERM / GROUP DRO
        # ====================================================

        if (
            self.dro_mode
            == "erm"
        ):

            diagnosis_loss = (
                per_sample.mean()
            )

        else:

            assert (
                self.dro
                is not None
            )

            group_ids = (
                self._group_ids(
                    domain_ids,
                    lead_group_ids,
                )
            )

            (
                diagnosis_loss,
                dro_stats,
            ) = self.dro(
                per_sample,
                group_ids,
            )

            stats.update(
                dro_stats
            )

        total = (
            diagnosis_loss
        )

        stats[
            "diagnosis_loss"
        ] = (
            diagnosis_loss
            .detach()
        )

        # ====================================================
        # DIAGNOSIS-SPECIFIC RELIABILITY
        #
        # Disabled in the 72 core classification runs.
        # It can be trained later without changing the core
        # comparison.
        # ====================================================

        if (
            train_reliability
            and self.reliability_weight
            > 0.0
        ):

            with torch.no_grad():

                probs = torch.sigmoid(
                    diagnosis_logits
                )

                preds = (
                    probs
                    >= threshold
                ).float()

                reliability_targets = (
                    preds
                    == targets
                ).float()

            reliability_loss = (
                F.binary_cross_entropy_with_logits(
                    reliability_logits,
                    reliability_targets,
                )
            )

            total = (
                total
                + self.reliability_weight
                * reliability_loss
            )

            stats[
                "reliability_loss"
            ] = (
                reliability_loss
                .detach()
            )

        stats[
            "total_loss"
        ] = (
            total.detach()
        )

        return (
            total,
            stats,
        )