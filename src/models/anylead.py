from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import nn

from .lead_encoder import SharedLeadEncoder


class AnyLeadECGModel(nn.Module):
    """
    Any-lead ECG classifier.

    Architecture:
        shared per-lead encoder
        + learnable lead identity embeddings
        + CLS token
        + Transformer set aggregation
        + diagnosis head
        + reliability head

    Supports variable numbers of ECG leads through lead_mask.

    This implementation is AMP-safe for mixed precision training.
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 256,
        encoder_channels: Sequence[int] = (64, 128, 256),
        transformer_layers: int = 4,
        attention_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        if embedding_dim % attention_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible "
                "by attention_heads."
            )

        self.embedding_dim = int(
            embedding_dim
        )

        # =====================================================
        # Shared single-lead ECG encoder
        # =====================================================

        self.encoder = SharedLeadEncoder(
            embedding_dim=embedding_dim,
            channels=encoder_channels,
            dropout=dropout,
        )

        # =====================================================
        # Lead identity embeddings
        #
        # IDs:
        # 0  = I
        # 1  = II
        # 2  = III
        # 3  = aVR
        # 4  = aVL
        # 5  = aVF
        # 6  = V1
        # ...
        # 11 = V6
        # =====================================================

        self.lead_embedding = nn.Embedding(
            12,
            embedding_dim,
        )

        # =====================================================
        # Learnable global aggregation token
        # =====================================================

        self.cls_token = nn.Parameter(
            torch.zeros(
                1,
                1,
                embedding_dim,
            )
        )

        # =====================================================
        # Transformer set aggregator
        # =====================================================

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=attention_heads,
            dim_feedforward=(
                embedding_dim * 4
            ),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.aggregator = nn.TransformerEncoder(
            layer,
            num_layers=transformer_layers,
        )

        # =====================================================
        # Output heads
        # =====================================================

        self.norm = nn.LayerNorm(
            embedding_dim
        )

        self.diagnosis_head = nn.Linear(
            embedding_dim,
            num_classes,
        )

        self.reliability_head = nn.Linear(
            embedding_dim,
            num_classes,
        )

        # =====================================================
        # Initialization
        # =====================================================

        nn.init.normal_(
            self.cls_token,
            std=0.02,
        )

    def forward(
        self,
        signals: torch.Tensor,
        lead_ids: torch.Tensor,
        lead_mask: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Parameters
        ----------
        signals:
            Tensor with shape:

                [B, K, T]

            B = batch size
            K = padded number of available leads
            T = ECG samples

        lead_ids:
            Tensor with shape:

                [B, K]

            Contains canonical lead identity IDs.

        lead_mask:
            Boolean Tensor with shape:

                [B, K]

            True  = real lead
            False = padded lead

        Returns
        -------
        diagnosis_logits:
            [B, num_classes]

        reliability_logits:
            [B, num_classes]
        """

        # =====================================================
        # Input validation
        # =====================================================

        if signals.ndim != 3:
            raise ValueError(
                "signals must have shape "
                "[batch, leads, samples]. "
                f"Got {tuple(signals.shape)}"
            )

        if lead_ids.ndim != 2:
            raise ValueError(
                "lead_ids must have shape "
                "[batch, leads]. "
                f"Got {tuple(lead_ids.shape)}"
            )

        if lead_mask.ndim != 2:
            raise ValueError(
                "lead_mask must have shape "
                "[batch, leads]. "
                f"Got {tuple(lead_mask.shape)}"
            )

        bsz, k, length = (
            signals.shape
        )

        if (
            lead_ids.shape[0] != bsz
            or lead_ids.shape[1] != k
        ):
            raise ValueError(
                "lead_ids shape does not "
                "match signals."
            )

        if (
            lead_mask.shape[0] != bsz
            or lead_mask.shape[1] != k
        ):
            raise ValueError(
                "lead_mask shape does not "
                "match signals."
            )

        # Every ECG must contain at least one real lead.
        has_lead = lead_mask.any(
            dim=1
        )

        if not bool(
            has_lead.all()
        ):
            raise ValueError(
                "Every ECG sample must contain "
                "at least one valid lead."
            )

        # =====================================================
        # Flatten:
        #
        # [B, K, T]
        #       ->
        # [B*K, T]
        # =====================================================

        flat_signals = signals.reshape(
            bsz * k,
            length,
        )

        flat_mask = lead_mask.reshape(
            -1
        )

        # =====================================================
        # Encode ONLY real leads
        #
        # Do not process padded channels through the
        # convolutional encoder.
        #
        # IMPORTANT FOR AMP:
        #
        # Under automatic mixed precision, the encoder
        # output may be float16 while the original input
        # signal is float32.
        #
        # Therefore the destination tensor MUST use the
        # encoder output's dtype.
        # =====================================================

        valid_signals = flat_signals[
            flat_mask
        ]

        valid_encoded = self.encoder(
            valid_signals
        )

        # Create destination using encoder output dtype.
        # This fixes:
        #
        # RuntimeError:
        # Index put requires source and destination
        # dtypes match, got Float and Half.
        encoded = torch.zeros(
            (
                bsz * k,
                self.embedding_dim,
            ),
            device=valid_encoded.device,
            dtype=valid_encoded.dtype,
        )

        # Functional index_copy keeps the operation
        # differentiable while placing encoded real leads
        # back into their padded batch positions.
        valid_indices = (
            flat_mask
            .nonzero(
                as_tuple=False
            )
            .squeeze(1)
        )

        encoded = encoded.index_copy(
            0,
            valid_indices,
            valid_encoded,
        )

        # =====================================================
        # Restore batch structure:
        #
        # [B*K, D]
        #       ->
        # [B, K, D]
        # =====================================================

        encoded = encoded.view(
            bsz,
            k,
            self.embedding_dim,
        )

        # =====================================================
        # Lead identity embeddings
        #
        # nn.Embedding parameters are normally float32.
        # During AMP, encoded may be float16.
        #
        # Explicitly cast embeddings so addition is
        # dtype-safe and remains inside mixed precision.
        # =====================================================

        lead_embeddings = (
            self.lead_embedding(
                lead_ids
            )
            .to(
                dtype=encoded.dtype
            )
        )

        tokens = (
            encoded
            + lead_embeddings
        )

        # =====================================================
        # CLS token
        #
        # Cast to the same AMP dtype before concatenation.
        # =====================================================

        cls = (
            self.cls_token
            .to(
                dtype=tokens.dtype
            )
            .expand(
                bsz,
                -1,
                -1,
            )
        )

        tokens = torch.cat(
            [
                cls,
                tokens,
            ],
            dim=1,
        )

        # =====================================================
        # Transformer padding mask
        #
        # False = usable token
        # True  = ignore/padded token
        #
        # CLS is always usable.
        # =====================================================

        cls_mask = torch.zeros(
            bsz,
            1,
            dtype=torch.bool,
            device=lead_mask.device,
        )

        padding_mask = torch.cat(
            [
                cls_mask,
                ~lead_mask,
            ],
            dim=1,
        )

        # =====================================================
        # Transformer aggregation
        # =====================================================

        z = self.aggregator(
            tokens,
            src_key_padding_mask=(
                padding_mask
            ),
        )

        # Use CLS representation.
        pooled = self.norm(
            z[
                :,
                0,
            ]
        )

        # =====================================================
        # Predictions
        # =====================================================

        diagnosis_logits = (
            self.diagnosis_head(
                pooled
            )
        )

        reliability_logits = (
            self.reliability_head(
                pooled
            )
        )

        return (
            diagnosis_logits,
            reliability_logits,
        )