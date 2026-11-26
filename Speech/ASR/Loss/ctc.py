"""Connectionist Temporal Classification loss for automatic speech recognition."""

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


TensorOrSequence = Union[torch.Tensor, Sequence[torch.Tensor]]


class CTCLoss(nn.Module):
    """PyTorch CTC loss with convenient length and target handling.

    Args:
        blank: Index of the CTC blank symbol.
        reduction: One of ``"none"``, ``"mean"``, or ``"sum"``.
        zero_infinity: Whether infinite losses are replaced with zero.
        apply_log_softmax: Apply ``log_softmax`` to logits. If false,
            ``log_probs`` are expected.
        batch_first: Whether ``log_probs`` is shaped ``(N, T, C)``.
    """

    def __init__(
        self,
        blank: int = 0,
        reduction: str = "mean",
        zero_infinity: bool = False,
        apply_log_softmax: bool = False,
        batch_first: bool = False,
    ) -> None:
        super().__init__()
        if reduction not in ("none", "mean", "sum"):
            raise ValueError(
                "reduction must be one of 'none', 'mean', or 'sum'"
            )

        self.blank = blank
        self.reduction = reduction
        self.zero_infinity = zero_infinity
        self.apply_log_softmax = apply_log_softmax
        self.batch_first = batch_first
        self._loss = nn.CTCLoss(
            blank=blank,
            reduction=reduction,
            zero_infinity=zero_infinity,
        )

    def forward(
        self,
        log_probs: torch.Tensor,
        targets: TensorOrSequence,
        input_lengths: Optional[TensorOrSequence] = None,
        target_lengths: Optional[TensorOrSequence] = None,
    ) -> torch.Tensor:
        """Compute CTC loss.

        ``log_probs`` may be shaped ``(T, N, C)`` or ``(N, T, C)``.
        Targets may be a padded ``(N, S)`` tensor or a flat tensor.
        If lengths are omitted, they default to the complete inputs.
        """
        if log_probs.ndim != 3:
            raise ValueError(
                "log_probs must have shape (T, N, C) or (N, T, C)"
            )

        # PyTorch's native CTC interface requires time-first tensors.
        if self.batch_first:
            input_tensor = log_probs.transpose(0, 1)
        else:
            input_tensor = log_probs

        input_length_tensor = self._length_tensor(
            input_lengths,
            input_tensor.shape[1],
            input_tensor.shape[0],
            "input_lengths",
            input_tensor.device,
        )

        if isinstance(targets, (list, tuple)):
            target_tensors = [
                target.detach().to(dtype=torch.long)
                for target in targets
            ]
            if not target_tensors:
                raise ValueError("targets cannot be an empty sequence")
            target_lengths_from_sequence = torch.as_tensor(
                [target.numel() for target in target_tensors],
                dtype=torch.long,
            )
            target_tensor = torch.nn.utils.rnn.pad_sequence(
                target_tensors,
                batch_first=True,
                padding_value=self.blank,
            ).to(device=log_probs.device)
        elif isinstance(targets, torch.Tensor):
            target_tensor = targets
        else:
            raise TypeError("targets must be a tensor or a sequence of tensors")

        target_tensor = target_tensor.to(
            device=log_probs.device,
            dtype=torch.long,
        )

        if target_tensor.ndim == 1:
            if target_lengths is not None:
                target_length_tensor = self._length_tensor(
                    target_lengths,
                    target_tensor.numel(),
                    target_tensor.numel(),
                    "target_lengths",
                    target_tensor.device,
                )
            else:
                target_length_tensor = torch.tensor(
                    [target_tensor.numel()],
                    dtype=torch.long,
                    device=target_tensor.device,
                )
        elif target_tensor.ndim == 2:
            if target_lengths is not None:
                target_length_tensor = self._length_tensor(
                    target_lengths,
                    target_tensor.shape[0],
                    target_tensor.shape[1],
                    "target_lengths",
                    target_tensor.device,
                )
            elif isinstance(targets, (list, tuple)):
                target_length_tensor = target_lengths_from_sequence
                target_length_tensor = target_length_tensor.to(
                    target_tensor.device
                )
            else:
                target_length_tensor = torch.full(
                    (target_tensor.shape[0],),
                    target_tensor.shape[1],
                    dtype=torch.long,
                    device=target_tensor.device,
                )
        else:
            raise ValueError("targets must be a 1-D or 2-D tensor")

        if self.apply_log_softmax:
            input_tensor = F.log_softmax(input_tensor, dim=-1)

        return self._loss(
            input_tensor,
            target_tensor,
            input_length_tensor,
            target_length_tensor,
        )

    @staticmethod
    def _length_tensor(
        lengths: Optional[TensorOrSequence],
        batch_or_default: int,
        default_value: int,
        name: str,
        device: torch.device,
    ) -> torch.Tensor:
        if lengths is None:
            return torch.full(
                (batch_or_default,),
                default_value,
                dtype=torch.long,
                device=device,
            )

        if isinstance(lengths, torch.Tensor):
            result = lengths
        elif isinstance(lengths, (list, tuple)):
            result = torch.as_tensor(lengths, dtype=torch.long)
        else:
            raise TypeError(f"{name} must be a tensor or a sequence")

        if result.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return result.to(device=device, dtype=torch.long)


# Short alias used by some ASR implementations.
CTC = CTCLoss


def ctc_loss(
    log_probs: torch.Tensor,
    targets: TensorOrSequence,
    input_lengths: Optional[TensorOrSequence] = None,
    target_lengths: Optional[TensorOrSequence] = None,
    blank: int = 0,
    reduction: str = "mean",
    zero_infinity: bool = False,
    apply_log_softmax: bool = False,
    batch_first: bool = False,
) -> torch.Tensor:
    """Functional convenience wrapper around :class:`CTCLoss`."""
    loss = CTCLoss(
        blank=blank,
        reduction=reduction,
        zero_infinity=zero_infinity,
        apply_log_softmax=apply_log_softmax,
        batch_first=batch_first,
    )
    return loss(
        log_probs,
        targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
    )

