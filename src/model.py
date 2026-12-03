"""Convolutional recurrent recognizer for variable-width line images."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def time_steps(width: int | torch.Tensor) -> int | torch.Tensor:
    return (width + 1) // 2


class CRNN(nn.Module):
    def __init__(self, classes: int, hidden_size: int = 64, order_classes: int = 0):
        super().__init__()
        self.first_conv = nn.Conv2d(1, 16, 3, padding=1)
        self.second_conv = nn.Conv2d(16, 32, 3, padding=1)
        self.vertical_pool = nn.MaxPool2d((2, 1))
        self.spatial_pool = nn.MaxPool2d(2, ceil_mode=True)
        self.column_pool = nn.AdaptiveAvgPool2d((4, None))
        self.recurrent = nn.LSTM(32 * 4, hidden_size, bidirectional=True)
        self.classifier = nn.Linear(2 * hidden_size, classes)
        self.order_classifier = nn.Linear(2 * hidden_size, order_classes) if order_classes else None

    def encode(
        self, images: torch.Tensor, widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if widths.shape != (images.shape[0],) or (widths < 1).any() or (widths > images.shape[-1]).any():
            raise ValueError("Expected one valid pixel width per image")
        columns = torch.arange(images.shape[-1], device=images.device)
        padding = columns[None, None, None, :] >= widths.to(images.device)[:, None, None, None]
        # Invert grayscale so white padding becomes zero, then mask features
        # between convolutions to keep valid columns independent of batch padding.
        features = self.vertical_pool(self.first_conv((1 - images).masked_fill(padding, 0)).relu())
        features = self.second_conv(features.masked_fill(padding, 0)).relu()
        features = self.spatial_pool(features.masked_fill(padding, 0))
        features = self.column_pool(features)
        sequence = features.permute(3, 0, 1, 2).flatten(2)
        lengths = time_steps(widths.cpu())
        packed = pack_padded_sequence(sequence, lengths, enforce_sorted=False)
        outputs, _ = self.recurrent(packed)
        outputs, _ = pad_packed_sequence(outputs, total_length=sequence.shape[0])
        return outputs, lengths

    def forward(self, images, widths):
        encoded, lengths = self.encode(images, widths)
        return self.classifier(encoded).log_softmax(dim=-1), lengths

    def forward_with_orders(self, images, widths):
        if self.order_classifier is None:
            raise ValueError("The vowel-order classifier is disabled")
        encoded, lengths = self.encode(images, widths)
        return (self.classifier(encoded).log_softmax(dim=-1), lengths,
                self.order_classifier(encoded).log_softmax(dim=-1))
