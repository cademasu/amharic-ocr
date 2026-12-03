"""Small autoregressive attention head for the existing CRNN."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .model import CRNN


class AttentionCRNN(CRNN):
    def __init__(self, classes: int, hidden_size: int = 64, decoder_size: int = 64):
        super().__init__(classes, hidden_size)
        self.bos = classes
        self.eos = classes + 1
        self.embedding = nn.Embedding(classes + 2, decoder_size, padding_idx=0)
        self.decoder = nn.GRU(decoder_size, decoder_size, batch_first=True)
        self.keys = nn.Linear(2 * hidden_size, decoder_size, bias=False)
        self.readout = nn.Linear(2 * hidden_size + decoder_size, classes + 2)
        self.scale = decoder_size ** -0.5

    def memory(self, encoded, lengths):
        values = encoded.transpose(0, 1)
        positions = torch.arange(values.shape[1], device=values.device)
        mask = positions >= lengths.to(values.device)[:, None]
        return values, self.keys(values).transpose(1, 2), mask

    def attend(self, queries, memory):
        values, keys, mask = memory
        scores = (queries @ keys) * self.scale
        weights = scores.masked_fill(mask[:, None, :], -torch.inf).softmax(dim=-1)
        return self.readout(torch.cat((queries, weights @ values), dim=-1))

    def teacher_forced(self, memory, targets, target_lengths):
        lines = targets.split(target_lengths.tolist())
        inputs = pad_sequence([torch.cat((line.new_tensor([self.bos]), line)) for line in lines],
                              batch_first=True)
        labels = pad_sequence([torch.cat((line, line.new_tensor([self.eos]))) for line in lines],
                              batch_first=True)
        device = memory[0].device
        queries, _ = self.decoder(self.embedding(inputs.to(device)))
        return self.attend(queries, memory), labels.to(device)

    def forward_with_attention(self, images, widths, targets, target_lengths):
        encoded, lengths = self.encode(images, widths)
        logits, labels = self.teacher_forced(self.memory(encoded, lengths), targets, target_lengths)
        counts = target_lengths.to(logits.device) + 1
        token_loss = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=0, reduction="none")
        attention_loss = (token_loss.sum(dim=1) / counts).mean()
        return self.classifier(encoded).log_softmax(dim=-1), lengths, attention_loss

    def attention_greedy(self, memory, lengths, vocabulary):
        """Decode without labels. Bound each line by its valid CTC time steps."""
        device = memory[0].device
        limit = lengths.to(device)
        token = torch.full((len(lengths), 1), self.bos, dtype=torch.long, device=device)
        finished = torch.zeros(len(lengths), dtype=torch.bool, device=device)
        hidden = None
        emitted = []
        for step in range(int(lengths.max())):
            queries, hidden = self.decoder(self.embedding(token), hidden)
            scores = self.attend(queries, memory)[:, 0]
            scores[:, 0] = scores[:, self.bos] = -torch.inf
            chosen = scores.argmax(dim=-1)
            finished |= (chosen == self.eos) | (step >= limit)
            chosen = chosen.masked_fill(finished, self.eos)
            emitted.append(chosen)
            if bool(finished.all()):
                break
            token = chosen[:, None]
        characters = {value: char for char, value in vocabulary.items()}
        return [
            "".join(characters.get(index, "�") for index in line if index != self.eos)
            for line in torch.stack(emitted, dim=1).tolist()
        ]
