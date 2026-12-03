import unittest

import torch

from src.attention import AttentionCRNN
from src.ctc import beam_decode, greedy_decode, loss, prefix_search
from src.data import collate_lines
from src.model import CRNN
from src.vowel_order import order_loss, order_vocabulary


class ModelTests(unittest.TestCase):
    def test_attention_is_causal_and_masks_padding(self):
        torch.manual_seed(42)
        model = AttentionCRNN(5, hidden_size=8, decoder_size=8)
        encoded = torch.rand(5, 2, 16, requires_grad=True)
        lengths = torch.tensor([3, 5])
        target_lengths = torch.tensor([1, 2])
        targets = torch.tensor([2, 3, 4])
        original, labels = model.teacher_forced(model.memory(encoded, lengths), targets, target_lengths)
        self.assertEqual(labels.tolist(), [[2, model.eos, 0], [3, 4, model.eos]])
        changed = encoded.detach().clone()
        changed[3:, 0] = 1000
        different, _ = model.teacher_forced(model.memory(changed, lengths),
                                           torch.tensor([2, 2, 2]), target_lengths)
        torch.testing.assert_close(original[0], different[0])
        torch.testing.assert_close(original[1, 0], different[1, 0])
        original.square().mean().backward()
        self.assertGreater(encoded.grad.abs().sum().item(), 0)
        self.assertEqual(encoded.grad[3:, 0].abs().sum().item(), 0)
        self.assertGreater(model.decoder.weight_ih_l0.grad.abs().sum().item(), 0)

    def test_ctc_shallow_fusion_scores_collapsed_prefix(self):
        from math import log

        frames = [(log(0.1), {1: log(0.6), 2: log(0.3)}, None)] * 2
        self.assertEqual(prefix_search(frames, 8), (1,))
        self.assertEqual(prefix_search(frames, 8, lambda _, token: 2 if token == 2 else -2), (2,))
        self.assertEqual(prefix_search(frames, 8, lambda *_: 0, lambda _: 0),
                         prefix_search(frames, 8))

    def test_vowel_orders_preserve_spaces_and_require_repeat_alignment(self):
        mapping = order_vocabulary("ሀለሁሉ ።ቋ")
        self.assertEqual([mapping[char] for char in "ሀለሁሉ"], [1, 1, 2, 2])
        self.assertEqual(len({mapping[char] for char in " ።ቋ"}), 3)
        self.assertTrue(all(mapping[char] >= 9 for char in " ።ቋ"))
        model = CRNN(5, hidden_size=8, order_classes=max(mapping.values()) + 1)
        images = torch.rand(2, 1, 32, 5)
        widths = torch.tensor([3, 5])
        primary, lengths, auxiliary = model.forward_with_orders(images, widths)
        ordinary, _ = model(images, widths)
        torch.testing.assert_close(primary, ordinary)
        target_lengths = torch.tensor([2, 2])
        projected = torch.ones(4, dtype=torch.long)
        self.assertEqual(order_loss(auxiliary[:, :1], projected[:2], lengths[:1],
                                    target_lengths[:1]), (None, 0))
        extra, count = order_loss(auxiliary, projected, lengths, target_lengths)
        self.assertEqual(count, 1)
        extra.backward()
        for parameter in (model.order_classifier.weight, model.recurrent.weight_ih_l0):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertIsNone(model.classifier.weight.grad)

    def test_padding_preserves_valid_logits(self):
        torch.manual_seed(42)
        model = CRNN(4, hidden_size=8).eval()
        short = torch.rand(1, 32, 9)
        long = torch.rand(1, 32, 14)
        targets = torch.tensor([2])
        images, _, widths, _ = collate_lines([(short, targets), (long, targets)])
        with torch.no_grad():
            single, _ = model(short.unsqueeze(0), torch.tensor([9]))
            batch, lengths = model(images, widths)
        self.assertEqual(tuple(batch.shape), (7, 2, 4))
        self.assertEqual(lengths.tolist(), [5, 7])
        torch.testing.assert_close(batch[:5, 0], single[:, 0])
        torch.testing.assert_close(batch.logsumexp(-1), torch.zeros(7, 2), atol=1e-6, rtol=0)

    def test_repeated_labels_require_blank_between_matches(self):
        logits = torch.tensor([[0., 0., 2.], [2., 0., 0.], [0., 0., 2.]], requires_grad=True)
        probabilities = logits.unsqueeze(1).log_softmax(-1)
        targets = torch.tensor([2, 2])
        with self.assertRaisesRegex(ValueError, "alignment is impossible"):
            loss(probabilities, targets, torch.tensor([2]), torch.tensor([2]))
        value = loss(probabilities, targets, torch.tensor([3]), torch.tensor([2]))
        value.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertEqual(greedy_decode(probabilities, torch.tensor([3]), {"ሀ": 2}), ["ሀሀ"])
        self.assertEqual(greedy_decode(probabilities, torch.tensor([2]), {"ሀ": 2}), ["ሀ"])
        self.assertEqual(beam_decode(probabilities, torch.tensor([3]), {"ሀ": 2}), ["ሀሀ"])

    def test_beam_combines_paths_for_the_same_transcript(self):
        probabilities = torch.tensor([[[0.55, 0.45]], [[0.55, 0.45]]]).log()
        lengths = torch.tensor([2])
        self.assertEqual(greedy_decode(probabilities, lengths, {"ሀ": 1}), [""])
        self.assertEqual(beam_decode(probabilities, lengths, {"ሀ": 1}), ["ሀ"])
