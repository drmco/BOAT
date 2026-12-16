import unittest

import torch

from boat.config import ModelConfig
from boat.model import BOATModel


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = ModelConfig(
            vocab_size=300,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_embd=64,
            dropout=0.0,
        )
        self.model = BOATModel(self.config)

    def test_forward_shapes_and_loss(self):
        inputs = torch.randint(0, 300, (2, 12))
        logits, loss = self.model(inputs, inputs)
        self.assertEqual(tuple(logits.shape), (2, 12, 300))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_generation_preserves_prompt(self):
        self.model.eval()
        prompt = torch.tensor([[1, 2, 3]])
        output = self.model.generate(prompt.clone(), max_new_tokens=4)
        self.assertEqual(tuple(output.shape), (1, 7))
        self.assertTrue(torch.equal(output[:, :3], prompt))

    def test_rejects_sequence_longer_than_context(self):
        inputs = torch.randint(0, 300, (1, 33))
        with self.assertRaises(ValueError):
            self.model(inputs)


if __name__ == "__main__":
    unittest.main()
