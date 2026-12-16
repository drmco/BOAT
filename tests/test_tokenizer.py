import tempfile
import unittest
from pathlib import Path

from boat.tokenizer import ByteBPETokenizer


class TokenizerTests(unittest.TestCase):
    def test_round_trip_utf8(self):
        tokenizer = ByteBPETokenizer.train(
            ["hello hello world", "print('boat')", "Kerala മലയാളം"],
            vocab_size=300,
        )
        sample = "print('hello') — മലയാളം 🚀"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_save_and_load(self):
        tokenizer = ByteBPETokenizer.train(["abc abc abc", "def def"], vocab_size=270)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = ByteBPETokenizer.load(path)
            self.assertEqual(restored.vocab_size, tokenizer.vocab_size)
            self.assertEqual(restored.decode(restored.encode("abc def")), "abc def")

    def test_empty_training_data_fails(self):
        with self.assertRaises(ValueError):
            ByteBPETokenizer.train(["", "  "], vocab_size=260)


if __name__ == "__main__":
    unittest.main()
