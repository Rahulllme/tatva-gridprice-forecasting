import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_pipeline


class TestConfigWrapper(unittest.TestCase):
    def _write_yaml(self, text: str) -> Path:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
        tmp.write(text)
        tmp.flush()
        tmp.close()
        return Path(tmp.name)

    def test_scientific_notation(self) -> None:
        path = self._write_yaml("weight_quantile: 1e-4\n")
        data = run_pipeline._load_simple_yaml(path)
        self.assertAlmostEqual(data["weight_quantile"], 1e-4)

    def test_inline_comments(self) -> None:
        path = self._write_yaml("test_size: 0.2 # holdout\n")
        data = run_pipeline._load_simple_yaml(path)
        self.assertEqual(data["test_size"], 0.2)

    def test_nested_inline_list(self) -> None:
        path = self._write_yaml("model:\n  target_lags: [96, 192]\n")
        data = run_pipeline._load_simple_yaml(path)
        self.assertEqual(data["model"]["target_lags"], [96, 192])

    def test_quoted_strings(self) -> None:
        path = self._write_yaml('label: "price"\nname: \'target\'\n')
        data = run_pipeline._load_simple_yaml(path)
        self.assertEqual(data["label"], "price")
        self.assertEqual(data["name"], "target")

    def test_quoted_string_with_hash(self) -> None:
        path = self._write_yaml('note: "alpha#beta" # keep hash\n')
        data = run_pipeline._load_simple_yaml(path)
        self.assertEqual(data["note"], "alpha#beta")

    def test_quoted_list_items(self) -> None:
        path = self._write_yaml('items: ["a", \'b#c\', 3]\n')
        data = run_pipeline._load_simple_yaml(path)
        self.assertEqual(data["items"], ["a", "b#c", 3])

    def test_unquoted_string(self) -> None:
        path = self._write_yaml("name: target\n")
        data = run_pipeline._load_simple_yaml(path)
        self.assertEqual(data["name"], "target")

    def test_cli_passthrough(self) -> None:
        with patch.object(run_pipeline, "parse_args", return_value="sentinel") as mock_parse:
            with patch.object(run_pipeline, "run_pipeline") as mock_run:
                with patch.object(sys, "argv", ["run_pipeline.py", "--target-market", "RTM", "--n-splits", "5"]):
                    run_pipeline.main()
        mock_parse.assert_called_once()
        mock_run.assert_called_once_with("sentinel")


if __name__ == "__main__":
    unittest.main()
