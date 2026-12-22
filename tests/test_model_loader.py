import tempfile
import unittest
from pathlib import Path

from src.model_loader import find_model_path


class FindModelPathTests(unittest.TestCase):
    def test_prefers_non_empty_artifact_in_model_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            preferred = model_dir / "best_model.pkl"
            preferred.write_bytes(b"model")
            (root / "best_model_XGBoost.pkl").write_bytes(b"fallback")
            self.assertEqual(find_model_path(model_dir, root), preferred)

    def test_falls_back_to_repository_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "best_model.pkl").touch()
            fallback = root / "best_model_XGBoost.pkl"
            fallback.write_bytes(b"model")
            self.assertEqual(find_model_path(model_dir, root), fallback)

    def test_ignores_empty_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "best_model.pkl").touch()
            with self.assertRaises(FileNotFoundError):
                find_model_path(model_dir, root)

    def test_reports_missing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "No non-empty best_model"):
                find_model_path(root / "model", root)


if __name__ == "__main__":
    unittest.main()
