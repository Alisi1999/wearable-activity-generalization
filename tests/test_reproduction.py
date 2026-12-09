import json
from pathlib import Path
import shutil
import tempfile
import unittest

from reproduce_results import verify_artifacts


class ReproductionTests(unittest.TestCase):
    def test_changed_model_score_fails_verification(self):
        reference = Path(__file__).resolve().parents[1] / "results"
        with tempfile.TemporaryDirectory() as temporary:
            generated = Path(temporary)
            shutil.copytree(reference, generated, dirs_exist_ok=True)
            comparison = generated / "model_comparison.json"
            records = json.loads(comparison.read_text())
            records[0]["mean_fold_macro_f1"] += 0.01
            comparison.write_text(json.dumps(records, indent=2) + "\n")
            with self.assertRaisesRegex(RuntimeError, "artifact mismatch for model_comparison.json"):
                verify_artifacts(generated, reference)
