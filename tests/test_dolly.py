import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from fedlora.dolly import load_dolly, prepare_dolly


class DollySplitTests(unittest.TestCase):
    def test_seeded_split_covers_cleaned_rows_with_exact_client_quotas(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            source = root / "source.jsonl"
            rows = [
                {"instruction": f"Prompt {i}", "context": "", "response": "Example.", "category": str(i % 5)}
                for i in range(1000)
            ]
            rows.append({**rows[0], "response": "A second response to the same prompt."})
            source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            options = dict(source=source, seed=17, alpha=0.2, global_fraction=0.1, client_fraction=0.1)
            first = prepare_dolly(root / "first", **options)
            prepare_dolly(root / "repeat", **options)
            self.assertEqual(
                (root / "first" / "splits.json").read_bytes(),
                (root / "repeat" / "splits.json").read_bytes(),
            )
            data = load_dolly(root / "first")
            totals = [len(split.train) + len(split.validation) for split in data.clients]
            self.assertEqual(totals, [450, 225, 135, 63, 27])
            self.assertEqual(Counter(data.rows[i].category for i in data.global_validation), dict.fromkeys("01234", 20))
            self.assertEqual(first["retained_examples"], 1000)

    def test_modified_rows_fail_manifest_verification(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            local = root / "dataset.jsonl"
            rows = [
                {"instruction": str(i), "context": "", "response": "yes", "category": "test"}
                for i in range(100)
            ]
            local.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            prepare_dolly(root, source=None, seed=1, alpha=0.5, global_fraction=0.1, client_fraction=0.1)
            local.write_text(local.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_dolly(root)
