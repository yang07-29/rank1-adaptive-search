from pathlib import Path
import importlib.util
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from fieldlab.portable import convert


@skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "Export needs torch and safetensors",
)
class PortableTests(TestCase):
    def test_laptop_cast_including_cross_file_guard(self):
        from safetensors.torch import save_file, load_file
        import torch

        with TemporaryDirectory() as d:
            source, target = Path(d) / "src.safetensors", Path(d) / "dst.safetensors"
            values = dict(weight=torch.linspace(-5.1, 3.2, 241), matrix=torch.eye(6))
            save_file(values, source)
            with self.assertRaises(ValueError):
                convert(source, target, ["weight"])
            stats = convert(source, target, list(values))
            self.assertEqual(stats, {"tensors": 2, "elements": 277, "bytes": 554})
            copy = load_file(target)
            for key, value in values.items():
                self.assertTrue(torch.equal(value.to(torch.bfloat16), copy[key]))
            with self.assertRaises(ValueError):
                convert(source, target, list(values))
