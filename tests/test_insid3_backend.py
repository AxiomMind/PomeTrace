"""A1 离线适配层。无需安装 PyTorch 或提供真实数据。"""
import json
import hashlib
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.vision import insid3_backend as backend


class Insid3Checks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.weights = self.root / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

    def test_reject_invalid_patch_grid_before_loading_models(self):
        for size in (0, -16, 513):
            with self.subTest(size=size), self.assertRaises(ValueError):
                backend.Insid3Backend(self.root, self.root, self.weights, size)

    def test_wrong_weight_contents_fail_even_with_right_name(self):
        self.weights.write_bytes(b"bad checkpoint")
        with self.assertRaisesRegex(ValueError, "8aa4cbdd"):
            backend.Insid3Backend(self.root, self.root, self.weights)

    def test_same_prefix_wrong_digest_fails_before_import(self):
        with (patch.object(backend, "sha256", return_value="8aa4cbdd" + "0" * 56),
              patch.object(backend, "_source_sha",
                           side_effect=[backend.INSID3_SHA, backend.DINOV3_SHA]),
              self.assertRaisesRegex(ValueError, "SHA-256")):
            backend.check_assets(self.root, self.root, self.weights)

    def test_missing_weights_do_not_trigger_download(self):
        with self.assertRaises(FileNotFoundError):
            backend.Insid3Backend(self.root, self.root, self.weights)

    def test_checkpoint_digest_on_python_310(self):
        from src.vision.plan import sha256

        payload = b"A1 input" * 200000 + b"end"
        self.weights.write_bytes(payload)
        expected = hashlib.sha256(payload).hexdigest()
        with (patch.object(hashlib, "file_digest", None, create=True),
              patch.object(backend, "WEIGHT_SHA256", expected),
              patch.object(backend, "_source_sha",
                           side_effect=[backend.INSID3_SHA, backend.DINOV3_SHA])):
            self.assertEqual(sha256(self.weights), expected)
            self.assertEqual(backend.check_assets(self.root, self.root, self.weights), expected)

    def test_unknown_sources_fail_before_import_or_gpu_access(self):
        self.weights.write_bytes(b"test")
        (self.root / "models").mkdir()
        (self.root / "models" / "__init__.py").write_text("raise AssertionError")
        with patch.object(backend, "WEIGHT_SHA256", hashlib.sha256(b"test").hexdigest()):
            with self.assertRaisesRegex(ValueError, "INSID3"):
                backend.Insid3Backend(self.root, self.root, self.weights)

    def test_preflight_checks_real_source_contents_without_loading_cuda(self):
        for name in ("models", "utils", "dinov3"):
            (self.root / name).mkdir()
            (self.root / name / "__init__.py").write_text("raise AssertionError")
        with (patch.object(backend, "INSID3_SHA", backend._source_sha(self.root, ("models", "utils"))),
              patch.object(backend, "DINOV3_SHA", backend._source_sha(self.root, ("dinov3",)))):
            self.assertIsNone(backend.check_assets(self.root, self.root))
            (self.root / "dinov3/backbone.py").write_text("pass")
            with self.assertRaisesRegex(ValueError, "DINOv3"):
                backend.check_assets(self.root, self.root)


class Insid3Predict(unittest.TestCase):
    """用本地极小模块代替两个上游和 CUDA，测试真实适配逻辑。"""
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = self.root = Path(temp.name)
        for package in ("models", "utils", "dinov3", "dinov3/hub"):
            (root / package).mkdir()
            (root / package / "__init__.py").touch()
        (root / "dinov3/hub/backbones.py").write_text("""
def dinov3_vitl16(*, pretrained):
    assert not pretrained
    return Encoder()

class Encoder:
    def load_state_dict(self, state, *, strict):
        assert strict and state == b"test"
    def eval(self):
        return self
    def requires_grad_(self, value):
        assert not value
        return self
""")
        (root / "models/insid3.py").write_text("""
import numpy as np
from types import SimpleNamespace

class INSID3:
    def __init__(self, encoder, image_size, device, **kwargs):
        assert device == "cuda" and image_size == 768
        self.reset_state()
    def eval(self):
        return self
    def reset_state(self):
        self.refs = []
    def set_reference(self, image, mask):
        self.refs.append(np.asarray(mask) > 0)
    def set_target(self, image):
        self.red = np.asarray(image)[..., 0] > 0
    def segment(self):
        result = self.red & np.logical_or.reduce(self.refs)
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: result))
""")
        weights = root / "weights.pth"
        weights.write_bytes(b"test")
        def load(path, *, map_location, weights_only):
            self.assertTrue(weights_only)
            self.assertEqual(map_location, "cpu")
            return Path(path).read_bytes()
        cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True,
                               get_device_name=lambda: "synthetic", synchronize=lambda: None,
                               reset_peak_memory_stats=lambda: None,
                               max_memory_allocated=lambda: 7 * 2**19)
        torch = SimpleNamespace(__version__="test", version=SimpleNamespace(cuda="test"),
                                cuda=cuda, inference_mode=nullcontext, load=load)
        with (patch.dict(sys.modules, torch=torch),
              patch("importlib.metadata.version", return_value="test"),
              patch.object(backend, "WEIGHT_SHA256", hashlib.sha256(b"test").hexdigest()),
              patch.object(backend, "INSID3_SHA", backend._source_sha(root, ("models", "utils"))),
              patch.object(backend, "DINOV3_SHA", backend._source_sha(root, ("dinov3",)))):
            self.engine = backend.Insid3Backend(root, root, weights, 768)
        self.image = Image.new("RGB", (3, 2), "red")
        self.mask = np.array([[True, False, False], [False, True, False]])

    def test_environment_omits_private_paths(self):
        self.assertTrue(hasattr(self.engine, "environment"))
        env = self.engine.environment
        self.assertEqual(env["gpu"], "synthetic")
        self.assertEqual(env["weights_sha256"],
                         "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08")
        self.assertNotIn(self.root.name, json.dumps(env))

    def test_new_references_for_each_image_and_gpu_measurements(self):
        self.assertTrue(hasattr(self.engine, "predict"))
        support = [(self.image, self.mask)]
        both = self.engine.predict(support + [(self.image, ~self.mask)], self.image)
        self.assertTrue(both.all())
        pred = self.engine.predict(support, self.image)
        self.assertEqual(pred.dtype, np.bool_)
        np.testing.assert_array_equal(pred, self.mask)
        self.assertGreaterEqual(self.engine.last_stats["seconds"], 0)
        self.assertEqual(self.engine.last_stats["peak_allocated_mib"], 3.5)

    def test_no_empty_or_misaligned_support(self):
        self.assertTrue(hasattr(self.engine, "predict"))
        for bad in [[], [(self.image, self.mask.T)], [(self.image, self.mask.astype(int))],
                    [(self.image, np.zeros_like(self.mask))]]:
            with self.subTest(support=bad), self.assertRaises(ValueError):
                self.engine.predict(bad, self.image)
