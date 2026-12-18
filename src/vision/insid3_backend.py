"""A1 单卡离线推理。所有输入均为本地已准备的源码和权重。"""
import hashlib
import importlib.metadata
import importlib.util
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .plan import sha256

# A1 五折实测文件的完整摘要。Meta 源码仅列出摘要前缀 8aa4cbdd。
WEIGHT_SHA256 = "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"
INSID3_COMMIT = "0c165a10cf52ab91f335883d06260de86854adbe"
DINOV3_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
INSID3_SHA = "4b7e237e0183b417ce5a4cf58ee6c684f71a90f78234be42426cb476e50c2cec"
DINOV3_SHA = "ca824f09c840cd47ac267c7eb698c211182090d28fe2591f60eb729c2e753ef7"


def _source_sha(root, packages):
    """校验固定提交的 Python 源文件，同时兼容压缩包和 Git 的 CRLF 检出。"""
    paths = (p.relative_to(root).as_posix()
             for package in packages for p in (root / package).rglob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        data = (root / path).read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def _import_package(root, name):
    """上游使用 models、utils 等绝对导入。只加载指定包，不把整个目录放进 sys.path。"""
    init = (root / name / "__init__.py").resolve()
    if name in sys.modules:
        if getattr(sys.modules[name], "__file__", None) != str(init):
            raise RuntimeError(f"已加载其他 {name} 包，请在独立 Python 进程中运行 A1")
        return
    spec = importlib.util.spec_from_file_location(name, init)
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    try:
        spec.loader.exec_module(package)
    except Exception:
        del sys.modules[name]
        raise


def check_assets(insid3_dir: Path, dinov3_dir: Path, weights: Path | None = None):
    """离线校验源码，并在提供本地权重时返回完整散列，不加载模型或 GPU。"""
    sha = None
    if weights is not None:
        sha = sha256(weights)
        if sha != WEIGHT_SHA256:
            raise ValueError(f"DINOv3 ViT-L/16 LVD-1689M 权重与 A1 基准不符，预期 SHA-256 为 {WEIGHT_SHA256}")
    if _source_sha(insid3_dir, ("models", "utils")) != INSID3_SHA:
        raise ValueError(f"请使用未修改的 INSID3 源码，提交 {INSID3_COMMIT}")
    if _source_sha(dinov3_dir, ("dinov3",)) != DINOV3_SHA:
        raise ValueError(f"请使用未修改的 DINOv3 源码，提交 {DINOV3_COMMIT}")
    return sha


class Insid3Backend:
    def __init__(self, insid3_dir: Path, dinov3_dir: Path, weights: Path, image_size=1024):
        if not isinstance(image_size, int) or image_size <= 0 or image_size % 16:
            raise ValueError("image_size 必须是正的 16 的倍数")
        sha = check_assets(insid3_dir, dinov3_dir, weights)

        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("INSID3 需要支持 BF16 的 CUDA GPU")
        _import_package(dinov3_dir, "dinov3")
        _import_package(insid3_dir, "utils")
        _import_package(insid3_dir, "models")
        from dinov3.hub.backbones import dinov3_vitl16
        from models.insid3 import INSID3

        # 跳过上游 build_insid3 的远程 Torch Hub 调用及默认权重下载。
        encoder = dinov3_vitl16(pretrained=False)
        encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        encoder.eval().requires_grad_(False)
        self._model = INSID3(encoder=encoder, image_size=image_size, device="cuda",
                             mask_refiner="bilinear", resize_to_orig_size=True).eval()
        self._torch = torch
        self.last_stats = {}
        deps = ("torchvision", "numpy", "Pillow", "einops", "scikit-learn", "pycocotools")
        self.environment = {
            "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "python": platform.python_version(), "torch": str(torch.__version__),
            "dependencies": {name: importlib.metadata.version(name) for name in deps},
            "insid3_commit": INSID3_COMMIT, "dinov3_commit": DINOV3_COMMIT,
            "weights": "dinov3_vitl16_pretrain_lvd1689m", "weights_sha256": sha,
            "image_size": image_size, "encoder_autocast": "bfloat16",
        }

    def predict(self, supports, image):
        """单张目标图，计时包含支持集处理、CPU 聚类和返回原图大小的掩膜。"""
        self.last_stats = {}
        if not supports or image.mode != "RGB":
            raise ValueError("需要非空支持集和 RGB 目标图")
        for ref, mask in supports:
            if (ref.mode != "RGB" or mask.dtype != np.bool_ or
                    mask.shape != (ref.height, ref.width) or not mask.any()):
                raise ValueError("支持图须为 RGB，掩膜须是同尺寸且含前景的布尔数组")
        cuda = self._torch.cuda
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with self._torch.inference_mode():
            self._model.reset_state()
            for ref, mask in supports:
                self._model.set_reference(ref, Image.fromarray(mask))
            self._model.set_target(image)
            result = self._model.segment().cpu().numpy()
        cuda.synchronize()
        if result.shape != (image.height, image.width) or result.dtype != np.bool_:
            raise ValueError("INSID3 输出掩膜的尺寸或类型异常")
        self.last_stats = {
            "seconds": time.perf_counter() - start,
            "peak_allocated_mib": cuda.max_memory_allocated() / 2**20,
        }
        return result
