"""A2 全果与四角局部视图。图块按行优先排列，位置以原图像素边界为准。"""
import numpy as np
from PIL import Image

from .masks import _check_array

_GRID = 512 // 16
_BACKGROUND = (124, 116, 104)  # ImageNet 均值乘 255 后四舍五入


def _check_foreground(mask):
    _check_array(mask)
    if not mask.any():
        raise ValueError("分割掩膜缺少前景")


def main_component(mask: np.ndarray) -> np.ndarray:
    """保留最大 8 连通域，面积并列时取逐行扫描遇到的第一个，保留孔洞。"""
    _check_foreground(mask)
    from scipy import ndimage

    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n == 1:
        return mask.copy()
    # 分块计数，避免 bincount 创建整张图的 int64 标签副本。
    counts = np.zeros(n + 1, dtype=np.int64)
    for start in range(0, len(labels), 256):
        counts += np.bincount(labels[start:start + 256].ravel(), minlength=n + 1)
    return labels == 1 + counts[1:].argmax()


def _coverage(integral, x, y):
    """对像素边界上的积分图做双线性插值，精确计入跨图块的分数像素。"""
    ix = np.minimum(x.astype(int), integral.shape[1] - 2)
    iy = np.minimum(y.astype(int), integral.shape[0] - 2)[:, None]
    fx, fy = x - ix, y[:, None] - iy
    upper = (1 - fx) * integral[iy, ix] + fx * integral[iy, ix + 1]
    lower = (1 - fx) * integral[iy + 1, ix] + fx * integral[iy + 1, ix + 1]
    sums = (1 - fy) * upper + fy * lower
    areas = np.diff(np.diff(sums, axis=0), axis=1)
    return areas.ravel() / ((x[1] - x[0]) * (y[1] - y[0]))


def make_views(image: Image.Image, mask: np.ndarray):
    """按传入的果皮范围裁剪，返回全果、左上、右上、左下、右下。

    四角框宽高各取全果框的 60% 向上取整。返回 512² RGB 图列表、
    原图半开框 xyxy、图块中心 xy 和原始果皮覆盖率。按需先调用 main_component。
    """
    _check_foreground(mask)
    if (not isinstance(image, Image.Image) or image.mode != "RGB"
            or mask.shape != (image.height, image.width)):
        raise ValueError("需要原图尺寸一致的 RGB 图片与布尔掩膜")

    full = Image.fromarray(mask).getbbox()
    x0, y0, x1, y1 = full
    w, h = x1 - x0, y1 - y0
    dw, dh = (3 * w + 4) // 5, (3 * h + 4) // 5
    boxes = [full] + [(x, y, x + dw, y + dh) for y in (y0, y1 - dh) for x in (x0, x1 - dw)]
    region = mask[y0:y1, x0:x1]
    fruit = image.crop(full)
    fruit.paste(_BACKGROUND, (0, 0, w, h), Image.fromarray(~region))

    integral = np.zeros((h + 1, w + 1), dtype=np.int32)
    sums = integral[1:, 1:]
    np.cumsum(region, axis=1, dtype=integral.dtype, out=sums)
    np.cumsum(sums, axis=0, dtype=integral.dtype, out=sums)

    images = []
    coords = np.empty((5, _GRID * _GRID, 2), dtype=np.float32)
    coverage = np.empty((5, _GRID * _GRID), dtype=np.float32)
    for i, (left, top, right, bottom) in enumerate(boxes):
        box = (left - x0, top - y0, right - x0, bottom - y0)
        crop = fruit.crop(box) if i else fruit
        images.append(crop.resize((512, 512), Image.Resampling.BICUBIC))
        x = np.linspace(left, right, _GRID + 1)
        y = np.linspace(top, bottom, _GRID + 1)
        centres = np.meshgrid((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2)
        coords[i] = np.stack(centres, axis=-1).reshape(-1, 2)
        coverage[i] = _coverage(integral, x - x0, y - y0)
    return images, np.asarray(boxes, dtype=np.int32), coords, coverage
