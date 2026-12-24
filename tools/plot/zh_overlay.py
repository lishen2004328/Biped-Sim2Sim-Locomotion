"""
公共视频中文水印叠加工具（基于 Pillow + Windows 微软雅黑 / 黑体）。
解决 OpenCV cv2.putText 不支持中文导致视频标签难以辨识的问题。
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = (
    "/mnt/c/Windows/Fonts/msyhbd.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
)


@lru_cache(maxsize=16)
def load_zh_font(size: int = 18, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = _FONT_CANDIDATES if bold else _FONT_CANDIDATES[1:] + (_FONT_CANDIDATES[0],)
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=int(size))
    return ImageFont.load_default()


def draw_zh_texts(
    rgb_frame: np.ndarray,
    items: Sequence[Tuple[Tuple[int, int], str, int, Tuple[int, int, int], bool]],
) -> np.ndarray:
    """
    在 RGB numpy 帧上批量绘制简体中文文本。
    items 每项为: ((x, y), text, font_size, (r, g, b), bold)
    """
    img = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(img)
    for (x, y), text, size, color, bold in items:
        font = load_zh_font(size=size, bold=bold)
        draw.text((x, y), str(text), font=font, fill=tuple(int(c) for c in color))
    return np.asarray(img)
