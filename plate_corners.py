"""车牌四角点回归：在检测框内预测车牌四个顶点，再对原图做透视矫正。

动机
----
水平框无法描述倾斜、旋转的车牌。把倾斜车牌直接裁成矩形，字符会被压扁、
拉伸，识别率大幅下降。如果能在框内找到车牌的四个真实顶点，就可以用
透视变换把它「摆正」，识别器看到的就是正面矩形。

做法
----
1. 把检测框向外扩 18% 作为感兴趣区域（ROI），保留车牌边缘的上下文；
2. ROI 缩放成 128×80 送进一个小卷积网络，回归 4 个点；
3. 4 个点在 ROI 内以 0~1 的相对坐标输出，再换算回原图坐标；
4. 通过几何检查后做透视矫正，否则回退到水平框裁剪。

设计取舍
--------
这里用回归而不是分割/热力图，是因为回归更轻量（模型约 1 MB，单框约 4 ms），
在 4 GiB 显存的机器上可以和检测、识别共存。
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from recognizer import crop, rectify


# ROI 相对检测框向外扩展的比例。0.18 表示左右各扩 18% 框宽、上下各扩 18% 框高。
ROI_PADDING = 0.18

# 网络输入尺寸：宽 128、高 80。车牌是横向长条，宽高比取 1.6。
ROI_INPUT_WIDTH = 128
ROI_INPUT_HEIGHT = 80

# 预测角点围成的面积至少要有检测框面积的这个比例，否则认为回归失败。
MINIMUM_AREA_RATIO = 0.15


class CornerNet(nn.Sequential):
    """四角点回归网络。

    结构：4 个「步长 2 卷积 + 批归一化 + SiLU」块，把 128×80 压到 8×5，
    再用自适应平均池化固定到 3×5，展平后接两层全连接，输出 8 个数
    （4 个点，每个点 2 个坐标）。

    继承 ``nn.Sequential`` 是为了让前向传播直接复用容器实现，
    省掉一个只有一行 ``return`` 的 ``forward`` 方法。
    """

    def __init__(self):
        layers = []
        channels = 3  # 输入是 BGR 三通道
        for width in (24, 40, 64, 96):
            layers.append(nn.Conv2d(channels, width, 3, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(width))
            layers.append(nn.SiLU())
            channels = width

        super().__init__(
            *layers,
            # 自适应池化把任意大小的特征图统一成 3×5，避免依赖精确输入尺寸。
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Linear(channels * 3 * 5, 128),
            nn.SiLU(),
            nn.Linear(128, 8),
        )


def expanded_region(image, box, padding):
    """把检测框向外扩展，得到 ROI 的像素范围。

    参数:
        image: 原图，仅用于取图像宽高做边界裁剪。
        box: 检测框 ``(x1, y1, x2, y2)``。
        padding: 扩展比例，按框的宽高计算。

    返回:
        ROI 的 ``(left, top, right, bottom)``，已裁到图像范围内。
    """
    left, top, right, bottom = box
    padding_x = padding * (right - left)
    padding_y = padding * (bottom - top)

    region_left = max(0, math.floor(left - padding_x))
    region_top = max(0, math.floor(top - padding_y))
    region_right = min(image.shape[1], math.ceil(right + padding_x))
    region_bottom = min(image.shape[0], math.ceil(bottom + padding_y))
    return region_left, region_top, region_right, region_bottom


def roi_to_tensor(image, roi):
    """把 ROI 区域转换成网络输入张量。

    参数:
        image: 原图（BGR）。
        roi: ``(left, top, right, bottom)``。

    返回:
        形状 ``(3, 80, 128)``、取值范围 [0, 1] 的 float32 张量。
    """
    left, top, right, bottom = roi
    patch = image[top:bottom, left:right]
    patch = cv2.resize(
        patch,
        (ROI_INPUT_WIDTH, ROI_INPUT_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )

    # HWC -> CHW，并把 0~255 归一化到 0~1。
    channels_first = patch.transpose(2, 0, 1).copy()
    return torch.from_numpy(channels_first).float().div_(255)


def load_corners(path, device):
    """加载角点模型权重。

    参数:
        path: 权重文件路径（只保存了 ``state_dict``）。
        device: 计算设备。

    返回:
        处于 eval 模式的 CornerNet。
    """
    model = CornerNet().to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def rectified_crops(image, boxes, model, device):
    """对多个检测框批量预测角点并矫正，返回识别器可直接使用的图块。

    参数:
        image: 原图（BGR）。
        boxes: 检测框列表。
        model: CornerNet。
        device: 计算设备。

    返回:
        ``(crops, corners)`` 二元组：
        - ``crops`` 是图块列表，矫正失败的位置放的是水平框裁剪；
        - ``corners`` 是原图坐标下的四角点，失败位置为 None。
          调用方可以用它诊断角点质量。
    """
    if not boxes:
        return [], []

    rois = []
    for box in boxes:
        rois.append(expanded_region(image, box, ROI_PADDING))

    tensors = []
    for roi in rois:
        tensors.append(roi_to_tensor(image, roi))
    batch = torch.stack(tensors).to(device)

    # 网络输出 8 个数，重排成 4 个点 × 2 个坐标。
    predictions = model(batch).reshape(-1, 4, 2).cpu().numpy()

    crops = []
    corner_points = []
    for box, roi, relative_points in zip(boxes, rois, predictions):
        left, top, right, bottom = roi

        # 相对坐标（0~1）换算回原图像素坐标。
        region_width = right - left
        region_height = bottom - top
        points = relative_points * (region_width, region_height)
        points = points + (left, top)

        warped = None
        relative_is_valid = np.isfinite(relative_points).all()
        if relative_is_valid:
            relative_inside = ((relative_points >= 0) & (relative_points <= 1)).all()
        else:
            relative_inside = False

        if relative_inside:
            points = points.astype(np.float32)
            box_area = (box[2] - box[0]) * (box[3] - box[1])
            polygon_area = cv2.contourArea(points, oriented=True)
            # 面积过小说明角点挤在一起，面积过大说明角点跑到了框外，
            # 两种情况下矫正都不会有好结果，直接回退。
            if polygon_area >= MINIMUM_AREA_RATIO * box_area:
                warped = rectify(image, points)

        if warped is None:
            crops.append(crop(image, box))
            corner_points.append(None)
        else:
            crops.append(warped)
            corner_points.append(points)

    return crops, corner_points
