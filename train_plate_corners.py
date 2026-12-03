"""训练车牌四角点回归模型。

用法::

    python train_plate_corners.py --work data/ccpd-balanced-ssd --output runs/corners-new

数据来自数据集的训练划分：每条样本有标注四角点，先按检测框外扩 85% 取一块
上下文图，再在训练时随机旋转/剪切，最后按推理时的 18% 外扩取出 ROI 送进网络。
训练目标是「四角点在 ROI 内的相对坐标」，用 Smooth L1 回归。

权重选择：验证集上平均角点误差（以 ROI 尺寸为单位）最小的轮次保存为 ``best.pt``。
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ccpd import read_manifest
from copy_ccpd_subset import DEFAULT_OUTPUT
from plate_corners import ROI_PADDING, CornerNet, expanded_region, roi_to_tensor
from recognizer import MINIMUM_CORNER_AREA, read_image


# 取训练样本时在检测框外扩的比例。比推理时的 0.18 大很多，
# 是为了给随机旋转留出足够画布，旋转后车牌不会被裁掉。
TRAINING_REGION_PADDING = 0.85

# 上下文图的最长边上限（像素）。超过就缩小，控制内存占用。
MAXIMUM_PATCH_SIZE = 220

# 随机旋转的角度范围（度）。CCPD 的倾斜/旋转子集最大约 40 度。
ROTATION_RANGE = 42

# 随机剪切幅度。x 方向剪切系数最大 0.16，y 方向 0.12。
SHEAR_X_RANGE = 0.16
SHEAR_Y_RANGE = 0.12

# 框抖动幅度，相对框的宽/高。
BOX_JITTER_RANGE = 0.08

# Smooth L1 的 beta。目标坐标在 0~1 之间，beta 取 0.035 相当于
# 「误差小于 3.5% ROI 时按平方惩罚，超过后按线性惩罚」。
SMOOTH_L1_BETA = 0.035

# 训练固定使用第一块 GPU。
DEVICE_NAME = "cuda:0"

# 随机种子，保证数据划分与增广可复现。
RANDOM_SEED = 42


class CornerDataset(Dataset):
    """四角点训练集。

    初始化时会把所有样本的上下文图预加载进内存（约 4 千张 220 像素小图），
    这样每个轮次不再重复解码原图，训练速度主要受 GPU 限制。

    参数:
        root: 数据集工作目录。
        split: 划分名，``train`` 时启用增广。
    """

    def __init__(self, root, split):
        self.augment = split == "train"
        self.samples = []

        for record in read_manifest(root, split):
            image = read_image(root / record.image)
            image_height, image_width = image.shape[:2]

            # 跳过角点非法的样本：越界、非凸、面积过小都无法作为监督信号。
            corner_points = np.asarray(record.corners, dtype=np.float32)
            points_inside = ((corner_points >= 0) & (corner_points < (image_width, image_height))).all()
            if not points_inside:
                continue
            if not cv2.isContourConvex(corner_points):
                continue
            if cv2.contourArea(corner_points, oriented=True) < MINIMUM_CORNER_AREA:
                continue

            # 取一块比车牌大得多的上下文图，供后续旋转使用。
            left, top, right, bottom = expanded_region(image, record.box, TRAINING_REGION_PADDING)
            patch = image[top:bottom, left:right]

            # 过大的图缩小，避免内存占用过高。
            longest_side = max(right - left, bottom - top)
            scale = min(1.0, MAXIMUM_PATCH_SIZE / longest_side)
            if scale < 1:
                patch = cv2.resize(
                    patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )

            # 把角点和框从原图坐标换算到「缩小后的上下文图」坐标。
            # 这里刻意保持 float64：框坐标会被 floor/ceil 取整成 ROI 边界，
            # 若中途降到 float32，边界可能偏移 1 像素，进而改变 ROI 尺寸。
            scale_x = patch.shape[1] / (right - left)
            scale_y = patch.shape[0] / (bottom - top)
            scale_factors = np.asarray((scale_x, scale_y))

            corner_points = ((corner_points - (left, top)) * scale_factors).astype(np.float32)

            # record.box 是 (x1, y1, x2, y2)，reshape 成两点后同样换算。
            box_corners = np.asarray(record.box).reshape(2, 2)
            box_in_patch = ((box_corners - (left, top)) * scale_factors).flatten()

            # copy() 保证每行持有独立的内存，避免视图共享底层数组。
            self.samples.append((patch.copy(), corner_points, box_in_patch))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, corner_points, box_in_patch = self.samples[index]

        if self.augment:
            image, corner_points, box_in_patch = self.augment_sample(
                image, corner_points, box_in_patch
            )

        # 按推理时的方式取出 ROI，并把角点换算成 ROI 内的相对坐标（0~1）。
        roi = expanded_region(image, box_in_patch, ROI_PADDING)
        left, top, right, bottom = roi

        relative_points = (corner_points - (left, top)) / (right - left, bottom - top)

        target = torch.tensor(relative_points.flatten(), dtype=torch.float32)
        return roi_to_tensor(image, roi), target

    def augment_sample(self, image, corner_points, box_in_patch):
        """对一张上下文图做随机旋转、剪切和框抖动。

        参数:
            image: 上下文图。
            corner_points: 角点在上下文图中的坐标。
            box_in_patch: 框在上下文图中的坐标 ``(x1, y1, x2, y2)``。

        返回:
            增广后的 ``(图像, 角点, 框)``。
        """
        image_height, image_width = image.shape[:2]

        # 以四个角点的中心为旋转中心，构造「旋转 + 剪切」的仿射矩阵。
        center = tuple(corner_points.mean(axis=0).tolist())
        angle = random.uniform(-ROTATION_RANGE, ROTATION_RANGE)
        transform = cv2.getRotationMatrix2D(center, angle, 1)

        # getRotationMatrix2D 的对角线元素是旋转项，非对角线是剪切项，
        # 这里直接在非对角线上叠加随机量，得到「旋转 + 错切」的组合变换。
        transform[0, 1] += random.uniform(-SHEAR_X_RANGE, SHEAR_X_RANGE)
        transform[1, 0] += random.uniform(-SHEAR_Y_RANGE, SHEAR_Y_RANGE)

        transformed_points = cv2.transform(corner_points[None], transform)[0]

        # 变换后如果有点太靠近边界，就放弃这次增广，保留原图。
        # 留 2 像素余量，避免后续外扩 ROI 时出现空图。
        limit_x = image_width - 2
        limit_y = image_height - 2
        points_inside = ((transformed_points >= 2) & (transformed_points < (limit_x, limit_y))).all()

        if points_inside:
            corner_points = transformed_points
            image = cv2.warpAffine(
                image, transform, (image_width, image_height), borderMode=cv2.BORDER_REPLICATE
            )
            # 旋转后框不再轴对齐，用角点的外接矩形近似。
            new_minimum = corner_points.min(axis=0)
            new_maximum = corner_points.max(axis=0)
            box_in_patch = np.concatenate((new_minimum, new_maximum))

        # 框抖动：模拟检测器给出的框不够贴合的情况。
        # 四个坐标各自独立抖动，幅度分别是框宽、框高的一定比例。
        jitter_scale = np.tile(np.subtract(box_in_patch[2:], box_in_patch[:2]), 2)
        jitter = np.random.uniform(-BOX_JITTER_RANGE, BOX_JITTER_RANGE, 4)
        box_in_patch = box_in_patch + jitter * jitter_scale

        return image, corner_points, box_in_patch


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work", type=Path, default=DEFAULT_OUTPUT, help="数据集工作目录")
    parser.add_argument("--output", type=Path, required=True, help="输出目录，必须不存在")
    parser.add_argument("--epochs", type=int, default=24, help="训练轮数")
    args = parser.parse_args()

    args.output.mkdir(parents=True)

    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    # OpenCV 内部多线程会让结果出现微小非确定性，固定为单线程。
    cv2.setNumThreads(1)

    device = torch.device(DEVICE_NAME)

    training_set = CornerDataset(args.work, "train")
    validation_set = CornerDataset(args.work, "val")
    train_loader = DataLoader(training_set, batch_size=64, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=64)

    print(f"Samples: train={len(training_set)}, val={len(validation_set)}", flush=True)

    model = CornerNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    best_error = float("inf")

    log_path = args.output / "epochs.csv"
    with log_path.open("w", encoding="utf-8") as log:
        print("epoch,val_mean_corner_error_roi", file=log)

        for epoch in range(1, args.epochs + 1):
            model.train()
            for images, targets in train_loader:
                images = images.to(device)
                targets = targets.to(device)

                optimizer.zero_grad(set_to_none=True)
                predictions = model(images)
                loss = torch.nn.functional.smooth_l1_loss(
                    predictions, targets, beta=SMOOTH_L1_BETA
                )
                loss.backward()
                optimizer.step()

            scheduler.step()

            # 验证：统计每个角点的欧氏距离，取所有样本所有角点的平均。
            # 距离单位是 ROI 的相对尺寸（1.0 表示整个 ROI 的宽或高）。
            model.eval()
            total_error = 0.0
            with torch.inference_mode():
                for images, targets in validation_loader:
                    images = images.to(device)
                    targets = targets.to(device)
                    predictions = model(images)

                    differences = predictions - targets
                    per_corner_errors = differences.reshape(-1, 4, 2).norm(dim=-1)
                    total_error += per_corner_errors.sum().item()

            # 每条样本有 4 个角点，所以分母是 4 × 样本数。
            mean_error = total_error / (4 * len(validation_set))

            print(f"{epoch},{mean_error:.6f}", file=log, flush=True)
            print(f"epoch {epoch}: validation corner error {mean_error:.4f} ROI units", flush=True)

            if mean_error < best_error:
                best_error = mean_error
                torch.save(model.state_dict(), args.output / "best.pt")


if __name__ == "__main__":
    main()
