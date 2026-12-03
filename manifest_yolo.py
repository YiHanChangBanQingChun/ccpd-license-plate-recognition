"""让 Ultralytics 直接读 jsonl 索引，而不是读 ``images/`` 目录。

标准 YOLO 数据集要求 ``images/train`` 与 ``labels/train`` 两个目录一一对应。
本项目的数据以 jsonl 索引 + 原始 JPEG 的形式存在，目录结构不满足要求，
因此这里替换掉「找图片」和「读标签」两个环节：

- ``get_img_files``：从 jsonl 读出相对路径，拼上 ``plate_root`` 得到绝对路径；
- ``get_labels``：直接从 jsonl 里的框字段生成标签，不需要 .txt 文件；
- ``update_labels_info``：把绝对像素框裁剪并归一化成 YOLO 需要的格式。

其余流程（增广、letterbox、损失、评估）仍由 Ultralytics 负责。
"""

from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

from ccpd import clip_box, read_manifest


class ManifestDataset(YOLODataset):
    """基于 jsonl 索引的 YOLO 数据集。

    参数:
        manifest: 索引文件路径，例如 ``.../train.jsonl``。
        args: Ultralytics 的训练/验证参数。
        data: ``detect.yaml`` 解析后的字典，其中 ``plate_root`` 是原图根目录。
        batch: 批大小。
        augment: 是否启用数据增广。
    """

    def __init__(self, manifest, args, data, batch, augment):
        # 注意：父类构造函数内部会依次调用 get_img_files 与 get_labels，
        # 所以 self.records 必须在 get_img_files 里赋值，不能放到构造函数的后面。
        super().__init__(
            img_path=manifest,
            imgsz=args.imgsz,
            hyp=args,
            batch_size=batch,
            augment=augment,
            cache=False,
            rect=False,
            data=data,
            task="detect",
        )
        # 忽略 EXIF 旋转标记，保证读到的像素坐标与 CCPD 标注一致。
        self.cv2_flag |= cv2.IMREAD_IGNORE_ORIENTATION

    def get_img_files(self, img_path):
        """返回本划分的全部图片绝对路径。

        父类原本在这里扫描目录，这里改成读 jsonl 索引。
        """
        manifest_path = Path(img_path)
        dataset_root = Path(self.data["plate_root"])

        # 索引文件名（train / val / test）就是划分名。
        self.records = read_manifest(manifest_path.parent, manifest_path.stem)

        image_paths = []
        for record in self.records:
            image_paths.append(str(dataset_root / record.image))
        return image_paths

    def get_labels(self):
        """按图片顺序生成标签字典列表。

        每个标签字典的 ``bboxes`` 使用绝对像素坐标，且 ``normalized`` 为 False；
        归一化推迟到 ``update_labels_info``，因为那里才能拿到图片的真实尺寸。
        """
        labels = []
        for image_path, record in zip(self.im_files, self.records):
            labels.append(
                {
                    "im_file": image_path,
                    # 只有一个类别「车牌」，类别编号固定为 0。
                    "cls": np.zeros((1, 1), dtype=np.float32),
                    "bboxes": np.asarray([record.box], dtype=np.float32),
                    "segments": [],
                    "keypoints": None,
                    "normalized": False,
                    "bbox_format": "xyxy",
                }
            )
        return labels

    def update_labels_info(self, label):
        """把绝对像素框裁剪到图像范围内，再归一化成 0~1。

        父类要求此时 ``bboxes`` 已经是归一化坐标，所以这里先做转换再交给父类。
        """
        height, width = label["ori_shape"]

        x1, y1, x2, y2 = clip_box(label["bboxes"][0], width, height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Box outside image: {label['im_file']}")

        label["bboxes"][0] = (x1 / width, y1 / height, x2 / width, y2 / height)
        label["normalized"] = True
        return super().update_labels_info(label)


class ManifestTrainer(DetectionTrainer):
    """使用 ``ManifestDataset`` 的检测训练器。"""

    def build_dataset(self, img_path, mode="train", batch=None):
        is_training = mode == "train"
        return ManifestDataset(
            img_path, self.args, self.data, batch, augment=is_training
        )


class ManifestValidator(DetectionValidator):
    """使用 ``ManifestDataset`` 的检测验证器（不做增广）。"""

    def build_dataset(self, img_path, mode="val", batch=None):
        return ManifestDataset(img_path, self.args, self.data, batch, augment=False)
