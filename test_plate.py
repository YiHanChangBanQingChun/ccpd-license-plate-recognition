"""核心逻辑的单元测试。

覆盖四类容易改错的地方：

1. CCPD 文件名解析（尤其是字符表索引和四角点顺序）；
2. 划分隔离规则（同牌号按 test > val > train 保留）；
3. CTC 解码与网络输出形状；
4. 指标口径（漏检、重复预测、角点回退分别算进哪个分母）。

运行::

    python -m unittest test_plate -v
"""

import unittest

import numpy as np
import torch

from ccpd import LETTERS, VOCAB, Plate, clip_box, iou, parse_name, partition
from plate import Scores
from recognizer import (
    CHARACTER_TO_INDEX,
    CRNN,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    decode_path,
    edit_distance,
    rectify,
)


class PlateTests(unittest.TestCase):
    """数据解析、指标与网络结构的测试集合。"""

    def test_official_example_and_green(self):
        """蓝牌与绿牌的文件名都能正确解析，非法字符索引会被拒绝。"""
        # CCPD 官方 README 里给出的示例文件名。
        blue_name = (
            "025-95_113-154&383_386&473-386&473_177&454_154&383_363&402"
            "-0_0_22_27_27_33_16-37-15.jpg"
        )
        text, box, corners = parse_name(blue_name, 7)

        self.assertEqual(text, "皖AY339S")
        self.assertEqual(box, (154, 383, 386, 473))
        # 四角点顺序必须是：左上、右上、右下、左下。
        self.assertEqual(
            corners,
            ((154, 383), (363, 402), (386, 473), (177, 454)),
        )

        green_name = "1-1-2&3_4&5-4&5_2&5_2&3_4&3-0_0_3_30_30_25_31_32-1-1.jpg"
        self.assertEqual(parse_name(green_name, 8)[0], "皖AD66178")

        # 绿牌字符表的第 8 位只有 34 个候选，索引 34 越界。
        with self.assertRaises(ValueError):
            parse_name(green_name.replace("31_32", "31_34"), 8)

    def test_split_priority(self):
        """同一牌号出现多次时，只在优先级最高的划分中保留。"""
        records = [
            Plate("a", "train", "green", "A", (), ()),
            Plate("b", "val", "green", "A", (), ()),
            Plate("c", "test", "green", "A", (), ()),
            Plate("d", "train", "green", "B", (), ()),
        ]

        kept, overlaps = partition(records, "disjoint")
        self.assertEqual([record.image for record in kept], ["c", "d"])
        self.assertEqual(overlaps, {("train", "green"): 1, ("val", "green"): 1})

        # official 协议保留全部样本，不做隔离。
        self.assertEqual(partition(records, "official")[0], records)

    def test_ctc_and_network_shape(self):
        """CTC 解码规则与网络输出形状符合预期。"""
        index_a = CHARACTER_TO_INDEX["A"]
        index_b = CHARACTER_TO_INDEX["B"]

        # 相邻重复合并、blank 删除。
        self.assertEqual(decode_path([index_a, index_a, 0, index_a, index_b, index_b]), "AAB")
        self.assertEqual(edit_distance("AAB", "AB"), 1)

        with torch.inference_mode():
            prediction = CRNN().eval()(torch.zeros((1, 1, IMAGE_HEIGHT, IMAGE_WIDTH)))

        # 输出形状是 (时间步, 批大小, 字符数)，宽度 128 压 4 倍后是 32 个时间步。
        self.assertEqual(tuple(prediction.shape[:2]), (32, 1))
        # 每个时间步的字符概率之和应为 1。
        torch.testing.assert_close(prediction.exp().sum(-1), torch.ones((32, 1)))

    def test_perspective_and_fallback(self):
        """合法角点能矫正成固定尺寸，顺序错误的角点会回退。"""
        image = np.zeros((80, 90, 3), np.uint8)
        corners = ((10, 10), (80, 11), (78, 55), (12, 50))

        rectified = rectify(image, corners)
        self.assertEqual(rectified.shape, (IMAGE_HEIGHT, IMAGE_WIDTH, 3))

        # 角点顺序反转后会变成自交四边形，必须判定为不可用。
        self.assertIsNone(rectify(image, corners[::-1]))

    def test_metrics_count_misses_and_duplicates(self):
        """漏检计入召回分母，多检计入精确分母，回退单独计数。"""
        self.assertEqual(iou((0, 0, 2, 2), (1, 0, 3, 2)), 1 / 3)

        scores = Scores()
        # 第 1 张：两个预测框，匹配上且读对。
        scores.add("A", "A", "A", "A", 2, True)
        # 第 2 张：没有预测框，漏检。
        scores.add("B", "A", "B", None, 0, True)
        # 第 3 张：一个预测框，读错；标注角点未通过检查，回退。
        scores.add("C", "C", "C", "", 1, False)

        metrics = scores.result()
        self.assertEqual(metrics["detection_recall"], 2 / 3)
        self.assertEqual(metrics["e2e_recall"], 1 / 3)
        self.assertEqual(metrics["e2e_precision"], 1 / 3)
        self.assertEqual(metrics["gt_box_cer"], 1 / 3)
        self.assertEqual(metrics["gt_corners_cer"], 0)
        self.assertEqual(metrics["gt_corners_corrected"], 1)
        self.assertEqual(metrics["gt_corners_fallback"], 1)

    def test_character_table(self):
        """字符表规模与易混字母的排除规则。"""
        # 33 个省份/特殊汉字 + 24 个字母 + 10 个数字 = 67 个字符。
        self.assertEqual(len(VOCAB), 67)
        self.assertEqual(len(CHARACTER_TO_INDEX), 67)
        # 字母 I 与 O 容易和数字 1、0 混淆，车牌中不使用。
        self.assertNotIn("I", LETTERS)
        self.assertNotIn("O", LETTERS)

    def test_clip_box(self):
        """越界框会被裁到图像范围内。"""
        self.assertEqual(clip_box((-5, -5, 200, 100), 100, 50), (0, 0, 100, 50))
        self.assertEqual(clip_box((10, 20, 30, 40), 100, 50), (10, 20, 30, 40))


if __name__ == "__main__":
    unittest.main()
