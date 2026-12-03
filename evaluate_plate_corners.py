"""对照评估：水平框裁剪、预测角点矫正、标注角点矫正三种流程的识别效果。

这个脚本回答的问题是：「把检测框里的车牌先摆正，能多读对多少张？」
为此对每张**检测匹配成功**的图做三次识别，共用同一个识别器：

    plain      预测框水平裁剪            —— 当前线上流程
    predicted  预测框 + 预测角点矫正      —— 端到端可用流程
    annotated  预测框 + 标注角点矫正      —— 收益上限（只用于诊断）

结果里还会记录预测角点相对标注角点的误差，以及矫正带来的额外耗时。

注意：这里的 ``plain`` 用的是**预测框**，而 ``plate.py evaluate`` 里的
``gt_box_exact`` 用的是**标注框**，两者不是同一个基线，不能直接对比。
"""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ccpd import clip_box, iou, read_manifest
from copy_ccpd_subset import DEFAULT_OUTPUT, PROJECT
from plate import detect, inference_context, recognize
from plate_corners import load_corners, rectified_crops
from recognizer import crop, read_image, rectify


# 本脚本把推理参数固定下来，保证历次对照结果可比。
FIXED_DEVICE = "cuda:0"
FIXED_IMAGE_SIZE = 640
FIXED_CONFIDENCE = 0.25
MATCH_IOU_THRESHOLD = 0.5

# 前若干张图不计入耗时统计，避免首次调用时的 CUDA 初始化被算进去。
LATENCY_WARMUP_IMAGES = 10

# 每个分组最多保留几个「矫正把结果弄错」的例子，用于人工检查。
MAX_REGRESSION_EXAMPLES = 3


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=("val", "test"), default="val", help="评估划分")
    parser.add_argument("--work", type=Path, default=DEFAULT_OUTPUT, help="数据集工作目录")
    parser.add_argument(
        "--detector",
        type=Path,
        default=PROJECT / "runs/det-ssd-seed42/weights/best.pt",
        help="检测器权重",
    )
    parser.add_argument(
        "--recognizer",
        type=Path,
        default=PROJECT / "runs/ocr-ssd-seed42/best.pt",
        help="识别器权重",
    )
    parser.add_argument("--corners", type=Path, required=True, help="角点模型权重")
    parser.add_argument("--output", type=Path, required=True, help="输出 JSON，必须不存在")
    args = parser.parse_args()

    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".ultralytics"))

    if args.output.exists():
        raise FileExistsError(args.output)

    # detect() 与 inference_context() 从 args 读取这些字段，这里统一注入固定值。
    args.device = FIXED_DEVICE
    args.imgsz = FIXED_IMAGE_SIZE
    args.conf = FIXED_CONFIDENCE

    dataset_info = json.loads((args.work / "dataset.json").read_text(encoding="utf-8"))
    root = Path(dataset_info["data"])

    detector, recognizer, device = inference_context(args)
    corner_model = load_corners(args.corners, device)

    # 分组 -> 计数器。每个计数器记录该组的图像数、匹配数以及三种流程的读对数。
    totals = defaultdict(Counter)

    # 分组 -> 「水平裁剪读对、矫正后读错」的样本路径，便于人工复盘。
    regression_examples = defaultdict(list)

    latencies = []
    corner_errors = []

    records = read_manifest(args.work, args.split)

    for index, record in enumerate(records, 1):
        image = read_image(root / record.image)
        ground_truth_box = clip_box(record.box, image.shape[1], image.shape[0])

        detections = detect(image, detector, args)

        # 匹配规则与 plate.py evaluate 一致：按分数降序取第一个 IoU 达标者。
        matched_box = None
        for candidate_box, _score in detections:
            if iou(ground_truth_box, candidate_box) >= MATCH_IOU_THRESHOLD:
                matched_box = candidate_box
                break

        for key in ("all", record.group):
            counts = totals[key]
            counts["images"] += 1
            counts["detections"] += len(detections)

        patches = []
        corner_points = []
        if detections:
            boxes = []
            for box, _score in detections:
                boxes.append(box)

            start_time = perf_counter()
            patches, corner_points = rectified_crops(image, boxes, corner_model, device)
            elapsed_ms = (perf_counter() - start_time) * 1000
            if index > LATENCY_WARMUP_IMAGES:
                latencies.append(elapsed_ms)

        if index % 500 == 0:
            print(f"{args.split}: {index}", flush=True)

        if matched_box is None:
            continue

        # 找出匹配框在检测列表中的位置，以便取到对应的矫正图块和角点。
        # 这里用 is 做身份比较，因为 matched_box 就是列表里的同一个对象。
        matched_index = 0
        for position, (candidate_box, _score) in enumerate(detections):
            if candidate_box is matched_box:
                matched_index = position
                break

        baseline_crop = crop(image, matched_box)
        annotated_corners_image = rectify(image, record.corners)
        estimated_corners = corner_points[matched_index]

        # 角点精度：预测角点与标注角点的平均距离，除以框的对角线长度做归一化。
        if estimated_corners is not None and annotated_corners_image is not None:
            diagonal = np.hypot(
                ground_truth_box[2] - ground_truth_box[0],
                ground_truth_box[3] - ground_truth_box[1],
            )
            point_distances = np.linalg.norm(estimated_corners - record.corners, axis=1)
            corner_errors.append(float(point_distances.mean() / diagonal))

        if annotated_corners_image is None:
            annotated_crop = baseline_crop
        else:
            annotated_crop = annotated_corners_image

        crops = [baseline_crop, patches[matched_index], annotated_crop]
        plain, predicted, annotated = recognize(crops, recognizer, device)

        plain_is_correct = plain == record.text
        predicted_is_correct = predicted == record.text
        annotated_is_correct = annotated == record.text

        # 记录「本来读对、矫正后读错」的例子，用于排查矫正的副作用。
        if plain_is_correct and not predicted_is_correct:
            examples = regression_examples[record.group]
            if len(examples) < MAX_REGRESSION_EXAMPLES:
                examples.append(record.image)

        for key in ("all", record.group):
            counts = totals[key]
            counts["matched"] += 1
            counts["plain_correct"] += 1 if plain_is_correct else 0
            counts["predicted_correct"] += 1 if predicted_is_correct else 0
            counts["annotated_correct"] += 1 if annotated_is_correct else 0
            counts["fallback"] += 1 if estimated_corners is None else 0
            counts["rescued"] += 1 if (not plain_is_correct and predicted_is_correct) else 0
            counts["regressed"] += 1 if (plain_is_correct and not predicted_is_correct) else 0

    payload = {
        "split": args.split,
        "groups": totals,
        "regression_examples": regression_examples,
        "parameters": {
            "imgsz": FIXED_IMAGE_SIZE,
            "conf": FIXED_CONFIDENCE,
            "iou": MATCH_IOU_THRESHOLD,
            "weights": {
                "detector": str(args.detector),
                "recognizer": str(args.recognizer),
                "corners": str(args.corners),
            },
        },
        "added_latency_ms": {},
        "corner_error_over_box_diagonal": {},
    }

    if latencies:
        payload["added_latency_ms"] = {
            "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95)),
        }
    if corner_errors:
        payload["corner_error_over_box_diagonal"] = {
            "mean": float(np.mean(corner_errors)),
            "n": len(corner_errors),
        }

    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
