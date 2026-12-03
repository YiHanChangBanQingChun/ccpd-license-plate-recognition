"""车牌检测与识别的主命令行入口。

提供六个子命令::

    prepare     生成数据集索引与 Ultralytics 配置
    train-det   训练 YOLO 水平框检测器
    train-ocr   训练 CRNN 识别器
    det-ap      用 Ultralytics 口径计算检测 AP
    evaluate    在指定划分上做端到端评估
    infer       对单张图片做推理

整图推理流程：检测器给出若干水平框 -> 每个框裁剪成图块 -> 识别器解码成文本。
若传入 ``--corners``，则先用角点模型估计车牌四角并透视矫正，再送识别器。

关于指标的说明见 ``Scores`` 类；关于数据格式见 ``ccpd`` 模块。
"""

import argparse
from collections import defaultdict
import json
import os
import sys
from pathlib import Path

from ccpd import clip_box, iou, prepare, read_manifest
from copy_ccpd_subset import DEFAULT_OUTPUT


# 项目根目录，用于定位项目内的 Ultralytics 配置目录。
PROJECT_ROOT = Path(__file__).resolve().parent

# 单张图最多保留多少个检测框。CCPD 每张图只有一个车牌，
# 限制上限可以避免背景误检拖慢识别阶段。
MAX_DETECTIONS = 30


def inference_context(args):
    """加载推理所需的三个对象。

    把导入放在函数内部，是为了让 ``prepare`` 这类纯数据处理命令
    不必加载 torch 和 ultralytics（两者导入都很慢）。

    参数:
        args: 命令行参数，需要 ``detector``、``recognizer``、``device``。

    返回:
        ``(检测器, 识别器, 设备)``。
    """
    from ultralytics import YOLO
    import torch

    from recognizer import load_model

    device = torch.device(args.device)
    detector = YOLO(args.detector)
    recognizer = load_model(args.recognizer, device)
    return detector, recognizer, device


def detect(image, detector, args):
    """对整张图做检测，返回按置信度降序排列的 ``(框, 分数)`` 列表。

    参数:
        image: 原图（BGR）。
        detector: YOLO 模型。
        args: 命令行参数，需要 ``imgsz``、``conf``、``device``。

    返回:
        列表，每个元素是 ``((x1, y1, x2, y2), 置信度)``。
    """
    results = detector.predict(
        image,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        max_det=MAX_DETECTIONS,
        verbose=False,
    )
    first_result = results[0]

    boxes = first_result.boxes.xyxy.cpu().tolist()
    scores = first_result.boxes.conf.cpu().tolist()

    detections = list(zip(boxes, scores))
    # 按置信度从高到低排序，后续匹配和展示都依赖这个顺序。
    detections.sort(key=lambda pair: pair[1], reverse=True)
    return detections


def recognize(crops, recognizer, device):
    """对一个批次的图块做识别。

    参数:
        crops: 图块列表（BGR）。
        recognizer: CRNN 模型。
        device: 计算设备。

    返回:
        与 ``crops`` 等长的字符串列表。
    """
    import torch

    from recognizer import decode, tensorize

    if not crops:
        return []

    tensors = []
    for crop_image in crops:
        tensors.append(tensorize(crop_image))
    batch = torch.stack(tensors).to(device)

    with torch.inference_mode():
        log_probs = recognizer(batch)
    return decode(log_probs)


def inference_crops(image, detections, args, device):
    """把检测框转换成送进识别器的图块。

    没有角点模型时直接按水平框裁剪；有角点模型时先做透视矫正，
    矫正失败（角点不合法）会自动回退到水平框裁剪。

    参数:
        image: 原图（BGR）。
        detections: ``detect`` 的返回值。
        args: 命令行参数，``corners`` 为 None 表示不做矫正。
        device: 计算设备。

    返回:
        与 ``detections`` 等长的图块列表。
    """
    from recognizer import crop

    boxes = []
    for box, _score in detections:
        boxes.append(box)

    if args.corners is None:
        crops = []
        for box in boxes:
            crops.append(crop(image, box))
        return crops

    from plate_corners import load_corners, rectified_crops

    corner_model = load_corners(args.corners, device)
    # rectified_crops 同时返回图块和角点坐标，这里只需要图块。
    crops, _corner_points = rectified_crops(image, boxes, corner_model, device)
    return crops


def infer(args):
    """对单张图片推理，并把结果打印成 JSON。"""
    from recognizer import read_image

    detector, recognizer, device = inference_context(args)

    image = read_image(args.image)
    detections = detect(image, detector, args)
    crops = inference_crops(image, detections, args, device)
    texts = recognize(crops, recognizer, device)

    output = []
    for (box, score), text in zip(detections, texts):
        output.append({"box": box, "detection_score": score, "text": text})

    print(json.dumps(output, ensure_ascii=False, indent=2))


def safe_divide(numerator, denominator):
    """安全除法：分母为 0 时返回 None，避免指标里出现 NaN。"""
    if denominator == 0:
        return None
    return numerator / denominator


class Scores:
    """累计一个分组（或全体）的检测与识别指标。

    指标口径（报告里的键名与这里的属性一一对应）：

    images / predictions
        图像数、预测框总数。预测框可能比图像多（一张图检出多个框）。
    localized
        至少有一个预测框与标注框 IoU 达到阈值的图像数。
    read_correct
        端到端读对的图像数：匹配框存在，且识别结果与标注完全一致。

    由此得到：
        定位召回 = localized / images
        定位精确 = localized / predictions
        端到端召回 = read_correct / images
        端到端精确 = read_correct / predictions

    gt_box_exact / gt_box_cer
        用**标注水平框**裁剪后识别的整牌准确率与字符错误率，分母是全部图像。
    gt_corners_exact / gt_corners_cer
        用**标注四角点**矫正后识别的整牌准确率与字符错误率，分母是全部图像。
        这一组是「角点矫正能带来多少收益」的上限估计，不是端到端能力。
    gt_corners_warped / fallback
        矫正成功与回退到水平框的图像数。
    gt_corners_corrected / regressed
        角点矫正让结果由错变对 / 由对变错的图像数。
    matched_gt_box_exact / matched_pred_box_exact
        只在「匹配上」的子集上统计的整牌准确率，用于分离定位误差与识别误差。
    """

    def __init__(self):
        self.num_images = 0
        self.num_predictions = 0
        self.num_localized = 0
        self.num_read_correct = 0
        self.num_characters = 0

        self.num_gt_box_exact = 0
        self.num_gt_box_edits = 0
        self.num_gt_corners_exact = 0
        self.num_gt_corners_edits = 0

        self.num_matched_gt_box_exact = 0
        self.num_matched_prediction_exact = 0

        self.num_rectified = 0
        self.num_corrected = 0
        self.num_regressed = 0

    def add(
        self,
        ground_truth,
        text_from_gt_box,
        text_from_gt_corners,
        text_from_detection,
        num_predictions,
        was_rectified,
    ):
        """累加一张图的统计结果。

        参数:
            ground_truth: 标注车牌字符串。
            text_from_gt_box: 用标注水平框裁剪后的识别结果。
            text_from_gt_corners: 用标注四角点矫正后的识别结果。
            text_from_detection: 用匹配到的预测框识别的结果；未匹配时为 None。
            num_predictions: 本图的预测框数量。
            was_rectified: 标注角点是否成功完成矫正。
        """
        from recognizer import edit_distance

        self.num_images += 1
        self.num_predictions += num_predictions
        self.num_characters += len(ground_truth)

        if text_from_gt_box == ground_truth:
            self.num_gt_box_exact += 1
        self.num_gt_box_edits += edit_distance(text_from_gt_box, ground_truth)

        if text_from_gt_corners == ground_truth:
            self.num_gt_corners_exact += 1
        self.num_gt_corners_edits += edit_distance(text_from_gt_corners, ground_truth)

        if was_rectified:
            self.num_rectified += 1

        # 「由错变对」与「由对变错」都以标注框裁剪为基线来比较。
        if text_from_gt_box != ground_truth and text_from_gt_corners == ground_truth:
            self.num_corrected += 1
        if text_from_gt_box == ground_truth and text_from_gt_corners != ground_truth:
            self.num_regressed += 1

        if text_from_detection is not None:
            self.num_localized += 1
            if text_from_detection == ground_truth:
                self.num_read_correct += 1
            # 匹配子集上的两项准确率，分别对应「标注框」和「预测框」两种裁剪。
            if text_from_gt_box == ground_truth:
                self.num_matched_gt_box_exact += 1
            if text_from_detection == ground_truth:
                self.num_matched_prediction_exact += 1

    def result(self):
        """转换成写入报告的字典。键名与历史报告保持一致。"""
        return {
            "images": self.num_images,
            "predictions": self.num_predictions,
            "localized": self.num_localized,
            "read_correct": self.num_read_correct,
            "detection_recall": safe_divide(self.num_localized, self.num_images),
            "detection_precision": safe_divide(self.num_localized, self.num_predictions),
            "e2e_recall": safe_divide(self.num_read_correct, self.num_images),
            "e2e_precision": safe_divide(self.num_read_correct, self.num_predictions),
            "gt_box_exact": safe_divide(self.num_gt_box_exact, self.num_images),
            "gt_box_cer": safe_divide(self.num_gt_box_edits, self.num_characters),
            "gt_corners_exact": safe_divide(self.num_gt_corners_exact, self.num_images),
            "gt_corners_cer": safe_divide(self.num_gt_corners_edits, self.num_characters),
            "gt_corners_warped": self.num_rectified,
            "gt_corners_fallback": self.num_images - self.num_rectified,
            "gt_corners_corrected": self.num_corrected,
            "gt_corners_regressed": self.num_regressed,
            "matched_gt_box_exact": safe_divide(
                self.num_matched_gt_box_exact, self.num_localized
            ),
            "matched_pred_box_exact": safe_divide(
                self.num_matched_prediction_exact, self.num_localized
            ),
        }


def evaluate(args, root):
    """在指定划分上做端到端评估，并写出 JSON 报告。

    每张图会做三次识别：标注框裁剪、标注角点矫正、匹配到的预测框裁剪。
    三者共用同一个识别器，因此可以观察「裁剪方式」带来的差异。

    参数:
        args: 命令行参数。
        root: 原图根目录。
    """
    from recognizer import crop, read_image, rectify

    if args.output.exists():
        raise FileExistsError(args.output)

    detector, recognizer, device = inference_context(args)

    groups = defaultdict(Scores)
    records = read_manifest(args.work, args.split)

    for index, record in enumerate(records, 1):
        image = read_image(root / record.image)
        ground_truth_box = clip_box(record.box, image.shape[1], image.shape[0])

        candidates = detect(image, detector, args)

        # 每张图只匹配一个预测框：按分数降序，取第一个 IoU 达标的。
        # 匹配过程刻意不看识别结果，否则定位指标会被 OCR 影响。
        matched_box = None
        for candidate_box, _score in candidates:
            if iou(ground_truth_box, candidate_box) >= args.iou:
                matched_box = candidate_box
                break

        gt_box_crop = crop(image, ground_truth_box)

        # 标注角点矫正；角点非法时回退成标注框裁剪，保证三次识别都有输入。
        gt_corners_image = rectify(image, record.corners)
        if gt_corners_image is None:
            gt_corners_crop = gt_box_crop
        else:
            gt_corners_crop = gt_corners_image

        crops = [gt_box_crop, gt_corners_crop]
        if matched_box is not None:
            crops.append(crop(image, matched_box))

        texts = recognize(crops, recognizer, device)
        text_from_gt_box = texts[0]
        text_from_gt_corners = texts[1]
        if matched_box is not None:
            text_from_detection = texts[2]
        else:
            text_from_detection = None

        for key in ("all", record.group):
            groups[key].add(
                record.text,
                text_from_gt_box,
                text_from_gt_corners,
                text_from_detection,
                len(candidates),
                gt_corners_image is not None,
            )

        if index % 1000 == 0:
            print(f"Evaluated {index:,}/{len(records):,}", flush=True)

    dataset_info = json.loads((args.work / "dataset.json").read_text(encoding="utf-8"))

    report = {
        "split": args.split,
        "device": args.device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": MAX_DETECTIONS,
        "detector": str(Path(args.detector).resolve()),
        "recognizer": str(Path(args.recognizer).resolve()),
        "dataset": dataset_info,
        "groups": {},
    }
    for key, statistics in sorted(groups.items()):
        report["groups"][key] = statistics.result()

    write_report(args.output, report)


def write_report(path, report):
    """写出 JSON 报告，并同时打印到标准输出。

    使用 ``"x"`` 模式打开文件，保证不会覆盖已有报告。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")
    print(serialized)


def dataset_metadata(args):
    """读取工作目录下的 ``dataset.json``。"""
    metadata_path = args.work / "dataset.json"
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def train_detector(args):
    """用 Ultralytics 训练 YOLO 检测器。

    索引式数据集（``layout`` 为 ``indexed``）需要自定义 Trainer，
    由它直接读 jsonl 索引，而不是读 ``images/`` 目录。
    """
    from ultralytics import YOLO, settings

    # 关闭 Ultralytics 的同步功能，避免训练结束后卡在联网上传。
    settings.update({"sync": False})

    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)

    trainer_class = None
    if dataset_metadata(args).get("layout") == "indexed":
        from manifest_yolo import ManifestTrainer

        trainer_class = ManifestTrainer

    model = YOLO(args.model)
    model.train(
        trainer=trainer_class,
        data=str((args.work / "detect.yaml").resolve()),
        project=str(destination.parent),
        name=destination.name,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        # 车牌不会上下颠倒，水平翻转还会破坏字符顺序，因此关闭翻转增广。
        fliplr=0.0,
        flipud=0.0,
        cache=False,
        plots=False,
        amp=not args.no_amp,
    )


def det_ap(args):
    """用 Ultralytics 口径计算检测 AP50 与 AP50-95。

    注意：这是 Ultralytics 的多预测、COCO 式口径，
    与 CCPD 论文的单预测、IoU > 0.7 口径不同，报告时必须注明。
    """
    from ultralytics import YOLO

    if args.output.exists():
        raise FileExistsError(args.output)

    model = YOLO(args.detector)

    validator_class = None
    if dataset_metadata(args).get("layout") == "indexed":
        from manifest_yolo import ManifestValidator

        validator_class = ManifestValidator

    metrics = model.val(
        validator=validator_class,
        data=str((args.work / "detect.yaml").resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.output.resolve().parent),
        name=args.output.stem + "-val",
        plots=False,
        conf=0.001,
    )

    report = {
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": 0.001,
        "detector": str(args.detector.resolve()),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }
    write_report(args.output, report)


def positive_int(value):
    """argparse 类型：必须是正整数。"""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def probability(value):
    """argparse 类型：必须落在 (0, 1] 区间。"""
    parsed = float(value)
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("expected a value between 0 (exclusive) and 1")
    return parsed


def add_dataset_arguments(parser):
    """为需要读数据集的子命令添加 ``--work`` 与 ``--output``。"""
    parser.add_argument(
        "--work",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="数据集索引目录（默认：%(default)s）",
    )
    parser.add_argument("--output", type=Path, required=True, help="输出路径，必须不存在")


def add_device_argument(parser):
    """为所有子命令添加 ``--device``。"""
    parser.add_argument("--device", default="cuda:0", help="cuda:0 或 cpu")


def build_argument_parser():
    """构建完整的命令行解析器。

    每个子命令单独声明参数，而不是用循环批量生成，
    这样每个命令支持哪些选项一目了然。
    """
    # RawDescriptionHelpFormatter 保留文档字符串里的换行，让 --help 更好读。
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    # ---- prepare：生成数据集索引 ----
    prepare_parser = commands.add_parser("prepare", help="生成数据集索引与配置")
    default_data = Path("data")
    prepare_parser.add_argument(
        "--data",
        type=Path,
        default=default_data,
        help="CCPD2019 与 CCPD2020 的父目录（默认：%(default)s）",
    )
    prepare_parser.add_argument("--work", type=Path, required=True, help="输出工作目录，必须不存在")
    prepare_parser.add_argument(
        "--protocol",
        choices=("disjoint", "official"),
        default="disjoint",
        help="disjoint 表示按车牌字符串隔离划分",
    )
    prepare_parser.add_argument(
        "--indexed",
        action="store_true",
        help="只写 jsonl 索引，直接读原始 JPEG，不复制图片",
    )
    prepare_parser.add_argument(
        "--limit",
        type=positive_int,
        help="每个（划分, 分组）最多抽样多少张，用于小规模冒烟测试",
    )
    prepare_parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    prepare_parser.add_argument("--green-only", action="store_true", help="只使用绿牌")

    # ---- train-det：训练检测器 ----
    detector_parser = commands.add_parser("train-det", help="训练 YOLO 水平框检测器")
    add_device_argument(detector_parser)
    add_dataset_arguments(detector_parser)
    detector_parser.add_argument("--imgsz", type=positive_int, default=640, help="训练输入边长")
    detector_parser.add_argument("--seed", type=int, default=42)
    detector_parser.add_argument("--epochs", type=positive_int, default=30)
    detector_parser.add_argument("--batch", type=positive_int, default=4, help="批大小")
    detector_parser.add_argument(
        "--workers", type=int, choices=range(0, 17), default=0, help="数据加载进程数"
    )
    detector_parser.add_argument("--model", default="yolo26n.pt", help="初始权重")
    detector_parser.add_argument("--no-amp", action="store_true", help="关闭混合精度")

    # ---- train-ocr：训练识别器 ----
    ocr_parser = commands.add_parser("train-ocr", help="训练 CRNN 识别器")
    add_device_argument(ocr_parser)
    add_dataset_arguments(ocr_parser)
    ocr_parser.add_argument("--seed", type=int, default=42)
    ocr_parser.add_argument("--epochs", type=positive_int, default=30)
    ocr_parser.add_argument("--batch", type=positive_int, default=32, help="批大小")
    ocr_parser.add_argument(
        "--workers", type=int, choices=range(0, 17), default=0, help="数据加载进程数"
    )
    ocr_parser.add_argument("--lr", type=float, default=0.001, help="学习率")

    # ---- det-ap：计算检测 AP ----
    ap_parser = commands.add_parser("det-ap", help="计算检测 AP50 与 AP50-95")
    add_device_argument(ap_parser)
    add_dataset_arguments(ap_parser)
    ap_parser.add_argument("--imgsz", type=positive_int, default=640)
    ap_parser.add_argument("--batch", type=positive_int, default=4)
    ap_parser.add_argument("--workers", type=int, choices=range(0, 17), default=0)
    ap_parser.add_argument("--split", choices=("val", "test"), default="test")
    ap_parser.add_argument("--detector", type=Path, required=True, help="检测器权重")

    # ---- evaluate：端到端评估 ----
    evaluate_parser = commands.add_parser("evaluate", help="端到端评估")
    add_device_argument(evaluate_parser)
    add_dataset_arguments(evaluate_parser)
    evaluate_parser.add_argument("--imgsz", type=positive_int, default=640)
    evaluate_parser.add_argument("--split", choices=("val", "test"), default="test")
    evaluate_parser.add_argument("--detector", type=Path, required=True, help="检测器权重")
    evaluate_parser.add_argument("--recognizer", type=Path, required=True, help="识别器权重")
    evaluate_parser.add_argument(
        "--conf", type=probability, default=0.25, help="检测置信度阈值"
    )
    evaluate_parser.add_argument(
        "--iou", type=probability, default=0.5, help="检测框与标注框的匹配 IoU 阈值"
    )

    # ---- infer：单图推理 ----
    infer_parser = commands.add_parser("infer", help="对单张图片推理")
    add_device_argument(infer_parser)
    infer_parser.add_argument("--imgsz", type=positive_int, default=640)
    infer_parser.add_argument("--detector", type=Path, required=True, help="检测器权重")
    infer_parser.add_argument("--recognizer", type=Path, required=True, help="识别器权重")
    infer_parser.add_argument(
        "--conf", type=probability, default=0.25, help="检测置信度阈值"
    )
    infer_parser.add_argument("image", type=Path, help="待推理的图片路径")
    infer_parser.add_argument(
        "--corners", type=Path, help="可选的角点模型权重，启用透视矫正"
    )

    return parser


def main():
    """解析命令行并分发到对应处理函数。"""
    # 把 Ultralytics 的配置写到项目内，避免污染用户主目录。
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))
    # 保证中文路径和中文输出在 Windows 控制台正常显示。
    sys.stdout.reconfigure(encoding="utf-8")

    parser = build_argument_parser()
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args)
    elif args.command == "train-det":
        train_detector(args)
    elif args.command == "train-ocr":
        from recognizer import train

        dataset = dataset_metadata(args)
        train(args, Path(dataset["data"]))
    elif args.command == "det-ap":
        det_ap(args)
    elif args.command == "evaluate":
        dataset = dataset_metadata(args)
        evaluate(args, Path(dataset["data"]))
    elif args.command == "infer":
        infer(args)


if __name__ == "__main__":
    main()
