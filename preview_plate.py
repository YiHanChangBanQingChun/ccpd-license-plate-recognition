"""把检测框和识别结果画到图片上，用于人工检查模型效果。

三种模式：

    preview  打开 Matplotlib 窗口（需要图形界面）
    save     只保存 PNG（适合 SSH / 无桌面环境）
    both     先保存 PNG，再打开窗口

默认从测试集随机抽一张图。可用 ``--seed`` 复现同一张，或用 ``--image`` 指定图片。
"""

import argparse
import os
from pathlib import Path
import random
import sys

from ccpd import read_manifest
from copy_ccpd_subset import DEFAULT_OUTPUT, PROJECT
from plate import (
    dataset_metadata,
    detect,
    inference_context,
    inference_crops,
    positive_int,
    probability,
    recognize,
)


# 框线颜色与文字背景色，选用与绿色车牌相近的深绿，避免遮挡字符。
BOX_COLOR = "#21c781"
LABEL_BACKGROUND = "#075a3c"

# 框线宽度与字号（像素）。
BOX_LINE_WIDTH = 2
LABEL_FONT_SIZE = 12

# 框上边缘低于这个高度时，把标签画在框下方，避免超出画布。
LABEL_BELOW_THRESHOLD = 32


def select_image(args):
    """决定要画哪张图。

    参数:
        args: 命令行参数，``image`` 非空时直接使用，否则从测试集随机抽。

    返回:
        图片路径。
    """
    if args.image is not None:
        return args.image

    records = read_manifest(args.work, "test")
    if not records:
        raise ValueError(f"Empty test manifest in {args.work}")

    # 用独立的随机源，避免影响其他模块的全局随机状态。
    random_generator = random.Random(args.seed)
    record = random_generator.choice(records)

    dataset_root = Path(dataset_metadata(args)["data"])
    return dataset_root / record.image


def draw(image, detections, texts):
    """绘制检测框和识别文本。

    参数:
        image: 原图（BGR）。
        detections: ``[(框, 分数), ...]``。
        texts: 与 ``detections`` 等长的识别结果。

    返回:
        Matplotlib 的 Figure 对象，由调用方负责保存或显示。
    """
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle

    height, width = image.shape[:2]

    # 画布按 100 dpi、每像素 1/100 英寸设置，使输出 PNG 与原图等分辨率。
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    axes = figure.add_axes((0, 0, 1, 1))

    # Matplotlib 期望 RGB，而 OpenCV 给的是 BGR，所以反转通道维。
    rgb_image = image[:, :, ::-1]
    # extent 把图像坐标映射到数据坐标，并把 y 轴翻转成「向下为正」的图像惯例。
    axes.imshow(rgb_image, extent=(0, width, height, 0))
    axes.set_axis_off()

    # 车牌含汉字，必须指定中文字体，否则会显示成方框。
    windows_directory = os.environ.get("WINDIR", "C:/Windows")
    font_path = Path(windows_directory) / "Fonts" / "msyh.ttc"  # 微软雅黑
    if font_path.is_file():
        font = FontProperties(fname=str(font_path))
    else:
        # 非 Windows 环境下的后备字体列表。
        font = FontProperties(
            family=["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "sans-serif"]
        )

    for (box, _score), text in zip(detections, texts):
        left, top, right, bottom = box

        rectangle = Rectangle(
            (left, top),
            right - left,
            bottom - top,
            fill=False,
            edgecolor=BOX_COLOR,
            linewidth=BOX_LINE_WIDTH,
        )
        axes.add_patch(rectangle)

        # 框离画布顶部太近时，标签改画到框下方。
        label_above = top >= LABEL_BELOW_THRESHOLD
        vertical_alignment = "bottom" if label_above else "top"
        offset_y = 3 if label_above else -3

        axes.annotate(
            text or "未读出",
            (left, top),
            xytext=(0, offset_y),
            textcoords="offset points",
            va=vertical_alignment,
            fontproperties=font,
            color="white",
            fontsize=LABEL_FONT_SIZE,
            bbox={"facecolor": LABEL_BACKGROUND, "edgecolor": "none", "pad": 3},
        )

    axes.set(xlim=(0, width), ylim=(height, 0))
    return figure


def build_argument_parser():
    """构建命令行解析器。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=("preview", "save", "both"),
        default="preview",
        help="preview 只开窗口，save 只存图，both 两者都做",
    )
    parser.add_argument("--image", type=Path, help="指定图片，默认从测试集随机抽一张")
    parser.add_argument("--work", type=Path, default=DEFAULT_OUTPUT, help="数据集工作目录")
    parser.add_argument("--seed", type=int, help="随机抽图的种子，用于复现")
    parser.add_argument("--output", type=Path, help="PNG 输出路径，默认写到 runs/previews")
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
    parser.add_argument("--device", default="cuda:0", help="cuda:0 或 cpu")
    parser.add_argument("--corners", type=Path, help="可选的角点模型权重，启用透视矫正")
    parser.add_argument("--imgsz", type=positive_int, default=640, help="检测输入边长")
    parser.add_argument("--conf", type=probability, default=0.25, help="检测置信度阈值")
    return parser


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".ultralytics"))

    parser = build_argument_parser()
    args = parser.parse_args()

    # --output 只在需要写文件时才有意义。
    if args.mode == "preview" and args.output is not None:
        parser.error("--output requires --mode save or both")

    image_path = select_image(args)

    if args.output is None:
        default_name = f"{image_path.stem}_recognized.png"
        output_path = PROJECT / "runs" / "previews" / default_name
    else:
        output_path = args.output

    if args.mode != "preview":
        if output_path.suffix.lower() != ".png":
            parser.error("--output must end in .png")
        if output_path.exists():
            parser.error(f"Output already exists: {output_path}")

    import matplotlib

    # save 模式必须用不依赖显示器的后端；preview/both 保持默认后端。
    if args.mode == "save":
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    from recognizer import read_image

    if args.mode != "save" and plt.get_backend().lower() == "agg":
        parser.error(
            "Matplotlib preview needs a GUI backend. "
            "Run in desktop PowerShell or use --mode save."
        )

    print(f"Image: {image_path.resolve()}")

    detector, recognizer, device = inference_context(args)
    image = read_image(image_path)
    detections = detect(image, detector, args)
    crops = inference_crops(image, detections, args, device)
    texts = recognize(crops, recognizer, device)

    if not detections:
        print("No plates detected.")

    for (_box, score), text in zip(detections, texts):
        print(f"{text or '未读出'}  detection_score={score:.3f}")

    figure = draw(image, detections, texts)
    try:
        if args.mode != "preview":
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # "xb" 模式：文件已存在就报错，避免覆盖历史预览图。
            with output_path.open("xb") as stream:
                figure.savefig(stream, format="png")
            print(f"Saved: {output_path.resolve()}")

        if args.mode != "save":
            plt.show()
    finally:
        plt.close(figure)


if __name__ == "__main__":
    main()
