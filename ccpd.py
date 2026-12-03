"""解析 CCPD 数据集，并生成可复现的索引与 Ultralytics 数据集配置。

本模块只负责「数据」这一层，不涉及任何模型：

1. 从 CCPD 文件名中解析车牌文本、水平框和四角点（``parse_name``）。
2. 把 CCPD2019 / CCPD2020 的原始目录整理成 train / val / test 三个划分
   （``collect`` 与 ``partition``）。
3. 把划分写成 ``{split}.jsonl`` 索引和 ``detect.yaml`` 配置（``prepare``）。
4. 提供其他模块复用的小工具：IoU、框裁剪、读索引、写 JSONL。

术语约定
--------
水平框（bounding box）
    轴对齐矩形，格式为 ``(x1, y1, x2, y2)``，单位是原图像素。
四角点（corners）
    车牌在图像中的四个顶点，顺序统一为「左上、右上、右下、左下」，
    用于把倾斜车牌透视矫正成正面矩形。
分组（group）
    数据来源类别，例如 ``green``、``blue_tilt``。评估时按分组分别统计，
    这样能看出模型在清晰蓝牌、模糊蓝牌、倾斜蓝牌上的差异。
划分（split）
    ``train`` / ``val`` / ``test``，分别用于训练、调参与最终报告。
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import mkdtemp
from uuid import uuid4

from PIL import Image, UnidentifiedImageError


# 省份简称与特殊用途汉字，对应车牌第一位。共 33 个，
# 其中「警」「学」用于警车和教练车，不是省级行政区。
PROVINCES = "皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学"

# 车牌第二位允许的字母。按车牌规范，字母 I 与 O 不使用，避免与数字 1、0 混淆。
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

# 第三位及之后既可以是字母也可以是数字。
ALNUM = LETTERS + "0123456789"

# 完整字符表：33 个省份/特殊汉字 + 24 个字母 + 10 个数字，共 67 个字符。
# 训练时字符编号从 1 开始（编号 0 留给 CTC 的 blank 占位符），
# 因此字符表中第 i 个字符（从 0 数）对应的编号是 i + 1。
VOCAB = PROVINCES + ALNUM

# 三个数据划分，顺序固定为 训练 -> 验证 -> 测试。
SPLITS = ("train", "val", "test")

# CCPD2019 测试集包含的六个困难子集。
# db=数据库检索图，blur=模糊，fn=远距离/小目标，rotate=旋转，tilt=倾斜，challenge=综合挑战。
BLUE_TEST_CATEGORIES = ("db", "blur", "fn", "rotate", "tilt", "challenge")


@dataclass(frozen=True)
class Plate:
    """一条车牌样本的元信息，也是 ``{split}.jsonl`` 中每一行的结构。

    属性:
        image: 相对数据集根目录的图片路径，例如 ``CCPD2020/ccpd_green/train/xxx.jpg``。
        split: 所属划分，取值 ``train`` / ``val`` / ``test``。
        group: 所属分组，例如 ``green``、``blue_base``、``blue_tilt``。
        text: 车牌字符串，例如 ``皖AD66178``。
        box: 水平框 ``(x1, y1, x2, y2)``，原图像素坐标。
        corners: 四角点，顺序为「左上、右上、右下、左下」，每个点是 ``(x, y)``。
    """

    image: str
    split: str
    group: str
    text: str
    box: tuple
    corners: tuple


def parse_name(filename, text_length):
    """从 CCPD 文件名中解析车牌文本、水平框和四角点。

    CCPD 的文件名由 7 个字段用 ``-`` 连接而成，例如::

        025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg

    字段含义依次是：区域编号、倾斜角度、水平框、四角点、字符编号、亮度、模糊度。

    参数:
        filename: 图片文件名（可以带目录）。
        text_length: 车牌字符数，普通蓝牌为 7，新能源绿牌为 8。

    返回:
        ``(text, box, corners)`` 三元组：
        - ``text`` 是解码后的车牌字符串；
        - ``box`` 是 ``(x1, y1, x2, y2)``；
        - ``corners`` 是重排后的四角点，顺序为左上、右上、右下、左下。

    异常:
        ValueError: 字段数量、坐标格式或字符编号不合法。
    """
    fields = Path(filename).stem.split("-")
    if len(fields) != 7:
        raise ValueError("expected seven CCPD fields")

    def parse_points(field, expected_count):
        """把 ``x1&y1_x2&y2_...`` 形式的字段解析成坐标点列表。"""
        points = []
        for pair in field.split("_"):
            parts = pair.split("&")
            # 每个点必须是两个整数；先原样转成元组，长度检查放在后面统一做，
            # 这样错误信息与字段语义一致，而不是在解包时抛出难以理解的异常。
            points.append(tuple(int(part) for part in parts))
        if len(points) != expected_count:
            raise ValueError("invalid coordinate field")
        for point in points:
            if len(point) != 2:
                raise ValueError("invalid coordinate field")
        return points

    # 第 3 个字段是水平框，只有左上和右下两个点。
    upper_left, lower_right = parse_points(fields[2], 2)
    left, top = upper_left
    right, bottom = lower_right
    if right <= left or bottom <= top:
        raise ValueError("invalid bounding box")

    # 第 4 个字段是四角点，CCPD 的存储顺序是「右下、左下、左上、右上」。
    # 这里统一重排成图像处理中更常用的「左上、右上、右下、左下」。
    bottom_right, bottom_left, top_left, top_right = parse_points(fields[3], 4)

    # 第 5 个字段是每个字符在字符表中的编号，用下划线连接。
    character_indices = list(map(int, fields[4].split("_")))
    if len(character_indices) != text_length:
        raise ValueError(f"expected {text_length} characters")

    # 车牌不同位置的候选字符集合不同：
    # 第 1 位是省份，第 2 位是字母，之后每一位是字母或数字。
    character_tables = [PROVINCES, LETTERS] + [ALNUM] * (text_length - 2)

    characters = []
    for position, table in enumerate(character_tables):
        index = character_indices[position]
        if index < 0 or index >= len(table):
            raise ValueError("invalid character index or no-character sentinel")
        characters.append(table[index])
    text = "".join(characters)

    corners = (top_left, top_right, bottom_right, bottom_left)
    return text, (left, top, right, bottom), corners


def jpgs(folder):
    """返回目录下所有 JPEG 文件，按文件名排序以保证可复现。"""
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    paths = sorted(folder.glob("*.jpg"))
    if not paths:
        raise ValueError(f"No JPEGs in {folder}")
    return paths


def blue_lists(root):
    """按官方划分名单产出 CCPD2019 蓝牌图片路径。

    官方归档提供 ``splits/train.txt``、``val.txt``、``test.txt`` 三个名单，
    每行是相对 ``CCPD2019`` 的图片路径，例如 ``ccpd_base/xxx.jpg``。

    参数:
        root: CCPD2019 的父目录，其下应有 ``CCPD2019`` 与 ``splits`` 两个子目录。

    产出:
        ``(split, group, text_length, image_paths)`` 四元组，每个类别产出一次。
    """
    # 官方归档里目录名既可能是 splits 也可能是 split，两种都接受。
    split_directory = None
    for candidate_name in ("splits", "split"):
        candidate = root / candidate_name
        if candidate.is_dir():
            split_directory = candidate
            break
    if split_directory is None:
        raise FileNotFoundError(f"Missing official CCPD split directory in {root}")

    for split in SPLITS:
        list_path = split_directory / f"{split}.txt"

        # 训练和验证只使用 ccpd_base；测试集才使用六个困难子集。
        if split == "test":
            allowed_folders = {"ccpd_" + name for name in BLUE_TEST_CATEGORIES}
        else:
            allowed_folders = {"ccpd_base"}

        grouped_paths = {}
        with list_path.open(encoding="utf-8-sig") as stream:
            for raw_line in stream:
                item = raw_line.strip().replace("\\", "/")
                if not item:
                    continue

                relative_path = Path(item)
                parts = relative_path.parts
                # 有些名单会带上顶层目录名，这里统一去掉。
                if parts and parts[0] == root.name:
                    parts = parts[1:]

                # 训练/验证名单只写文件名，目录默认是 ccpd_base。
                if len(parts) == 1 and split != "test":
                    parts = ("ccpd_base", parts[0])

                is_expected = (
                    len(parts) == 2
                    and parts[0] in allowed_folders
                    and relative_path.suffix.lower() == ".jpg"
                )
                if not is_expected:
                    raise ValueError(f"Unexpected image in {list_path}: {item}")

                folder, filename = parts
                grouped_paths.setdefault(folder, []).append(root / folder / filename)

        # 每个划分必须包含预期的全部类别，缺类别说明名单文件不完整。
        if grouped_paths.keys() != allowed_folders:
            raise ValueError(f"Missing categories in official split: {list_path}")

        for folder, image_paths in grouped_paths.items():
            # folder 形如 ccpd_base，去掉 "ccpd_" 前缀作为分组名，得到 blue_base。
            yield split, "blue_" + folder[5:], 7, image_paths


def collect(root, green_only, check_files=False):
    """扫描全部原始图片，解析文件名并收集成 ``Plate`` 记录。

    参数:
        root: 同时包含 ``CCPD2019`` 和 ``CCPD2020`` 的父目录。
        green_only: 为真时只收集绿牌，跳过 CCPD2019。
        check_files: 为真时额外抽查每个分组首尾图片是否存在，
            索引模式下用于尽早发现磁盘路径失效。

    返回:
        ``(records, rejected)``：解析成功的记录列表，以及被拒绝的文件和原因。
    """
    sources = []
    if not green_only:
        sources.extend(list(blue_lists(root / "CCPD2019")))

    green_directory = root / "CCPD2020" / "ccpd_green"
    for split in SPLITS:
        sources.append((split, "green", 8, jpgs(green_directory / split)))

    records = []
    rejected = []
    seen_paths = set()

    for split, group, text_length, image_paths in sources:
        if check_files:
            for path in (image_paths[0], image_paths[-1]):
                if not path.is_file():
                    raise FileNotFoundError(path)

        for image_path in image_paths:
            relative_path = image_path.relative_to(root).as_posix()
            if relative_path in seen_paths:
                raise ValueError(f"Repeated input path: {relative_path}")
            seen_paths.add(relative_path)

            try:
                text, box, corners = parse_name(image_path.name, text_length)
            except ValueError as error:
                rejected.append({"image": relative_path, "reason": str(error)})
                continue

            records.append(Plate(relative_path, split, group, text, box, corners))

    return records, rejected


def partition(records, protocol):
    """按车牌字符串做划分隔离，避免同一个牌号同时出现在训练和测试中。

    规则：同一个车牌字符串若出现在多个划分，按 ``test > val > train`` 的优先级，
    只在优先级最高的那个划分中保留样本。

    参数:
        records: 全部样本。
        protocol: ``disjoint`` 表示执行隔离；``official`` 表示保留官方原始划分。

    返回:
        ``(records, overlap)``：处理后的样本，以及被剔除样本按 ``(split, group)``
        的计数，用于在 ``dataset.json`` 中说明隔离强度。
    """
    split_priority = {"train": 0, "val": 1, "test": 2}

    # 第一步：找出每个车牌字符串出现过的最高优先级划分。
    highest_priority = {}
    for record in records:
        priority = split_priority[record.split]
        previous_priority = highest_priority.get(record.text)
        if previous_priority is None or priority > previous_priority:
            highest_priority[record.text] = priority

    # 第二步：统计「因为更高优先级划分已有同牌号」而被剔除的样本。
    overlap = Counter()
    for record in records:
        if split_priority[record.split] < highest_priority[record.text]:
            overlap[(record.split, record.group)] += 1

    if protocol == "disjoint":
        kept_records = []
        for record in records:
            if split_priority[record.split] == highest_priority[record.text]:
                kept_records.append(record)
        records = kept_records

    return records, overlap


def iou(box, other):
    """计算两个水平框的交并比（Intersection over Union）。

    参数:
        box: 第一个框 ``(x1, y1, x2, y2)``。
        other: 第二个框，格式相同。

    返回:
        交并比，范围 0 到 1；两个框面积都为 0 时返回 0。
    """
    left, top, right, bottom = box
    other_left, other_top, other_right, other_bottom = other

    intersection_width = max(0, min(right, other_right) - max(left, other_left))
    intersection_height = max(0, min(bottom, other_bottom) - max(top, other_top))
    intersection_area = intersection_width * intersection_height

    box_area = (right - left) * (bottom - top)
    other_area = (other_right - other_left) * (other_bottom - other_top)
    union_area = box_area + other_area - intersection_area

    if union_area <= 0:
        return 0.0
    return intersection_area / union_area


def jsonl_row(stream, row):
    """把一行记录写成 JSONL，并保持中文原样（不转成 \\uXXXX）。"""
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_manifest(work, split):
    """读取某个划分的索引文件，返回 ``Plate`` 列表。"""
    manifest_path = Path(work) / f"{split}.jsonl"
    records = []
    with manifest_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            records.append(Plate(**row))
    return records


def jpeg_dimensions(path):
    """读取 JPEG 的宽高，同时做三项安全检查。

    之所以不直接用 OpenCV 读图，是因为索引阶段要检查的正是「文件本身是否可用」：
    必须确认它是 JPEG、尺寸合理、没有旋转 EXIF、并且带有完整的结束标记。

    参数:
        path: JPEG 文件路径。

    返回:
        ``(width, height)``。

    异常:
        ValueError: 不是 JPEG、尺寸过小、带旋转 EXIF，或缺少结束标记。
    """
    with path.open("rb") as stream:
        with Image.open(stream) as image:
            if image.format != "JPEG" or min(image.size) < 10:
                raise ValueError("expected a JPEG of at least 10 pixels on each side")

            # EXIF 方向不为 1 时，像素坐标与显示方向不一致，
            # 而 CCPD 的标注是按原始像素坐标给出的，无法直接对齐。
            exif_orientation = image.getexif().get(274, 1)
            if exif_orientation != 1:
                raise ValueError("rotated EXIF is ambiguous for native pixel coordinates")

            # Ultralytics 可能给缺少结束标记的 JPEG 补上标记，那会就地改写文件。
            # 这里提前拒绝，避免源文件被硬链接进数据集后再被修改。
            stream.seek(-2, os.SEEK_END)
            end_marker = stream.read()
            if end_marker != b"\xff\xd9":
                raise ValueError("missing JPEG end marker")

            return image.size


def clip_box(box, width, height):
    """把框裁剪到图像范围内。

    CCPD 里少数标注框会略微越界，训练前必须裁剪，否则裁剪出的图块尺寸不对。

    参数:
        box: ``(x1, y1, x2, y2)``。
        width: 图像宽度。
        height: 图像高度。

    返回:
        裁剪后的框。
    """
    x1, y1, x2, y2 = box
    clipped_x1 = max(0, x1)
    clipped_y1 = max(0, y1)
    clipped_x2 = min(width, x2)
    clipped_y2 = min(height, y2)
    return clipped_x1, clipped_y1, clipped_x2, clipped_y2


def make_label(job, *, root, images, labels):
    """把一条样本导出成 YOLO 需要的「图片硬链接 + 标签文件」。

    这是 ``prepare`` 在线程池里并行执行的工作函数。

    参数:
        job: ``(index, record)``，index 决定导出后的文件名。
        root: 原图根目录。
        images: 导出图片的目录。
        labels: 导出标签的目录。

    返回:
        ``(index, record, reason, was_clipped)``：
        - ``reason`` 为 None 表示成功，否则是被拒绝的原因；
        - ``was_clipped`` 表示标注框是否被裁剪过。
    """
    index, record = job
    source = root / record.image

    try:
        width, height = jpeg_dimensions(source)
    except (UnidentifiedImageError, ValueError) as error:
        return index, record, str(error), False

    box = clip_box(record.box, width, height)
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return index, record, "box outside image", False

    stem = f"{index:07d}"
    # 用硬链接而不是复制，节省磁盘空间；源文件在准备阶段已确认不会被改写。
    os.link(source, images / f"{stem}.jpg")

    # YOLO 标签格式：类别编号 + 中心点 x、中心点 y、宽、高，全部按图像尺寸归一化。
    center_x = (x1 + x2) / (2 * width)
    center_y = (y1 + y2) / (2 * height)
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    coordinates = (center_x, center_y, box_width, box_height)

    label_text = "0 " + " ".join(f"{value:.9f}" for value in coordinates) + "\n"
    (labels / f"{stem}.txt").write_text(label_text, encoding="ascii")

    was_clipped = box != record.box
    return index, replace(record, box=box), None, was_clipped


def split_has_samples(counts, split):
    """判断某个划分是否至少写入了一条样本。"""
    for counted_split, _group in counts:
        if counted_split == split:
            return True
    return False


def format_group_counts(counts):
    """把 ``(split, group)`` 为键的计数转换成 ``split/group`` 为键的字典。"""
    formatted = {}
    for (split, group), value in sorted(counts.items()):
        formatted[f"{split}/{group}"] = value
    return formatted


def prepare(args):
    """根据命令行参数生成数据集工作目录。

    产出的目录结构::

        <work>/
        ├── dataset.json      # 元信息，其他脚本从这里读数据根目录
        ├── detect.yaml       # Ultralytics 配置
        ├── train.jsonl       # 三个划分的索引
        ├── val.jsonl
        ├── test.jsonl
        └── rejected.jsonl    # 被拒绝的文件及原因

    索引模式（``--indexed``）只写 jsonl，不复制图片；
    非索引模式会把图片硬链接进 ``images/`` 并写 YOLO 标签。

    参数:
        args: 已解析的命令行参数。
    """
    root = args.data.resolve()
    output = args.work.resolve()

    # 硬链接不能跨盘，因此非索引模式下工作目录必须与数据在同一块磁盘。
    if not args.indexed and root.drive.casefold() != output.drive.casefold():
        raise ValueError(
            f"--work must be on {root.drive} with --data for JPEG hard links: {output}"
        )
    if output.exists():
        raise FileExistsError(f"Choose a new --work: {output}")

    records, rejected = collect(root, args.green_only, check_files=args.indexed)
    print(f"Parsed {len(records):,}; invalid filename annotations: {len(rejected):,}", flush=True)

    records, overlap = partition(records, args.protocol)

    # 小规模调试时按 (划分, 分组) 分层抽样，每层最多 limit 张。
    if args.limit:
        random_generator = random.Random(args.seed)
        grouped_records = {}
        for record in records:
            grouped_records.setdefault((record.split, record.group), []).append(record)

        limited_records = []
        for group_records in grouped_records.values():
            sample_size = min(args.limit, len(group_records))
            limited_records.extend(random_generator.sample(group_records, sample_size))
        records = limited_records

    output.parent.mkdir(parents=True, exist_ok=True)

    # 先写到临时目录，全部成功后再改名成正式目录，
    # 这样中途失败不会留下「看起来存在但内容不全」的工作目录。
    if os.name == "nt":
        # Windows 上直接新建的目录会继承工作区 ACL，桌面用户也能访问。
        stage = output.parent / f".{output.name}-{uuid4().hex}"
        stage.mkdir()
    else:
        stage = Path(mkdtemp(prefix=f".{output.name}-", dir=output.parent))

    counts = Counter()
    clipped = Counter()

    try:
        for split in SPLITS:
            if args.indexed:
                manifest_path = stage / f"{split}.jsonl"
                with manifest_path.open("w", encoding="utf-8") as manifest:
                    for record in records:
                        if record.split != split:
                            continue
                        jsonl_row(manifest, asdict(record))
                        counts[(split, record.group)] += 1

                if not split_has_samples(counts, split):
                    raise ValueError(f"No valid samples in {split}")
                continue

            images_directory = stage / "images" / split
            labels_directory = stage / "labels" / split
            images_directory.mkdir(parents=True)
            labels_directory.mkdir(parents=True)

            split_records = []
            for record in records:
                if record.split == split:
                    split_records.append(record)

            jobs = enumerate(split_records)
            export = partial(
                make_label, root=root, images=images_directory, labels=labels_directory
            )

            manifest_path = stage / f"{split}.jsonl"
            with manifest_path.open("w", encoding="utf-8") as manifest:
                with ThreadPoolExecutor(max_workers=8) as workers:
                    # 每次取 1024 条交给线程池，避免一次性把所有任务压进内存。
                    while True:
                        batch = list(islice(jobs, 1024))
                        if not batch:
                            break

                        for index, record, reason, was_clipped in workers.map(export, batch):
                            if reason is not None:
                                rejected.append({"image": record.image, "reason": reason})
                                continue
                            if was_clipped:
                                clipped[record.group] += 1
                            jsonl_row(manifest, asdict(record))
                            counts[(split, record.group)] += 1
                            if index > 0 and index % 10000 == 0:
                                print(f"{split}: processed {index:,}", flush=True)

            if not split_has_samples(counts, split):
                raise ValueError(f"No valid samples in {split}")

        rejected_path = stage / "rejected.jsonl"
        with rejected_path.open("w", encoding="utf-8") as stream:
            for row in rejected:
                jsonl_row(stream, row)

        report = {
            "data": str(root),
            "protocol": args.protocol,
            "layout": "indexed" if args.indexed else "hardlinks",
            "seed": args.seed,
            "limit_per_split_group": args.limit,
            "green_only": args.green_only,
            "counts": format_group_counts(counts),
            "records_with_identity_in_higher_priority_split": format_group_counts(overlap),
            "clipped_boxes": dict(clipped),
            "rejected": len(rejected),
        }
        report_path = stage / "dataset.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        dataset_lines = ["path: " + json.dumps(output.as_posix(), ensure_ascii=False)]
        if args.indexed:
            dataset_lines.append("plate_root: " + json.dumps(root.as_posix(), ensure_ascii=False))
            dataset_lines.append("train: train.jsonl")
            dataset_lines.append("val: val.jsonl")
            dataset_lines.append("test: test.jsonl")
        else:
            dataset_lines.append("train: images/train")
            dataset_lines.append("val: images/val")
            dataset_lines.append("test: images/test")
        dataset_lines.append("names: {0: plate}")
        dataset_yaml = "\n".join(dataset_lines) + "\n"
        (stage / "detect.yaml").write_text(dataset_yaml, encoding="utf-8")

        stage.rename(output)
    except BaseException:
        # 任何一步失败都清掉临时目录，保持「要么完整、要么不存在」。
        shutil.rmtree(stage)
        raise

    print(json.dumps(report, indent=2), flush=True)
