"""从全量隔离索引中复制一份「绿牌 + 等量蓝牌」的均衡子集到 SSD。

为什么要复制
------------
原始 CCPD 数据在机械盘（``data/ccpd``）上，且体量很大。
训练时逐张随机读取会让 GPU 长时间空转，所以这里把用得到的图片复制到 SSD，
得到一个体量可控、读写更快的工作集。

为什么是「绿牌 + 等量蓝牌」
--------------------------
绿牌（新能源）样本量远少于蓝牌，如果按原始比例采样，绿牌在训练中几乎不起作用。
按划分分别取「全部绿牌 + 同数量蓝牌」，可以让蓝绿两组在损失中权重相当。
蓝牌按 ``blue_*`` 分组做分层抽样，保证模糊、倾斜、旋转等难例子集都有代表。

产物
----
``<output>/`` 下会有 ``dataset.json``、``detect.yaml``、三个 ``{split}.jsonl``，
以及 ``CCPD2019`` / ``CCPD2020`` 的图片副本。
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
from uuid import uuid4

from ccpd import SPLITS, jsonl_row, read_manifest


PROJECT = Path(__file__).resolve().parent

# 默认输出目录，也是其他脚本默认读取的工作集。
DEFAULT_OUTPUT = PROJECT / "data" / "ccpd-balanced-ssd"

# 默认的源索引：G 盘全量数据按牌号隔离后生成的索引。
DEFAULT_SOURCE_WORK = PROJECT / "work" / "ccpd-disjoint"


def stratified_sample(records, count, rng):
    """按分组分层抽样，抽出的总数正好等于 ``count``。

    分配名额用的是「最大余数法」：
    先按各分组占比向下取整，剩余名额再按余数从大到小依次分配。
    这样既保证总数精确，也让各分组的抽样比例尽量贴近原始比例。

    参数:
        records: 候选样本（只包含蓝牌）。
        count: 需要抽出的总数。
        rng: 随机数生成器，保证可复现。

    返回:
        抽样后的样本列表，按分组名排序。
    """
    groups = defaultdict(list)
    for record in records:
        groups[record.group].append(record)

    total = len(records)
    if not 0 < count <= total:
        raise ValueError(f"Cannot draw {count:,} samples from {total:,} blue plates")

    quotas = {}
    remainders = {}
    for group, group_records in groups.items():
        base, remainder = divmod(count * len(group_records), total)
        quotas[group] = base
        remainders[group] = remainder

    assigned = 0
    for group in quotas:
        assigned += quotas[group]
    remaining = count - assigned

    # 余数大的优先；余数相同时按分组名字典序，保证不同运行结果一致。
    priority = sorted(groups, key=lambda group: (-remainders[group], group))
    for group in priority[:remaining]:
        quotas[group] += 1

    sampled = []
    for group in sorted(groups):
        sampled.extend(rng.sample(groups[group], quotas[group]))
    return sampled


def copy_subset(source_work, output, seed, workers):
    """执行复制。

    参数:
        source_work: 源索引目录（必须是不限样本数的 disjoint 索引）。
        output: 输出目录，必须不存在。
        seed: 抽样随机种子。
        workers: 复制线程数。
    """
    source_work = source_work.resolve()
    output = output.resolve()

    if output.exists():
        raise FileExistsError(output)

    source_metadata = json.loads((source_work / "dataset.json").read_text(encoding="utf-8"))
    if source_metadata["protocol"] != "disjoint":
        raise ValueError("Use the full, plate-identity-disjoint source index")
    if source_metadata["limit_per_split_group"] is not None:
        raise ValueError("Use the full, plate-identity-disjoint source index")

    source = Path(source_metadata["data"])
    # 输出目录不能放在源数据里面，否则递归复制会把自己也复制进去。
    if output.is_relative_to(source):
        raise ValueError("Choose an output directory outside the source dataset")

    rng = random.Random(seed)

    selected = {}
    counts = Counter()
    blue_files = set()
    # 用于检查三个划分之间是否出现同一牌号（源索引已经隔离过，这里是二次保险）。
    seen_identities = set()

    for split in SPLITS:
        records = read_manifest(source_work, split)

        green_records = []
        blue_records = []
        for record in records:
            if record.group == "green":
                green_records.append(record)
            elif record.group.startswith("blue_"):
                blue_records.append(record)

        # 蓝牌数量与绿牌对齐，使每个划分内蓝绿各占一半。
        blue_sample = stratified_sample(blue_records, len(green_records), rng)
        chosen = green_records + blue_sample

        split_identities = set()
        for record in chosen:
            split_identities.add(record.text)
        if seen_identities & split_identities:
            raise ValueError(f"Plate-identity overlap in {split}")
        seen_identities.update(split_identities)

        selected[split] = chosen
        for record in chosen:
            counts[f"{split}/{record.group}"] += 1
        for record in blue_sample:
            blue_files.add(record.image)

    # CCPD2020 目录整体复制（包含 jsonl 之外的文件），保证目录结构完整。
    green_files = []
    for path in (source / "CCPD2020").rglob("*"):
        if path.is_file():
            green_files.append(path.relative_to(source).as_posix())

    files = set(green_files)
    files.update(blue_files)

    for split, records in selected.items():
        for record in records:
            if record.image not in files:
                raise FileNotFoundError("A selected image is absent from the copy list")

    print(
        f"Copying {len(green_files):,} CCPD2020 files and {len(blue_files):,} blue images",
        flush=True,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f".{output.name}-{uuid4().hex}"
    stage.mkdir()

    def copy_file(relative_path):
        """复制单个文件，并校验目标文件大小与源文件一致。"""
        original = source / relative_path
        target = stage / relative_path
        shutil.copyfile(original, target)

        copied_size = target.stat().st_size
        if not copied_size or copied_size != original.stat().st_size:
            raise OSError(f"Copy size mismatch: {relative_path}")
        return copied_size

    try:
        # 先建好所有需要的目录，避免多线程同时创建同一目录。
        parent_directories = set()
        for relative_path in files:
            parent_directories.add(Path(relative_path).parent)
        for parent in parent_directories:
            (stage / parent).mkdir(parents=True, exist_ok=True)

        total_bytes = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # sorted 保证复制顺序固定，便于复现和观察进度。
            for index, size in enumerate(pool.map(copy_file, sorted(files)), 1):
                total_bytes += size
                if index % 1000 == 0 or index == len(files):
                    print(f"Copied {index:,}/{len(files):,}", flush=True)

        for split, records in selected.items():
            manifest_path = stage / f"{split}.jsonl"
            with manifest_path.open("w", encoding="utf-8") as stream:
                for record in records:
                    jsonl_row(stream, asdict(record))

        settings = {
            "data": str(output),
            "layout": "indexed",
            "protocol": "disjoint",
            "seed": seed,
            "limit_per_split_group": None,
            "green_only": False,
            "counts": dict(sorted(counts.items())),
            "source_index": str(source_work),
            "source_data": str(source),
            "source_green_files_copied": len(green_files),
            "source_blue_images_copied": len(blue_files),
            "copied_bytes": total_bytes,
        }
        settings_path = stage / "dataset.json"
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

        root = json.dumps(output.as_posix(), ensure_ascii=False)
        dataset_lines = [
            f"path: {root}",
            f"plate_root: {root}",
            "train: train.jsonl",
            "val: val.jsonl",
            "test: test.jsonl",
            "names: {0: plate}",
        ]
        (stage / "detect.yaml").write_text("\n".join(dataset_lines) + "\n", encoding="utf-8")

        stage.rename(output)
    except BaseException:
        # 失败时清掉临时目录，避免留下半成品让人误以为复制完成。
        shutil.rmtree(stage)
        raise

    print(json.dumps(settings, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source-work", type=Path, default=DEFAULT_SOURCE_WORK, help="源索引目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出目录")
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12, help="复制线程数")
    args = parser.parse_args()

    copy_subset(args.source_work, args.output, args.seed, args.workers)


if __name__ == "__main__":
    main()
