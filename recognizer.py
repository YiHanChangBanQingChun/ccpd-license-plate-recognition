"""车牌识别器：CRNN + CTC，输入裁剪后的车牌图，输出车牌字符串。

模型结构对应论文《An End-to-End Trainable Neural Network for Image-based
Sequence Recognition and Its Application to Scene Text Recognition》（CRNN）：

    输入灰度图 (1, 32, 128)
      -> 卷积层，把高度压到 2、宽度压到 32
      -> 展平成 32 个时间步，每步 256 维特征
      -> 两层双向 LSTM，每步输出 256 维
      -> 全连接分类头，每步输出 68 个字符的分数（67 个字符 + 1 个 blank）
      -> CTC 贪心解码，得到变长字符串

同一套字符表既支持 7 位普通蓝牌，也支持 8 位新能源绿牌，
因为 CTC 解码本身不限制输出长度。
"""

import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ccpd import VOCAB, clip_box, jsonl_row, read_manifest


# 识别器固定输入尺寸：高 32 像素、宽 128 像素。
# 这个比例（约 1:4）接近中国车牌的物理长宽比，横向压缩最少。
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 128

# 字符 -> 编号。编号从 1 开始，0 留给 CTC 的 blank。
CHARACTER_TO_INDEX = {character: index for index, character in enumerate(VOCAB, 1)}

# 裁剪时在检测框四周留出的相对边距。
# 横向 4%、纵向 8%：纵向多留一点，避免车牌上下边缘被切掉。
CROP_MARGIN_X = 0.04
CROP_MARGIN_Y = 0.08

# 训练时对检测框做的随机平移幅度（相对框尺寸）。
AUGMENT_SHIFT_X = 0.035
AUGMENT_SHIFT_Y = 0.06

# 训练时对亮度/对比度做的随机扰动范围。
AUGMENT_CONTRAST_RANGE = (0.8, 1.2)
AUGMENT_BRIGHTNESS_RANGE = (0, 12)

# 透视矫正的最小合法面积（平方像素）。太小的四边形视为退化，直接回退。
MINIMUM_CORNER_AREA = 16


def read_image(image_path):
    """读取图片，兼容中文路径。

    ``cv2.imread`` 在 Windows 上无法处理非 ASCII 路径（例如 ``data/ccpd``），
    所以这里先用 ``np.fromfile`` 读成字节流，再交给 ``cv2.imdecode`` 解码。

    参数:
        image_path: 图片路径。

    返回:
        BGR 三通道图像（numpy 数组）。

    异常:
        ValueError: 文件无法解码。
    """
    file_bytes = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Unable to decode {image_path}")
    return image


def rectify(image, corners):
    """按四个角点把车牌透视矫正成 128×32 的正面矩形。

    参数:
        image: 原图（BGR）。
        corners: 四个角点，顺序为左上、右上、右下、左下。

    返回:
        矫正后的 128×32 图像；角点不合法时返回 None，由调用方回退到水平框裁剪。
    """
    points = np.asarray(corners, dtype=np.float32)
    height, width = image.shape[:2]

    # 三个合法性检查，任何一项不通过都说明角点不可信：
    # 1. 所有点必须落在图像范围内；
    # 2. 四点必须构成凸四边形（自交或顺序错乱会失败）；
    # 3. 面积不能过小（退化成一个点或一条线）。
    points_inside = ((points >= 0) & (points < (width, height))).all()
    if not points_inside:
        return None
    if not cv2.isContourConvex(points):
        return None
    if cv2.contourArea(points, oriented=True) < MINIMUM_CORNER_AREA:
        return None

    # 目标矩形：左上、右上、右下、左下，铺满整个输出画布。
    target = np.float32(
        [
            [0, 0],
            [IMAGE_WIDTH - 1, 0],
            [IMAGE_WIDTH - 1, IMAGE_HEIGHT - 1],
            [0, IMAGE_HEIGHT - 1],
        ]
    )
    transform = cv2.getPerspectiveTransform(points, target)
    rectified = cv2.warpPerspective(
        image,
        transform,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rectified


def crop(image, box):
    """按水平框裁剪车牌，并在四周留出少量边距。

    留边距有两个作用：一是补偿检测框不够贴合，二是让识别器在训练时
    （标注框）和推理时（预测框）看到相近的上下文。

    参数:
        image: 原图（BGR）。
        box: 水平框 ``(x1, y1, x2, y2)``，允许越界，内部会裁到图像范围内。

    返回:
        裁剪出的图块。

    异常:
        ValueError: 框退化（宽或高为 0）。
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box

    margin_x = CROP_MARGIN_X * (x2 - x1)
    margin_y = CROP_MARGIN_Y * (y2 - y1)

    left = max(0, math.floor(x1 - margin_x))
    top = max(0, math.floor(y1 - margin_y))
    right = min(width, math.ceil(x2 + margin_x))
    bottom = min(height, math.ceil(y2 + margin_y))

    if right <= left or bottom <= top:
        raise ValueError(f"Degenerate crop {box} for {(width, height)}")

    return image[top:bottom, left:right]


def tensorize(image):
    """把 BGR 图块转换成识别器输入张量。

    步骤：转灰度 -> 缩放到 128×32 -> 归一化到 [-1, 1] -> 增加通道维。

    参数:
        image: BGR 图块。

    返回:
        形状为 ``(1, 32, 128)`` 的 float32 张量。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)

    tensor = torch.from_numpy(resized)
    tensor = tensor.unsqueeze(0)  # 增加通道维：(32, 128) -> (1, 32, 128)
    tensor = tensor.float()
    # 像素范围 [0, 255] 映射到 [-1, 1]：先除以 127.5，再减 1。
    tensor = tensor.div_(127.5)
    tensor = tensor.sub_(1)
    return tensor


def decode_path(token_indices):
    """对单个样本的时间步序列做 CTC 贪心解码。

    CTC 解码规则有两条：
    1. 合并相邻的重复字符；
    2. 删除 blank（编号 0）。

    例如 ``A A blank A B B`` 解码为 ``AAB``。

    参数:
        token_indices: 每个时间步概率最大的字符编号。

    返回:
        解码后的字符串。
    """
    characters = []
    previous_index = 0
    for index in token_indices:
        if index != 0 and index != previous_index:
            characters.append(VOCAB[index - 1])
        previous_index = index
    return "".join(characters)


def decode(log_probs):
    """把一个批次的输出解码成字符串列表。

    参数:
        log_probs: 形状 ``(时间步, 批大小, 字符数)`` 的对数概率。

    返回:
        长度为批大小的字符串列表。
    """
    # argmax(-1) 得到每个时间步的字符编号，形状 (时间步, 批大小)；
    # 转置成 (批大小, 时间步) 后逐行解码。
    best_indices = log_probs.argmax(-1)
    per_sample_indices = best_indices.T.tolist()

    texts = []
    for token_indices in per_sample_indices:
        texts.append(decode_path(token_indices))
    return texts


def edit_distance(reference, hypothesis):
    """计算两个字符串的编辑距离（Levenshtein distance）。

    编辑距离等于「把 reference 改成 hypothesis 所需的最少增删改次数」，
    用于计算字符错误率 CER = 总编辑距离 / 总字符数。

    参数:
        reference: 标准答案。
        hypothesis: 预测结果。

    返回:
        编辑距离，非负整数。
    """
    # previous_row[j] 表示 reference 的前 i-1 个字符与 hypothesis 前 j 个字符的距离。
    previous_row = list(range(len(hypothesis) + 1))

    for i, reference_character in enumerate(reference, 1):
        current_row = [i]  # 第 0 列：把 hypothesis 前 0 个字符变成空串，需要删 i 次
        for j, hypothesis_character in enumerate(hypothesis, 1):
            delete_cost = current_row[j - 1] + 1
            insert_cost = previous_row[j] + 1
            substitute_cost = previous_row[j - 1]
            if reference_character != hypothesis_character:
                substitute_cost += 1
            current_row.append(min(delete_cost, insert_cost, substitute_cost))
        previous_row = current_row

    return previous_row[-1]


class CRNN(nn.Module):
    """卷积 + 循环 + CTC 的识别网络。

    注意：子模块名称 ``encoder`` / ``sequence`` / ``head`` 会写进检查点的
    参数名（例如 ``sequence.weight_ih_l0``），改名会导致已有权重无法加载。
    """

    def __init__(self):
        super().__init__()

        # 卷积编码器：4 个「卷积 + 批归一化 + ReLU + 池化」块。
        # 池化步长 (2,2), (2,2), (2,1), (2,1) 把 32×128 压成 2×32，
        # 即高度方向压 16 倍、宽度方向压 4 倍，宽度方向保留更多时间步。
        layers = []
        previous_channels = 1
        block_settings = (
            (32, (2, 2)),
            (64, (2, 2)),
            (96, (2, 1)),
            (128, (2, 1)),
        )
        for channels, stride in block_settings:
            layers.append(nn.Conv2d(previous_channels, channels, 3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=stride, stride=stride))
            previous_channels = channels
        self.encoder = nn.Sequential(*layers)

        # 循环层：两层双向 LSTM，输入 256 维（128 通道 × 高度 2），隐藏 128 维，
        # 双向拼接后每步输出 256 维。
        self.sequence = nn.LSTM(256, 128, num_layers=2, bidirectional=True, dropout=0.1)

        # 分类头：每个时间步输出 67 个字符 + 1 个 blank 的分数。
        self.head = nn.Linear(256, len(VOCAB) + 1)

    def forward(self, image):
        """前向计算。

        参数:
            image: 形状 ``(批大小, 1, 32, 128)`` 的灰度图张量。

        返回:
            形状 ``(时间步, 批大小, 字符数)`` 的对数概率。
        """
        features = self.encoder(image)  # (批, 128, 2, 32)

        # 把通道维和高度维合并，得到每个时间步的特征向量：
        # (批, 128, 2, 32) -> (批, 256, 32) -> (32, 批, 256)
        features = features.flatten(1, 2)
        sequence = features.permute(2, 0, 1).contiguous()

        recurrent_output = self.sequence(sequence)[0]  # (32, 批, 256)
        logits = self.head(recurrent_output)  # (32, 批, 68)
        return logits.log_softmax(dim=-1)


class PlateCropDataset(Dataset):
    """车牌图块数据集：按索引读取原图，裁剪成识别器输入。

    参数:
        root: 原图根目录。
        records: ``Plate`` 记录列表。
        augment: 是否做训练增广（随机平移 + 亮度扰动）。
    """

    def __init__(self, root, records, augment):
        self.root = root
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = read_image(self.root / record.image)
        box = clip_box(record.box, image.shape[1], image.shape[0])
        x1, y1, x2, y2 = box

        if self.augment:
            # 平移裁剪框而不是平移图像，效果等价但实现更简单。
            # 平移后仍走 crop()，它会补足边距，所以不会裁出越界区域。
            shift_x = random.uniform(-AUGMENT_SHIFT_X, AUGMENT_SHIFT_X) * (x2 - x1)
            shift_y = random.uniform(-AUGMENT_SHIFT_Y, AUGMENT_SHIFT_Y) * (y2 - y1)
            shifted_box = (x1 + shift_x, y1 + shift_y, x2 + shift_x, y2 + shift_y)
            image = crop(image, shifted_box)

            contrast = random.uniform(*AUGMENT_CONTRAST_RANGE)
            brightness = random.uniform(*AUGMENT_BRIGHTNESS_RANGE)
            image = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
        else:
            image = crop(image, box)

        return tensorize(image), record.text, record.group


class GroupStatistics:
    """按分组累计整牌匹配统计，用于验证集上的模型选择。

    统计口径与评估脚本一致：整牌完全一致才算对；字符错误率用编辑距离。
    """

    def __init__(self):
        self.num_samples = 0
        self.num_exact = 0
        self.num_character_errors = 0
        self.num_characters = 0

    def update(self, predicted_text, actual_text):
        """累加一条样本。"""
        self.num_samples += 1
        if predicted_text == actual_text:
            self.num_exact += 1
        self.num_character_errors += edit_distance(predicted_text, actual_text)
        self.num_characters += len(actual_text)

    def as_metrics(self):
        """转换成写入日志的字典，键名与历史记录保持一致。"""
        return {
            "n": self.num_samples,
            "exact": self.num_exact / self.num_samples,
            "cer": self.num_character_errors / self.num_characters,
        }


def run_epoch(model, data_loader, device, optimizer=None):
    """跑一个完整轮次。

    传入 ``optimizer`` 表示训练（会反向传播并更新参数）；
    传 None 表示只做验证（不计算梯度，并统计整牌准确率与 CER）。

    参数:
        model: CRNN 模型。
        data_loader: 数据加载器。
        device: 计算设备。
        optimizer: 优化器，验证时传 None。

    返回:
        ``{"loss": 平均损失, "groups": {分组: {"n", "exact", "cer"}}}``。
        训练模式下 ``groups`` 为空，因为训练集不统计准确率。
    """
    is_training = optimizer is not None
    model.train(is_training)

    loss_function = nn.CTCLoss(blank=0)
    group_statistics = {}
    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(is_training):
        for images, texts, groups in data_loader:
            images = images.to(device)
            output = model(images)

            # CTC 需要两类长度：模型输出的时间步数，以及每个标注的字符数。
            target_lengths = torch.tensor([len(text) for text in texts], dtype=torch.long)
            input_lengths = torch.full_like(target_lengths, output.shape[0])

            # 把整个批次的标注拼成一条长序列，这是 CTCLoss 要求的输入格式。
            target_indices = []
            for text in texts:
                for character in text:
                    target_indices.append(CHARACTER_TO_INDEX[character])
            targets = torch.tensor(target_indices, dtype=torch.long)

            loss = loss_function(output, targets, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite CTC loss")

            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # 梯度裁剪，防止 CTC 在训练早期出现梯度爆炸。
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()

            total_loss += loss.item() * len(texts)
            total_samples += len(texts)

            if not is_training:
                predicted_texts = decode(output)
                for predicted, actual, group in zip(predicted_texts, texts, groups):
                    # 每条样本同时计入自己的分组和 all 汇总。
                    for key in (group, "all"):
                        statistics = group_statistics.get(key)
                        if statistics is None:
                            statistics = GroupStatistics()
                            group_statistics[key] = statistics
                        statistics.update(predicted, actual)

    metrics = {}
    for key, statistics in group_statistics.items():
        metrics[key] = statistics.as_metrics()

    return {"loss": total_loss / total_samples, "groups": metrics}


def save_state(path, state):
    """原子地保存检查点：先写临时文件，再改名覆盖。

    直接覆盖写如果中途断电，会留下损坏的 ``best.pt``。
    """
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def train(args, root):
    """训练识别器，并在每个轮次结束后用验证集选择最佳权重。

    产出目录内容::

        config.json     # 本次训练的完整配置，便于复现
        epochs.jsonl    # 每轮的训练损失、验证指标
        last.pt         # 最后一轮权重
        best.pt         # 验证集上表现最好的权重

    参数:
        args: 命令行参数（含 epochs、batch、lr、seed、device 等）。
        root: 原图根目录。
    """
    # 固定所有随机源，保证同一配置可复现。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device(args.device)

    training_set = PlateCropDataset(root, read_manifest(args.work, "train"), augment=True)
    validation_set = PlateCropDataset(root, read_manifest(args.work, "val"), augment=False)

    loader_options = {
        "batch_size": args.batch,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        training_set,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        **loader_options,
    )
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_options)

    model = CRNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    args.output.mkdir(parents=True, exist_ok=False)

    config = {
        "work": str(args.work.resolve()),
        "dataset": json.loads((args.work / "dataset.json").read_text(encoding="utf-8")),
        "seed": args.seed,
        "device": args.device,
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "lr": args.lr,
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
    }
    config_path = args.output / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # 模型选择标准：先比蓝/绿分组的宏平均整牌准确率，再比宏平均 CER。
    # 用宏平均而不是总体平均，避免 5006 张绿牌单独主导选择。
    best_macro_exact = -1.0
    best_macro_cer = float("inf")

    history_path = args.output / "epochs.jsonl"
    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, device, optimizer)
            validation_metrics = run_epoch(model, validation_loader, device)

            # 只对具体分组求平均，跳过 "all" 汇总项。
            group_metrics = []
            for key, metrics in validation_metrics["groups"].items():
                if key == "all":
                    continue
                group_metrics.append(metrics)

            macro_exact = 0.0
            macro_cer = 0.0
            for metrics in group_metrics:
                macro_exact += metrics["exact"]
                macro_cer += metrics["cer"]
            macro_exact = macro_exact / len(group_metrics)
            macro_cer = macro_cer / len(group_metrics)

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val": validation_metrics,
            }
            record["val_macro_exact"] = macro_exact
            record["val_macro_cer"] = macro_cer

            state = {
                "model": model.state_dict(),
                "epoch": epoch,
                "vocab": VOCAB,
                "height": IMAGE_HEIGHT,
                "width": IMAGE_WIDTH,
            }
            save_state(args.output / "last.pt", state)

            is_better = False
            if macro_exact > best_macro_exact:
                is_better = True
            elif macro_exact == best_macro_exact and macro_cer < best_macro_cer:
                is_better = True

            if is_better:
                save_state(args.output / "best.pt", state)
                best_macro_exact = macro_exact
                best_macro_cer = macro_cer

            jsonl_row(history, record)
            history.flush()
            print(json.dumps(record), flush=True)


def load_model(path, device):
    """加载识别器检查点。

    检查点里保存了字符表和输入尺寸，加载时会校验。
    一旦字符表顺序或尺寸变化，旧权重就失去意义，必须显式报错而不是静默出错。

    参数:
        path: 检查点路径。
        device: 计算设备。

    返回:
        处于 eval 模式的 CRNN 模型。
    """
    state = torch.load(path, map_location=device, weights_only=True)

    saved_settings = (state["vocab"], state["height"], state["width"])
    expected_settings = (VOCAB, IMAGE_HEIGHT, IMAGE_WIDTH)
    if saved_settings != expected_settings:
        raise ValueError("Checkpoint uses a different character table or image size")

    model = CRNN().to(device)
    model.load_state_dict(state["model"])
    return model.eval()
