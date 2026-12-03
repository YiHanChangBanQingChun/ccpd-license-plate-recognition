# CCPD 车牌检测与识别 · 完整说明

[返回项目概览](README.md) · [公开实验成果](results/README.md)

基线由单类 YOLO26n 水平框检测和 CRNN + CTC 整牌识别组成。识别器接收灰度 32×128 裁剪图，CNN 输出 32 个横向时间步，双向 LSTM 编码后用 CTC 贪心解码。同一字符表支持七字符普通车牌和八字符绿牌。整图推理输出原图坐标、检测分数和原始文本。

## 在 Win11 运行

默认使用项目 `data/ccpd-balanced-ssd` 中的本地索引和原图。原始数据由使用者从 CCPD 来源准备，重建子集时运行 `copy_ccpd_subset.py`，它使用 `work/ccpd-disjoint` 的全量隔离索引、固定种子 42 和普通牌分层配额。脚本复制全部 CCPD2020 原始文件，三个训练相关划分分别纳入隔离后保留的全部绿牌，再为每个划分匹配同数普通牌。

| 划分 | 绿牌 | 普通牌 |
| --- | ---: | ---: |
| train | 1,993 | 1,993 |
| val | 497 | 497 |
| test | 5,006 | 5,006 |

在 PowerShell 执行以下命令。首次复现时，运行 `python plate.py prepare --data data/ccpd --work work/ccpd-disjoint --protocol disjoint --indexed` 建立源索引。项目内 `.venv` 复用已有环境的 PyTorch 2.11.0+cu128，使用项目内安装的 torchvision 0.26.0+cu128、Ultralytics 8.4.224 和 OpenCV 5.1.0。默认用单张 CUDA GPU，RTX 2050 4 GiB 从检测 batch 4 起步。

```powershell
# 在项目根目录运行
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$work = 'data/ccpd-balanced-ssd'
if (!(Test-Path -LiteralPath (Join-Path $work 'dataset.json'))) {
    & $py copy_ccpd_subset.py
    if ($LASTEXITCODE -ne 0) { throw 'SSD dataset preparation failed' }
}
& $py plate.py train-det --work $work --output runs/det-ssd-seed42 --epochs 30
& $py plate.py train-ocr --work $work --output runs/ocr-ssd-seed42 --epochs 30
& $py plate.py evaluate --split val --work $work --output runs/val-ssd-seed42.json --detector runs/det-ssd-seed42/weights/best.pt --recognizer runs/ocr-ssd-seed42/best.pt
& $py plate.py det-ap --work $work --output runs/ap-ssd-seed42.json --detector runs/det-ssd-seed42/weights/best.pt
& $py plate.py evaluate --work $work --output runs/test-ssd-seed42.json --detector runs/det-ssd-seed42/weights/best.pt --recognizer runs/ocr-ssd-seed42/best.pt
& $py plate.py infer --detector runs/det-ssd-seed42/weights/best.pt --recognizer runs/ocr-ssd-seed42/best.pt './image.jpg'
```

如果工作目录已有 dataset.json 和 detect.yaml，可以从训练命令开始。索引仅记录原图路径和车牌标注，训练和评估按实际解码尺寸裁剪、归一化车牌框。检测训练和验证均采用固定尺寸的 letterbox。小规模调试时另指定工作目录，并给 prepare 加 --limit 32。每次训练使用新的输出目录。RTX 2050 上检测训练可从默认的 batch 4、workers 0 起步。

Win11 的索引烟测覆盖了 YOLO 训练、OCR 训练、检测 AP 和整图评估。OCR 烟测在保存检查点之后触发了 Windows 原生退出错误 `0xc0000409`，已用保存的 `best.pt` 成功完成整图评估。正式运行时可结合 `epochs.jsonl` 和检查点确认完成轮次。

## 带车牌框的图片预览

训练结束后，在 Win11 桌面 PowerShell 运行。默认加载 SSD 实验两份最佳权重，从 test.jsonl 随机抽取整张照片。也可用 --image 指定自己的照片，用 --seed 复现抽样。

~~~powershell
# 在项目根目录运行
$py = '.\.venv\Scripts\python.exe'
& $py preview_plate.py --mode preview
& $py preview_plate.py --mode save --output runs/previews/result.png
& $py preview_plate.py --mode both --seed 42 --output runs/previews/result-seed42.png
& $py preview_plate.py --mode both --image './car.jpg'
~~~

preview 打开 Matplotlib 窗口。save 无需桌面窗口。both 先保存 PNG 再打开窗口。未指定输出路径时保存到 runs/previews。可用 --device cpu 切换到 CPU。窗口中显示模型预测号码，随机看一张图适合检查效果，整体性能用 evaluate 在完整测试集上计算。

## 四角点矫正对照

角点模型用 SSD 训练集的车牌角点监督学习，并按验证集角点误差选权重。推理时，角点模型接收 YOLO 检出的局部图像，预测四个角点，再从原图执行透视矫正。角点未通过几何检查时，程序使用水平框裁剪。

~~~powershell
& $py preview_plate.py --mode preview --corners runs/corners-ssd-seed42/best.pt
& $py evaluate_plate_corners.py --split test --corners runs/corners-ssd-seed42/best.pt --output runs/corners-comparison-new.json
~~~

报告记录水平框、预测角点和人工角点三种整图流程的读对数量。三者都要求先匹配同一个预测框，计算整图召回率时统一以该组全部图像为分母。可从报告中的匹配数和预测框数量计算检测召回率与精确率。人工角点用于估计潜在收益。附加耗时统计包含角点预测和图像矫正。

## 数据与划分

- CCPD2019 采用归档中的官方 Base 训练和验证名单，DB、Blur、FN、Rotate、Tilt、Challenge 用于测试。CCPD2020 使用 ccpd_green 的 train、val、test 目录。
- 默认协议是 `disjoint`。同一标注车牌字符串若出现在多个划分，按 test > val > train 保留优先级最高的划分中的样本。这个协议适合评估未见牌号。若要保留官方归档的原始划分和规模，另生成 `--protocol official` 的工作目录。官方划分可能含同牌号，报告结果时标注协议。车牌字符串隔离不等同于摄像头或时间隔离。
- `dataset.json` 记录样本数、跨划分同牌号样本数和拒收数。索引准备阶段抽查各名单的首尾图片。训练与评估逐张打开原图，发现缺失或无法解码的图片会报出路径，并按实际尺寸裁剪越界框。无法解析的文件名标注进入 `rejected.jsonl`。硬链接模式还在准备阶段逐张检查 JPEG 并记录裁边数。
- 两个数据版本的正样本遵循 CCPD 的单标注车牌假设。评估不能代表完整的无牌、多牌或跨场景表现。

## 指标与对照

- `train-det` 用 Ultralytics 的验证流程选最佳权重。 `det-ap` 用 Ultralytics 计算 AP50 和 AP50–95。报告这些数值时注明指标为 Ultralytics 的定义。它们与 CCPD 论文的单预测和 IoU > 0.7 指标口径不同。
- `train-ocr` 用训练集标注框加轻度框偏移与亮度变化。验证集报告整牌完全匹配率和字符错误率 CER，按蓝牌与绿牌验证准确率的宏平均选检查点，整牌准确率相同时优先较低的分组宏平均 CER，避免大样本组单独主导模型选择。
- `evaluate` 在固定置信阈值和 IoU 阈值下，按子集给出检测及整图的查准率与召回率。每张图仅匹配一个满足 IoU 的预测框，优先用检测分数最高者，匹配时不看文字。错误读码、漏检和重复预测均计入对应分母。
- 同一批图另用真实水平框、真实角点矫正图做 OCR 对照，四角点无效时回退到水平框。报告包含成功矫正和回退张数，以及矫正后由错变对、由对变错的样本数。该对照使用同一个水平框训练的识别器，可观察输入裁剪变化。真实角点只用于诊断，普通推理使用预测水平框，因此角点指标不能作为端到端结果。
- 先用验证集确定分辨率、阈值与超参数，再冻结配置评估测试。正式比较建议使用相同划分和多种训练种子。小样本训练的结果用于检查代码和数据入口。

## Win11 绿牌基线结果

以下是一次单种子基线。检测器在同牌号隔离后的 256 张绿牌训练图上微调 5 轮，OCR 在 1,993 张绿牌训练图上训练 15 轮。同一块 RTX 2050 上，整图评估使用 416 像素检测输入、置信阈值 0.25、匹配 IoU 0.50。验证集用于选择权重，随后用同一权重和阈值评估绿牌测试集。

| 指标 | 验证集（497 张） | 测试集（5,006 张） |
| --- | ---: | ---: |
| 定位召回率 | 488 / 497（98.19%） | 4,798 / 5,006（95.84%） |
| 整图识别召回率 | 334 / 497（67.20%） | 3,362 / 5,006（67.16%） |
| 整图识别精确率 | 334 / 513（65.11%） | 3,362 / 5,004（67.19%） |
| 真实水平框 OCR 整牌准确率、CER | 64.39%、8.38% | 66.20%、9.05% |
| 真实四角点矫正后 OCR 整牌准确率、CER | 81.69%、3.40% | 70.34%、6.53% |

报告位于 `runs/green-disjoint-val.json` 和 `runs/green-disjoint-test.json`。测试集四角点对照中，604 张由读错变为读对，397 张由读对变为读错，6 张因角点无效回退到水平框。以上结果仅覆盖该版本的绿牌。

## 参考

- [CCPD 官方仓库与标注说明](https://github.com/detectRecog/CCPD)
- [CCPD 原始论文](https://openaccess.thecvf.com/content_ECCV_2018/papers/Zhenbo_Xu_Towards_End-to-End_License_ECCV_2018_paper.pdf)
- [CRNN 原始论文](https://arxiv.org/abs/1507.05717)
- [Ultralytics 训练文档](https://docs.ultralytics.com/modes/train/)
- [CCPD 近重复图像与划分研究](https://arxiv.org/abs/2304.04653)
