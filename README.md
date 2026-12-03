# CCPD 车牌检测与识别

用 YOLO26n 定位车牌，再用 CRNN + CTC 读取整牌。识别器接收 32×128 灰度图，支持 CCPD 中的七字符普通车牌和八字符新能源车牌。可选的角点模型用四点透视变换矫正倾斜车牌。

## 运行

使用 Python 3.11。按 PyTorch 官方说明安装与设备匹配的 PyTorch 和 torchvision，再安装其余依赖。

```powershell
python -m pip install ultralytics opencv-python numpy matplotlib pillow
python plate.py --help
python -m unittest test_plate -v
```

从 CCPD 官方来源获取并解压 CCPD2019 和 CCPD2020，将两个目录置于 `data/ccpd/` 下。生成按牌号隔离的索引后，可直接训练检测器与识别器。首次使用建议加 `--limit 32` 给 `prepare` 做流程检查。

```powershell
python plate.py prepare --data data/ccpd --work work/ccpd-disjoint --protocol disjoint --indexed
python plate.py train-det --work work/ccpd-disjoint --output runs/det --epochs 30
python plate.py train-ocr --work work/ccpd-disjoint --output runs/ocr --epochs 30
python plate.py evaluate --work work/ccpd-disjoint --split test --output runs/test.json --detector runs/det/weights/best.pt --recognizer runs/ocr/best.pt
python plate.py infer --detector runs/det/weights/best.pt --recognizer runs/ocr/best.pt ./example.jpg
```

## 实验记录

一个早期绿牌基线在 5,006 张牌号隔离测试图中的定位召回率为 95.84%，整图识别召回率为 67.16%。评估使用 416 像素检测输入、0.25 置信阈值和 0.50 匹配 IoU 阈值。以上命令可复现通用流程，复核这组数值还需要对应的训练子集与超参数。

仓库提供代码、汇总指标、CRNN 识别器与 CornerNet 角点模型的精简推理权重。图像、真实车牌号、逐样本预测、数据索引和完整训练检查点在本地管理。项目原创代码采用 MIT。Ultralytics 及其权重按上游条款使用或分发。

## 实验成果

- [完整项目说明](README-full.md)
- [验证曲线、指标口径和推理权重](results/README.md)

## 参考资料

- [CCPD 官方仓库和数据](https://github.com/detectRecog/CCPD)
- [Xu 等，Towards End-to-End License Plate Detection and Recognition，ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Zhenbo_Xu_Towards_End-to-End_License_ECCV_2018_paper.pdf)
- [Shi 等，An End-to-End Trainable Neural Network for Image-based Sequence Recognition](https://arxiv.org/abs/1507.05717)
- [Ultralytics 训练文档](https://docs.ultralytics.com/modes/train/)
- [Ultralytics 授权说明](https://www.ultralytics.com/license)
