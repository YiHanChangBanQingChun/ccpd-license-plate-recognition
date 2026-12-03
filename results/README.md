# CCPD 验证结果

本页记录普通车牌与新能源车牌平衡训练实验的验证结果。图中的检测指标由 Ultralytics 在验证集上计算。读牌指标按普通牌和绿牌做宏平均，完全匹配要求一整张车牌的字符都正确。

![检测和 OCR 验证曲线](training-curves.png)

| 模块 | 结果 | 统计口径 |
| --- | --- | --- |
| YOLO26n 检测 | 第 30 轮 AP50 为 100.00%，AP50–95 为 82.34% | 验证集定位指标 |
| CRNN 识别 | 第 23 轮完全匹配率 85.61%，字符错误率 3.09% | 验证集真实框裁剪，蓝牌和绿牌宏平均 |
| CornerNet | 第 24 轮平均角点误差 0.0215 | 车牌候选区域内的归一化坐标误差 |

检测验证结果、真实框 OCR 指标和整图识别是不同实验口径。整图测试还会受到漏检、框偏移与透视误差影响。[完整项目说明](../README-full.md)

## 推理文件

- [CRNN](../weights/crnn-ccpd.pt) 可用于 `plate.py infer --recognizer`。
- [CornerNet](../weights/cornernet-ccpd.pt) 可用于 `plate.py infer --corners`。
- 整图推理还需通过 `--detector` 指定本地训练的 YOLO 检测器。

可下载[检测日志](det-ssd-seed42-results.csv)、[OCR 日志](ocr-ssd-seed42-epochs.jsonl)和[角点日志](corners-ssd-seed42-epochs.csv)。
