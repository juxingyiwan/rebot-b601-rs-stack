# 顶部相机视角恢复演练指南

本流程用于使用已保存的照片基准恢复顶部相机的构图与观察方向（无需先布置多码环境布局）。

> **说明**：本文为通用演练模板，不包含任何实验室私有设备路径、端口号、现场采集时间戳或基准哈希。真实物理移机复原演练尚待执行。

## 准备基准

- 建议分辨率：`1280×720`（或与训练/评估一致的分辨率）。
- 基准保存路径：`tools/apriltag_camera_align/data/view_references/baselines/<BASELINE_ID>/`（包含原始照片、SHA-256 校验值与元数据 manifest）。
- 将基准 ZIP 另行备份至外部存储。演练界面不会修改或覆盖原基准，后续调整画面均另存为检查点。

## 启动演练服务

确认顶部相机未被其他采集或推理进程占用后启动（**用完立即释放相机**）：

```bash
cd tools/apriltag_camera_align
HOST="<HOST>"
PORT="<PORT>"
python3 view_rehearsal.py \
  --camera "<CAMERA_DEVICE>" \
  --host "$HOST" --port "$PORT"
```

浏览器打开终端输出的 `http://<HOST>:<PORT>`。演练模式不显示旧版 G/L/S 或多码环境按钮。

## 演练步骤

1. 先不动相机，按桌边与桌布标记恢复桌布并保持平整固定。
2. 保存一个“移动前”检查点，用于记录本轮初始条件（不改动原基准）。
3. 记住相机支架位置、高度和朝向；程序不控制任何机器人关节。
4. 使用半透明叠加、青色轮廓或左右分屏模式恢复固定参照（桌边、桌布记号等），避免因机械臂或桌面上可移动物体的位置变化去误调相机。
5. 保持焦距、变焦和分辨率与基准一致，先恢复位置和高度，再微调朝向。
6. 满意后点击“保存当前画面与基准对比包”下载检查点 ZIP（状态标记为“未自动评估”，由人工比对）。
7. 在运行终端按 `Ctrl+C` 停止 `view_rehearsal.py` 并释放相机。

## 能力边界

- 无完整可解码标定码或无实测内参时，这只是一份**图像构图基准**，不输出未经验证的 Roll/Pitch/Yaw 角度，也不自动判定通过。
- 界面直接显示未经几何配准的实时画面与原始基准，避免隐藏变换掩盖实际偏移。
- 若需从备份恢复基准，将备份 ZIP 中的 `<BASELINE_ID>` 目录解压至 `data/view_references/baselines/` 并显式指定 `--reference-id <BASELINE_ID>`：

```bash
python3 view_rehearsal.py \
  --camera "<CAMERA_DEVICE>" \
  --host "$HOST" --port "$PORT" \
  --reference-id "<BASELINE_ID>"
```

启动时自动校验原始照片 SHA-256。

## 自动化验证记录

合成图像与模拟设备测试覆盖照片校验、相机/分辨率/内参不匹配拒绝、无隐藏几何配准、过期帧拒绝及检查点不覆盖基准。完整当前测试集（`130` 项 pytest）见 [`VALIDATION.md`](VALIDATION.md)。
