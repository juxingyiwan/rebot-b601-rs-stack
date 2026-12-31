# 搬迁前记录与搬迁后恢复（多码扩展模式）

本程序默认入口（`./start.sh`）启动的是 **双码固定像素 2D 视角对齐**（`--dual-image-reference`），不依赖相机内参或 3D 位姿。若需在设备搬迁时记录相机、机械臂固定底座与桌布之间的相对关系，可显式使用本文的多码环境模式。

**目前没有保存真实的搬迁前环境基准，也尚未完成真机移机复原演练。先完成下面的贴码、内参和现场记录，再拆设备。** 测试均使用临时合成记录，不会作为现场目标载入。

## 1. 先布置能随部件保留下来的标记

打印 `assets/environment_restore_tags_A4.pdf`，A4、100% 原始尺寸、关闭适合页面。实测黑框外边长，不含白边；保留码周围的白边。

| ID | 黑框外边长 | 固定位置 | 用途 |
|---|---:|---|---|
| 10 | 90 mm | 硬质台面 | 总基准原点与坐标轴 |
| 11、12 | 各 60 mm | 同一硬质台面的另外两处 | 复核基准关系、相机画面和桌面装配 |
| 1 | 45 mm | 机械臂非活动底座的刚性部位 | 恢复底座相对台面的位置和方向 |
| 0 | **30 mm** | 桌布或垫层角点（与 `environment_layout.json` 一致） | 恢复桌布角点位置 |
| 2、3、4 | 各 45 mm | 桌布或垫层其余三个角 | 恢复桌布的平移、旋转与四角铺展 |
| 6 | 45 mm | 可选第二个机械臂的固定底座 | 默认非必需；需要时先修改配置 |

现有 ID 0 可以继续用；不要同时贴另一个 ID 0。原先整页相同 ID 0 的打印纸不能充当这些不同角色。

- ID 10/11/12 应分散、不共线，并与同一块刚性台面永久固定。不要贴在会揭走的桌布、松动饰板或软泡棉上。软件要求三枚码中心围成的图像面积至少为画面的 1%。
- 底座码固定在非活动底座上。底座码的坐标系不是机器人厂家定义的 base 坐标系，也不提供手眼外参。
- 所有必需码均须在同一相机画面内完整可见，留出边缘余量；公制模式最短边至少 `28` 像素。

配置文件是 `environment_layout.json`。要恢复两台机械臂，保存基准前将 ID 6 的 `required` 改为 `true`。

## 2. 拆迁前建立真实基准

1. 将机器人、桌布、物品和相机调到满意状态，固定相机焦距、变焦和画面分辨率（默认 `1280×720`）。先停止其他独占此相机的采集程序。
2. 建议先用 ChArUco 完成真实镜头内参标定（`generate_charuco.py` 与 `calibrate_charuco_live.py`）。没有内参也可保存照片和像素目标，但恢复结果仅表示画面重合，不提供可信毫米、角度和 3D 检验。
3. 显式以多码环境模式启动（注意 `./start.sh` 默认启动双码 2D 模式）：

   ```bash
   cd tools/apriltag_camera_align
   HOST="<HOST>"
   PORT="<PORT>"
   python3 apriltag_align_live.py \
     --camera "<CAMERA_DEVICE>" \
     --width 1280 --height 720 \
     --host "$HOST" --port "$PORT" \
     --environment-layout environment_layout.json
   ```

   打开终端输出的 `http://<HOST>:<PORT>`。

4. 在“搬迁前记录 / 搬迁后载入”填写名称和备注，等全部必需码稳定约 1 秒后勾选确认项并点击“保存搬迁前基准并下载备份”。
5. 将下载的 ZIP 与源码包备份到外部存储，确认内含 `manifest.json`、`reference.jpg`、`environment_layout.json`（公制模式含 `camera_intrinsics.json`）。
6. 另行备份机器人自身关节零位/编码器校准与控制配置。

## 3. 搬迁后按依赖顺序恢复

1. **桌子与基准**：组装并调平桌子，确认 ID 10/11/12 未松动或移位。
2. **相机**：恢复原镜头、焦距、分辨率与相机控制值，载入基准并将三枚桌面码对准目标框。
3. **机械臂固定底座**：依据 ID 1 目标框恢复安装位置与方向后再固定底座；调整期间保持电机失能。
4. **桌布**：依次对齐 ID 0/2/3/4 四个角并铺平固定。
5. **任务状态**：按机器人正常流程核验零位、物品位置、照明与线缆，再另存“搬迁后验收”记录。

## 4. 备份恢复命令

换电脑或数据丢失时，先导入基准 ZIP：

```bash
cd tools/apriltag_camera_align
python3 manage_environment.py /absolute/path/your_baseline.zip
```

使用导出目录中的布局文件和内参启动（无内参图像基准省略 `--calibration`）：

```bash
HOST="<HOST>"
PORT="<PORT>"
python3 apriltag_align_live.py \
  --camera "<CAMERA_DEVICE>" \
  --width 1280 --height 720 \
  --host "$HOST" --port "$PORT" \
  --environment-layout "data/environment/baselines/<BASELINE_ID>/environment_layout.json" \
  --calibration "data/environment/baselines/<BASELINE_ID>/camera_intrinsics.json"
```

将 `<BASELINE_ID>` 替换为导入命令输出的目录名。只有相机身份、分辨率、内参和布局一致时才接受载入。

## 5. 判定的含义和边界

- 公制模式中，部件变换相对于硬质桌面 ID 10 计算，同帧相机运动会被抵消；图像模式不验证 3D 关系。
- 默认阈值 `5 mm` / `2°` / `3 px` 尚未通过真实重复安装实验验证精度。
- 姿态计算与角点顺序依据 [OpenCV solvePnP / IPPE_SQUARE 文档](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)。
