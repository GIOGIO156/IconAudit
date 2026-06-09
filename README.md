# IconAudit

## 中文说明

IconAudit 是一个完全本地运行的 Windows 桌面工具，用于批量审核 PNG / SVG 图标资源是否符合统一设计规范。

### 核心能力

- 透明背景检测：检查 Alpha 通道、边缘透明性、透明像素占比
- 主体边界提取：自动计算 Bounding Box
- 几何居中检测：计算主体边界中心与画布中心的偏移
- 视觉重心检测：计算非透明像素的重心偏移，优先级高于几何居中
- 尺寸检测：检查主体占比是否过大或过小
- 图标库一致性：支持批量分析文件夹，计算均值、标准差和异常值
- 自动修正建议：针对视觉偏移和尺寸异常给出具体建议
- 裁剪导出（Crop Selected）：按主体边界裁剪并导出单图
- 去背景导出（Remove Background Selected）：将背景转透明并导出 PNG
- 图像拆分：支持把一张透明画布中的多个动作图标按连通域拆成单独 PNG
- 输出画布尺寸：可设置目标宽高，导出结果会等比例缩放并居中补透明背景，不会拉伸变形
- 导出：支持 CSV 检测报告与修正后的 PNG 批量导出

### 三种导出功能

- `Crop Selected`：用于去除多余留白，只保留主体区域，可设置 `Crop padding`。
- `Remove Background Selected`：用于把非透明背景图转成透明背景图，保持画布尺寸不变。
- `Split Selected`：用于把图集按连通域拆成多个动作图标文件。
- `Output width` / `Output height`：用于指定导出的最终画布大小，例如 256 x 256；程序会保持比例并补透明背景。

- 新增按钮 `Fit to Target Canvas`：单独将选中的原始图像等比缩放并居中填充到目标画布，适合仅需改变画布尺寸而不裁剪或去背景的场景。

### 界面说明

- 左侧：文件列表，支持多选、全选、筛选、删除
- 中间：原图预览与视觉标注，显示 Bounding Box、Canvas Center、Geometry Center、Visual Center
- 右侧：分析结果、评分、等级、批量一致性和修正建议

### 评分规则

- 透明背景：20 分
- 几何居中：20 分
- 视觉居中：30 分
- 尺寸合理：30 分
- 总分 100，等级按 A/B/C/D 输出

### 运行方式

1. 安装 Python 3.10+。
1. 安装依赖：

```bash
pip install -r requirements.txt
```

1. 启动应用：

```bash
python run.py
```

### 打包成可点击 EXE

运行下面脚本会生成 `dist/IconAudit.exe`：

```bash
python tools/build_exe.py
```

也可以直接双击 `build_exe.bat`。

### 示例图标与回归测试

- 示例资产在 `sample_assets/`
- 批量回归测试在 `tests/test_regression.py`
- 图像拆分示例可直接对一张透明 sprite sheet 使用 `Split Selected`
- 背景非透明的素材建议先执行 `Remove Background Selected`，再执行 `Crop Selected` 或 `Split Selected`

---

## English

IconAudit is a local Windows desktop tool for auditing PNG / SVG icon assets against a unified design spec.

### Features

- Transparency checks
- Bounding box extraction
- Geometry centering checks
- Visual center-of-mass checks
- Size / occupancy checks
- Batch folder analysis with outlier detection
- Independent Crop / Remove Background / Split exports
- CSV report export
- Non-destructive PNG export on a transparent canvas

### Tech Stack

- Python
- PySide6
- Pillow
- NumPy
- OpenCV
- Matplotlib

### Usage

```bash
pip install -r requirements.txt
python run.py
```

### Packaging

```bash
python tools/build_exe.py
```

This creates a Windows executable in `dist/IconAudit.exe`.
