# particle-video

**简体中文** | [English](README.en.md)

把任意 3D 模型、图片或文字变成粒子动画视频（MP4）。粒子从下到上逐层汇聚成形，多个素材之间依次变形。纯 CPU 渲染，不需要独立显卡。

![demo](demo.gif)

## 安装

需要 Python 3。

```bash
pip install -r requirements.txt
```

系统里有 FFmpeg 就直接使用，没有则使用 `imageio-ffmpeg` 自带的版本。

## 使用

```bash
# 单个模型
python particle_video.py model.glb -o out.mp4

# 多个素材依次变形
python particle_video.py model.glb logo.png "text:新年快乐" -o out.mp4

# 竖屏
python particle_video.py model.glb --size 1080x1920

# 只出预览图，几秒看效果
python particle_video.py model.glb --preview
```

## 支持的素材

| 类型 | 说明 |
|---|---|
| 3D 模型 | GLB、GLTF、OBJ、STL、PLY、OFF、3MF。尽量保留原色，没有颜色时使用渐变色 |
| 图片 | PNG、JPG、WebP、BMP。透明背景最好，纯色背景会自动去掉，复杂背景请先抠图 |
| 文字 | 写成 `"text:内容"`，支持中文，可用 `--font` 指定字体 |

图片只能生成带轻微起伏的平面，不能转到背面。

## 常用参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--size` | `1920x1080` | 画面尺寸 |
| `--fps` | `30` | 帧率 |
| `--particles` | `90000` | 粒子数 |
| `--build` | `up` | 成形顺序：`up` 从下到上，`down` 从上到下，`random` 同时聚拢 |
| `--gather` | `4.5` | 开头汇聚成形的秒数 |
| `--morph` | `2.6` | 物体之间变形的秒数 |
| `--hold` | `2.6` | 每个物体停留的秒数 |
| `--spin` | `32` | 模型每秒旋转的角度 |
| `--up` | `auto` | 模型哪个轴朝上（`y` 或 `z`），模型躺倒时使用 |
| `--glow` | `1.0` | 辉光强度 |
| `--recolor` | 关 | 忽略素材原色，改用渐变色 |
| `--xray` | 关 | 半透明效果 |
| `--lang` | 跟随系统 | 提示和帮助的语言：`zh` 或 `en` |

模型没有正对镜头时，在文件名后加角度，例如 `cow.obj@180`。全部参数见 `python particle_video.py -h`。

## 原理

1. 在模型表面（或图片、文字的有效像素）上采样，得到每个粒子的目标坐标。
2. 按目标高度安排每个粒子的出发时刻，于是物体从底部开始逐层成形。
3. 用 NumPy 投影并累加粒子亮度，加上辉光，逐帧送给 FFmpeg 编码。

## 演示素材

演示中的茶壶（Utah teapot）和小牛（Spot，作者 Keenan Crane）来自 [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models)，本仓库不包含这些模型文件。

## 许可证

[MIT](LICENSE)
