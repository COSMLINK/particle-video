#!/usr/bin/env python3
"""把任意物体变成粒子动画视频 (MP4)。

安装:  pip install numpy pillow opencv-python trimesh scipy imageio-ffmpeg

用法:  python particle_video.py 素材1 [素材2 ...] -o out.mp4
  素材可以是:
    3D 模型   model.glb / .gltf / .obj / .stl / .ply / .off / .3mf
    图片      logo.png / photo.jpg   (透明背景最好；纯色背景会自动去掉)
    文字      "text:你好"
  给多个素材时，粒子会依次变形。
  模型没有正对镜头时，在文件名后加 @角度，例如 cow.obj@180

例子:  python particle_video.py cup.glb logo.png "text:新年快乐" -o demo.mp4
       python particle_video.py cup.glb --size 1080x1920 --particles 120000
       python particle_video.py cup.glb --preview     # 只出几张预览图，几秒看效果

界面语言跟随系统，也可以用 --lang zh 或 --lang en 指定。
---
Turn any object into a particle animation video (MP4).

Install:  pip install numpy pillow opencv-python trimesh scipy imageio-ffmpeg

Usage:  python particle_video.py SOURCE1 [SOURCE2 ...] -o out.mp4
  A source can be:
    3D model  model.glb / .gltf / .obj / .stl / .ply / .off / .3mf
    image     logo.png / photo.jpg   (transparent is best; plain backgrounds are removed)
    text      "text:Hello"
  With several sources, the particles morph from one to the next.
  If a model faces away from the camera, add @angle to its name, e.g. cow.obj@180

Examples:  python particle_video.py cup.glb logo.png "text:Hello" -o demo.mp4
           python particle_video.py cup.glb --size 1080x1920 --particles 120000
           python particle_video.py cup.glb --preview     # a few preview images, in seconds

Messages follow the system language; use --lang zh or --lang en to choose.
"""
import argparse
import locale
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ZH = True       # 当前界面语言，由 main() 设置 / current UI language, set by main()


def T(zh, en):
    return zh if ZH else en


def system_is_chinese():
    """系统界面是否为中文 / whether the system UI language is Chinese"""
    if sys.platform == "win32":
        try:
            import ctypes
            return ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x04
        except (AttributeError, OSError):
            pass
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        if os.environ.get(var):
            return os.environ[var].lower().startswith("zh")
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["defaults", "read", "-g", "AppleLocale"], capture_output=True, text=True, timeout=3)
            return out.stdout.strip().lower().startswith("zh")
        except (OSError, subprocess.SubprocessError):
            pass
    return (locale.getlocale()[0] or "").lower().startswith(("zh", "chinese"))


MESH_EXT = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".3mf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
# 素材自身没有颜色时，依次使用的渐变色 (底部, 顶部) / gradients for uncolored sources (bottom, top)
PALETTE = [((0.10, 0.35, 1.0), (0.25, 1.0, 0.95)),
           ((1.0, 0.20, 0.45), (1.0, 0.75, 0.25)),
           ((0.45, 0.20, 1.0), (1.0, 0.45, 0.85)),
           ((0.05, 0.80, 0.45), (0.80, 1.0, 0.35))]
FONTS = ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
         "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
         "/System/Library/Fonts/Hiragino Sans GB.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
         "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]


# ---------------------------------------------------------------- 素材 -> 粒子 / sources -> particles
class Shape:
    """pos: N×3 坐标 (y 向上); col: N×3 颜色 0-1; nrm: N×3 法线或 None; flat: 平面素材只小幅摆动

    pos: N×3 positions (y up); col: N×3 colors 0-1; nrm: N×3 normals or None; flat: flat sources only sway
    """

    def __init__(self, pos, col, nrm, flat):
        self.yaw = 0.0
        self.pos, self.col, self.nrm, self.flat = pos, col, nrm, flat


def gradient(y, k):
    lo, hi = np.array(PALETTE[k % len(PALETTE)])
    t = ((y - y.min()) / max(np.ptp(y), 1e-9))[:, None]
    return lo * (1 - t) + hi * t


def lift(col, floor=0.35):
    """黑底上暗色粒子看不见，保持色相把亮度抬起来；先转线性光，避免叠加后发白。

    Lift dark colors so they show on black, keeping the hue; linearize first so blending does not wash out.
    """
    col = col ** 1.9
    peak = col.max(axis=1, keepdims=True)
    want = floor + (1 - floor) * peak
    return np.where(peak > 0.02, col / np.maximum(peak, 1e-6) * want, floor)


def from_mesh(path, n, k, up, rng, recolor):
    import trimesh
    mesh = trimesh.load(path, force="mesh")
    if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        sys.exit(T(f"{path}: 没有读到三角面，无法采样", f"{path}: no triangles found, cannot sample it"))
    col = None
    has_color = mesh.visual.kind in ("texture", "vertex", "face")
    if has_color and not recolor:
        try:
            pos, face, rgba = trimesh.sample.sample_surface(mesh, n, sample_color=True, seed=int(rng.integers(1 << 31)))
            col = np.asarray(rgba, float)[:, :3] / 255
            if col.std(axis=0).max() < 0.01 and np.ptp(col.mean(axis=0)) < 0.03:
                col = None      # 只是默认灰色，改用渐变 / just default gray, use the gradient
        except Exception:
            col = None
    if col is None:
        pos, face = trimesh.sample.sample_surface(mesh, n, seed=int(rng.integers(1 << 31)))[:2]
    pos, nrm = np.asarray(pos, float), np.asarray(mesh.face_normals[face], float)
    if up == "z" or (up == "auto" and path.lower().endswith((".stl", ".3mf"))):
        pos, nrm = pos[:, [0, 2, 1]] * [1, 1, -1], nrm[:, [0, 2, 1]] * [1, 1, -1]
    return Shape(pos, gradient(pos[:, 1], k) if col is None else lift(col), nrm, False)


def from_mask(mask, rgb, relief, n, k, rng):
    """按 mask 权重撒点；rgb 为 None 时用渐变色 / scatter points by mask weight; gradient if rgb is None"""
    h, w = mask.shape
    p = mask.ravel().astype(float)
    if p.sum() == 0:
        sys.exit(T("图片里没有找到主体 (全透明或全是背景色)",
                   "No subject found in the image (fully transparent, or all background color)"))
    idx = rng.choice(h * w, n, p=p / p.sum())
    iy, ix = np.divmod(idx, w)
    s = max(h, w)
    depth = rng.uniform(-0.035, 0.035, n)
    if relief is not None:
        depth = depth * 0.4 + relief.ravel()[idx] * 0.12
    pos = np.stack([(ix + rng.random(n)) / s, -(iy + rng.random(n)) / s, depth], 1)
    col = gradient(pos[:, 1], k) if rgb is None else lift(rgb.reshape(-1, 3)[idx])
    return Shape(pos, col, None, True)


def from_image(path, n, k, rng, recolor):
    im = Image.open(path).convert("RGBA")
    im.thumbnail((900, 900), Image.LANCZOS)
    a = np.asarray(im, float) / 255
    rgb, mask = a[..., :3], a[..., 3].copy()
    if mask.min() > 0.95:       # 没有透明通道: 四边颜色一致就当背景去掉 / opaque: drop a uniform border color
        edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(edge, axis=0)
        if np.mean(np.abs(edge - bg).max(axis=1) < 0.08) > 0.8:
            mask = np.clip((np.abs(rgb - bg).max(axis=2) - 0.06) / 0.08, 0, 1)
        else:
            name = os.path.basename(path)
            print(T(f"  提示: {name} 背景较复杂，整张图都会变成粒子；先抠图效果更好",
                    f"  Note: {name} has a busy background, so the whole picture becomes particles; "
                    "cut out the subject first for a better result"))
    lum = rgb @ [0.299, 0.587, 0.114]
    relief = cv2.GaussianBlur(lum, (0, 0), 3) - 0.5
    return from_mask(mask, None if recolor else rgb, relief, n, k, rng)


def from_text(text, n, k, rng, font):
    path = next((f for f in ([font] if font else []) + FONTS if os.path.exists(f)), None)
    if path is None:
        sys.exit(T("没有找到合适的字体，请用 --font 指定一个 .ttf/.ttc 文件",
                   "No suitable font found; pass a .ttf/.ttc file with --font"))
    ft = ImageFont.truetype(path, 320)
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("L", (1, 1))).multiline_textbbox((0, 0), text, font=ft, align="center")
    im = Image.new("L", (int(x1 - x0) + 20, int(y1 - y0) + 20))
    ImageDraw.Draw(im).multiline_text((10 - x0, 10 - y0), text, font=ft, fill=255, align="center")
    return from_mask(np.asarray(im, float) / 255, None, None, n, k, rng)


def load(src, k, args, rng, aspect):
    n, yaw = args.particles, args.yaw
    head, at, tail = src.rpartition("@")
    if at and not src.startswith("text:") and not os.path.isfile(src):
        try:
            src, yaw = head, float(tail)
        except ValueError:
            pass
    ext = os.path.splitext(src)[1].lower()
    if src.startswith("text:"):
        s = from_text(src[5:].replace("\\n", "\n"), n, k, rng, args.font)
    elif not os.path.isfile(src):
        sys.exit(T(f"找不到文件: {src}   (文字请写成 text:内容)",
                   f"File not found: {src}   (write text as text:your words)"))
    elif ext in MESH_EXT:
        s = from_mesh(src, n, k, args.up, rng, args.recolor)
    elif ext in IMAGE_EXT:
        s = from_image(src, n, k, rng, args.recolor)
    else:
        sys.exit(T(f"不支持的格式: {src}", f"Unsupported format: {src}"))
    s.yaw = np.radians(yaw)
    # 居中并缩放: 旋转一圈也不会出画 / center and scale so a full turn stays in frame
    lo, hi = s.pos.min(axis=0), s.pos.max(axis=0)
    s.pos = s.pos - (lo + hi) / 2
    radius = np.hypot(s.pos[:, 0], s.pos[:, 2]).max()
    s.pos /= max(np.abs(s.pos[:, 1]).max() / 0.68, radius / (0.80 * aspect))
    # 估算投影面积，让大小不同的物体亮度一致 / projected area, to even out brightness
    cells = np.unique(np.floor(s.pos[:, :2] * 40).astype(int), axis=0)
    s.area = len(cells) / 1600
    # 按高度排序后再配对，变形时呈流动感而不是乱飞 / pair particles by height so morphs flow
    order = np.argsort(s.pos[:, 1] + rng.normal(0, 0.12, n))
    s.pos, s.col = s.pos[order], s.col[order]
    s.nrm = None if s.nrm is None else s.nrm[order]
    print(T(f"  已载入 {src}", f"  Loaded {src}"))
    return s


# ---------------------------------------------------------------- 动画与渲染 / animation and rendering
def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def rot(yaw, pitch):
    cy, sy, cx, sx = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])


class Renderer:
    def __init__(self, shapes, args, w, h, rng):
        self.shapes, self.a, self.w, self.h = shapes, args, w, h
        n = args.particles
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.cloud = d * rng.uniform(1.2, 3.2, (n, 1)) * [w / h, 1, 1]
        self.jitter = rng.random(n)
        self.delays = [self.build_delay(shapes[min(i, len(shapes) - 1)]) for i in range(len(shapes) + 1)]
        self.phase = rng.random((n, 3)) * 2 * np.pi
        self.size = rng.gamma(3.0, 1 / 3.0, n)
        # 第 k 段过渡的时长和开始时刻: 0 = 首次汇聚，最后一段 = 散开
        # length and start time of transition k: 0 = opening gather, last = final scatter
        self.trans = [args.gather] + [args.morph] * len(shapes)
        self.start = [0.0]
        for d in self.trans[:-1]:
            self.start.append(self.start[-1] + d + args.hold)
        self.duration = self.start[-1] + self.trans[-1]

    TRAVEL = 0.30       # 单个粒子的飞行时间占比 / share of a transition that one particle is in flight

    def build_delay(self, s):
        """每个粒子的出发时刻 (0-1)，由它在物体上的高度决定，于是物体逐层成形。

        Start time of each particle (0-1), set by its height on the object, so it builds up in layers.
        """
        room = 1 - self.TRAVEL
        if self.a.build == "random":
            return self.jitter * room
        y = s.pos[:, 1]
        level = (y - y.min()) / max(np.ptp(y), 1e-9)
        if self.a.build == "down":
            level = 1 - level
        return (0.88 * level + 0.12 * self.jitter) * room

    def pose(self, i, t):
        """第 i 个素材在 t 时刻的坐标、颜色和亮度；越界编号表示散开的粒子云。

        Positions, colors and brightness of source i at time t; out-of-range i is the scattered cloud.
        """
        if i < 0 or i >= len(self.shapes):
            j = min(max(i, 0), len(self.shapes) - 1)
            return self.cloud @ rot(0.15 * t, 0).T, self.shapes[j].col, np.full(len(self.cloud), 0.25 * self.shapes[j].area)
        s = self.shapes[i]
        local = t - (self.start[i] + self.trans[i] + self.a.hold / 2)    # 0 = 停留段正中 / middle of the hold
        if s.flat:
            m = rot(0.42 * np.sin(local * 0.9), 0.06)
        else:
            m = rot(s.yaw + 0.45 + local * self.a.spin * np.pi / 180, 0.28)
        light = np.ones(len(s.pos))
        if s.nrm is not None:
            nr = s.nrm @ m.T
            lit = np.clip(nr @ np.array([-0.45, 0.65, 0.61]), 0, 1)
            front = np.clip(nr[:, 2] * 4 + 0.5, 0, 1)
            rim = np.clip(1 - np.abs(nr[:, 2]), 0, 1) ** 3
            light = (0.22 + 1.15 * lit + 0.5 * rim) * (0.06 + 0.94 * front)
        pos = s.pos @ m.T
        if s.nrm is not None and not self.a.xray:
            light = light * self.visible(pos)
        return pos, s.col, light * s.area

    @staticmethod
    def visible(pos, cell=0.022, tol=0.10):
        """粗略深度缓冲: 压暗被挡住的粒子，物体显得实心 / coarse depth buffer that dims hidden particles"""
        f = 4.2 / (4.2 - pos[:, 2])
        g = np.floor(pos[:, :2] * f[:, None] / cell).astype(int)
        g -= g.min(axis=0)
        gw = g[:, 0].max() + 1
        idx = g[:, 1] * gw + g[:, 0]
        front = np.full(gw * (g[:, 1].max() + 1), -9.0)
        np.maximum.at(front, idx, pos[:, 2])
        return 0.04 + 0.96 * np.clip(2 - (front[idx] - pos[:, 2]) / tol, 0, 1)

    def frame(self, t):
        # 时间轴 / timeline: [聚合 gather][停留 hold][变形 morph][停留 hold]...[散开 scatter]
        k = int(np.searchsorted(self.start, t, side="right")) - 1
        u = (t - self.start[k]) / self.trans[k]
        pa, ca, la = self.pose(k - 1, t)
        pb, cb, lb = self.pose(k, t)
        if u >= 1:
            pos, col, lum, mid = pb, cb, lb, 0.0
        else:
            e = smooth((u - self.delays[k]) / self.TRAVEL)
            m = e[:, None]
            pos, col = pa * (1 - m) + pb * m, ca * (1 - m) + cb * m
            lum, mid = la * (1 - e) + lb * e, 4 * e * (1 - e)
            lum = lum * (1 + 0.7 * mid)     # 正在就位的粒子更亮，形成上升的光带 / landing particles glow
            q = pos * 2.6
            swirl = np.stack([np.sin(q[:, 1] + 1.3 * t) + np.cos(q[:, 2] * 1.7 + t),
                              np.sin(q[:, 2] + 1.1 * t) + np.cos(q[:, 0] * 1.7 - t),
                              np.sin(q[:, 0] + 0.9 * t) + np.cos(q[:, 1] * 1.7 + t)], 1)
            pos = pos + swirl * (0.17 * mid)[:, None]
        pos = pos + 0.0035 * np.sin(t * 2.2 + self.phase)
        lum = lum * self.size * (1 + 0.35 * np.sin(t * 5 + self.phase[:, 0]))
        # 首尾淡入淡出 / fade in and out
        lum = lum * smooth(t / 0.6) * smooth((self.duration - t) / 0.6)
        return self.splat(pos, col, lum)

    def splat(self, pos, col, lum):
        w, h, cam = self.w, self.h, 4.2
        z = cam - pos[:, 2]
        ok = z > 0.4
        f = cam / np.where(ok, z, 1)
        x, y = w / 2 + pos[:, 0] * f * h / 2 - 0.5, h / 2 - pos[:, 1] * f * h / 2 - 0.5
        ok &= (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        x, y = x[ok], y[ok]
        val = col[ok] * (lum[ok] * f[ok] ** 2)[:, None] * (self.a.brightness * 0.62 * h * h / 4 / len(pos))
        ix, iy = x.astype(int), y.astype(int)
        fx, fy = x - ix, y - iy
        base = iy * w + ix
        idx = np.concatenate([base, base + 1, base + w, base + w + 1])
        wt = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        buf = np.stack([np.bincount(idx, wt * np.tile(val[:, c], 4), w * h) for c in range(3)], 1)
        buf = buf.reshape(h, w, 3).astype(np.float32)
        s = h / 1080
        core = cv2.GaussianBlur(buf, (0, 0), 0.85 * s + 0.1)
        small = cv2.resize(buf, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.GaussianBlur(small, (0, 0), 2.2 * s) * 0.30 + cv2.GaussianBlur(small, (0, 0), 11 * s) * 0.16
        img = core * 1.5 + cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR) * self.a.glow
        img = 1 - np.exp(-img * 1.5)
        return (np.clip(img, 0, 1) ** (1 / 1.6) * 255 + 0.5).astype(np.uint8)


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit(T("没有找到 ffmpeg。安装 ffmpeg，或运行: pip install imageio-ffmpeg",
                   "ffmpeg not found. Install ffmpeg, or run: pip install imageio-ffmpeg"))


def main():
    global ZH
    for stream in (sys.stdout, sys.stderr):     # 终端编码不支持中文时不报错 / never crash on a non-UTF-8 console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--lang", nargs="?")
    lang = pre.parse_known_args()[0].lang
    ZH = lang == "zh" if lang in ("zh", "en") else system_is_chinese()

    p = argparse.ArgumentParser(description=T(*__doc__.split("\n---\n")),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", choices=["zh", "en"], help=T("界面语言，默认跟随系统", "message language (default: system language)"))
    p.add_argument("sources", nargs="+", help=T("模型 / 图片 / text:文字", "model / image / text:words"))
    p.add_argument("-o", "--output", default="particles.mp4", help=T("输出文件", "output file"))
    p.add_argument("--size", default="1920x1080", help=T("宽x高，竖屏用 1080x1920", "width x height; use 1080x1920 for vertical video"))
    p.add_argument("--fps", type=int, default=30, help=T("帧率", "frame rate"))
    p.add_argument("--particles", type=int, default=90000, help=T("粒子数", "number of particles"))
    p.add_argument("--hold", type=float, default=2.6, help=T("每个物体停留秒数", "seconds each object is held"))
    p.add_argument("--gather", type=float, default=4.5, help=T("开头粒子汇聚成形的秒数", "seconds for the opening gather"))
    p.add_argument("--morph", type=float, default=2.6, help=T("物体之间变形的秒数", "seconds for each morph between objects"))
    p.add_argument("--build", choices=["up", "down", "random"], default="up",
                   help=T("成形顺序: up 从下到上 / down 从上到下 / random 同时聚拢", "build order: up = bottom to top, down = top to bottom, random = all at once"))
    p.add_argument("--spin", type=float, default=32, help=T("模型每秒旋转角度", "model rotation in degrees per second"))
    p.add_argument("--yaw", type=float, default=0, help=T("所有模型的朝向修正 (度)；单个模型用 文件名@角度", "turn every model by this many degrees; for one model use file@angle"))
    p.add_argument("--up", choices=["auto", "y", "z"], default="auto", help=T("模型哪个轴朝上；躺倒了就换一个", "which model axis points up; change it if a model is lying down"))
    p.add_argument("--glow", type=float, default=1.0, help=T("辉光强度", "glow strength"))
    p.add_argument("--brightness", type=float, default=1.0, help=T("整体亮度", "overall brightness"))
    p.add_argument("--recolor", action="store_true", help=T("忽略素材原色，改用渐变色", "ignore original colors and use a gradient"))
    p.add_argument("--xray", action="store_true", help=T("半透明效果，能看到模型背面", "see-through look that shows the back of the model"))
    p.add_argument("--font", help=T("文字用的字体文件", "font file for text sources"))
    p.add_argument("--seed", type=int, default=7, help=T("随机种子", "random seed"))
    p.add_argument("--preview", action="store_true", help=T("只输出每个物体的预览 PNG", "only save preview PNGs of each object"))
    a = p.parse_args()
    try:
        w, h = (int(v) // 2 * 2 for v in a.size.lower().split("x"))
    except ValueError:
        p.error(T("--size 格式应为 1920x1080", "--size must look like 1920x1080"))
    if min(a.hold, a.morph, a.gather) <= 0 or a.particles < 1 or a.fps < 1 or min(w, h) < 64:
        p.error(T("时长、粒子数和帧率必须为正数，画面边长不能小于 64",
                  "durations, particle count and fps must be positive, and each side at least 64 pixels"))

    rng = np.random.default_rng(a.seed)
    r = Renderer([load(s, k, a, rng, w / h) for k, s in enumerate(a.sources)], a, w, h, rng)
    stem = os.path.splitext(a.output)[0]
    if a.preview:
        for k in range(len(a.sources)):
            for tag, t in (("build", r.start[k] + r.trans[k] * 0.55), ("hold", r.start[k] + r.trans[k] + a.hold / 2)):
                Image.fromarray(r.frame(t)).save(f"{stem}_{k + 1}_{tag}.png")
        print(T(f"预览图已保存: {stem}_*.png", f"Previews saved: {stem}_*.png"))
        return

    total, tmp = round(r.duration * a.fps), stem + ".part.mp4"
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(a.fps), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264",
           "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries",
           "bt709", "-color_trc", "bt709", "-movflags", "+faststart", tmp]
    ff, t0 = subprocess.Popen(cmd, stdin=subprocess.PIPE), time.time()
    try:
        for i in range(total):
            ff.stdin.write(r.frame(i / a.fps).tobytes())
            if i % a.fps == 0 or i == total - 1:
                left = (time.time() - t0) / (i + 1) * (total - i - 1)
                print(T(f"\r渲染 {i + 1}/{total} 帧，剩余约 {left:.0f} 秒   ",
                        f"\rRendering frame {i + 1}/{total}, about {left:.0f} s left   "), end="", flush=True)
    except BrokenPipeError:
        pass
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit(T("\nffmpeg 编码失败，见上方错误信息", "\nffmpeg failed to encode; see the error above"))
    os.replace(tmp, a.output)
    print(T(f"\n完成: {a.output}  ({w}x{h}, {total / a.fps:.1f} 秒)",
            f"\nDone: {a.output}  ({w}x{h}, {total / a.fps:.1f} s)"))


if __name__ == "__main__":
    main()
