# particle-video

[简体中文](README.md) | **English**

Turn any 3D model, image or text into a particle animation video (MP4). Particles gather layer by layer from bottom to top, and morph from one object to the next when you give several. Rendering runs on the CPU, so no graphics card is needed.

![demo](demo.gif)

## Install

Requires Python 3.

```bash
pip install -r requirements.txt
```

The script uses FFmpeg if it is installed on your system, and otherwise falls back to the copy bundled with `imageio-ffmpeg`.

## Usage

```bash
# A single model
python particle_video.py model.glb -o out.mp4

# Morph through several sources in order
python particle_video.py model.glb logo.png "text:Hello" -o out.mp4

# Vertical video
python particle_video.py model.glb --size 1080x1920

# Preview images only, ready in seconds
python particle_video.py model.glb --preview
```

## Supported sources

| Type | Notes |
|---|---|
| 3D models | GLB, GLTF, OBJ, STL, PLY, OFF, 3MF. Original colors are kept where possible; models without color get a gradient |
| Images | PNG, JPG, WebP, BMP. Transparent backgrounds work best. Plain backgrounds are removed automatically; cut out the subject first if the background is busy |
| Text | Written as `"text:your words"`. Use `--font` to choose a font file |

Images become a flat layer with slight relief, so they sway instead of turning all the way around.

## Options

| Option | Default | What it does |
|---|---|---|
| `-o`, `--output` | `particles.mp4` | Output file |
| `--size` | `1920x1080` | Frame size, width x height |
| `--fps` | `30` | Frame rate |
| `--particles` | `90000` | Number of particles |
| `--build` | `up` | Build order: `up` (bottom to top), `down` (top to bottom) or `random` (all at once) |
| `--gather` | `4.5` | Seconds for the opening gather |
| `--morph` | `2.6` | Seconds for each morph between objects |
| `--hold` | `2.6` | Seconds each object is held |
| `--spin` | `32` | Model rotation, in degrees per second |
| `--yaw` | `0` | Turns every model by this many degrees |
| `--up` | `auto` | Which model axis points up (`y` or `z`). Change it if a model is lying on its side |
| `--glow` | `1.0` | Glow strength |
| `--brightness` | `1.0` | Overall brightness |
| `--recolor` | off | Ignores the original colors and uses a gradient |
| `--xray` | off | See-through look that shows the back of the model |
| `--font` | auto | Font file for text sources |
| `--seed` | `7` | Random seed |
| `--preview` | off | Saves preview PNGs instead of a video |
| `--lang` | system | Message language: `en` or `zh` |

If a model faces away from the camera, add an angle after its file name, for example `cow.obj@180`.

Help and messages appear in English or Chinese, following your system language. Use `--lang en` or `--lang zh` to choose.

## How it works

1. Points are sampled from the model's surface, or from the visible pixels of an image or text. Each point is one particle's target position.
2. Each particle's start time depends on the height of its target, so the object builds up from the bottom.
3. NumPy projects the particles and adds up their light, a glow is applied, and each frame is sent to FFmpeg for encoding.

## Demo sources

The teapot (Utah teapot) and the cow (Spot, by Keenan Crane) in the demo come from [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models). The model files are not included in this repository.

## License

[MIT](LICENSE)
