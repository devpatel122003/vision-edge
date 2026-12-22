# Demo script (75 seconds)

A silent screen capture that follows this script is committed as
[`docs/images/demo.mp4`](images/demo.mp4) (52 s) and
[`docs/images/demo.gif`](images/demo.gif). It was recorded by
[`scripts/record_demo.py`](../scripts/record_demo.py), which drives the real
viewer with Playwright and stitches screenshots with ffmpeg; nothing is
staged or edited. A narrated version is still to be recorded by hand with the
script below. The data is synthetic.

To re-record the silent version from a fresh checkout (after the steps below):

```bash
VISIONEDGE_WEIGHTS=resnet18-f37072fd.pth python scripts/record_demo.py
```

## Before recording

```bash
python -m pip install -r requirements-deep.txt --extra-index-url https://download.pytorch.org/whl/cpu
curl -L -o resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
python inspect_cpu.py --weights resnet18-f37072fd.pth      # pixel.npz and patch-v1.npz in ./artifacts
python -m streamlit run viewer.py   # weights in this folder: the field shows no absolute path
```

Browser at 1440 px wide, zoom 100%, system set to reduced motion. Sidebar:
Model A = `pixel.npz`, Model B = `patch-v1.npz`, Samples = Synthetic v1.

## Script

| Time | Screen | Say |
|---|---|---|
| 0:00 to 0:10 | Showcase tab, step 1 (scratch) | "This is a synthetic part with a scratch. Left, a mean-image pixel baseline. Right, nearest-neighbour search over ResNet-18 patch features. Both light up along the scratch." |
| 0:10 to 0:25 | Scroll to step 2 (brighter good part) | "This part is fine, but the whole image is 12 grey levels brighter. The pixel baseline compares raw intensities, so it flags it. The feature detector passes it. Note the text verdict next to each score, not just the colour." |
| 0:25 to 0:40 | Inspect tab, pick `test/scratch/3`, zoom 4×, move zoom centre onto the scratch | "Original, heatmap, ground-truth mask and overlay stay in sync when I zoom. The colour bar is fixed to twice the frozen threshold, and the white tick is the threshold." |
| 0:40 to 0:50 | Sidebar: tick Temporary override, move to 0.8× | "I can try a different threshold here, but it is labelled temporary. It never changes the evaluation numbers." |
| 0:50 to 1:05 | Evaluation tab, Run evaluation, scroll to the false-positive gallery | "On this easy set both catch all ten scratches. The pixel baseline has one false alarm, the lighting change; the feature detector has two different ones. With only six calibration images, that difference is inside the noise." |
| 1:05 to 1:15 | Switch to `docs/images/shift.png` | "On harder data the story changes: the feature detectors shrug off lighting changes, but once the part moves 4 pixels the pixel baseline, PatchCore and PaDiM reject every good part at their frozen thresholds, even where their ranking is still perfect. That gap between ranking and threshold is what this repo measures." |

## Recording steps (Linux)

```bash
# 1440x900 capture of the browser window; stop with q
ffmpeg -video_size 1440x900 -framerate 30 -f x11grab -i :0.0+0,0 -c:v libx264 -crf 23 -pix_fmt yuv420p demo.mp4
# trim and make a small GIF for the README if wanted
ffmpeg -i demo.mp4 -vf "fps=12,scale=960:-1:flags=lanczos" -loop 0 demo.gif
```

Check the recording shows no local paths, usernames or browser tabs you do
not want public, then stop Streamlit with Ctrl+C and remove `artifacts/` and
`synthetic/` if you do not need them.
