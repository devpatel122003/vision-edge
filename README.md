# VisionEdge

VisionEdge looks for unusual regions in product images. It learns what normal samples look like and highlights differences on a heatmap. The demo runs on a CPU.

## Try a simple example

Compare a round part with a scratched one. A bright band on the heatmap marks the scratch. A change in lighting can also trigger a warning on a good part.

**What to look for**

In the Streamlit viewer, compare each score with the threshold. A higher score flags an image for review. The default demo generates its own images and needs no pretrained weights.

## Get the code

If you already have the implementation branch, skip this step. Otherwise, install Git and run

```bash
git clone --branch implementation https://github.com/devpatel122003/vision-edge.git
cd vision-edge
```

## Run the demo

Use Python 3.12 on Linux CPU, PyTorch and optional local ResNet-18 weights. From this folder in Bash, run the following commands in order. 
 
```bash
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python inspect_cpu.py && python -m streamlit run viewer.py
```

The demo generates synthetic images and a pixel bundle. Inspect the bright normal image and scratch in the viewer. A global brightness shift of 12 levels makes good/0.png a false alarm for the pixel detector. The validation percentile does not guarantee a fixed false-positive rate on new scenes.

For the patch detector, obtain [torchvision ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) locally. Run the benchmark, then open the viewer and supply that path. The included PatchCore-style implementation v1 uses layer2, local average pooling, a seeded random subset and exact nearest-neighbor distances. It is a simplified implementation without the reference greedy coreset or multi-layer aggregation. Use --budget 512 --batch 8 for fitting. The NPZ bundles store preprocessing metadata, features or the mean, and the threshold. Reload with numpy.load. Pixel score tolerance is 1e-6.

For real data, review the [MVTec AD license and download](https://www.mvtec.com/company/research/datasets/mvtec-ad), extract locally, and add --category /path/to/bottle. Use a separate working copy for real runs. The viewer shows synthetic samples only. Real data and production approval are absent. No inference speedup is claimed.

## Verification

After stopping the demo, run these commands in the same environment.

```bash
python -m pytest -q

# Optional comparison after downloading the weights described above
python inspect_cpu.py --weights resnet18-f37072fd.pth --export
```

Stop the server with Ctrl+C if running. Use a disposable working copy for generated state.

## How it works

```text
Images → resize → mean residual or frozen features → validation cutoff → heatmaps
```

Start with [inspect_cpu.py](inspect_cpu.py) to see image generation, training and scoring.

## Measured results

Both detectors found all ten scratches. The pixel baseline flagged one normal sample and the patch detector flagged two. ONNX matched all classifications.

[Benchmark details](BENCHMARKS.md) · [Raw results](results.jsonl) · [Project requirements](PROJECT.md)
