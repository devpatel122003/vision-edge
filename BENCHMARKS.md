# VisionEdge measurements

Both detectors found all ten scratches. The pixel baseline flagged one normal sample and the patch detector flagged two. ONNX matched all classifications.

Run `python inspect_cpu.py --weights resnet18-f37072fd.pth --export` after setup. Synthetic seed 42, 24 training normals, 6 calibration normals, 20 tests. Torch 2.16 CPU, torchvision 0.29.2, OpenCV 5.1, ONNX Runtime 1.32. One warmup batch before each pass. stage_ms contains p50 then p95 for preprocessing, features and scoring. The final partial batch counts. RSS is process high-water memory. Parity is evaluated on the synthetic set.

One measured pass per configuration on shared Linux x86-64, AMD EPYC 9V74 with a two-CPU quota. Python 3.12.14 where used. Other tests ran concurrently, so latency is illustrative. No Git revision was created. Source bundle SHA-256 (ordered inputs excluding results and generated documentation) is `cd77aad6ac3bf4d35bb181f6a50893b123fc817abb985be8e9a6372dc96cb3cc`.

[Full machine-readable output](results.jsonl) contains 5 records. The first three records follow.

```json
[
  {
    "dataset": "synthetic",
    "method": "pixel",
    "threshold": 0.02194218337535858,
    "batch": 1,
    "image_auc": 1.0,
    "pixel_auc": 0.9999629492116174,
    "precision": 0.9090909090909091,
    "recall": 1.0,
    "false_positives": [
      "0.png"
    ],
    "stage_ms": [
      [
        0.5742654999494334,
        0.00036049993923370494,
        0.4404685000736208
      ],
      [
        1.0123273499402794,
        0.0009655500662120177,
        2.157676799822658
      ]
    ],
    "batch_ms": [
      1.0465965001458244,
      4.192894299990275
    ],
    "images_sec": 399.1558094081117,
    "peak_kib": 227076,
    "bank_bytes": 196608
  },
  {
    "dataset": "synthetic",
    "method": "pixel",
    "threshold": 0.02194218337535858,
    "batch": 8,
    "image_auc": 1.0,
    "pixel_auc": 0.9999629492116174,
    "precision": 0.9090909090909091,
    "recall": 1.0,
    "false_positives": [
      "0.png"
    ],
    "stage_ms": [
      [
        4.517745999919498,
        0.0007009998626017477,
        2.7466080000522197
      ],
      [
        4.555260699976316,
        0.0008999000101539423,
        3.327298800149947
      ]
    ],
    "batch_ms": [
      7.306959000061397,
      7.8498642001022745
    ],
    "images_sec": 1037.6771762377775,
    "peak_kib": 229088,
    "bank_bytes": 196608
  },
  {
    "dataset": "synthetic",
    "method": "patchcore",
    "threshold": 0.8758534789085388,
    "batch": 1,
    "image_auc": 1.0,
    "pixel_auc": 0.9930038834699195,
    "precision": 0.8333333333333334,
    "recall": 1.0,
    "false_positives": [
      "2.png",
      "4.png"
    ],
    "stage_ms": [
      [
        0.8032834999767147,
        10.205820500004847,
        1.3953644998991876
      ],
      [
        1.7496935498570576,
        53.05102914999231,
        7.832281549917762
      ]
    ],
    "batch_ms": [
      13.234391499850062,
      56.28692104999125
    ],
    "images_sec": 40.75409237011769,
    "peak_kib": 588252,
    "bank_bytes": 262144
  }
]
```
