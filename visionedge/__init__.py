"""VisionEdge: compare simple and learned anomaly detectors on CPU.

The package is split by responsibility:

- ``imageio``: bounded, validated image decoding
- ``synthetic``: seeded image generators (the original v1 set and the harder v2 set)
- ``data``: dataset adapters (synthetic, MVTec AD layout, VisA), manifests and split checks
- ``features``: pretrained backbone loading, provenance checks and ONNX export
- ``detectors``: detector implementations behind one contract
- ``calibration``: threshold selection from held-out normal images only
- ``metrics``: image and pixel metrics, confusion counts, bootstrap intervals
- ``bundle``: versioned save and load
- ``inference``: the single inference path used by the CLI, the API and the viewer
"""

__version__ = "2.0.0"
