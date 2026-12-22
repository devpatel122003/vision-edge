import streamlit as st
from inspect_cpu import Path, backbone, infer, np, read

st.title("VisionEdge · synthetic inspection")
method = st.selectbox("Detector", ["pixel", "patchcore"])
if not Path(method + ".npz").exists():
    st.info("Train the selected bundle first with inspect_cpu.py")
    st.stop()
b = np.load(method + ".npz")
net = None
if method == "patchcore":
    path = st.text_input("Local backbone path")
    if not path:
        st.stop()
    net = backbone(path)
for folder in ["good", "scratch"]:
    p = Path("synthetic/test") / folder / "0.png"
    s, m, t = infer([p], b, net)
    st.write(
        folder,
        {"score": float(s[0]), "threshold": float(b["threshold"]), "ms": t.sum()},
    )
    st.image([read(p), m[0] / max(m.max(), 1e-8)], width=240)
