"""
Interactive 3D viewer for the live demo.
Mouse: left-drag = rotate, scroll = zoom, shift+drag = pan.  Keys: +/- point size, Q = quit.

Run:  .venv/bin/python pipeline/view.py                        (dense cloud, or the lite one in the repo)
      .venv/bin/python pipeline/view.py outputs/sparse_cloud.ply
"""

import sys
from pathlib import Path

import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent
DENSE = ROOT / "outputs" / "dense_cloud.ply"            # made by run_all.sh, too big for GitHub
LITE = ROOT / "outputs" / "dense_cloud_lite.ply"        # shipped with the repo

if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    path = DENSE if DENSE.exists() else LITE

if not path.exists():
    raise SystemExit(f"{path} not found. Run ./run_all.sh first, or pass a .ply file, "
                     f"e.g. outputs/dense_cloud_lite.ply")

pcd = o3d.io.read_point_cloud(str(path))
if len(pcd.points) == 0:
    raise SystemExit(f"{path} has no points (is it a valid .ply point cloud?)")
print(f"{path}: {len(pcd.points):,} points")
o3d.visualization.draw_geometries(
    [pcd], window_name="Lumido - Lighthouse reconstruction", width=1600, height=1000
)
