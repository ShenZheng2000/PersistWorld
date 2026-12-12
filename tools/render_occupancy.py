"""Render a PersistWorld prediction alongside Occ3D ground truth in the style of Figure 7.

Install numpy, numba, matplotlib and pillow. Generate predictions first with
tools/evaluate.py eval --dump. Use the nuScenes sample token of a keyframe
with at least three seconds of future labels in the same scene.

    python render_occupancy.py --data DATA_ROOT --dump DUMP_DIR --scene SCENE_NAME --anchor SAMPLE_TOKEN --out panel.png

Both rows use each target frame's camera mask by default. Use --mask none
for the complete grids. The renderer runs on the CPU and reads inputs only.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numba as nb
import numpy as np
from PIL import Image

ORIGIN = np.array([-40., -40., -1.])
VOXEL = .4
SHAPE = (200, 200, 16)
FREE = 17
LIGHTS = (((-.3, -.2, .93), .25),)
AMBIENT, HEADLIGHT = .22, .6
AO_LEVEL = np.ones(4, np.float32)
PALETTE = np.array([
    [  0,   0,   0], [112, 128, 144], [220,  20,  60], [255, 127,  80], [255, 158,   0], [233, 150,  70],
    [255,  61,  99], [  0,   0, 230], [ 47,  79,  79], [255, 140,   0], [255,  99,  71], [  0, 207, 191],
    [175,   0,  75], [ 75,   0,  75], [112, 180,  60], [222, 184, 135], [  0, 175,   0], [255, 255, 255],
], np.uint8)
CAMERA = dict(eye=(-58., 0., 40.), target=(12., 0., -1.), fov=35.)
SIZE = (840, 600)
TITLES = ("Current", "1 s", "2 s", "3 s")


class Camera:
    def __init__(self, eye, target, fov, size, up=(0., 0., 1.)):
        self.eye = np.asarray(eye, np.float64); target = np.asarray(target, np.float64)
        f = target-self.eye; f /= np.linalg.norm(f)
        r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
        self.R = np.stack([r, u, f])          # camera x right, y up, z forward
        self.W, self.H = size
        self.fpx = (self.H/2)/math.tan(math.radians(fov)/2)

    def project(self, P):
        pc = (P-self.eye)@self.R.T
        z = pc[..., 2]
        zs = np.where(z > 1e-3, z, 1e-3)
        return self.W/2+self.fpx*pc[..., 0]/zs, self.H/2-self.fpx*pc[..., 1]/zs, z


def _shade(normals, centres, eye):
    s = np.full(len(normals), AMBIENT, np.float32)
    for d, k in LIGHTS:
        d = np.asarray(d)/np.linalg.norm(d); s += k*np.clip(normals@d, 0, None)
    v = eye-centres; v /= np.linalg.norm(v, axis=-1, keepdims=True)
    s += HEADLIGHT*np.clip((normals*v).sum(-1), 0, None)
    return s


def voxel_triangles(labels, eye, colors=None, edge=.42, cull_below=None):
    """Triangles of the exposed, camera-facing faces of all non-free voxels.

    labels: [X,Y,Z] uint8 (FREE = not drawn). colors: optional [X,Y,Z,3] float (0..1) per voxel,
    overriding the palette. Returns xyz [T,3,3], rgb [T,3,3], uv [T,3,2] (metres in the face),
    edge strength [T]."""
    occ = labels != FREE
    pad = np.zeros(tuple(n+2 for n in SHAPE), bool); pad[1:-1, 1:-1, 1:-1] = occ
    if colors is None:
        base = PALETTE[labels.astype(np.int64)].astype(np.float32)/255.
    else:
        base = colors.astype(np.float32)
    out = []
    for axis in range(3):
        t1, t2 = [a for a in range(3) if a != axis]
        for sign in (1, -1):
            n = np.zeros(3, int); n[axis] = sign
            nb_occ = pad[tuple(slice(1+n[a], 1+n[a]+SHAPE[a]) for a in range(3))]
            idx = np.argwhere(occ & ~nb_occ)
            if not len(idx): continue
            lo = ORIGIN+idx*VOXEL
            plane = lo[:, axis]+(VOXEL if sign > 0 else 0.)
            centre = lo+VOXEL/2; centre[:, axis] = plane
            normal = n.astype(np.float64)
            facing = ((eye-centre)@normal) > 0
            if cull_below is not None: facing &= centre[:, 2] > cull_below
            idx, lo, centre, plane = idx[facing], lo[facing], centre[facing], plane[facing]
            if not len(idx): continue
            shade = _shade(np.broadcast_to(normal, centre.shape), centre, eye)
            col = base[idx[:, 0], idx[:, 1], idx[:, 2]]*shade[:, None]
            # corners (u, v) in {0,1}^2 along (t1, t2); per-corner ambient occlusion
            corners = []; aos = []
            p = idx+1+n          # padded index of the neighbour layer
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = lo.copy(); c[:, axis] = plane
                c[:, t1] += u*VOXEL; c[:, t2] += v*VOXEL
                d1 = np.zeros(3, int); d1[t1] = 2*u-1
                d2 = np.zeros(3, int); d2[t2] = 2*v-1
                s1 = pad[tuple((p+d1).T)]; s2 = pad[tuple((p+d2).T)]; cc = pad[tuple((p+d1+d2).T)]
                level = np.where(s1 & s2, 0, 3-(s1.astype(int)+s2+cc))
                corners.append(c); aos.append(AO_LEVEL[level])
            C = np.stack(corners, 1); A = np.stack(aos, 1)                       # [F,4,3], [F,4]
            UV = np.array([[0, 0], [VOXEL, 0], [VOXEL, VOXEL], [0, VOXEL]], np.float32)
            for tri in ((0, 1, 2), (0, 2, 3)):
                out.append((C[:, tri], col[:, None, :]*A[:, tri, None], np.broadcast_to(UV[list(tri)], (len(C), 3, 2)),
                            np.full(len(C), edge, np.float32)))
    if not out:
        return (np.zeros((0, 3, 3)), np.zeros((0, 3, 3), np.float32), np.zeros((0, 3, 2), np.float32), np.zeros(0, np.float32))
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4))


@nb.njit(cache=True, fastmath=True, nogil=True)
def _raster(sx, sy, dz, col, uv, edge, zbuf, img, pix_angle, edge_px, edge_w, size):
    H, W = zbuf.shape
    for t in range(sx.shape[0]):
        x0, x1, x2 = sx[t, 0], sx[t, 1], sx[t, 2]; y0, y1, y2 = sy[t, 0], sy[t, 1], sy[t, 2]
        if dz[t, 0] <= .05 or dz[t, 1] <= .05 or dz[t, 2] <= .05: continue
        xmin = max(int(math.floor(min(x0, min(x1, x2)))), 0); xmax = min(int(math.ceil(max(x0, max(x1, x2)))), W-1)
        ymin = max(int(math.floor(min(y0, min(y1, y2)))), 0); ymax = min(int(math.ceil(max(y0, max(y1, y2)))), H-1)
        if xmin > xmax or ymin > ymax: continue
        area = (x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(area) < 1e-9: continue
        i0 = 1./dz[t, 0]; i1 = 1./dz[t, 1]; i2 = 1./dz[t, 2]
        e = edge[t]
        for py in range(ymin, ymax+1):
            Y = py+.5
            for px in range(xmin, xmax+1):
                X = px+.5
                w0 = ((x1-X)*(y2-Y)-(x2-X)*(y1-Y))/area
                w1 = ((x2-X)*(y0-Y)-(x0-X)*(y2-Y))/area
                w2 = 1.-w0-w1
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6: continue
                iz = w0*i0+w1*i1+w2*i2
                if iz <= zbuf[py, px]: continue
                zbuf[py, px] = iz
                a0 = w0*i0/iz; a1 = w1*i1/iz; a2 = w2*i2/iz
                f = 1.
                if e > 0.:
                    u = a0*uv[t, 0, 0]+a1*uv[t, 1, 0]+a2*uv[t, 2, 0]
                    v = a0*uv[t, 0, 1]+a1*uv[t, 1, 1]+a2*uv[t, 2, 1]
                    d = min(min(u, size-u), min(v, size-v))
                    w = max(edge_w, edge_px*pix_angle/iz)   # metres: a world-space line, at least edge_px pixels
                    if d < w: f = 1.-e*(1.-d/w)
                for c in range(3):
                    img[py, px, c] = f*(a0*col[t, 0, c]+a1*col[t, 1, c]+a2*col[t, 2, c])


def render(labels, camera, size=SIZE, ss=2, edge=.1, edge_px=.5, edge_w=.03):
    """Rasterize exposed voxel faces, then downsample the supersampled RGB buffer."""
    W, H = size[0]*ss, size[1]*ss
    cam = Camera(camera['eye'], camera['target'], camera['fov'], (W, H))
    xyz, rgb, uv, ed = voxel_triangles(labels, cam.eye, edge=edge)
    rgb, uv, ed = (x.astype(np.float32) for x in (rgb, uv, ed))
    sx, sy, dz = cam.project(xyz)
    zbuf = np.zeros((H, W), np.float32)
    img = np.empty((H, W, 3), np.float32); img[:] = 1.
    _raster(sx.astype(np.float32), sy.astype(np.float32), dz.astype(np.float32), rgb, uv, ed, zbuf, img,
            np.float32(1./cam.fpx), np.float32(edge_px*ss), np.float32(edge_w), np.float32(VOXEL))
    img = img.reshape(size[1], ss, size[0], ss, 3).mean((1, 3))
    return (np.clip(img, 0, 1)*255+.5).astype(np.uint8)


def setup(font_file):
    if font_file:
        font_manager.fontManager.addfont(str(font_file))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_file)).get_name()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "text.color": "#111111",
                         "axes.edgecolor": "#3a3a3a", "savefig.facecolor": "white"})


def frames(samples, scene_id, anchor):
    token = anchor
    for j in range(7):
        if not token:
            raise ValueError(f"{anchor} needs at least three seconds of future labels")
        if token not in samples or samples[token]["scene_token"] != scene_id:
            raise ValueError(f"Sample {token} does not belong to the selected scene")
        if j % 2 == 0:
            yield j // 2, token
        token = samples[token]["next"]


def panel(grid, visible):
    if grid.shape != SHAPE or not np.issubdtype(grid.dtype, np.integer):
        raise ValueError("Expected an integer Occ3D grid of shape (200, 200, 16)")
    if grid.min() < 0 or grid.max() > FREE:
        raise ValueError("Expected Occ3D classes 0..17")
    labels = np.where(visible, grid, FREE).astype(np.uint8)
    if not np.any(labels != FREE):
        return np.full((SIZE[1], SIZE[0], 3), 255, dtype=np.uint8)
    return render(labels, CAMERA)


def render_scene(args, scene, anchor, scene_id, samples):
    rows = [[], []]
    path = args.dump / (scene + ".npz")
    with np.load(path, allow_pickle=False) as preds:
        for h, token in frames(samples, scene_id, anchor):
            key = f"{anchor}_{h}"
            if key not in preds:
                raise KeyError(f"{key} missing in {path}. Use the main model with --dump and horizons 1,2,3.")
            target = args.data / "extracted" / "gts" / scene / token / "labels.npz"
            with np.load(target, allow_pickle=False) as z:
                gt = z["semantics"]
                visible = z["mask_camera"].astype(bool)
            if visible.shape != SHAPE:
                raise ValueError(f"Invalid mask in {target}")
            if args.mask == "none":
                visible = np.ones_like(visible)
            for i, (label, grid) in enumerate((("gt", gt), ("pred", preds[key]))):
                img = panel(grid, visible)
                rows[i].append(img)
                if args.panels:
                    name = f"{scene}_{anchor}_{h}_{label}_{args.mask}.png"
                    Image.fromarray(img).save(args.panels / name)
            print(f"{scene}  {h} s  target {token}", flush=True)
    return rows


def compose(rows, out, mask):
    # Original layout in inches. Only the optional full-grid view has a separate heading.
    width = 6.875
    label_w, gap, header = .14, .03, .15
    w = (width - label_w - 3 * gap) / 4
    h = w * SIZE[1] / SIZE[0]
    height = header + len(rows) * h + (len(rows) - 1) * gap + .02
    fig = plt.figure(figsize=(width, height))

    def text(x, y, s, rotation=0):
        fig.text(x / width, 1 - y / height, s, fontsize=7, rotation=rotation,
                 ha="center", va="center", color="#111111")

    for col, title in enumerate(TITLES):
        if mask == "none":
            title += " (full grid)"
        text(label_w + col * (w + gap) + w / 2, header / 2, title)
    for i, row in enumerate(rows):
        y = header + i * (h + gap)
        label = ("GT", "Pred.")[i]
        text(label_w * .45, y + h / 2, label, 90)
        for col, img in enumerate(row):
            x = label_w + col * (w + gap)
            ax = fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])
            ax.imshow(img, interpolation="antialiased", aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(-.5, SIZE[0] - .5)
            ax.set_ylim(SIZE[1] - .5, -.5)
            for spine in ax.spines.values():
                spine.set_linewidth(.5)
                spine.set_color("black")
    fig.savefig(out, dpi=500 if out.suffix.lower() == ".pdf" else 400)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="Occ3D-nuScenes root with raw_nuscenes and extracted/gts")
    p.add_argument("--dump", type=Path, required=True, help="Directory of prediction files from tools/evaluate.py eval --dump")
    p.add_argument("--scene", required=True, help="nuScenes scene name matching a prediction file")
    p.add_argument("--anchor", required=True, help="nuScenes sample token of the input keyframe")
    p.add_argument("--out", type=Path, required=True, help="Output .png or .pdf")
    p.add_argument("--panels", type=Path, help="Optional directory for the eight 840 x 600 panels")
    p.add_argument("--font-file", type=Path, help="Optional local typeface for labels")
    p.add_argument("--mask", choices=("camera", "none"), default="camera",
                   help="Apply the target camera mask to both rows (default) or render the full grid")
    args = p.parse_args()
    if args.out.suffix.lower() not in (".png", ".pdf"):
        p.error("--out must end with .png or .pdf")
    md = args.data / "raw_nuscenes" / "extracted" / "v1.0-trainval"
    scenes = {s["name"]: s["token"] for s in json.loads((md / "scene.json").read_bytes())}
    samples = {s["token"]: s for s in json.loads((md / "sample.json").read_bytes())}
    if args.scene not in scenes:
        p.error(f"Unknown scene {args.scene}")
    try:
        list(frames(samples, scenes[args.scene], args.anchor))
    except ValueError as exc:
        p.error(str(exc))
    setup(args.font_file)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.panels:
        args.panels.mkdir(parents=True, exist_ok=True)
    rows = render_scene(args, args.scene, args.anchor, scenes[args.scene], samples)
    compose(rows, args.out, args.mask)


if __name__ == "__main__":
    main()
