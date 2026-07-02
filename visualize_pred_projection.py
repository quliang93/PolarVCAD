# -*- coding: utf-8 -*-
# Visualization for PolarVCAD CAD predictions.
#
# Produces TWO kinds of per-sample images (both keyed by nuScenes sample_token):
#   1) BEV render  -> val_results/bev_render/<token>.png
#   2) PV projection -> val_results/pv_projection/<token>.png

import os
import argparse
import numpy as np
import cv2
import torch
import torch.utils.data
from tqdm import tqdm
from pyquaternion import Quaternion

from utils.config import _C
from models.polarcad import PolarVCAD  # type: ignore
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from dataset.data import nuScenesCADVis

# =========================================================================== #
#                       *** COLOR / STYLE INTERFACE ***                       #
#         (all colors are BGR, the OpenCV convention; tweak freely)           #
# =========================================================================== #
CFG_VIZ = {
    # ---- BEV render (requirement 1) ----
    'bev_pred_color':   (241, 105, 128),   # filled predicted CAD polygon (periwinkle, == visualize_pred)
    'bev_draw_gt':      False,             # also overlay GT polygon outline on BEV?
    'bev_gt_color':     (255, 180, 154),   # GT polygon color if bev_draw_gt

    # ---- PV projection (requirement 2) ----
    'pv_draw_fill':     True,              # draw translucent filled traversable region
    'pv_fill_color':    (241, 105, 128),   # fill color (periwinkle, same as BEV)
    'pv_fill_alpha':    0.40,              # <-- transparency of the fill (0=invisible,1=opaque)

    'pv_draw_contour':  True,              # draw the traversable boundary contour line
    'pv_contour_color': (200, 70, 105),    # contour color (slightly darker periwinkle)
    'pv_contour_alpha': 0.85,              # transparency of the contour
    'pv_contour_thick': 2,                 # contour line thickness (px, original-res image)

    # optionally also project GT region (off by default)
    'pv_draw_gt':         False,
    'pv_gt_fill_color':   (255, 0, 0),     # blue (VCADNet GT)
    'pv_gt_contour_color':(220, 0, 0),
}

# Camera montage layout (2 rows x 3 cols), nuScenes standard surround order
CAM_LAYOUT = [
    ['CAM_FRONT_LEFT',  'CAM_FRONT',  'CAM_FRONT_RIGHT'],
    ['CAM_BACK_LEFT',   'CAM_BACK',   'CAM_BACK_RIGHT'],
]
PANEL_W = 800   # each panel resized to this width in the montage (keeps aspect)

# Geometry (CAD) — must match validate_per_class.py / visualize_pred
N_RAYS = 384
R_RES_M = 20.0 / 128.0                  # bin -> meters
_PHI = -np.pi + (2 * np.pi / N_RAYS) * (np.arange(N_RAYS) + 0.5)   # (384,)

# BEV canvas geometry (== visualize_pred)
BEV_GRID = 200
BEV_RES = 40.0 / BEV_GRID               # 0.2 m/px
BEV_CENTER = BEV_GRID / 2.0 - 0.5       # 99.5

DRIVE_NAME = 'flat.driveable_surface'
CAD_R_MAX = 20.0


# --------------------------------------------------------------------------- #
#  Geometry helpers
# --------------------------------------------------------------------------- #
def pose_matrix(translation, rotation_quat):
    """4x4 homogeneous transform from translation (3,) and Quaternion."""
    T = np.eye(4)
    T[:3, :3] = rotation_quat.rotation_matrix
    T[:3, 3] = np.asarray(translation)
    return T


def cad_reference_from_lidar(nusc, lidar_sd):
    """CAD reference frame (X): yaw-only lidar ego pose, origin at ego translation.
    Returns (T_world_from_cad 4x4, R_yaw 3x3, ego_t 3,). Matches dataset/data.py.
    """
    ego = nusc.get('ego_pose', lidar_sd['ego_pose_token'])
    yaw = Quaternion(ego['rotation']).yaw_pitch_roll[0]
    R_yaw = Quaternion(scalar=np.cos(yaw / 2), vector=[0, 0, np.sin(yaw / 2)]).rotation_matrix
    ego_t = np.array(ego['translation'])
    T = np.eye(4)
    T[:3, :3] = R_yaw
    T[:3, 3] = ego_t
    return T, R_yaw, ego_t


def fit_ground_plane(nusc, lidar_sd, drive_idx, T_world_from_cad):
    """Least-squares plane z=a*x+b*y+c on drivable lidarseg points in the CAD frame.
    Returns (a, b, c). Falls back to (0,0,0) if too few drivable points.
    """
    pc = LidarPointCloud.from_file(os.path.join(nusc.dataroot, lidar_sd['filename']))
    pts = pc.points[:3].T                                            # lidar sensor frame
    cs = nusc.get('calibrated_sensor', lidar_sd['calibrated_sensor_token'])
    ego = nusc.get('ego_pose', lidar_sd['ego_pose_token'])
    # lidar sensor -> world (full ego rotation)
    P_ego = (Quaternion(cs['rotation']).rotation_matrix @ pts.T).T + np.array(cs['translation'])
    P_world = (Quaternion(ego['rotation']).rotation_matrix @ P_ego.T).T + np.array(ego['translation'])
    # world -> CAD frame
    Tinv = np.linalg.inv(T_world_from_cad)
    P_cad = (Tinv[:3, :3] @ P_world.T).T + Tinv[:3, 3]

    seg = nusc.get('lidarseg', lidar_sd['token'])
    labels = np.fromfile(os.path.join(nusc.dataroot, seg['filename']), dtype=np.uint8)
    r = np.linalg.norm(P_cad[:, :2], axis=1)
    m = (labels == drive_idx) & (r <= CAD_R_MAX)
    if m.sum() < 50:
        return 0.0, 0.0, 0.0
    A = np.c_[P_cad[m, 0], P_cad[m, 1], np.ones(int(m.sum()))]
    coef, *_ = np.linalg.lstsq(A, P_cad[m, 2], rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def cad_bins_to_xyz(pred_bins, plane):
    """384 CAD bins -> (384,3) ground points in CAD frame, z on the fitted plane."""
    a, b, c = plane
    depth = pred_bins.astype(np.float64) * R_RES_M     # meters
    x = depth * np.cos(_PHI)
    y = depth * np.sin(_PHI)
    z = a * x + b * y + c
    return np.stack([x, y, z], axis=1)                 # (384,3)


def cam_projector(nusc, cam_sd, T_world_from_cad):
    """Return (T_cam_from_cad 4x4, K 3x3, img_path, (W,H)) for one camera, ORIGINAL res."""
    cs = nusc.get('calibrated_sensor', cam_sd['calibrated_sensor_token'])
    ego = nusc.get('ego_pose', cam_sd['ego_pose_token'])
    T_world_from_camego = pose_matrix(ego['translation'], Quaternion(ego['rotation']))
    T_world_from_cam = T_world_from_camego @ pose_matrix(cs['translation'], Quaternion(cs['rotation']))
    T_cam_from_cad = np.linalg.inv(T_world_from_cam) @ T_world_from_cad
    K = np.array(cs['camera_intrinsic'])               # original 3x3
    img_path = os.path.join(nusc.dataroot, cam_sd['filename'])
    return T_cam_from_cad, K, img_path, (cam_sd['width'], cam_sd['height'])


Z_NEAR = 0.1   # camera near plane (m); geometry in front of this is kept/clipped


def to_cam(P_cad_xyz, T_cam_from_cad):
    """(N,3) CAD-frame points -> (N,3) camera-frame points."""
    N = P_cad_xyz.shape[0]
    Ph = np.c_[P_cad_xyz, np.ones(N)]
    return (T_cam_from_cad @ Ph.T).T[:, :3]


def proj_K(p_cam, K):
    """Single camera-frame point (3,) -> pixel (2,)."""
    uvw = K @ p_cam
    return uvw[:2] / uvw[2]


def clip_poly_near(verts, z_near=Z_NEAR):
    """Sutherland-Hodgman clip of a camera-space polygon against z >= z_near."""
    out = []
    n = len(verts)
    for i in range(n):
        A = verts[i]
        B = verts[(i + 1) % n]
        Ain = A[2] >= z_near
        Bin = B[2] >= z_near
        if Ain:
            out.append(A)
        if Ain != Bin:
            t = (z_near - A[2]) / (B[2] - A[2])
            out.append(A + t * (B - A))
    return out


def clip_seg_near(A, B, z_near=Z_NEAR):
    """Clip a camera-space segment against z >= z_near. Returns (A',B') or None."""
    Ain = A[2] >= z_near
    Bin = B[2] >= z_near
    if Ain and Bin:
        return A, B
    if not Ain and not Bin:
        return None
    t = (z_near - A[2]) / (B[2] - A[2])
    P = A + t * (B - A)
    return (P, B) if Bin else (A, P)


# --------------------------------------------------------------------------- #
#  Renderers
# --------------------------------------------------------------------------- #
def draw_cad_polygon_bev(canvas, bins, color):
    """Filled predicted CAD polygon on the BEV canvas (== visualize_pred geometry)."""
    h, w = canvas.shape[:2]
    depth = bins.astype(np.float64) * R_RES_M
    x_real = depth * np.cos(_PHI)
    y_real = depth * np.sin(_PHI)
    x_pix = (x_real / BEV_RES + BEV_CENTER).astype(int)
    y_pix = (h - 1 - (y_real / BEV_RES + BEV_CENTER)).astype(int)
    pts = np.stack([x_pix, y_pix], 1).astype(np.int32)
    return cv2.fillPoly(canvas, [pts], color=color)


def render_bev(canvas, pred_bins, gt_bins, viz):
    out = canvas.copy()
    out = draw_cad_polygon_bev(out, pred_bins, viz['bev_pred_color'])
    if viz['bev_draw_gt'] and gt_bins is not None:
        depth = gt_bins.astype(np.float64) * R_RES_M
        h, w = out.shape[:2]
        x_pix = ((depth * np.cos(_PHI)) / BEV_RES + BEV_CENTER).astype(int)
        y_pix = (h - 1 - ((depth * np.sin(_PHI)) / BEV_RES + BEV_CENTER)).astype(int)
        pts = np.stack([x_pix, y_pix], 1).astype(np.int32)
        cv2.polylines(out, [pts], True, viz['bev_gt_color'], 2)
    return out


def overlay_region(img, xyz, center_xyz, T_cam_from_cad, K, fill_color, fill_alpha,
                   contour_color, contour_alpha, contour_thick, draw_fill, draw_contour):
    """Project a traversable region (384 boundary pts + center) into one camera image
    and overlay a translucent fill (triangle fan from center) and/or boundary contour.

    All geometry is clipped against the camera near plane (z >= Z_NEAR), so cameras
    whose apex/boundary fall behind the lens are handled correctly (fixes the
    'only CAM_BACK gets filled' bug)."""
    B = to_cam(xyz, T_cam_from_cad)                          # (384,3) camera frame
    C = to_cam(center_xyz[None, :], T_cam_from_cad)[0]       # (3,) center in camera frame

    if draw_fill:
        overlay = img.copy()
        drew = False
        for k in range(N_RAYS):
            k2 = (k + 1) % N_RAYS
            poly = clip_poly_near([C, B[k], B[k2]])          # near-plane clip
            if len(poly) < 3:
                continue
            pix = np.array([proj_K(v, K) for v in poly], dtype=np.int32)
            cv2.fillConvexPoly(overlay, pix, fill_color)
            drew = True
        if drew:
            img = cv2.addWeighted(overlay, fill_alpha, img, 1 - fill_alpha, 0)

    if draw_contour:
        overlay = img.copy()
        drew = False
        for k in range(N_RAYS):
            k2 = (k + 1) % N_RAYS
            seg = clip_seg_near(B[k], B[k2])
            if seg is None:
                continue
            p1 = tuple(np.round(proj_K(seg[0], K)).astype(int))
            p2 = tuple(np.round(proj_K(seg[1], K)).astype(int))
            cv2.line(overlay, p1, p2, contour_color, contour_thick, cv2.LINE_AA)
            drew = True
        if drew:
            img = cv2.addWeighted(overlay, contour_alpha, img, 1 - contour_alpha, 0)
    return img


def render_pv(nusc, sample, pred_xyz, gt_xyz, plane, viz):
    """Build the 2x3 montage of 6 cameras with the projected traversable overlay."""
    T_world_from_cad, _, _ = cad_reference_from_lidar(
        nusc, nusc.get('sample_data', sample['data']['LIDAR_TOP']))
    center = np.array([0.0, 0.0, plane[2]])             # z at (0,0) = c

    panels = {}
    for row in CAM_LAYOUT:
        for cam in row:
            cam_sd = nusc.get('sample_data', sample['data'][cam])
            T_cam_from_cad, K, img_path, (W, H) = cam_projector(nusc, cam_sd, T_world_from_cad)
            img = cv2.imread(img_path)
            if img is None:
                img = np.zeros((H, W, 3), np.uint8)
            # predicted region
            img = overlay_region(
                img, pred_xyz, center, T_cam_from_cad, K,
                viz['pv_fill_color'], viz['pv_fill_alpha'],
                viz['pv_contour_color'], viz['pv_contour_alpha'], viz['pv_contour_thick'],
                viz['pv_draw_fill'], viz['pv_draw_contour'])
            # optional GT region
            if viz['pv_draw_gt'] and gt_xyz is not None:
                img = overlay_region(
                    img, gt_xyz, center, T_cam_from_cad, K,
                    viz['pv_gt_fill_color'], viz['pv_fill_alpha'],
                    viz['pv_gt_contour_color'], viz['pv_contour_alpha'], viz['pv_contour_thick'],
                    viz['pv_draw_fill'], viz['pv_draw_contour'])
            cv2.putText(img, cam, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
            panels[cam] = img

    # assemble montage
    rows_img = []
    for row in CAM_LAYOUT:
        cells = []
        for cam in row:
            p = panels[cam]
            h = int(p.shape[0] * PANEL_W / p.shape[1])
            cells.append(cv2.resize(p, (PANEL_W, h)))
        hmax = max(c.shape[0] for c in cells)
        cells = [cv2.copyMakeBorder(c, 0, hmax - c.shape[0], 0, 0, cv2.BORDER_CONSTANT) for c in cells]
        rows_img.append(np.hstack(cells))
    return np.vstack(rows_img)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=10, help='process first N val samples (0=all)')
    ap.add_argument('--fill_alpha', type=float, default=None, help='override pv fill alpha')
    ap.add_argument('--contour_alpha', type=float, default=None, help='override pv contour alpha')
    ap.add_argument('--out', default='val_results', help='output root')
    args = ap.parse_args()

    viz = dict(CFG_VIZ)
    if args.fill_alpha is not None:
        viz['pv_fill_alpha'] = args.fill_alpha
    if args.contour_alpha is not None:
        viz['pv_contour_alpha'] = args.contour_alpha

    cfg = _C.clone()
    nusc = NuScenes(version='v1.0-trainval', dataroot=cfg.DATASET.DATAROOT, verbose=False)
    drive_idx = nusc.lidarseg_name2idx_mapping[DRIVE_NAME]
    canvas_dir = os.path.join(cfg.DATASET.LABEL, 'canvas')

    val_dataset = nuScenesCADVis(nusc=nusc, is_train=False, cfg=cfg)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=cfg.N_WORKERS, pin_memory=True, drop_last=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PolarVCAD(cfg).to(device)
    ckpt_path = 'checkpoints/polarvcad_effb4_224x480.pth'
    model.load_state_dict(torch.load(ckpt_path))
    model.eval()
    print(f'Model loaded: {ckpt_path}')

    bev_dir = os.path.join(args.out, 'bev_render')
    pv_dir = os.path.join(args.out, 'pv_projection')
    os.makedirs(bev_dir, exist_ok=True)
    os.makedirs(pv_dir, exist_ok=True)

    n_done = 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='visualize'):
            if args.limit and n_done >= args.limit:
                break
            image = batch['image'].to(device)
            intrinsics = batch['intrinsics'].to(device)
            extrinsics = batch['extrinsics'].to(device)
            lidar2imgs = batch['lidar2imgs'].to(device)
            pred, _ = model(image, intrinsics, extrinsics, lidar2imgs)   # [1,128,384]
            pred_bins = torch.argmax(pred, dim=1).cpu().numpy()[0]       # [384]
            gt_bins = batch['cad_label'].cpu().numpy()[0]                # [384]
            canvas = batch['canvas'].cpu().numpy()[0].astype(np.uint8)   # [200,200,3] BGR
            name = batch['names'][0]
            if isinstance(name, (list, tuple)):
                name = name[0]

            # ---- BEV ----
            bev = render_bev(canvas, pred_bins, gt_bins, viz)
            cv2.imwrite(os.path.join(bev_dir, f'{name}.png'), bev)

            # ---- PV ----
            sample = nusc.get('sample', name)
            lidar_sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            T_world_from_cad, _, _ = cad_reference_from_lidar(nusc, lidar_sd)
            plane = fit_ground_plane(nusc, lidar_sd, drive_idx, T_world_from_cad)
            pred_xyz = cad_bins_to_xyz(pred_bins, plane)
            gt_xyz = cad_bins_to_xyz(gt_bins, plane) if viz['pv_draw_gt'] else None
            pv = render_pv(nusc, sample, pred_xyz, gt_xyz, plane, viz)
            cv2.imwrite(os.path.join(pv_dir, f'{name}.png'), pv)

            n_done += 1

    print(f'Done {n_done} samples.\n  BEV -> {bev_dir}\n  PV  -> {pv_dir}')


if __name__ == '__main__':
    main()
