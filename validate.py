import os
import cv2
import json
import torch
import numpy as np
import torch.utils
import torch.utils.data
import torch.nn.functional as F

from math import exp
from tqdm import tqdm
from utils.config import _C
from models.polarcad import PolarVCAD # type: ignore
from nuscenes.nuscenes import NuScenes
from dataset.data import nuScenesCADVis


def criterion(pred, label):
    pred = pred.cpu().detach().numpy()
    label = label.cpu().numpy()
    # classification mode.
    pred = np.argmax(pred, 1)
    r_resolution = 20/128
    batch_mae = np.abs(pred - label).mean() # MAE in classification mode !
    batch_mae_dis = batch_mae * r_resolution
    batch_accuracy = (np.abs(pred - label) * r_resolution < 0.5).mean()
    # print(f"batch mae (cls): {batch_mae}")
    # print(f"batch mae (dis): {batch_mae_dis}")
    # print(f"batch accuracy: {batch_accuracy}")
    # return mae cls of current batch, mae distance of current batch, and accuracy of current batch
    return batch_mae, batch_mae_dis, batch_accuracy


def draw_cad_polygon(cad_scan, canvas, color_=(255, 180, 154)): # (241, 105, 128) CAD predition default purple
    real_range = np.asarray([0, -3.141592653589793, -2, 20, 3.141592653589793, 0.5])
    grid_size = np.asarray([128, 384, 1])
    unit_size = (real_range[3:] - real_range[:3]) / grid_size
    h, w, c = canvas.shape
    resolution = 40 / 200
    center = [w/2-0.5, h/2-0.5]
    phi_start = real_range[1] + unit_size[1] / 2
    phi_real = phi_start + unit_size[1] * np.arange(0, grid_size[1])
    x_real = cad_scan * unit_size[0] * np.cos(phi_real)
    y_real = cad_scan * unit_size[0] * np.sin(phi_real)
    x_pix = (x_real / resolution + center[0]).astype(int)
    y_pix = (h - 1 - (y_real / resolution + center[1])).astype(int)
    points = np.stack([x_pix, y_pix], 0).T
    points = points.astype(np.int32)
    res = cv2.fillPoly(canvas, [points], color=color_)

    return res


def iter_visualization(labels: torch.Tensor, preds: torch.Tensor, canvas: torch.Tensor, names: list, val_dict: dict):
    """
    Input:
        labels: [4, 384]
        preds:  [4, 128, 384]
        canvas: [4, 200, 200, 3]
        names:  List of sample file names. ['sample_rec1', 'sample_rec2', ...]
        val_dict: A Dictionary for storing all validation samples' MAE, (key, value) = ("rec1", MAE1)
    """
    
    assert len(names) == labels.shape[0] == preds.shape[0] == canvas.shape[0], f"Warning: Batch Size mismatching !"
    
    for idx, name in enumerate(names):
        cur_label = labels[idx].detach().cpu().numpy()
        cur_pred = preds[idx].detach().cpu().numpy()
        cur_canvas = canvas[idx].detach().cpu().numpy().astype(np.uint8)

        cur_gt_canvas = cur_canvas.copy()
        cur_pred_canvas = cur_canvas.copy()

        # filter CAD prediction.
        cur_pred = np.argmax(cur_pred, 0)
        # print(f"current label | pred | canvas shape: {cur_label.shape} | {cur_pred.shape} | {cur_canvas.shape}")

        cur_mae_dis = np.abs(cur_label - cur_pred).mean() * (40 / 200) # don't forget to time resolution in r-axis !
        # print(f"current sample MAE (m): {cur_mae_dis}")

        gt_cad_vis = draw_cad_polygon(cur_label, cur_gt_canvas) # light blue
        pred_cad_vis = draw_cad_polygon(cur_pred, cur_pred_canvas, color_= (240, 105, 131)) # light purple, bak: (241, 105, 128)
        
        # Records !
        val_dict[name] = cur_mae_dis
        sep_width = 2
        separator = np.full((200, sep_width, 3), 0, dtype=np.uint8)
        merged = np.hstack([gt_cad_vis, separator, pred_cad_vis])
        cv2.imwrite(f'val_results/merge/{name}.png', merged)
        

if __name__ == '__main__':
    cfg = _C.clone()
    task_name = 'PolarVCAD'
    # 1. Prepare the dataset / dataloader for training / validating
    nusc = NuScenes(version='v1.0-trainval', dataroot=cfg.DATASET.DATAROOT, verbose=False)
    
    val_dataset = nuScenesCADVis(nusc=nusc, is_train= False, cfg = cfg)

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=4, shuffle= False,
                                             num_workers=cfg.N_WORKERS, pin_memory= True, drop_last= False) # cfg.BATCHSIZE
    # 2. Prepare the PolarCAD model.
    device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
    model = PolarVCAD(cfg).to(device)

    ckpt_path = 'checkpoints/polarvcad_effb4_224x480.pth'
    ckpt_file = torch.load(ckpt_path)
    # model.load_state_dict(ckpt_file['model']) # for best or latest checkpoint file.
    model.load_state_dict(ckpt_file)
    model.eval()
    print(f"Polar VCAD Model has been prepared, weight file has been loaded !")

    mae_cls_epoch = 0
    mae_dis_epoch = 0
    accuracy_epoch = 0
    num_batches = 0

    # Validation results directory
    val_res_path = "val_results"
    if not os.path.exists(val_res_path):
        os.makedirs(val_res_path)

    if not os.path.exists(os.path.join(val_res_path, 'merge')):
        os.makedirs(os.path.join(val_res_path, 'merge'))
    
    if not os.path.exists(os.path.join(val_res_path, 'gt')):
        os.makedirs(os.path.join(val_res_path, 'gt'))

    if not os.path.exists(os.path.join(val_res_path, 'pred')):
        os.makedirs(os.path.join(val_res_path, 'pred'))
       
    val_dict = dict()
    with torch.no_grad():
        for batch_data in tqdm(val_loader):
            image = batch_data['image'].to(device)
            intrinsics = batch_data['intrinsics'].to(device)
            extrinsics = batch_data['extrinsics'].to(device)
            lidar2imgs = batch_data['lidar2imgs'].to(device)

            sample_names = batch_data['names']
            # print(f"sample_names length: {len(sample_names)}, item: {sample_names}")
            # predictions.
            pred, _ = model(image, intrinsics, extrinsics, lidar2imgs)
            # print(pred.shape)

            # cad bales
            cad_labels = batch_data['cad_label'].to(device) # (4, 384)
            # print(cad_labels.shape)

            # canvas
            canvas = batch_data['canvas']
            # print(canvas.shape)

            b_mae_cls, b_mae_dis, b_accuracy = criterion(pred, cad_labels)
            # print(f"current batch MAE cls: {b_mae_cls} | MAE (m): {b_mae_dis} | Acc: {b_accuracy}")
            mae_cls_epoch += b_mae_cls
            mae_dis_epoch += b_mae_dis
            accuracy_epoch += b_accuracy
            
            num_batches += 1
            
            # res = visualization(cad_labels, pred, canvas)
            # iter_visualization(labels=cad_labels, preds= pred, canvas= canvas, names= sample_names, val_dict=val_dict)

    # with open(os.path.join(val_res_path, f'{task_name}.json'), 'w', encoding='utf-8') as f:
    #     json.dump(val_dict, f, ensure_ascii=False, indent=4)

    print(f"Total Validation Finished: {task_name}")            
    print(f"Validation MAE cls: {mae_cls_epoch / num_batches}")
    print(f"Validation MAE (m): {mae_dis_epoch / num_batches}")
    print(f"Validation Acc (%): {accuracy_epoch / num_batches}")