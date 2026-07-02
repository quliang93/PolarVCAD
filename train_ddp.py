import os
import torch
import datetime
import numpy as np
import torch.distributed
import torch.utils
import torch.utils.data
import torch.nn.functional as F

from math import exp
from tqdm import tqdm
from utils.config import _C
from tensorboardX import SummaryWriter
from models.polarcad import PolarVCAD # type: ignore
from nuscenes.nuscenes import NuScenes
from dataset.data import nuScenesCAD

# DDP Training
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


class CEMSELoss(torch.nn.Module):
    def __init__(self, sigma: float = 0.04, miu: int = 250, alpha: int = 100): # default : miu: int = 250
        super(CEMSELoss, self).__init__()
        self.sigma = sigma
        self.miu = miu
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, epoch: int):
        weight = 1 / (1 + exp(-self.sigma * (epoch - self.miu)))

        input_sm = torch.softmax(pred, 1)  # (b, r, phi)
        label_oh = F.one_hot(target, pred.shape[1]).transpose(1, 2)  # (b, r, phi)

        # cross entropy loss
        input_nlog = -torch.log(input_sm)  # (b, r, phi)
        ce_loss = torch.mean(torch.sum(input_nlog * label_oh, dim=1))

        # mse loss
        sq_err = torch.pow(input_sm - label_oh, 2)  # (b, r, phi)
        sq_err_with_mask = sq_err * mask  # (b, r, phi)
        mse_loss = self.alpha * torch.sum(sq_err_with_mask) / pred.shape[1]

        return weight * ce_loss + mse_loss, weight, ce_loss, mse_loss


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


def worst_k(pred, label, ks):
    pred = pred.cpu().detach().numpy()
    label = label.cpu().numpy()
    # classification mode.
    batch_num, length, ori_num = pred.shape
    pred = np.argmax(pred, 1)
    diff = np.abs(pred - label)
    worst_list = []
    for k in ks:
        worst_list.append(np.sum(diff > k * length) / (batch_num * ori_num))

    return np.array(worst_list)


def train_epoch(model,
          train_loader,
          loss_func,
          optimizer,
          criterion_func,
          epoch,
          device,
          rank):
    # open model's train mode.
    model.train()
    num_batches = 0

    loss_epoch = 0
    mae_cls_epoch = 0
    mae_dis_epoch = 0
    accuracy_epoch = 0
    worst_k_list_epoch = np.array([0, 0, 0], dtype=float)
    ce_loss_sum_epoch = 0
    mse_loss_sum_epoch = 0
    
    height_loss_epoch = 0

    weight = 0

    for batch_data in tqdm(train_loader, disable= rank!=0):
        image = batch_data['image'].to(device)
        intrinsics = batch_data['intrinsics'].to(device)
        extrinsics = batch_data['extrinsics'].to(device)
        lidar2imgs = batch_data['lidar2imgs'].to(device)

        cad_labels = batch_data['cad_label'].to(device) # (4, 384)
        masks = batch_data['cad_mask'].to(device)       # (4, 128, 384)        

        height_mask = batch_data['height_mask'].to(device) # (B, R, Phi)
        height_gt = batch_data['height_gt'].to(device)     # (B, R, Phi)

        # CAD predictions !
        pred, height_pred = model(image, intrinsics, extrinsics, lidar2imgs) # height_pred: [4, 1, 128, 384]

        # calculate loss (classification mode & cfg.loss.ce_mse = True)
        loss, weight, ce_loss, mse_loss = loss_func(pred, cad_labels, masks, epoch)

        # calculate height loss
        height_loss = F.l1_loss(
            height_pred.squeeze(1) * height_mask,          # (B, R, Phi)
            height_gt * height_mask,                       # (B, R, Phi)
            reduction='sum'
        ) / (height_mask.sum() + 1e-6)

        loss += height_loss # we weight the height_loss as 1.0 to see whether it influce the whole training process.

        # Gradient Descend .
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_epoch += loss.item()
        ce_loss_sum_epoch += ce_loss
        mse_loss_sum_epoch += mse_loss
        height_loss_epoch += height_loss

        b_mae_cls, b_mae_dis, b_accuracy = criterion_func(pred, cad_labels)
        mae_cls_epoch += b_mae_cls
        mae_dis_epoch += b_mae_dis
        accuracy_epoch += b_accuracy  
        num_batches += 1

    return (
        loss_epoch / num_batches,
        mae_cls_epoch / num_batches, # mae cls of current epoch !
        mae_dis_epoch / num_batches, # mae distance of current epoch !
        accuracy_epoch / num_batches, # accuracy of current epoch !
        weight,
        ce_loss_sum_epoch / num_batches,
        mse_loss_sum_epoch / num_batches,
        height_loss_epoch / num_batches
    )


def validate_epoch(model,
          val_loader,
          loss_func,
          criterion_func,
          epoch,
          device,
          rank):
    # open model's train mode.
    model.eval()
    num_batches = 0
    loss_epoch = 0
    mae_cls_epoch = 0
    mae_dis_epoch = 0
    accuracy_epoch = 0

    ce_loss_sum_epoch = 0
    mse_loss_sum_epoch = 0
    height_loss_epoch = 0


    with torch.no_grad():
        for batch_data in tqdm(val_loader, disable= rank!=0):
            image = batch_data['image'].to(device)
            intrinsics = batch_data['intrinsics'].to(device)
            extrinsics = batch_data['extrinsics'].to(device)
            lidar2imgs = batch_data['lidar2imgs'].to(device)

            cad_labels = batch_data['cad_label'].to(device) # (4, 384)
            masks = batch_data['cad_mask'].to(device)       # (4, 128, 384)        

            height_mask = batch_data['height_mask'].to(device) # (B, R, Phi)
            height_gt = batch_data['height_gt'].to(device)     # (B, R, Phi)

            # CAD predictions !
            pred, height_pred = model(image, intrinsics, extrinsics, lidar2imgs)

            # calculate loss (classification mode & cfg.loss.ce_mse = True)
            loss, weight, ce_loss, mse_loss = loss_func(pred, cad_labels, masks, epoch)

            # calculate height loss
            height_loss = F.l1_loss(
                height_pred.squeeze(1) * height_mask,          # (B, R, Phi)
                height_gt * height_mask,                       # (B, R, Phi)
                reduction='sum'
            ) / (height_mask.sum() + 1e-6)

            loss += 0.5 * height_loss

            loss_epoch += loss.item()
            ce_loss_sum_epoch += ce_loss
            mse_loss_sum_epoch += mse_loss
            height_loss_epoch += height_loss

            b_mae_cls, b_mae_dis, b_accuracy = criterion_func(pred, cad_labels)
            mae_cls_epoch += b_mae_cls
            mae_dis_epoch += b_mae_dis
            accuracy_epoch += b_accuracy
            
            num_batches += 1
 
    return (
        loss_epoch / num_batches,
        mae_cls_epoch / num_batches, # mae cls of current epoch !
        mae_dis_epoch / num_batches, # mae distance of current epoch !
        accuracy_epoch / num_batches, # accuracy of current epoch !
        ce_loss_sum_epoch / num_batches,
        mse_loss_sum_epoch / num_batches,
        height_loss_epoch / num_batches
    )


if __name__ == '__main__':
    # Global Config
    cfg = _C.clone()

    # DDP Setup
    rank        = int(os.environ['RANK'])
    local_rank  = int(os.environ['LOCAL_RANK'])
    world_size  = int(os.environ['WORLD_SIZE'])
    print(f"RANK, LOCAL_RANK and WORLD_SIZE in environ: {rank}/{local_rank}/{world_size}")
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank,
                            timeout=datetime.timedelta(minutes=15))
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True

    if rank == 0:
        print(f"********** DDP Training Initializatio has been finished ! **********")
    
    # DDP Dataset & Dataloader
    nusc = NuScenes(version='v1.0-trainval', dataroot=cfg.DATASET.DATAROOT, verbose=False)
    train_dataset = nuScenesCAD(nusc=nusc, is_train= True, cfg = cfg)
    val_dataset = nuScenesCAD(nusc=nusc, is_train= False, cfg = cfg)

    train_sampler = DistributedSampler(train_dataset, shuffle= True, num_replicas= world_size, rank= rank)
    val_sampler = DistributedSampler(val_dataset, shuffle= False, num_replicas= world_size, rank= rank)

    train_loader = torch.utils.data.DataLoader(train_dataset, 
                                               batch_size=cfg.BATCHSIZE,
                                               sampler=train_sampler, 
                                               num_workers=cfg.N_WORKERS,
                                               pin_memory= True,
                                               drop_last= True)
    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=cfg.BATCHSIZE,
                                             sampler= val_sampler,
                                             num_workers=cfg.N_WORKERS,
                                             pin_memory= True,
                                             drop_last= False)    
    if rank == 0:
        print(f"********** DDP DataLoader Prepared ! **********")
    
    # DDP Model
    model = PolarVCAD(cfg=cfg).to(device)
    model = DDP(model, device_ids = [local_rank], find_unused_parameters= True)
    
    # DDP: Optimizer
    weight_decay=1e-7 # copy from LSS for vision-based backbone !
    base_lr = 1e-3
    
    # Deformable Attention Optimizer
    deform_params = []
    base_params = []
    for name, param in model.module.named_parameters():
        if 'iter_refines' in name:
            deform_params.append(param)
        else:
            base_params.append(param)
    optimizer = torch.optim.AdamW([
        {'params': base_params, 'lr': 2e-4, 'weight_decay': 1e-2},
        {'params': deform_params, 'lr': 1e-5}
    ])

    # Original optimizer.
    # optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    step_size = 100
    gamma = 0.8
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size= step_size, gamma= gamma) # parameters choosen from CADNet !

    # Loss function. Select from CADNet, in 'classification' mode.
    sigma = 0.04
    miu = 80 # when cross entropy loss start to play a key role
    alpha = 20
    loss_func = CEMSELoss(sigma=sigma, miu=miu, alpha=alpha) # classification mode loss.

    task_name = 'PolarVCAD'
    if rank == 0:
        summary_writer = SummaryWriter(f'runs/{task_name}')
        if not os.path.exists(os.path.join('checkpoints', task_name)):
            os.mkdir(os.path.join('checkpoints', task_name))    
    val_mae_min = 1000.

    # DDP Train-Loop
    for epoch in range(250):
        train_sampler.set_epoch(epoch)
        loss, mae, mae_dis, acc, weight, ce_loss, mse_loss, height_loss = train_epoch(
            model= model,
            train_loader= train_loader,
            loss_func= loss_func,
            optimizer= optimizer,
            criterion_func= criterion,
            epoch= epoch,
            device=device,
            rank=rank
        )
        
        metrics = torch.tensor([loss, mae, mae_dis, acc, weight, ce_loss, mse_loss, height_loss], dtype=torch.float32, device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        metrics /= world_size

        train_loss = metrics[0].item()
        train_mae = metrics[1].item()
        train_mae_dis = metrics[2].item()
        train_acc = metrics[3].item()
        train_weight = metrics[4].item()
        train_ce_loss = metrics[5].item()
        train_mse_loss = metrics[6].item()
        train_height_loss = metrics[7].item()
       

        # SummaryWriter
        if rank == 0:
            summary_writer.add_scalar('loss/train', train_loss, global_step=epoch)
            summary_writer.add_scalar('mae/train', train_mae, global_step=epoch)
            summary_writer.add_scalar('mae_dis/train', train_mae_dis, global_step=epoch)
            summary_writer.add_scalar('accuracy/train', train_acc, global_step=epoch)
            summary_writer.add_scalar('weight', train_weight, global_step=epoch)
            summary_writer.add_scalar('loss/train_ce', train_ce_loss, global_step=epoch)
            summary_writer.add_scalar('loss/train_mse', train_mse_loss, global_step=epoch)
            summary_writer.add_scalar('loss/train_height_loss', train_height_loss, global_step=epoch)
            
            print(f"Epoch: {epoch} | Train loss: {loss:.2f} | MAE: {mae:.2f} | MAE (m): {mae_dis:.2f} | Acc: {acc:.4f}")
        
        scheduler.step()

        if epoch % 10 == 0:
            # val_sampler.set_epoch(epoch)
            val_loss, val_mae, val_mae_dis, val_acc, val_ce, val_mse, val_height_loss = validate_epoch(
                model= model,
                val_loader= val_loader,
                loss_func= loss_func,
                criterion_func= criterion,
                epoch= epoch,
                device=device,
                rank=rank)
            
            val_metrics = torch.tensor([val_loss, val_mae, val_mae_dis, val_acc, val_height_loss], dtype=torch.float32, device=device)
            dist.all_reduce(val_metrics, op=dist.ReduceOp.SUM)
            val_metrics /= world_size

            val_loss = val_metrics[0].item()
            val_mae = val_metrics[1].item()
            val_mae_dis = val_metrics[2].item()
            val_acc = val_metrics[3].item()
            val_height_error = val_metrics[-1].item() * 20

            if rank == 0:
                summary_writer.add_scalar('val/loss', val_loss, epoch)
                summary_writer.add_scalar('val/mae', val_mae, epoch)
                summary_writer.add_scalar('val/mae_dis', val_mae_dis, epoch)
                summary_writer.add_scalar('val/acc', val_acc, epoch)
                summary_writer.add_scalar('val/height_error(m)', val_height_error, epoch)

                print(f"VAL Epoch: {epoch} | loss: {val_loss:.2f} | MAE: {val_mae:.2f} | MAE(m): {val_mae_dis:.2f} | Acc: {val_acc:.4f}")

                if val_mae < val_mae_min:
                    val_mae_min = val_mae
                    torch.save(
                        model.module.state_dict(),
                        f"checkpoints/{task_name}/polarvcad_{epoch}.pth")

    dist.destroy_process_group()