import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class RingConv(nn.Module):
    def __init__(self, rho_dims, phi_dims, in_channels, out_channels):
        super().__init__()
        self.phi_dims = phi_dims
        self.rho_dims = rho_dims
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=(0, 1)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=(0, 1)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        L, bs, c = x.shape
        x = x.permute(1, 2, 0).reshape(bs, c, self.phi_dims, self.rho_dims)
        x = F.pad(x, (0, 0, 1, 1), mode='circular')
        x = self.conv1(x)
        x = F.pad(x, (0, 0, 1, 1), mode='circular')
        x = self.conv2(x)
        x = x.view(bs, c, -1).permute(2, 0, 1)
        
        return x


class Camera2BEV(nn.Module):
    def __init__(self, 
                 phi_dims, # 384
                 rho_dims, # 128
                 query_number, # 49152
                 embed_dims,  # 64
                 n_layers,  # 3
                 n_cameras, # 6
                 n_levels,  # 1
                 rho, # (384, 128)
                 phi, # (384, 128)
                 zz,  # (384, 128)
                 intervals, # (rmax/100, 2pi/400)
                 pc_range,  # [r_rmax, 2pi, -20, 20]
                 img_size,  # [224, 480]
                 n_classes): # class weights
        super().__init__()
        self.n_levels = n_levels
        self.n_layers = n_layers
        self.img_size = img_size
        self.pc_range = pc_range
        self.rho = rho
        self.phi = phi
        self.zz = zz
        self.embed_dims = embed_dims
        self.intervals = intervals
        self.query_number = query_number
        
        self.phi_query = nn.Embedding(phi_dims, embed_dims * 2) # (384, 128)
        self.rho_query = nn.Embedding(rho_dims, embed_dims * 2) # (128, 128)
        self.reference_points = nn.Linear(embed_dims, 1) # linear transformation 400 -> 1
                
        self.reg_branchs = nn.ModuleList()
        self.iter_refines = nn.ModuleList()
        self.ring_convs = nn.ModuleList()
        self.seg_heads = nn.ModuleList()
        self.instance_center_heads = nn.ModuleList()
        self.instance_offset_heads = nn.ModuleList()
        for i in range(n_layers):
            # self.iter_refines.append(CrossAttention(embed_dims, n_cameras, n_levels, dropout=0.0))
            self.iter_refines.append(
                DeformableCrossAttention(embed_dims, n_cameras, n_levels, dropout=0.0, num_points=4)
            )
            self.ring_convs.append(RingConv(rho_dims, phi_dims, embed_dims, embed_dims))
            self.reg_branchs.append(nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(),
                nn.Linear(embed_dims, 1)
            ))
            
    def forward(self, x, lidar2imgs):
        bs, n_cameras, h, w, c = x.shape
        x = x.permute(0, 1, 4, 2, 3)
        # QxNxC
        query_embeds = (self.phi_query.weight.unsqueeze(1) + self.rho_query.weight.unsqueeze(0)).flatten(0, 1) # (49152, 128)
        # query_embeds.unsqueeze(1).repeat(1, bs, 1) => (49152, 2, 128)
        query_embed, output = torch.split(query_embeds.unsqueeze(1).repeat(1, bs, 1), self.embed_dims, dim=-1)
        # query_embed shape : (49152, bs, 64)
        # output shape      : (49152, bs, 64)
        
        reference_points = self.reference_points(query_embed) # (49152, bs, 1)

        zz = self.zz.to(x)
        zz = zz.unsqueeze(0).repeat(bs, 1, 1).view(bs, -1, 1)
        zz = (inverse_sigmoid(zz) + reference_points.permute(1, 0, 2)).sigmoid()

        rho = self.rho.to(x)
        phi = self.phi.to(x)
        
        for i in range(self.n_layers):
            # mask: [bs, c, n_q, n_c, 1]
            # output, mask = self.iter_refines[i](output, query_embed, rho, phi, zz, x, lidar2imgs, self.intervals, self.pc_range, self.img_size)
            output = self.iter_refines[i](output, query_embed, rho, phi, zz, x, lidar2imgs, self.intervals, self.pc_range, self.img_size)

            output = self.ring_convs[i](output)
            
            tmp = self.reg_branchs[i](output.permute(1, 0, 2))
            zz = (inverse_sigmoid(zz) + tmp).sigmoid()
        # Notice: all you need here is the output & reg !!!
        # output: polar BEV feature
        # reg: height prediction for BEV space, related to PV-BEV transformation !
        # print(f"zz shape : {zz.shape}, max : {zz.max(dim=1)}, min : {zz.min(dim=1)}")
        return output, zz
    

class CrossAttention(nn.Module):
    def __init__(self, hidden_dims, n_cameras, n_levels, dropout, n_points=4):
        super().__init__()
        self.hidden_dims = hidden_dims # 64
        self.n_cameras = n_cameras # 6
        self.n_levels = n_levels # 1
        self.num_points = n_points # 4
        self.dropout = nn.Dropout(p=dropout)
        
        assert n_levels == 1
        
        self.attention_weights = nn.Linear(hidden_dims, n_cameras * n_points)
        self.output_poj = nn.Linear(hidden_dims, hidden_dims)
        
    def forward(self, 
                query, # (49152, bs, 64)
                query_pos,  # (49152, bs, 64)
                rho, # (384, 128)
                phi, # (384, 128)
                zz_cord, # (384, 128)
                img_feats, # (bs, 6, 64, 28, 60)
                lidar2imgs, # (bs, 6, 4, 4)
                intervals, # (rmax/128, 2pi/384)
                pc_range, # [r_rmax, 2pi, -20, 20]
                img_size # [224, 480]
                ):
        inp_residual = query
        query = query + query_pos
        
        query = query.permute(1, 0, 2) # (bs, 49152, 64)
        bs, num_query, _ = query.size()
        
        # attention_weights shape: [B, 1, 49152, 6, 4]
        attention_weights = self.attention_weights(query).view(bs, 1, num_query, self.n_cameras, self.num_points)
                
        # output shape: [bs, 64, 49152, 6, 1], mask shape: [bs, 1, 49152, 6, 1]
        output, mask = feature_sampling(img_feats, rho, phi, zz_cord, intervals, pc_range, lidar2imgs, img_size)
        
        output = torch.nan_to_num(output) # [bs, 64, 49152, 6, 1]
        mask = torch.nan_to_num(mask)     # [bs, 1, 49152, 6, 1]

        attention_weights = attention_weights.sigmoid() * mask # [B, 1, 49152, 6, 4]

        output = output * attention_weights # output shape: [B, 64, 49152, 6, 4]

        output = output.sum(-1).sum(-1)
        output = output.permute(2, 0, 1)

        output = self.output_poj(output)
        
        return self.dropout(output) + inp_residual, mask
    

class DeformableCrossAttention(nn.Module):
    def __init__(self, hidden_dims, n_cameras, n_levels=1, dropout=0.0, num_points=4):
        super().__init__()
        assert n_levels == 1, "current limiting level=1 !"
        
        self.hidden_dims = hidden_dims
        self.n_cameras = n_cameras
        self.num_points = num_points
        self.n_levels = n_levels

        # Calculate offsets
        self.offset_head = nn.Linear(hidden_dims, n_cameras * num_points * 2)

        # Sampling Weights
        self.weight_head = nn.Linear(hidden_dims, n_cameras * num_points)

        # Projection
        self.output_proj = nn.Linear(hidden_dims, hidden_dims)

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # offset
        nn.init.xavier_uniform_(self.offset_head.weight, gain=0.01)
        nn.init.constant_(self.offset_head.bias, 0.0)
    
    def forward(self, 
                query, # (49152, bs, 64)
                query_pos,  # (49152, bs, 64)
                rho, # (384, 128)
                phi, # (384, 128)
                zz_cord, # (384, 128)
                img_feats, # (bs, 6, 64, 28, 60)
                lidar2imgs, # (bs, 6, 4, 4)
                intervals, # (rmax/128, 2pi/384)
                pc_range, # [r_rmax, 2pi, -20, 20]
                img_size # [224, 480]
                ):
        residual = query
        query = query + query_pos

        query = query.permute(1, 0, 2) # (bs, num_query, hidden_dims)
        bs, num_query, _ = query.shape

        # 1. Predict offset and attention_weights
        offset = self.offset_head(query)        
        offset = offset.view(bs, num_query, self.n_cameras, self.num_points, 2)
        # offset = torch.zeros(bs, num_query, self.n_cameras, self.num_points, 2, device= query.device) # disable offset

        attn_weight = self.weight_head(query)
        attn_weight = attn_weight.view(bs, num_query, self.n_cameras, self.num_points)
        attn_weight = F.softmax(attn_weight, dim= -1)

        # 2. Multi-point Sampling
        sampled_feat, mask = feature_sampling_dca(
            img_feats, rho, phi, zz_cord, 
            offset, intervals, pc_range, lidar2imgs, img_size
        )
        # sampled_feat: (bs, num_query, C, n_cams, num_points)
        # mask        : (bs, num_query, C, n_cams, num_points)

        # 3. Mask  & attention_weight
        sampled_feat = sampled_feat * mask.float()
        sampled_feat = sampled_feat * attn_weight.unsqueeze(2)

        # 4. Cross sampled points, cross cameras
        output = sampled_feat.sum(-1).sum(-1)

        # 5. Projecting
        output = self.output_proj(output) # (bs, num_query, hidden_dims)
        output = output.permute(1, 0, 2)  # (num_query, bs, hidden_dims)

        if self.dropout is not None:
            output = self.dropout(output)

        output = output + residual

        return output


def feature_sampling(
        img_feats, # img mid features: (bs, 6, 64, 28, 60)
        rho,       # (384, 128)
        phi,       # (384, 128)
        zz_cord,   # (bs, 49152, 1)
        intervals, # (rmax/128, 2pi/384)
        pc_range,  # [r_rmax, 2pi, -20, 20]
        lidar2imgs,# (bs, 6, 4, 4)
        img_size   # [224, 480]
        ):
    bs, _, _ = zz_cord.shape

    rho = rho.unsqueeze(0).repeat(bs, 1, 1).view(bs, -1, 1) # (bs, 40000, 1)
    phi = phi.unsqueeze(0).repeat(bs, 1, 1).view(bs, -1, 1) # (bs, 40000, 1)
    rho = rho * pc_range[0] + intervals[0] / 2
    phi = phi * pc_range[1] - np.pi + intervals[1] / 2
    xx_cord = rho * torch.cos(phi)
    yy_cord = rho * torch.sin(phi)

    zz_cord = zz_cord * (pc_range[3] - pc_range[2]) + pc_range[2]
    xyz_cord = torch.cat([xx_cord, yy_cord, zz_cord], dim=-1) # (bs, 49152, 3)
    xyz_cord = torch.cat((xyz_cord, torch.ones_like(xyz_cord[..., :1])), -1) # (bs, 49152, 4)
    bs, num_query = xyz_cord.size()[:2] # bs=2, num_query=49152
    n_camera = lidar2imgs.size(1) # 6

    # xyz_cord shape is: [2, 6, 49152, 4, 1]
    xyz_cord = xyz_cord.view(bs, 1, num_query, 4).repeat(1, n_camera, 1, 1).unsqueeze(-1)
    # lidar2imgs shape: [2, 6, 40000, 4, 4]
    lidar2imgs = lidar2imgs.view(bs, n_camera, 1, 4, 4).repeat(1, 1, num_query, 1, 1)
    # xyz_cord_cam shape: [bs, 6, 40000, 4]
    xyz_cord_cam = torch.matmul(lidar2imgs, xyz_cord).squeeze(-1)
    eps = 1e-5
    mask = (xyz_cord_cam[..., 2:3] > eps) # Z (depth) > 0 ?
    # Perspective transformation, acquires image pixel position u, v
    xyz_cord_cam = xyz_cord_cam[..., 0:2] / torch.maximum(xyz_cord_cam[..., 2:3], torch.ones_like(xyz_cord_cam[..., 2:3]) * eps)
    # Normalization of as (u, v)
    xyz_cord_cam[..., 0] /= img_size[0]
    xyz_cord_cam[..., 1] /= img_size[1]
    # xyz_cord_cam shape: [bs, 6, 40000, 2]

    # Transform (u, v) into [-1, 1] for F.grid_sample()
    xyz_cord_cam = (xyz_cord_cam - 0.5) * 2 # [bs, 6, 40000, 2]
    # Filter out (u, v) that locates outside the image left/right, top/down boundary.
    mask = (mask & (xyz_cord_cam[..., 0:1] > -1.)
                 & (xyz_cord_cam[..., 0:1] < 1.)
                 & (xyz_cord_cam[..., 1:2] > -1.)
                 & (xyz_cord_cam[..., 1:2] < 1.))
    # mask shape: [bs, 6, 40000, 1]
    mask = mask.view(bs, n_camera, 1, num_query, 1).permute(0, 2, 3, 1, 4) # mask shape : [2, 1, 40000, 6, 1]
    mask = torch.nan_to_num(mask) # mask shape : [2, 1, 40000, 6, 1]

    bs, N, C, H, W = img_feats.shape
    img_feats = img_feats.view(bs*N, C, H, W) # img_feats shape: [12, 64, 28, 60]
    xyz_cord_cam = xyz_cord_cam.view(bs*N, num_query, 1, 2) # xyz_cord_cam shape: [12, 40000, 1, 2]
    sampled_feat = F.grid_sample(img_feats, xyz_cord_cam, align_corners= False) # sampled_feat shape : [12, 64, 40000, 1]
    sampled_feat = sampled_feat.view(bs, N, C, num_query, 1).permute(0, 2, 3, 1, 4) # [2, 64, 40000, 6, 1]
    
    # sampled_feat shape: [bs, C, num_query, NCams, 1], mask shape: [bs, 1, num_query, NCams, 1]
    

    return sampled_feat, mask


def feature_sampling_dca(
        img_feats, # img mid features: (bs, 6, 64, 28, 60)
        rho,       # (384, 128)
        phi,       # (384, 128)
        zz_cord,   # (bs, 49152, 1)
        offsets,   # (bs, num_query, n_cameras, num_points, 2)
        intervals, # (rmax/128, 2pi/384)
        pc_range,  # [r_rmax, 2pi, -10, 10]
        lidar2imgs,# (bs, 6, 4, 4)
        img_size   # [224, 480]
    ):
    bs, n_cameras, C, H, W = img_feats.shape
    num_query = zz_cord.shape[1]
    num_points = offsets.shape[3] # 4

    # 1. Enlarge rho, phi, zz to (bs, num_query, 1)
    rho = rho.unsqueeze(0).repeat(bs, 1, 1).view(bs, -1, 1)
    phi = phi.unsqueeze(0).repeat(bs, 1, 1).view(bs, -1, 1)
    zz_cord = zz_cord.view(bs, num_query, 1)

    # 2. Calculate real polar coordinates
    rho = rho * pc_range[0] + intervals[0] / 2
    phi = phi * pc_range[1] - np.pi + intervals[1] / 2

    # 3. Convert to Cartesian coordinates
    x = rho * torch.cos(phi)
    y = rho * torch.sin(phi)
    z = zz_cord * (pc_range[3]-pc_range[2]) + pc_range[2]

    xyz = torch.cat([x, y, z], dim= -1)
    xyz = torch.cat((xyz, torch.ones_like(xyz[..., :1])), dim= -1) # (bs, num_query, 4)

    # 4. Project to each camera
    xyz = xyz.view(bs, 1, num_query, 4, 1).repeat(1, n_cameras, 1, 1, 1) # # (bs, n_cams, num_query, 4, 1)
    lidar2imgs = lidar2imgs.view(bs, n_cameras, 1, 4, 4).repeat(1, 1, num_query, 1, 1)

    xyz_cam = torch.matmul(lidar2imgs, xyz).squeeze(-1) # (bs, n_cams, num_query, 4)

    eps = 1e-5
    depth_mask = (xyz_cam[..., 2:3] > eps) # depth > 0 [4, 6, 49152, 1]
    
    # Normalize to image pixel coordinates, not [-1, 1]
    uv_original = xyz_cam[..., :2] / torch.clamp(xyz_cam[..., 2:3], min=eps)
    uv_original[..., 0] /= img_size[0]
    uv_original[..., 1] /= img_size[1]

    # 5. Calculate deformable offset !
    offsets = offsets.permute(0, 2, 1, 3, 4) # (bs, n_cams, num_query, num_points, 2)
    
    # (bs, n_cams, num_query, 1, 2) -> (bs, n_cams, num_query, 4, 2)
    uv_original = uv_original.unsqueeze(3).repeat(1, 1, 1, num_points, 1)
    uv_deformed = uv_original + offsets

    # 6. Normalize to [-1, 1] for grid_sample
    uv_grid = (uv_deformed - 0.5) * 2 # (bs, n_cams, num_query, num_points, 2)
    
    # 7. Generate Mask : depth > 0 && uv in [-1, 1]
    bound_mask = (uv_grid >= -1) & (uv_grid <= 1) # (bs, n_cams, num_query, num_points, 2)
    bound_mask = bound_mask.all(-1)               # (bs, n_cams, num_query, num_points)

    depth_mask = depth_mask.squeeze(-1).unsqueeze(3).repeat(1, 1, 1, num_points) # (bs, n_cams, num_query, num_points)
    final_mask = depth_mask & bound_mask # (bs, n_cams, num_query, num_points)

    # 8. grid_sample Sampling
    uv_flat = uv_grid.view(bs*n_cameras, num_query, num_points, 2) # (bs*n_cams, num_query, 4, 2)
    img_feats_flat = img_feats.view(bs*n_cameras, C, H, W)

    sampled_feat = F.grid_sample(img_feats_flat, uv_flat, mode='bilinear', padding_mode='zeros', align_corners=False)
    # (bs*n_cams, C, num_query, num_points)

    sampled_feat = sampled_feat.view(bs, n_cameras, C, num_query, num_points)
    sampled_feat = sampled_feat.permute(0, 3, 2, 1, 4) # (bs, num_query, C, n_cams, num_points)
    # (bs, num_query, C, n_cams, num_points)

    final_mask = final_mask.permute(0, 2, 1, 3).unsqueeze(2)  # (bs, num_query, 1, n_cams, num_points)
    final_mask = final_mask.repeat(1, 1, C, 1, 1)  # (bs, num_query, C, n_cams, num_points)

    return sampled_feat, final_mask