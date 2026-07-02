import torch
import numpy as np
import torch.nn as nn
from .encoder import Encoder
from .decoder import CADUnet
from .img2bev import Camera2BEV
from .network import pack_sequence_dim, unpack_sequence_dim, set_bn_momentum


class PolarVCAD(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # 1. One of the most important thing in initial step of PolarVCAD is building the 
        # polar bev query directly, instead of steping from Cartesian system.
        # We temporally keep the code style just the same as PolarBEV's .
        real_range = self.cfg.CAD.REAL_RANGE # list [0, -3.141592653589793, -10, 20, 3.141592653589793, 10]
        grid_size = self.cfg.CAD.GRID_SIZE # list [128, 384, 1] # r, phi, z
        
        polar_grid = grid_size[:2] # [128, 384] in (rho, phi)
        polar_r = real_range[3] - real_range[0] # 20
        polar_r_resolution = polar_r / grid_size[0] # 20/128
        intervals = [(polar_r + polar_r_resolution) / polar_grid[0]] # !!! notice !!!
        intervals.append(2*np.pi / polar_grid[1]) # 2pi / 384

        self.polar_r = torch.tensor(polar_r)
        self.polar_r_resolution = torch.tensor(polar_r_resolution)
        self.polar_grid = polar_grid
        self.intervals = intervals

        rho = torch.linspace(0., 1., int(polar_grid[0] + 1))
        phi = torch.linspace(0., 1., int(polar_grid[1] + 1))
        phi, rho = torch.meshgrid(phi[..., :-1], rho[..., :-1]) # (384, 128)

        zz = torch.ones([int(polar_grid[1]), int(polar_grid[0])]) * 0.55
        pc_range = [polar_r + polar_r_resolution, 2*np.pi, self.cfg.CAD.REAL_RANGE[2], self.cfg.CAD.REAL_RANGE[-1]]

        self.encoder_downsample = self.cfg.MODEL.ENCODER.DOWNSAMPLE
        self.encoder_out_channels = self.cfg.MODEL.ENCODER.OUT_CHANNELS
        self.hq_channels = self.encoder_out_channels # 64
        self.hq_number = int(polar_grid[0] * polar_grid[1]) # 128 * 384

        # PolarVCAD consists of 3 MAIN components.
        # 1. Encoder
        self.encoder = Encoder(cfg = self.cfg.MODEL.ENCODER)
        self.receptive_field = self.cfg.TIME_RECEPTIVE_FIELD

        # 2. Height-based PV-to-BEV Transformation
        self.img2bev = Camera2BEV(int(polar_grid[1]), int(polar_grid[0]), 
                                  self.hq_number, self.hq_channels, n_layers=3, n_cameras=6, 
                                  n_levels=1, rho=rho, phi=phi, zz=zz, intervals=intervals, 
                                  pc_range=pc_range, img_size=(self.cfg.IMAGE.FINAL_DIM[1], 
                                  self.cfg.IMAGE.FINAL_DIM[0]), n_classes=len(self.cfg.SEMANTIC_SEG.WEIGHTS))


        # 3. Decoder (CAD Task Head)
        self.spatial_feature_extractor = CADUnet(in_channel=self.hq_channels, use_dropblock= True)

        set_bn_momentum(self, self.cfg.MODEL.BN_MOMENTUM)

    
    def forward(self, image, intrinsics, extrinsics, lidar2imgs):
        # What is the data streaming in PolarVCAD ?
        # 1. Image encoded
        image = image[:, :self.receptive_field].contiguous()
        intrinsics = intrinsics[:, :self.receptive_field].contiguous()
        extrinsics = extrinsics[:, :self.receptive_field].contiguous()
        lidar2imgs = lidar2imgs[:, :self.receptive_field].contiguous()

        # 2. Iterative PV->BEV feature query.
        #   # 2.1 iterative loop: cross_attention
        #   # 2.2 iterative loop: ring_convs

        # original PolarBEV acquires polar_x shape is : [4, 64, 384, 128]
        # For CAD task head, we need polar_x shape is : [4, 64, 128, 384]
        polar_x, height_pred = self.calculate_birds_eye_view_features(image, intrinsics, extrinsics, lidar2imgs)

        # 3. Polar BEV features decoded
        pred = self.spatial_feature_extractor(polar_x)
        
        return pred, height_pred


    def encoder_forward(self, x):
        b, n, c, h, w = x.shape

        x = x.view(b * n, c, h, w)
        x = self.encoder(x)
        x = x.view(b, n, *x.shape[1:])
        # [batch, n_cameras, height, weight, channels]
        x = x.permute(0, 1, 3, 4, 2)

        return x


    def calculate_birds_eye_view_features(self, x, intrinsics, extrinsics, lidar2imgs):
        b, s, n, c, h, w = x.shape
        x = pack_sequence_dim(x)
        intrinsics = pack_sequence_dim(intrinsics)
        extrinsics = pack_sequence_dim(extrinsics)
        lidar2imgs = pack_sequence_dim(lidar2imgs)

        x = self.encoder_forward(x)

        x, zz = self.img2bev(x, lidar2imgs) # zz shape [B, R*Phi, 1]

        x = x.permute(1, 2, 0).view(b * s, -1, int(self.polar_grid[1]), int(self.polar_grid[0]))
        zz = zz.permute(0, 2, 1).view(b * s, -1, int(self.polar_grid[1]), int(self.polar_grid[0]))
        
        x = x.permute(0,1,3,2)
        zz = zz.permute(0,1,3,2) # [0-1]

        return x, zz
