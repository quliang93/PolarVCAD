import os
import cv2
import time
import torch
import struct
import torchvision
import numpy as np

from PIL import Image
from math import exp
from collections import defaultdict
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from fvcore.common.config import CfgNode
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.utils.splits import create_splits_scenes
from utils.geometry import resize_and_crop_image, resize_and_crop_cv2, update_intrinsics # type: ignore


class ExpMask:
    """
        For each direction, we calculate a mask
    """
    def __init__(self, gap: int, alpha: float, A: float = 1, length: int = 128):
        self.gap = gap
        self.alpha = alpha
        self.A = A
        self.length = length

    def __call__(self, label: int):
        mask = []
        for i in range(max(0, label - self.gap)):
            mask.append(1 - exp(self.alpha * (i - label + self.gap)))
        for i in range(max(0, label - self.gap), min(label + self.gap + 1, self.length)):
            mask.append(0)
        for i in range(min(label + self.gap + 1, self.length), self.length):
            mask.append(1 - exp(-self.alpha * (i - label - self.gap)))
        return self.A * np.array(mask)


class ExactVectorizedExpMask:
    """ We accelerate original ExpMask through Lookup table, which records all possible label index

    """
    def __init__(self, gap: int = 3, alpha: float = 0.2, A: float = 1.0, length: int = 128):
        self.gap = gap
        self.alpha = alpha
        self.A = A
        self.length = length

        i = np.arange(length)[:, None]       # (128, 1)
        r = np.arange(length)                # (128,)
        dist = i - r                          # (128, 128)

        left  = np.where(dist < -gap, 1 - np.exp(alpha * (dist + gap)), 0.0)
        right = np.where(dist >  gap, 1 - np.exp(-alpha * (dist - gap)), 0.0)

        mask_table = np.where(np.abs(dist) <= gap, 0.0, left + right)
        self.lookup_table = A * mask_table.astype(np.float32)   # (128, 128)

    def __call__(self, labels: np.ndarray) -> np.ndarray:
        """
        labels: (384,) np.int64, value range [0, 127]
        return: (128, 384) float32
        """
        return self.lookup_table[:, labels]


class nuScenesCAD(torch.utils.data.Dataset):
    def __init__(self, nusc: NuScenes, is_train: bool, cfg: CfgNode):
        self.nusc = nusc
        self.is_train = is_train
        self.cfg = cfg
        self.dataroot = self.nusc.dataroot # data path
        self.cad_label_path = os.path.join(cfg.DATASET.LABEL, 'label')
        self.cad_label_render = os.path.join(cfg.DATASET.LABEL, 'render')
        # print(f"{self.cad_label_path}")

        self.mode = 'train' if self.is_train else 'val' # open train mode.
        self.sequence_length = cfg.TIME_RECEPTIVE_FIELD + cfg.N_FUTURE_FRAMES
        
        self.scenes = self.get_scenes()
        self.ixes = self.prepro()
        self.indices = self.get_indices()

        # Image resizing and cropping
        self.augmentation_parameters = self.get_resizing_and_cropping_parameters()

        # Normalising input images
        self.normalise_image = torchvision.transforms.Compose(
            [torchvision.transforms.ToTensor(),
             torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        # BEVCAD task related settings
        self.real_range = np.asarray(cfg.CAD.REAL_RANGE) # [0, -3.141592653589793, -10, 20, 3.141592653589793, 10]
        self.grid_size = np.asarray(cfg.CAD.GRID_SIZE) # [128, 384, 1]
        self.vis_grid_size = np.asarray(cfg.CAD.VIS_GRID_SIZE) # [128, 384, 8]
        self.unit_size_r = ((self.real_range[3:] - self.real_range[:3]) / self.grid_size)[0]

        # Use the vectorized (lookup-table) exp mask for faster label-mask generation.
        self.exp_mask = ExactVectorizedExpMask(
            gap=3, # self.cfg.loss.exp_mask.gap,
            alpha=0.2, # self.cfg.loss.exp_mask.alpha,
            length=self.grid_size[0]
        )


    def get_scenes(self):
        """ Split train/val scenes according to official scene split of nuScenes
        Return: 
            list of total scenes involved train(700) or val(150)
        """
        split = {
            'v1.0-trainval': {True: 'train', False: 'val'},
            'v1.0-mini': {True: 'mini_train', False: 'mini_val'},
        }[self.nusc.version][self.is_train]
        scenes = create_splits_scenes()[split]
        # print(f"Version: {self.nusc.version}, Split: {split}, Scenes: {scenes}")
        return scenes


    def prepro(self):
        """ Prepare all samples involved self.scenes (train/val)
        Return:
            List of samples (sorted .)
        """
        samples = [samp for samp in self.nusc.sample]

        # remove samples that aren't in this split
        samples = [samp for samp in samples if self.nusc.get('scene', samp['scene_token'])['name'] in self.scenes]

        # sort by scene, timestamp (only to make chronological viz easier)
        samples.sort(key=lambda x: (x['scene_token'], x['timestamp']))

        return samples


    def get_indices(self):
        indices = []
        for index in range(len(self.ixes)):
            is_valid_data = True
            previous_rec = None
            current_indices = []
            for t in range(self.sequence_length):
                index_t = index + t
                # Going over the dataset size limit.
                if index_t >= len(self.ixes):
                    is_valid_data = False
                    break
                rec = self.ixes[index_t]
                # Check if scene is the same
                if (previous_rec is not None) and (rec['scene_token'] != previous_rec['scene_token']):
                    is_valid_data = False
                    break

                current_indices.append(index_t)
                previous_rec = rec

            if is_valid_data:
                indices.append(current_indices)

        return np.asarray(indices)


    def get_resizing_and_cropping_parameters(self):
        original_height, original_width = self.cfg.IMAGE.ORIGINAL_HEIGHT, self.cfg.IMAGE.ORIGINAL_WIDTH
        final_height, final_width = self.cfg.IMAGE.FINAL_DIM

        resize_scale = self.cfg.IMAGE.RESIZE_SCALE
        resize_dims = (int(original_width * resize_scale), int(original_height * resize_scale))
        resized_width, resized_height = resize_dims

        crop_h = self.cfg.IMAGE.TOP_CROP
        crop_w = int(max(0, (resized_width - final_width) / 2))
        # Left, top, right, bottom crops.
        crop = (crop_w, crop_h, crop_w + final_width, crop_h + final_height)

        if resized_width != final_width:
            print('Zero padding left and right parts of the image.')
        if crop_h + final_height != resized_height:
            print('Zero padding bottom part of the image.')

        return {'scale_width': resize_scale,
                'scale_height': resize_scale,
                'resize_dims': resize_dims,
                'crop': crop,
                }


    def get_input_data(self, rec):
        """ PIL-based get_input_data function
        Parameters
        ----------
            rec: nuscenes identifier for a given timestamp

        Returns
        -------
            images: torch.Tensor<float> (N, 3, H, W)
            intrinsics: torch.Tensor<float> (3, 3)
            extrinsics: torch.Tensor(N, 4, 4)
        """
        images = []
        intrinsics = []
        extrinsics = []
        lidar2imgs = []
        cameras = self.cfg.IMAGE.NAMES

        # The extrinsics we want are from the camera sensor to "flat egopose" as defined
        # https://github.com/nutonomy/nuscenes-devkit/blob/9b492f76df22943daf1dc991358d3d606314af27/python-sdk/nuscenes/nuscenes.py#L279
        # which corresponds to the position of the lidar.
        # This is because the labels are generated by projecting the 3D bounding box in this lidar's reference frame.

        # From lidar egopose to world.
        lidar_sample = self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])
        lidar_pose = self.nusc.get('ego_pose', lidar_sample['ego_pose_token'])
        yaw = Quaternion(lidar_pose['rotation']).yaw_pitch_roll[0]
        lidar_rotation = Quaternion(scalar=np.cos(yaw / 2), vector=[0, 0, np.sin(yaw / 2)])
        lidar_translation = np.array(lidar_pose['translation'])[:, None]
        lidar_to_world = np.vstack([
            np.hstack((lidar_rotation.rotation_matrix, lidar_translation)),
            np.array([0, 0, 0, 1])
        ])

        for cam in cameras:
            # import pdb; pdb.set_trace()
            camera_sample = self.nusc.get('sample_data', rec['data'][cam])

            # Transformation from world to egopose
            car_egopose = self.nusc.get('ego_pose', camera_sample['ego_pose_token'])
            egopose_rotation = Quaternion(car_egopose['rotation']).inverse
            egopose_translation = -np.array(car_egopose['translation'])[:, None]
            world_to_car_egopose = np.vstack([
                np.hstack((egopose_rotation.rotation_matrix, egopose_rotation.rotation_matrix @ egopose_translation)),
                np.array([0, 0, 0, 1])
            ]) # T_world2ego

            # From egopose to sensor
            sensor_sample = self.nusc.get('calibrated_sensor', camera_sample['calibrated_sensor_token'])
        
            intrinsic = torch.Tensor(sensor_sample['camera_intrinsic'])
            sensor_rotation = Quaternion(sensor_sample['rotation'])
            sensor_translation = np.array(sensor_sample['translation'])[:, None]

            car_egopose_to_sensor = np.vstack([
                np.hstack((sensor_rotation.rotation_matrix, sensor_translation)),
                np.array([0, 0, 0, 1])
            ])
            car_egopose_to_sensor = np.linalg.inv(car_egopose_to_sensor)

            # Combine all the transformation.
            # From sensor to lidar.
            lidar_to_sensor = car_egopose_to_sensor @ world_to_car_egopose @ lidar_to_world
            sensor_to_lidar = torch.from_numpy(np.linalg.inv(lidar_to_sensor)).float()
            
            # Load image
            image_filename = os.path.join(self.dataroot, camera_sample['filename'])
            img = Image.open(image_filename)
            # Resize and crop
            img = resize_and_crop_image(
                img, resize_dims=self.augmentation_parameters['resize_dims'], crop=self.augmentation_parameters['crop']
            )
            # Normalise image
            normalised_img = self.normalise_image(img)

            # Combine resize/cropping in the intrinsics
            top_crop = self.augmentation_parameters['crop'][1]
            left_crop = self.augmentation_parameters['crop'][0]
            intrinsic = update_intrinsics(
                intrinsic, top_crop, left_crop,
                scale_width=self.augmentation_parameters['scale_width'],
                scale_height=self.augmentation_parameters['scale_height']
            )
            
            # From lidar to image
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2img = viewpad @ lidar_to_sensor
            lidar2img = torch.from_numpy(lidar2img).float()

            images.append(normalised_img.unsqueeze(0).unsqueeze(0))
            intrinsics.append(intrinsic.unsqueeze(0).unsqueeze(0))
            extrinsics.append(sensor_to_lidar.unsqueeze(0).unsqueeze(0))
            lidar2imgs.append(lidar2img.unsqueeze(0).unsqueeze(0))

        images, intrinsics, extrinsics, lidar2imgs = (torch.cat(images, dim=1),
                                          torch.cat(intrinsics, dim=1),
                                          torch.cat(extrinsics, dim=1),
                                          torch.cat(lidar2imgs, dim=1)
                                          )

        return images, intrinsics, extrinsics, lidar2imgs


    def get_input_data_bak(self, rec):
        """ OpenCV-based get_input_data function
        Parameters
        ----------
            rec: nuscenes identifier for a given timestamp

        Returns
        -------
            images: torch.Tensor<float> (N, 3, H, W)
            intrinsics: torch.Tensor<float> (3, 3)
            extrinsics: torch.Tensor(N, 4, 4)
        """
        images = []
        intrinsics = []
        extrinsics = []
        lidar2imgs = []
        cameras = self.cfg.IMAGE.NAMES

        # The extrinsics we want are from the camera sensor to "flat egopose" as defined
        # https://github.com/nutonomy/nuscenes-devkit/blob/9b492f76df22943daf1dc991358d3d606314af27/python-sdk/nuscenes/nuscenes.py#L279
        # which corresponds to the position of the lidar.
        # This is because the labels are generated by projecting the 3D bounding box in this lidar's reference frame.

        # From lidar egopose to world.
        lidar_sample = self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])
        lidar_pose = self.nusc.get('ego_pose', lidar_sample['ego_pose_token'])
        yaw = Quaternion(lidar_pose['rotation']).yaw_pitch_roll[0]
        lidar_rotation = Quaternion(scalar=np.cos(yaw / 2), vector=[0, 0, np.sin(yaw / 2)])
        lidar_translation = np.array(lidar_pose['translation'])[:, None]
        lidar_to_world = np.vstack([
            np.hstack((lidar_rotation.rotation_matrix, lidar_translation)),
            np.array([0, 0, 0, 1])
        ])

        for cam in cameras:
            # import pdb; pdb.set_trace()
            camera_sample = self.nusc.get('sample_data', rec['data'][cam])

            # Transformation from world to egopose
            car_egopose = self.nusc.get('ego_pose', camera_sample['ego_pose_token'])
            egopose_rotation = Quaternion(car_egopose['rotation']).inverse
            egopose_translation = -np.array(car_egopose['translation'])[:, None]
            world_to_car_egopose = np.vstack([
                np.hstack((egopose_rotation.rotation_matrix, egopose_rotation.rotation_matrix @ egopose_translation)),
                np.array([0, 0, 0, 1])
            ]) # T_world2ego

            # From egopose to sensor
            sensor_sample = self.nusc.get('calibrated_sensor', camera_sample['calibrated_sensor_token'])
        
            intrinsic = torch.Tensor(sensor_sample['camera_intrinsic'])
            sensor_rotation = Quaternion(sensor_sample['rotation'])
            sensor_translation = np.array(sensor_sample['translation'])[:, None]

            car_egopose_to_sensor = np.vstack([
                np.hstack((sensor_rotation.rotation_matrix, sensor_translation)),
                np.array([0, 0, 0, 1])
            ])
            car_egopose_to_sensor = np.linalg.inv(car_egopose_to_sensor)

            # Combine all the transformation.
            # From sensor to lidar.
            lidar_to_sensor = car_egopose_to_sensor @ world_to_car_egopose @ lidar_to_world
            sensor_to_lidar = torch.from_numpy(np.linalg.inv(lidar_to_sensor)).float()
            
            # Load image
            image_filename = os.path.join(self.dataroot, camera_sample['filename'])
            img = cv2.imread(image_filename)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize and crop
            img = resize_and_crop_cv2(
                img, resize_dims=self.augmentation_parameters['resize_dims'], crop=self.augmentation_parameters['crop']
            )

            # Normalise image
            normalised_img = self.normalise_image(img)

            # Combine resize/cropping in the intrinsics
            top_crop = self.augmentation_parameters['crop'][1]
            left_crop = self.augmentation_parameters['crop'][0]
            intrinsic = update_intrinsics(
                intrinsic, top_crop, left_crop,
                scale_width=self.augmentation_parameters['scale_width'],
                scale_height=self.augmentation_parameters['scale_height']
            )
            
            # From lidar to image
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2img = viewpad @ lidar_to_sensor
            lidar2img = torch.from_numpy(lidar2img).float()

            images.append(normalised_img.unsqueeze(0).unsqueeze(0))
            intrinsics.append(intrinsic.unsqueeze(0).unsqueeze(0))
            extrinsics.append(sensor_to_lidar.unsqueeze(0).unsqueeze(0))
            lidar2imgs.append(lidar2img.unsqueeze(0).unsqueeze(0))

        images, intrinsics, extrinsics, lidar2imgs = (torch.cat(images, dim=1),
                                          torch.cat(intrinsics, dim=1),
                                          torch.cat(extrinsics, dim=1),
                                          torch.cat(lidar2imgs, dim=1)
                                          )

        return images, intrinsics, extrinsics, lidar2imgs


    def get_cad_label(self, rec, border_points_num=384):
        """
            we parse the cad label in 'classification' mode.
        Return: 
            (384, ): Accessible Depth is represented in a 0-127 idx, denoting depth in catogorical style.!
        """

        # 1. We parse the label
        rec_token = rec['token']
        cad_label_path = os.path.join(self.cad_label_path, rec_token+'.data')
        with open(cad_label_path, 'rb') as f:
            data = f.read()
        # parse label
        label = np.array(struct.unpack(str(border_points_num) + 'd', data))
        # 2. We process the label according to 'classification' mode.
        return np.clip((label / self.unit_size_r).astype(int), 0, self.grid_size[0] - 1)


    def get_label_mask_bak(self, label):
        """
        Input: 
            label: (384, ), recording each direction's accessible depth in classification mode (0-127)
        """
        mask = np.ones((self.grid_size[0], self.grid_size[1]))
        # under classification mode and loss.ce_mse = True , while the mask_type is 'exp'
        exp_mask = ExpMask(
            gap=3, # self.cfg.loss.exp_mask.gap,
            alpha=0.2, # self.cfg.loss.exp_mask.alpha,
            length=self.grid_size[0]
        )
        for phi_idx, r in enumerate(label):
            mask[:, phi_idx] = exp_mask(r)
        
        return mask


    def get_label_mask(self, label):
        return self.exp_mask(label)


    def cart2polar_np(self, points):
        r = np.linalg.norm(points[:, :2], axis=1)
        phi = np.arctan2(points[:, 1], points[:, 0])
        return np.column_stack((r, phi, points[:, 2]))


    def get_height_prior_mask_bak(self, rec, cnt_T=1):
        """Calculate height prior and mask from lidar points on polar BEV plane
        """       
        # Acqurei lidar points and transform them to ego vehicle frame.
        lidar_sample = self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])
        calibrated_sensor = self.nusc.get('calibrated_sensor', lidar_sample['calibrated_sensor_token'])
        lidar_path = os.path.join(self.dataroot, lidar_sample['filename'])
        lpc_curr = LidarPointCloud.from_file(lidar_path)
        # Notice : we must transform points from lidar frame to ego vehicle's frame
        translation = np.array(calibrated_sensor['translation'])
        rotation = Quaternion(calibrated_sensor['rotation'])
        transform_lidar2ego = transform_matrix(translation= translation, rotation= rotation, inverse= False)
        lpc_curr.transform(transform_lidar2ego)
        points = lpc_curr.points.T # (N, 4)

        # Calculate voxel mask for polar BEV plane
        min_bound = self.real_range[:3]
        max_bound = self.real_range[3:]
        R, Phi = self.grid_size[0], self.grid_size[1]
        unit_size = (self.real_range[3:] - self.real_range[:3]) / self.grid_size

        points_rpz = self.cart2polar_np(points)
        valid_points_mask = np.logical_and(
            np.all(points_rpz > min_bound, axis=1),
            np.all(points_rpz < max_bound, axis=1)
        )

        points_rpz = points_rpz[valid_points_mask]
        # print(f"points_rpz height: {points_rpz[:, 2]}, max: {points_rpz[:, 2].max()}, min : {points_rpz[:, 2].min()}")
        if len(points_rpz) == 0:
            return torch.zeros(R, Phi), torch.zeros(R, Phi) # R, Phi
        
        points_grid = ((points_rpz - min_bound) / unit_size).astype(int)


        r_bin = points_grid[:, 0]
        phi_bin = points_grid[:, 1]
        z_values = points_rpz[:, 2] # Notice: pick out the real Z-height values !

        bin_z_dict = defaultdict(list)
        for rb, pb, z in zip(r_bin, phi_bin, z_values):
            if rb < R and pb < Phi:
                bin_z_dict[(rb, pb)].append(z)

        mask = np.zeros((R, Phi))
        height_gt = np.zeros((R, Phi))

        for (rb, pb), z_list in bin_z_dict.items():
            cnt = len(z_list)
            if cnt >= cnt_T:
                mask[rb, pb] = 1
                # max_z = np.max(z_list)
                mean_z = np.mean(z_list)
                norm_value = (mean_z - (-10)) / 20 # normalization
                norm_value = np.clip(norm_value, 0.0, 1.0)
                height_gt[rb, pb] = norm_value
        
        # print(f"Total height prior & masks time cost: {(end-start) * 1000} ms")
        # print(f"height_gt shape: {height_gt.shape}, max: {height_gt.max()}, min : {height_gt.min()}")
        return torch.from_numpy(mask).float(), torch.from_numpy(height_gt).float()


    def get_height_prior_mask(self, rec, cnt_T=1, z_range_threshold=0.5):
        """Calculate height prior and mask from lidar points on polar BEV plane
        """       
        # Acqurei lidar points and transform them to ego vehicle frame.
        lidar_sample = self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])
        calibrated_sensor = self.nusc.get('calibrated_sensor', lidar_sample['calibrated_sensor_token'])
        lidar_path = os.path.join(self.dataroot, lidar_sample['filename'])
        lpc_curr = LidarPointCloud.from_file(lidar_path)
        # Notice : we must transform points from lidar frame to ego vehicle's frame
        translation = np.array(calibrated_sensor['translation'])
        rotation = Quaternion(calibrated_sensor['rotation'])
        transform_lidar2ego = transform_matrix(translation= translation, rotation= rotation, inverse= False)
        lpc_curr.transform(transform_lidar2ego)
        points = lpc_curr.points.T # (N, 4)

        # Calculate voxel mask for polar BEV plane
        min_bound = self.real_range[:3]
        max_bound = self.real_range[3:]
        R, Phi = self.grid_size[0], self.grid_size[1]
        unit_size = (self.real_range[3:] - self.real_range[:3]) / self.grid_size

        points_rpz = self.cart2polar_np(points)
        valid_points_mask = np.logical_and(
            np.all(points_rpz > min_bound, axis=1),
            np.all(points_rpz < max_bound, axis=1)
        )

        points_rpz = points_rpz[valid_points_mask]
        # print(f"points_rpz height: {points_rpz[:, 2]}, max: {points_rpz[:, 2].max()}, min : {points_rpz[:, 2].min()}")
        if len(points_rpz) == 0:
            return torch.zeros(R, Phi), torch.zeros(R, Phi) # R, Phi
        
        points_grid = ((points_rpz - min_bound) / unit_size).astype(int)


        r_bin = points_grid[:, 0]
        phi_bin = points_grid[:, 1]
        z_values = points_rpz[:, 2] # Notice: pick out the real Z-height values !

        bin_z_dict = defaultdict(list)
        for rb, pb, z in zip(r_bin, phi_bin, z_values):
            if rb < R and pb < Phi:
                bin_z_dict[(rb, pb)].append(z)

        mask = np.zeros((R, Phi))
        height_gt = np.zeros((R, Phi))

        for (rb, pb), z_list in bin_z_dict.items():
            cnt = len(z_list)
            if cnt >= cnt_T:
                mask[rb, pb] = 1
                z_arr = np.array(z_list)
                z_range = z_arr.max() - z_arr.min()
                if z_range > z_range_threshold:
                    selected_z = np.percentile(z_arr, 90)
                else:
                    selected_z = np.mean(z_arr)

                norm_value = np.clip((selected_z - (-10)) / 20, 0.0, 1.0)#  # normalization
        
                height_gt[rb, pb] = norm_value
        
        return torch.from_numpy(mask).float(), torch.from_numpy(height_gt).float()


    def __len__(self):
        #return len(self.ixes)
        return len(self.indices)


    def __getitem__(self, index):
        data = {}
        keys = ['image', 'intrinsics', 'extrinsics', 'lidar2imgs', 'cad_label', 'cad_mask', 'height_mask', 'height_gt']
        
        for key in keys:
            data[key] = []
        
        for index_t in self.indices[index]:
            rec = self.ixes[index_t]
            images, intrinsics, extrinsics, lidar2imgs = self.get_input_data(rec)

            height_mask, height_gt = self.get_height_prior_mask(rec)

            cad_labels = torch.from_numpy(self.get_cad_label(rec))
            cad_masks = torch.from_numpy(self.get_label_mask(cad_labels))
            data['image'].append(images)
            data['intrinsics'].append(intrinsics)
            data['extrinsics'].append(extrinsics)
            data['lidar2imgs'].append(lidar2imgs)
            data['cad_label'].append(cad_labels)
            data['cad_mask'].append(cad_masks)               
            data['height_mask'].append(height_mask)
            data['height_gt'].append(height_gt)

        for key, value in data.items():
            if key in ['sample_token', 'centerness', 'offset', 'flow']:
                continue
            data[key] = torch.cat(value, dim=0)
        
        return data


class nuScenesCADVis(nuScenesCAD):
    def __init__(self, nusc, is_train, cfg):
        super().__init__(nusc, is_train, cfg)
        self.cad_vis_canvas = os.path.join(cfg.DATASET.LABEL, 'canvas')


    def get_canvas(self, rec):
        rec_token = rec['token']
        canvas_path = os.path.join(self.cad_vis_canvas, rec_token+'.png')
        canvas = cv2.imread(canvas_path)
        return canvas


    def __getitem__(self, index):
        data = {}
        # For validation, we no longer need 'cad_mask' for MAE / Accuracy criterion
        # Instead, we need to add 'canvas' and 'names'.
        keys = ['image', 'intrinsics', 'extrinsics', 'lidar2imgs', 'cad_label', 'canvas', 'names']
        
        for key in keys:
            data[key] = []

        for index_t in self.indices[index]:
            rec = self.ixes[index_t]
            start = time.time()
            images, intrinsics, extrinsics, lidar2imgs = self.get_input_data(rec)
            end = time.time()
            # print(f"Time cost of student's get_input_data: {(end - start) * 1000} ms")
            canvas = torch.from_numpy(self.get_canvas(rec))
            cad_labels = torch.from_numpy(self.get_cad_label(rec))
            sample_name = rec['token']

            data['image'].append(images)
            data['canvas'].append(canvas)
            data['intrinsics'].append(intrinsics)
            data['extrinsics'].append(extrinsics)
            data['lidar2imgs'].append(lidar2imgs)
            data['cad_label'].append(cad_labels)
            data['names'].append(sample_name)            

        for key, value in data.items():
            if key == 'names':
                continue
            if key in ['sample_token', 'centerness', 'offset', 'flow']:
                continue
            data[key] = torch.cat(value, dim=0)
        data['names'] = data['names'][0] # length of bs
        return data


if __name__ == '__main__':
    nusc = NuScenes(version='v1.0-trainval', dataroot='./data/trainval/',
                    verbose=True)
    dataset = nuScenesCAD(nusc=nusc, is_train=True)