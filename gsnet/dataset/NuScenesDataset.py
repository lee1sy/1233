import os
import random
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from PIL import Image
from pyquaternion import Quaternion

class JointDrivingDataset(Dataset):
    def __init__(self, infos, dataset_poses, data_root, gaussian_dir, is_train=True, 
                 posDistThr=20.0, nonTrivPosDistThres=9.0, resize=(322, 574)):
        super().__init__()
        self.infos = infos
        self.dataset_poses = dataset_poses
        self.data_root = data_root
        self.gaussian_dir = gaussian_dir
        self.is_train = is_train
        self.posDistThr = posDistThr
        self.nonTrivPosDistThres = nonTrivPosDistThres
        self.resize = resize
        self.xy_coords = self.dataset_poses[:, 1:3]
        self.nuscenes_cams = [
            'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT'
        ]
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.boreas_aug = T.Compose([
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        ])

    def __len__(self):
        return len(self.infos)

    def _get_matrix_from_info(self, sensor_info):
        translation = sensor_info['translation']
        rotation = sensor_info['rotation']
        matrix = np.eye(4)
        matrix[:3, :3] = Quaternion(rotation).rotation_matrix
        matrix[:3, 3] = translation
        return torch.tensor(matrix, dtype=torch.float32)

    def _load_and_resize_img(self, rel_path, raw_intrinsic):
        img_path = os.path.join(self.data_root, rel_path)
        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size
        
        img = TF.resize(img, self.resize)
        img_tensor = TF.to_tensor(img)
        img_tensor = self.normalize(img_tensor)
        
        if isinstance(raw_intrinsic, torch.Tensor):
            intr = raw_intrinsic.clone()
        else:
            intr = torch.tensor(raw_intrinsic, dtype=torch.float32)
            
        intr[0, :] *= (self.resize[1] / orig_w)
        intr[1, :] *= (self.resize[0] / orig_h)
        return img_tensor, intr

    def _get_frame(self, index):
        info = self.infos[index]
        source = 'boreas' if 'sequence_name' in info else 'nuscenes'
        
        orig_lidar_path = info['lidar_infos']['LIDAR_TOP']['filename']
        lidar_fn = os.path.basename(orig_lidar_path)
        npy_name = lidar_fn.replace('.bin', '.npy')
        
        if source == 'boreas':
            npy_path = os.path.join(self.gaussian_dir, npy_name)
            if not os.path.exists(npy_path):
                npy_path = os.path.join(self.gaussian_dir, info['sequence_name'], npy_name)
        else:
            npy_path = os.path.join(self.gaussian_dir, npy_name)

        if not os.path.exists(npy_path):
            gaussians_tensor = torch.zeros((16384, 14), dtype=torch.float32)
        else:
            gaussians = np.load(npy_path).astype(np.float32)
            gaussians_tensor = torch.from_numpy(gaussians)
        
        images, extrinsics, intrinsics = [], [], []

        cam_key = 'camera_infos' if 'camera_infos' in info else 'cam_infos'
        selected_cams = self.nuscenes_cams if source == 'nuscenes' else ['Cam']

        for cam in selected_cams:
            cam_data = info[cam_key][cam]
            T_c2e = self._get_matrix_from_info(cam_data['calibrated_sensor'])
            T_e2c = torch.inverse(T_c2e)
            
            T_final = T_e2c
            
            img_t, intr = self._load_and_resize_img(cam_data['filename'], cam_data['calibrated_sensor']['camera_intrinsic'])
            
            if source == 'boreas' and self.is_train:
                img_t = self.boreas_aug(img_t)

            images.append(img_t)
            extrinsics.append(T_final)
            intrinsics.append(intr)

        return {
            'gaussians': gaussians_tensor,
            'images': torch.stack(images),
            'extrinsics': torch.stack(extrinsics),
            'intrinsics': torch.stack(intrinsics),
            'dataset_source': source
        }

    def __getitem__(self, index):
        anchor_dict = self._get_frame(index)
        anchor_xy = self.xy_coords[index]
        distances = np.linalg.norm(self.xy_coords - anchor_xy, axis=1)
        
        pos_indices = np.where((distances < self.nonTrivPosDistThres) & (distances > 0.1))[0]
        pos_index = np.random.choice(pos_indices) if len(pos_indices) > 0 else index
        positive_dict = self._get_frame(pos_index)

        neg_indices = np.where(distances > self.posDistThr)[0]
        neg_index = np.random.choice(neg_indices) if len(neg_indices) > 0 else index
        negative_dict = self._get_frame(neg_index)

        return {
            'anchor': anchor_dict,
            'positive': positive_dict,
            'negative': negative_dict,
            'anchor_xy': torch.tensor(anchor_xy, dtype=torch.float32)
        }

def _pad_and_batch_frames(frames):
    B = len(frames)
    max_v = max(frame['images'].shape[0] for frame in frames)
    _, C, H, W = frames[0]['images'].shape
    batched_images = torch.zeros((B, max_v, C, H, W), dtype=torch.float32)
    batched_extrinsics = torch.zeros((B, max_v, 4, 4), dtype=torch.float32)
    batched_intrinsics = torch.zeros((B, max_v, 3, 3), dtype=torch.float32)
    view_mask = torch.zeros((B, max_v), dtype=torch.bool)
    batched_gaussians = []
    sources = []
    for i, frame in enumerate(frames):
        v = frame['images'].shape[0]
        batched_images[i, :v] = frame['images']
        batched_extrinsics[i, :v] = frame['extrinsics']
        batched_intrinsics[i, :v] = frame['intrinsics']
        view_mask[i, :v] = True
        batched_gaussians.append(frame['gaussians'])
        sources.append(frame['dataset_source'])
    return {
        'gaussians': torch.stack(batched_gaussians),
        'images': batched_images,
        'extrinsics': batched_extrinsics,
        'intrinsics': batched_intrinsics,
        'view_mask': view_mask,
        'dataset_source': sources
    }

def custom_collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch) == 0: return None
    anchors = [item['anchor'] for item in batch]
    positives = [item['positive'] for item in batch]
    negatives = [item['negative'] for item in batch]
    anchor_xys = torch.stack([item['anchor_xy'] for item in batch])
    return {
        'anchor': _pad_and_batch_frames(anchors),
        'positive': _pad_and_batch_frames(positives),
        'negative': _pad_and_batch_frames(negatives),
        'anchor_xy': anchor_xys
    }