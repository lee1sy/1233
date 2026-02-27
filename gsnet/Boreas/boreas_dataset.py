import os
import pickle
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors
from torchvision.transforms import transforms
from PIL import Image
from pyquaternion import Quaternion

class BaseDataset(Dataset):
    def __init__(self, info_root, bev_dataset_root, gaussian_root=None, resize=None):
        super(BaseDataset, self).__init__()
        self.info_root = info_root
        self.bev_dataset_root = bev_dataset_root
        
        if gaussian_root is None:
            self.gaussian_root = '/home/james/LSY/11/boreas/'
        else:
            self.gaussian_root = gaussian_root 

        self.cam_channels = ['Cam']
        
        if resize is None:
            self.resize = [384, 448]  # ~1.16 aspect, close to Boreas 2448x2048 (1.195); 32-multiple for CNN
        else:
            self.resize = resize

        self.img_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.infos = self.read_info()

    def __getitem__(self, item):
        pass

    def __len__(self):
        pass

    def read_info(self):
        infos = list()
        for cur_info_root in self.info_root:
            with open(cur_info_root, 'rb') as f:
                infos.extend(pickle.load(f))
        return infos

    def load_data(self, index, l_enable=True, c_enable=True, r_enable=True):
        if c_enable:
            imgs = self.load_imgs(index)
            imgs = imgs.to(dtype=torch.float32)
            intr, extr = self.load_img_metas(index)
            
            gaussians = self.load_gaussians(index)
            gaussians = gaussians.to(dtype=torch.float32)
        else:
            imgs = None
            intr = None
            extr = None
            gaussians = None

        l_bev = torch.zeros(1) 
        r_bev = torch.zeros(1)
        
        return imgs, intr, extr, gaussians, l_bev, r_bev

    def load_imgs(self, index):
        imgs = []
        for channel in self.cam_channels:
            cam_data = self.infos[index]['cam_infos'][channel]
            img_path = cam_data['filename']
            if not os.path.exists(img_path):
                img = Image.new('RGB', (self.resize[1], self.resize[0]))
            else:
                img = Image.open(img_path)
            
            if self.resize is not None:
                target_h, target_w = self.resize[0], self.resize[1]
                if img.size != (target_w, target_h):
                    img = img.resize((target_w, target_h), Image.BILINEAR)

            img_tensor = self.img_transforms(img)
            imgs.append(img_tensor)
        
        imgs = torch.stack(imgs)
        return imgs

    def load_gaussians(self, index):
        lidar_data = self.infos[index]['lidar_infos']['LIDAR_TOP']
        raw_filename = os.path.basename(lidar_data['filename'])
        
        gaussian_filename = raw_filename.replace('.bin', '.npy')
        
        gaussian_path = os.path.join(self.gaussian_root, gaussian_filename)

        default_tensor = torch.zeros(4096, 14, dtype=torch.float32)

        if not os.path.exists(gaussian_path):
            return default_tensor
        
        try:
            gaussian_data = np.load(gaussian_path, allow_pickle=True)
            if gaussian_data.size == 0:
                 return default_tensor
            
            gaussian_tensor = torch.from_numpy(gaussian_data).float()
            # 与 nuScenes 一致：不做 intensity/255，训练时 nuScenes loader 也未做
            num_points = 4096
            N = gaussian_tensor.shape[0]
            if N > num_points:
                indices = torch.randperm(N)[:num_points]
                gaussian_tensor = gaussian_tensor[indices]
            elif N < num_points:
                padding = torch.zeros(num_points - N, 14, dtype=torch.float32)
                gaussian_tensor = torch.cat([gaussian_tensor, padding], dim=0)
            
            return gaussian_tensor
        except Exception as e:
            return default_tensor

    def load_img_metas(self, index):
        intrinsics = list()
        extrinsics = list()
        
        # ---------------------------------------------------------------------
        # 🔥【核心修正】直接填入官方标定数据 (来自 T_camera_lidar.txt 和 P_camera.txt)
        # ---------------------------------------------------------------------
        
        # 1. 官方内参 K (来自你发的 P_camera.txt 左上角 3x3)
        K_raw = np.array([
            [1.440158569335937500e+03, 0.000000000000000000e+00, 1.218227729041253042e+03],
            [0.000000000000000000e+00, 1.446921508789062500e+03, 1.045272153129240905e+03],
            [0.000000000000000000e+00, 0.000000000000000000e+00, 1.000000000000000000e+00]
        ], dtype=np.float32)
        
        # 2. 官方外参 T (来自你发的 T_camera_lidar.txt)
        # 经分析，这个矩阵直接就是 Lidar -> Camera 的变换矩阵
        # 所以：不需要求逆！不需要旋转修正！直接用！
        T_lidar_to_cam = np.array([
            [0.729304194569723, -0.684189392429244, -0.000516788457270013, -0.0231487194000858],
            [-0.0128793477606882, -0.0129733964677743, -0.999832892730255, -0.229363448544232],
            [0.68406835490634, 0.729188978435215, -0.018273465581034, -0.635346228374209],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # ---------------------------------------------------------------------

        # 3. 处理 Resize 带来的内参缩放
        # P_camera.txt 对应的原始尺寸应该是 2448 x 2048
        orig_w, orig_h = 2448, 2048
        target_h, target_w = self.resize[0], self.resize[1]
        
        scale_x = target_w / orig_w
        scale_y = target_h / orig_h
        
        K = K_raw.copy()
        K[0, 0] *= scale_x
        K[0, 2] *= scale_x
        K[1, 1] *= scale_y
        K[1, 2] *= scale_y

        intrinsics.append(torch.from_numpy(K).float())
        extrinsics.append(torch.from_numpy(T_lidar_to_cam).float())

        return intrinsics, extrinsics


class QueryDataset(BaseDataset):
    def __init__(self, info_root, bev_dataset_root, database_root_list, query_root_list, 
                 non_triv_pos_dist_thres, pos_rot_thres,
                 l_enable=True, c_enable=True, r_enable=True, 
                 gaussian_root=None, resize=None):
        
        super().__init__(info_root, bev_dataset_root, gaussian_root, resize)
        
        self.database_root_list = database_root_list
        self.query_root_list = query_root_list
        self.positives = None
        self.non_triv_pos_dist_thres = non_triv_pos_dist_thres
        self.pos_rot_thres = pos_rot_thres
        
        self.l_enable = l_enable
        self.c_enable = c_enable
        self.r_enable = r_enable

        self.len_per_seq = [0]
        self.query_len_per_seq = [0]
        self.dataset_len_per_seq = [0]
        for cur_info_file in info_root:
            with open(cur_info_file, 'rb') as f:
                self.len_per_seq.append(len(pickle.load(f)))

        if len(self.database_root_list) != 0:
            self.database_index_n_pos = np.load(self.database_root_list[0])
            self.dataset_len_per_seq.append(self.database_index_n_pos.shape[0])
            for i in range(1, len(self.database_root_list)):
                database_index_n_pos = np.load(self.database_root_list[i])
                database_index_n_pos[:, 0] = database_index_n_pos[:, 0] + self.len_per_seq[i]
                self.database_index_n_pos = np.concatenate([self.database_index_n_pos, database_index_n_pos], axis=0)
                self.dataset_len_per_seq.append(self.database_index_n_pos.shape[0])

        if len(self.query_root_list) != 0:
            self.query_index_n_pos = np.load(self.query_root_list[0])
            self.query_len_per_seq.append(self.query_index_n_pos.shape[0])
            for i in range(1, len(query_root_list)):
                query_index_n_pos = np.load(self.query_root_list[i])
                query_index_n_pos[:, 0] = query_index_n_pos[:, 0] + self.len_per_seq[i]
                self.query_index_n_pos = np.concatenate([self.query_index_n_pos, query_index_n_pos], axis=0)
                self.query_len_per_seq.append(self.query_index_n_pos.shape[0])

        self.dataset_index_n_pos = np.concatenate([self.database_index_n_pos, self.query_index_n_pos], axis=0)
        self.num_db = self.database_index_n_pos.shape[0]
        self.num_query = self.query_index_n_pos.shape[0]

    def __len__(self):
        return len(self.dataset_index_n_pos)

    def __getitem__(self, index):
        index_in_info = self.dataset_index_n_pos[index, 0].astype(int)

        imgs, intr, extr, gaussians, _, _ = self.load_data(index_in_info, 
                                                           l_enable=True,
                                                           c_enable=True,
                                                           r_enable=False)

        if imgs is None:
             pass

        res_dict = {
            'images': imgs,
            'gaussians': gaussians,
            'intrinsics': torch.stack(intr),
            'extrinsics': torch.stack(extr)
        }
        
        return res_dict

    def get_positives(self):
        if self.positives is None:
            knn = NearestNeighbors()
            dataset = np.ascontiguousarray(self.dataset_index_n_pos[:self.num_db, 1:3])
            knn.fit(dataset)
            self.positives = list(knn.radius_neighbors(self.dataset_index_n_pos[self.num_db:, 1:3],
                                                       radius=self.non_triv_pos_dist_thres,
                                                       return_distance=False))
        return self.positives