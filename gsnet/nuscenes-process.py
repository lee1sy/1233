import os
import pickle
import numpy as np
import torch
from tqdm import tqdm
from pyquaternion import Quaternion # nuScenes 标定必用
import warnings

warnings.filterwarnings('ignore')

# ================= 配置区域 =================
INFO_PATH = '/home/james/LSY/GSNET/nuscenes/nuscenes_infos-bs.pkl'
DATAROOT = '/mnt/nuscenes/'
SAVE_ROOT = '/home/james/LSY/11/nuscenes/'

TARGET_POINTS = 16384 
K_NEIGHBORS = 20
VOXEL_SIZE = 0.5
MAX_RANGE = 100.0
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ===========================================

def get_matrix_from_nuscenes(calib_data):
    """
    专门针对 nuScenes info 格式提取 T_lidar_to_ego
    """
    T = np.eye(4)
    # nuScenes 的旋转是 [w, x, y, z] 格式的四元数
    T[:3, :3] = Quaternion(calib_data['rotation']).rotation_matrix
    T[:3, 3] = np.array(calib_data['translation'])
    return T

def robust_rotation_matrix_to_quaternion_torch(R):
    det = torch.linalg.det(R)
    R_safe = R.clone() 
    R_safe[:, :, 2] *= det.unsqueeze(-1) 
    m00, m01, m02 = R_safe[:, 0, 0], R_safe[:, 0, 1], R_safe[:, 0, 2]
    m10, m11, m12 = R_safe[:, 1, 0], R_safe[:, 1, 1], R_safe[:, 1, 2]
    m20, m21, m22 = R_safe[:, 2, 0], R_safe[:, 2, 1], R_safe[:, 2, 2]
    def _copysign(a, b):
        signs_differ = (a < 0) != (b < 0)
        return torch.where(signs_differ, -a, a)
    q_abs = torch.stack([1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
                         1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22], dim=-1)
    q_abs = torch.sqrt(torch.clamp(q_abs, min=0.0))
    q = torch.stack([q_abs[:, 0], _copysign(q_abs[:, 1], m21 - m12),
                     _copysign(q_abs[:, 2], m02 - m20), _copysign(q_abs[:, 3], m10 - m01)], dim=-1)
    return q / (torch.norm(q, dim=-1, keepdim=True) + 1e-8)

@torch.no_grad()
def compute_local_features_gpu(points_torch):
    dist_mat = torch.cdist(points_torch, points_torch)
    dist, indices = torch.topk(dist_mat, k=K_NEIGHBORS + 1, largest=False, sorted=True)
    neighbor_indices = indices[:, 1:]
    neighbor_points = points_torch[neighbor_indices]
    mean_p = neighbor_points.mean(dim=1, keepdim=True)
    centered = neighbor_points - mean_p
    cov = torch.matmul(centered.transpose(1, 2), centered) / (K_NEIGHBORS - 1)
    cov = cov + torch.eye(3, device=DEVICE).unsqueeze(0) * 1e-6 
    vals, vecs = torch.linalg.eigh(cov)
    vals = torch.clamp(vals, min=1e-6)
    vals, vecs = torch.flip(vals, dims=[-1]), torch.flip(vecs, dims=[-1])
    scales = torch.sqrt(vals)
    rotations = robust_rotation_matrix_to_quaternion_torch(vecs)
    linearity = (vals[:, 0] - vals[:, 1]) / vals[:, 0]
    planarity = (vals[:, 1] - vals[:, 2]) / vals[:, 0]
    opacities = torch.clamp(torch.exp(-dist[:, 1:].mean(dim=1)), 0.01, 1.0)
    return scales, rotations, linearity, planarity, opacities

def process_frame(bin_path, save_path, T_l2e):
    if os.path.exists(save_path): return
    try:
        # nuScenes bin 通常是 5 列 [x, y, z, intensity, ring_index]
        raw_data = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 5)
        pts_np, intensity_np = raw_data[:, :3], raw_data[:, 3] / 255.0
        
        # --- 核心：Lidar -> Ego 坐标系变换 ---
        pts_homo = np.hstack([pts_np, np.ones((pts_np.shape[0], 1))])
        pts_ego = (T_l2e @ pts_homo.T).T[:, :3]
        
        dist = np.linalg.norm(pts_ego, axis=1)
        mask = dist < MAX_RANGE
        pts_ego, intensity_np = pts_ego[mask], intensity_np[mask]
        
        # 体素降采样逻辑保持一致
        coords = np.floor(pts_ego / VOXEL_SIZE).astype(np.int32)
        v_ids = coords[:, 0] * 1000000 + coords[:, 1] * 1000 + coords[:, 2]
        _, unq_idx = np.unique(v_ids, return_index=True)
        pts_ego, intensity_np = pts_ego[unq_idx], intensity_np[unq_idx]
        
        N = pts_ego.shape[0]
        if N > TARGET_POINTS:
            idx = np.random.choice(N, TARGET_POINTS, replace=False)
            pts_ego, intensity_np = pts_ego[idx], intensity_np[idx]
        else:
            idx = np.random.choice(N, TARGET_POINTS - N, replace=True)
            pts_ego = np.vstack([pts_ego, pts_ego[idx]])
            intensity_np = np.concatenate([intensity_np, intensity_np[idx]])

        pts_gpu = torch.from_numpy(pts_ego).float().to(DEVICE)
        s, r, l, p, o = compute_local_features_gpu(pts_gpu)
        
        res = np.zeros((TARGET_POINTS, 14), dtype=np.float32)
        res[:, 0:3] = pts_ego # 存储对齐后的车身系坐标
        res[:, 3] = intensity_np
        res[:, 4:7] = s.cpu().numpy()
        res[:, 7:11] = r.cpu().numpy()
        res[:, 11] = o.cpu().numpy()
        res[:, 12] = l.cpu().numpy()
        res[:, 13] = p.cpu().numpy()
        
        np.save(save_path, res)
    except Exception as e:
        print(f"Error processing {bin_path}: {e}")

def main():
    if not os.path.exists(SAVE_ROOT): os.makedirs(SAVE_ROOT)
    with open(INFO_PATH, 'rb') as f:
        infos = pickle.load(f)
    
    print(f"🚀 开始为 nuScenes 生成对齐 Ego 系的高斯点云...")
    
    for info in tqdm(infos):
        # nuScenes 的标定键名和结构
        calib_data = info['lidar_infos']['LIDAR_TOP']['calibrated_sensor']
        T_l2e = get_matrix_from_nuscenes(calib_data)
        
        raw_p = info['lidar_infos']['LIDAR_TOP']['filename']
        bin_p = raw_p if raw_p.startswith('/') else os.path.join(DATAROOT, raw_p)
        save_p = os.path.join(SAVE_ROOT, os.path.basename(bin_p).replace('.bin', '.npy'))
        
        process_frame(bin_p, save_p, T_l2e)

if __name__ == '__main__':
    main()