import os
import pickle
import numpy as np
import torch
from tqdm import tqdm
from pyquaternion import Quaternion
import warnings

warnings.filterwarnings('ignore')

# ================= 配置区域 =================
INFO_PATH = '/home/james/LSY/BOARES/info/boreas_train_rainy.pkl'
DATAROOT = '/home/james/LSY/BOARES/'
SAVE_ROOT = '/home/james/LSY/11/boreasnight/'

TARGET_POINTS = 16384 
K_NEIGHBORS = 20
VOXEL_SIZE = 0.5
MAX_RANGE = 100.0
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ===========================================

def get_matrix_from_dict(calib_dict):
    """从 info 字典中恢复 4x4 变换矩阵"""
    T = np.eye(4)
    T[:3, :3] = Quaternion(calib_dict['rotation']).rotation_matrix
    T[:3, 3] = np.array(calib_dict['translation'])
    return T

def robust_rotation_matrix_to_quaternion_torch(R):
    # 保持你原来的四元数转换逻辑不变，它在 GPU 上很高效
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
    # 保持你原来的特征提取逻辑不变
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
    """
    T_l2e: LiDAR to Ego 变换矩阵
    """
    if os.path.exists(save_path): return
    try:
        raw_data = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 6)
        pts_np, intensity_np = raw_data[:, :3], raw_data[:, 3]
        
        # --- 核心：坐标系对齐 (Lidar -> Ego) ---
        pts_homo = np.hstack([pts_np, np.ones((pts_np.shape[0], 1))])
        pts_ego = (T_l2e @ pts_homo.T).T[:, :3] # 关键一步：把点云掰正
        
        dist = np.linalg.norm(pts_ego, axis=1)
        mask = dist < MAX_RANGE
        pts_ego, intensity_np = pts_ego[mask], intensity_np[mask]
        
        # 体素采样与对齐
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

        # 基于对齐后的坐标计算特征
        pts_gpu = torch.from_numpy(pts_ego).float().to(DEVICE)
        s, r, l, p, o = compute_local_features_gpu(pts_gpu)
        
        res = np.zeros((TARGET_POINTS, 14), dtype=np.float32)
        res[:, 0:3] = pts_ego # 存入的是 Ego 坐标系下的点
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
    with open(INFO_PATH, 'rb') as f: infos = pickle.load(f)
    
    print(f"🚀 开始生成对齐标定的高斯点云 (Lidar -> Ego)...")
    
    # 假设所有帧共用一个标定，从第一帧提取
    T_l2e = get_matrix_from_dict(infos[0]['lidar_infos']['LIDAR_TOP']['calibrated_sensor'])
    print(f"✅ 已加载标定矩阵 T_lidar_to_ego:\n{T_l2e}")

    for info in tqdm(infos):
        raw_p = info['lidar_infos']['LIDAR_TOP']['filename']
        bin_p = raw_p if raw_p.startswith('/') else os.path.join(DATAROOT, raw_p)
        save_p = os.path.join(SAVE_ROOT, os.path.basename(bin_p).replace('.bin', '.npy'))
        process_frame(bin_p, save_p, T_l2e)

if __name__ == '__main__':
    main()