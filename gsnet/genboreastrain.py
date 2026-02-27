import sys
import os
import numpy as np
import csv
import pickle
from tqdm import tqdm
from pyquaternion import Quaternion  # 新增：用于将旋转矩阵转为四元数

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def find_nearest_ndx(target, array):
    # 将输入列表转换为 numpy 数组以支持减法运算
    array = np.asarray(array)
    return (np.abs(array - target)).argmin()

# ==================== 新增：标定文件读取与转换工具 ====================
def parse_txt_matrix(filepath):
    """读取 4x4 或 3x4 标定矩阵"""
    return np.loadtxt(filepath)

def mat2dict(mat):
    """将 4x4 矩阵拆分为 NuScenes 标准的 translation 和 rotation (四元数)"""
    trans = mat[:3, 3].tolist()
    rot_mat = mat[:3, :3]
    quat = Quaternion(matrix=rot_mat).elements.tolist() # [w, x, y, z]
    return {'translation': trans, 'rotation': quat}

def get_calib_data(calib_dir):
    """读取 Boreas 原厂标定，并转化为 NuScenes 标准 Ego 结构"""
    # 1. 读取内参 P_camera
    P_cam = parse_txt_matrix(os.path.join(calib_dir, 'P_camera.txt'))
    intrinsic = P_cam[:3, :3].tolist()

    # 2. 读取外参：雷达到车体 (Applanix 即 Boreas 的 Ego)
    T_l2e = parse_txt_matrix(os.path.join(calib_dir, 'T_applanix_lidar.txt'))
    
    # 3. 读取外参：雷达到相机
    T_l2c = parse_txt_matrix(os.path.join(calib_dir, 'T_camera_lidar.txt'))

    # 4. 逆向推导：相机到车体 T_c2e
    # 公式: T_c2e = T_l2e @ inv(T_l2c)
    T_c2e = T_l2e @ np.linalg.inv(T_l2c)

    return {
        'lidar_calib': mat2dict(T_l2e),
        'cam_calib': mat2dict(T_c2e),
        'cam_intrinsic': intrinsic
    }
# ======================================================================

def read_synchronized_data(poses_filepath, lidar_filepath, cam_filepath, t_tolerance):
    system_timestamps = np.zeros((0,), dtype=np.int64)
    poses = np.zeros((0, 2), dtype=np.float64)
    yaws = list()
    
    with open(poses_filepath, mode='r', newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            system_timestamps = np.hstack((system_timestamps, np.array(round(float(row[0]) * 1e6))))
            poses = np.vstack((poses, np.array([float(row[1]), float(row[2])])))
            cur_yaw = float(row[9])
            yaws.append(cur_yaw)

    sorted_ndx = np.argsort(system_timestamps, axis=0)
    system_timestamps = system_timestamps[sorted_ndx]
    poses = poses[sorted_ndx]
    yaws = np.array(yaws)[sorted_ndx]

    all_lidar_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(lidar_filepath) if f.endswith('.bin')]
    all_lidar_timestamps.sort()
    
    all_cam_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(cam_filepath) if f.endswith('.png')]
    all_cam_timestamps.sort()

    synchronized_data_list = []
    count_rejected = 0

    for lidar_ts in all_lidar_timestamps:
        synchronized_data_dict = dict()

        closest_pose_ts_ndx = find_nearest_ndx(lidar_ts, system_timestamps)
        closest_cam_ts_ndx = find_nearest_ndx(lidar_ts, all_cam_timestamps)
        
        system_ts = system_timestamps[closest_pose_ts_ndx]
        cam_ts = all_cam_timestamps[closest_cam_ts_ndx]
        
        delta_p = abs(system_ts - lidar_ts)
        delta_c = abs(cam_ts - lidar_ts)
        
        if (delta_p > t_tolerance * 1000000) | (delta_c > t_tolerance * 50000):
            count_rejected += 1
            continue

        synchronized_data_dict['lidar_ts'] = lidar_ts
        synchronized_data_dict['cam_ts'] = cam_ts
        synchronized_data_dict['yaw'] = yaws[closest_pose_ts_ndx]
        synchronized_data_dict['pose'] = poses[closest_pose_ts_ndx]
        synchronized_data_list.append(synchronized_data_dict)

    print(f'{len(synchronized_data_list)} samples synchronized, {count_rejected} rejected.')
    return synchronized_data_list

# 修改点：多传一个 sequence_path 进来，方便找 calib 文件夹
def gen_info_sequence(sequence_name, sequence_path, poses_file, lidar_filepath, cam_filepath, t_tolerance):
    infos = list()
    synchronized_data_list = read_synchronized_data(poses_file, lidar_filepath, cam_filepath, t_tolerance)

    # --- 新增：读取该序列的标定文件 ---
    calib_dir = os.path.join(sequence_path, 'calib')
    calib_data = get_calib_data(calib_dir)
    # ----------------------------------

    for synchronized_data_dict in synchronized_data_list:
        info = dict()
        info['sequence_name'] = sequence_name
        info['timestamp'] = synchronized_data_dict['lidar_ts']
        
        info['lidar_infos'] = {
            'LIDAR_TOP': {
                'ego_pose': synchronized_data_dict['pose'],
                'filename': os.path.join(sequence_name, 'lidar', str(synchronized_data_dict['lidar_ts']) + '.bin'),
                # 新增：雷达内外参
                'calibrated_sensor': calib_data['lidar_calib']
            }
        }
        
        cam_calib_copy = calib_data['cam_calib'].copy()
        cam_calib_copy['camera_intrinsic'] = calib_data['cam_intrinsic']
        
        info['cam_infos'] = {
            'Cam': {
                'ego_pose': synchronized_data_dict['pose'],
                'yaw': synchronized_data_dict['yaw'],
                'filename': os.path.join(sequence_name, 'camera', str(synchronized_data_dict['cam_ts']) + '.png'),
                # 新增：相机内外参
                'calibrated_sensor': cam_calib_copy
            }
        }
        infos.append(info)
    return infos

if __name__ == '__main__':
    data_root = '/home/james/LSY/BOARES/'
    info_save_path = '/home/james/LSY/BOARES/info/boreas_train_rainy.pkl'
    
    target_sequence = 'boreas-2021-04-29-15-55'
    
    pose_time_tolerance = 1.0
    
    sequence_path = os.path.join(data_root, target_sequence)
    poses_file = os.path.join(sequence_path, 'applanix/gps_post_process.csv')
    cam_path = os.path.join(sequence_path, 'camera')
    lidar_path = os.path.join(sequence_path, 'lidar')

    print(f"🚀 Processing rainy sequence: {target_sequence}")
    # 传入 sequence_path
    boreas_train_info = gen_info_sequence(target_sequence, sequence_path, poses_file, lidar_path, cam_path, pose_time_tolerance)
    
    os.makedirs(os.path.dirname(info_save_path), exist_ok=True)
    with open(info_save_path, 'wb') as f:
        pickle.dump(boreas_train_info, f)
        
    print(f"✅ Success! Rainy info with CALIBRATION saved to: {info_save_path}")