import sys
import os
import numpy as np
import csv
import pickle
from pyquaternion import Quaternion
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Boreas.utils import find_nearest_ndx
from tqdm import tqdm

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
    # 保证 T_l2c = inv(T_c2e) @ T_l2e 的等式在 Dataset 中依然成立
    T_c2e = T_l2e @ np.linalg.inv(T_l2c)

    return {
        'lidar_calib': mat2dict(T_l2e),
        'cam_calib': mat2dict(T_c2e),
        'cam_intrinsic': intrinsic
    }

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
    yaws = np.array(yaws)
    yaws = yaws[sorted_ndx]

    all_lidar_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(lidar_filepath) if os.path.splitext(f)[1] == '.bin']
    all_lidar_timestamps.sort()
    
    all_cam_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(cam_filepath) if os.path.splitext(f)[1] == '.png']
    all_cam_timestamps.sort()

    synchronized_data_list = []
    count_rejected = 0

    for ndx, lidar_ts in enumerate(all_lidar_timestamps):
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

    print(f'{len(synchronized_data_list)} samples with valid pose, {count_rejected} rejected due to unknown pose/camera')
    return synchronized_data_list

def gen_info_sequence(sequence_name, sequence_path, poses_file, lidar_filepath, cam_filepath, t_tolerance):
    infos = list()
    synchronized_data_list = read_synchronized_data(poses_file, lidar_filepath, cam_filepath, t_tolerance)
    
    # 获取标定数据 (关键修复)
    calib_dir = os.path.join(sequence_path, 'calib')
    calib_data = get_calib_data(calib_dir)

    for synchronized_data_dict in synchronized_data_list:
        info = dict()
        info['sequence_name'] = sequence_name
        info['timestamp'] = synchronized_data_dict['lidar_ts']
        
        lidar_info = dict()
        lidar_info['ego_pose'] = synchronized_data_dict['pose']
        lidar_info['filename'] = os.path.join(sequence_name, 'lidar', str(synchronized_data_dict['lidar_ts']) + '.bin')
        lidar_info['calibrated_sensor'] = calib_data['lidar_calib'] # 写入雷达位姿
        
        cam_info = dict()
        cam_info['ego_pose'] = synchronized_data_dict['pose']
        cam_info['yaw'] = synchronized_data_dict['yaw']
        cam_info['filename'] = os.path.join(sequence_name, 'camera', str(synchronized_data_dict['cam_ts']) + '.png')
        cam_info['calibrated_sensor'] = calib_data['cam_calib'] # 写入相机位姿
        cam_info['calibrated_sensor']['camera_intrinsic'] = calib_data['cam_intrinsic'] # 写入内参

        info['lidar_infos'] = {'LIDAR_TOP': lidar_info}
        info['cam_infos'] = {'Cam': cam_info}
        infos.append(info)

    return infos

def gen_info(dataset_root, sequences, pose_time_tolerance):
    all_infos = list()
    for sequence in sequences:
        sequence_path = os.path.join(dataset_root, sequence)
        pose_file = os.path.join(sequence_path, 'applanix/gps_post_process.csv')
        cam_path = os.path.join(sequence_path, 'camera')
        lidar_path = os.path.join(sequence_path, 'lidar')

        cur_infos = gen_info_sequence(sequence, sequence_path, pose_file, lidar_path, cam_path, pose_time_tolerance)
        all_infos.extend(cur_infos)
    return all_infos

if __name__ == '__main__':
    info_root = '/home/james/LSY/BOARES/info'
    data_root = '/home/james/LSY/BOARES/'
    pose_time_tolerance = 1.
    
    os.makedirs(info_root, exist_ok=True)
    sequences = ['boreas-2021-09-07-09-35', 'boreas-2021-09-14-20-00']
    
    print("🚀 正在生成带有原厂标定矩阵的 Boreas Info 文件...")
    all_infos = gen_info(data_root, sequences, pose_time_tolerance)
    
    out_file = os.path.join(info_root, 'boreas_train_rainy.pkl')
    with open(out_file, 'wb') as f:
        pickle.dump(all_infos, f)
    print(f"✅ 生成完毕！文件已保存至: {out_file}")