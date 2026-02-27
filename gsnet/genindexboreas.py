import numpy as np
import os
import pickle

def gen_train_index(infos_path, save_path):
    """
    为 Boreas 训练序列生成平铺索引文件。
    不再区分 DB 和 Query，仅提取 [Index, X, Y, Yaw] 供 Triplet Loss 挖掘。
    """
    with open(infos_path, 'rb') as f:
        infos = pickle.load(f)

    index_list = []
    
    print(f"正在读取 Info: {infos_path}")
    for i, info in enumerate(infos):
        # 1. 提取原始 Frame 索引 (在 info.pkl 中的位置)
        frame_idx = i 
        
        # 2. 提取 Ego Pose (X, Y)
        # 注意：Boreas 的 pose 是 [X, Y]，不需要额外切片
        pos = info['lidar_infos']['LIDAR_TOP']['ego_pose']
        
        # 3. 提取 Yaw (航向角)
        yaw = info['cam_infos']['Cam']['yaw']
        
        # 组合为 [i, x, y, yaw]
        index_list.append([frame_idx, pos[0], pos[1], yaw])

    index_array = np.array(index_list, dtype=np.float32)
    
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, index_array)
    
    print(f"✅ 处理完成! 总帧数: {len(index_array)}")
    print(f"💾 索引已保存至: {save_path}")
    return index_array

if __name__ == '__main__':
    # 路径配置
    dataroot = '/home/james/LSY/BOARES/'
    
    # 输入：你刚刚生成的雨天 info 文件
    infos_path = os.path.join(dataroot, 'info', 'boreas_train_rainy.pkl')
    
    # 输出：训练专用索引文件
    save_path = os.path.join(dataroot, 'index', 'boreas_train_rainy_index.npy')
    
    gen_train_index(infos_path, save_path)