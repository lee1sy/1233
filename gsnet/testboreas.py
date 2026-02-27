#!/usr/bin/env python3

import os
import sys
import torch
import faiss
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

# -----------------------------------------------------------------------------
# 1. 尝试导入模块
# 确保你的工程目录结构正确，或者在项目根目录下运行此脚本
# -----------------------------------------------------------------------------
try:
    # 你的 Dataset 文件名是 boreas_dataset.py，类名 QueryDataset
    from Boreas.boreas_dataset import QueryDataset
    # 你的模型文件名是 LCRFusionGCNExp.py，类名 GaussianFusionNet
    from modules.GS import GaussianFusionNet
except ImportError as e:
    print("❌ 导入错误：找不到 dataset 或 modules。")
    print(f"   请确保你在项目根目录运行，并且目录包含 dataset/ 和 modules/ 文件夹。")
    print(f"   报错详情: {e}")
    sys.exit(1)

# 设置打印选项
sys.maxsize = 3000
np.set_printoptions(threshold=sys.maxsize)


class Tester:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"⚡ 使用设备: {self.device}")

        # ================= 配置区域 (已根据你提供的信息填好) =================
        self.cfg = {
            # 1. 数据路径
            'info_path': '/home/james/LSY/BOARES/info/boreas-2021-09-14-20-00.pkl',
            'gaussian_root': '/home/james/LSY/11/boreas/',
            
            # 2. Index 路径 (用于划分 Database 和 Query)
            'db_index': '/home/james/LSY/BOARES/index/boreas_infos-2021-09-14-20-00_db.npy',
            'query_index': '/home/james/LSY/BOARES/index/boreas_infos-2021-09-14-20-00_test_query.npy',
            
            # 3. 权重路径
            'checkpoint': '/home/james/LSY/GSNET/weights/LCPR_epoch_16.pth.tar',
            
            # 4. 参数
            'batch_size': 8,      # 如果显存不够，改小这个
            'num_workers': 8,
            'output_dim': 256,    # 默认参数
            'pos_dist_thr': 25.0  # 判定成功的距离阈值(米)，通常设为 25m
        }
        # ===================================================================

        # 初始化步骤
        self._check_paths()
        self.model = self._build_model()
        self.dataloader, self.dataset = self._build_dataloader()

    def _check_paths(self):
        """检查所有文件是否存在，避免跑一半报错"""
        required_files = [
            self.cfg['info_path'], 
            self.cfg['db_index'], 
            self.cfg['query_index'], 
            self.cfg['checkpoint']
        ]
        for f in required_files:
            if not os.path.exists(f):
                print(f"❌ 错误：找不到文件 -> {f}")
                sys.exit(1)
        print("✅ 路径检查通过。")

    def _build_model(self):
        print("🏗️  正在初始化模型 (GaussianFusionNet)...")
        # 使用默认参数初始化
        model = GaussianFusionNet(
            visual_dim=64,
            gaussian_dim=14,
            hidden_dim=256,
            netvlad_clusters=64,
            netvlad_dim=128,
            output_dim=self.cfg['output_dim']
        )
        
        # 加载权重
        print(f"📥 加载权重: {self.cfg['checkpoint']}")
        checkpoint = torch.load(self.cfg['checkpoint'], map_location=self.device)
        
        # 兼容 runner 保存的 'net' 或其它脚本的 'state_dict'
        state_dict = checkpoint.get('net', checkpoint.get('state_dict', checkpoint))
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
            
        # 加载参数 (strict=False 允许忽略一些无关参数，如 loss function 的参数)
        model.load_state_dict(new_state_dict, strict=False)
        model.to(self.device)
        model.eval()
        return model

    def _build_dataloader(self):
        print("📂 正在加载数据集 (QueryDataset)...")
        # 注意：这里我们传入 Index 路径，Dataset 会自动拼接数据
        dataset = QueryDataset(
            info_root=[self.cfg['info_path']],
            bev_dataset_root=None, # 占位
            database_root_list=[self.cfg['db_index']], # 数据库索引
            query_root_list=[self.cfg['query_index']],    # 查询索引
            non_triv_pos_dist_thres=self.cfg['pos_dist_thr'],
            pos_rot_thres=None,
            l_enable=True, # 必须开
            c_enable=True, # 必须开
            r_enable=False,
            gaussian_root=self.cfg['gaussian_root'], # 你的高斯路径
            resize=[322, 574] # 你的默认尺寸
        )
        
        loader = DataLoader(
            dataset,
            batch_size=self.cfg['batch_size'],
            shuffle=False, # 测试严禁 shuffle
            num_workers=self.cfg['num_workers'],
            pin_memory=True
        )
        
        print(f"📊 数据集就绪: Database={dataset.num_db} 帧, Query={dataset.num_query} 帧")
        return loader, dataset

    def run_test(self):
        print("\n🚀 开始特征提取...")
        
        db_features = []
        query_features = []
        
        with torch.no_grad():
            # 遍历数据加载器
            for i, batch in enumerate(tqdm(self.dataloader, desc="Inference")):
                # 1. 整理数据 (将字典里的 tensor 移到 GPU)
                input_batch = {}
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        input_batch[k] = v.to(self.device)
                    else:
                        input_batch[k] = v
                
                outputs = self.model(input_batch)
                feats = outputs['embedding']
                feats = torch.nn.functional.normalize(feats, p=2, dim=1)
                batch_feats = feats.cpu().numpy()
                
                # 3. 分离 Database 和 Query
                # Dataset 内部是将 DB 排在前面，Query 排在后面
                for idx_in_batch in range(batch_feats.shape[0]):
                    global_idx = i * self.cfg['batch_size'] + idx_in_batch
                    
                    if global_idx < self.dataset.num_db:
                        db_features.append(batch_feats[idx_in_batch])
                    else:
                        query_features.append(batch_feats[idx_in_batch])

        # 转换为 numpy 数组
        db_features = np.array(db_features).astype('float32')
        query_features = np.array(query_features).astype('float32')
        
        print(f"✅ 特征提取完成. DB shape: {db_features.shape}, Query shape: {query_features.shape}")
        
        # 开始评估
        self._evaluate(db_features, query_features)

    def _evaluate(self, db_feats, query_feats):
        print("\n🔍 正在构建 FAISS 索引并搜索...")
        
        faiss_index = faiss.IndexFlatL2(self.cfg['output_dim'])
        faiss_index.add(db_feats)
        num_db = db_feats.shape[0]
        k_search = min(num_db, max(20, max(1, int(num_db * 0.01))))
        D, I = faiss_index.search(query_feats, k_search)
        
        print("📈 正在计算 Recall 指标...")
        # 获取真值 (Ground Truth)
        # get_positives 返回的是一个列表，每个元素是该 Query 对应的正确 Database 索引列表
        gt = self.dataset.get_positives()
        
        # 统计指标
        top_k = [1, 5, 10, 20]
        # Top-1% 的数量
        top_1_percent = max(1, int(self.dataset.num_db * 0.01))
        top_k.append(top_1_percent)
        
        correct = np.zeros(len(top_k))
        num_valid_queries = 0
        
        for i in range(len(query_feats)):
            if len(gt[i]) == 0:
                continue
            num_valid_queries += 1
            retrieved_indices = I[i]
            for k_idx, k in enumerate(top_k):
                n_retrieve = min(k, len(retrieved_indices))
                if n_retrieve <= 0:
                    continue
                if np.any(np.in1d(retrieved_indices[:n_retrieve], gt[i])):
                    correct[k_idx] += 1
        
        if num_valid_queries == 0:
            print("⚠️ 无有效 Query（所有 Query 的 GT 为空），跳过 Recall 计算。")
            return
        recalls = (correct / num_valid_queries) * 100.0

        print("=" * 40)
        print("       BOREAS 测试结果报告")
        print("=" * 40)
        print(f"Recall@1:    {recalls[0]:.2f}%")
        print(f"Recall@5:    {recalls[1]:.2f}%")
        print(f"Recall@10:   {recalls[2]:.2f}%")
        print(f"Recall@20:   {recalls[3]:.2f}%")
        print(f"Recall@1%:   {recalls[4]:.2f}% (Top {top_1_percent})")
        print("=" * 40)


if __name__ == "__main__":
    tester = Tester()
    tester.run_test()