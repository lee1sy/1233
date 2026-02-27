import os
import torch
import pickle
import numpy as np
import faiss
from torch.utils.data import DataLoader, ConcatDataset
from tools.runner import Trainer
from tools.utils import load_config, check_dir
from modules.GS import GaussianFusionNet
from dataset.NuScenesDataset import JointDrivingDataset, custom_collate_fn, _pad_and_batch_frames

class EvalDataset(JointDrivingDataset):
    def __init__(self, infos, database_path, query_path, data_root, gaussian_dir, nonTrivPosDistThres=9.0, resize=(322, 574)):
        db_poses = np.load(database_path)
        query_poses = np.load(query_path)
        dataset_poses = np.concatenate([db_poses, query_poses], axis=0)
        aligned_infos = [infos[int(pose[0])] for pose in dataset_poses]
        
        super().__init__(infos=aligned_infos, dataset_poses=dataset_poses, data_root=data_root, 
                         gaussian_dir=gaussian_dir, is_train=False, posDistThr=0.0, 
                         nonTrivPosDistThres=nonTrivPosDistThres, resize=resize)
        
        self.num_db = len(db_poses)
        self.num_query = len(query_poses)
        self.positives = None

    def getPositives(self):
        if self.positives is None:
            db_coords = self.dataset_poses[:self.num_db, 1:3].astype(np.float32)
            query_coords = self.dataset_poses[self.num_db:, 1:3].astype(np.float32)
            index = faiss.IndexFlatL2(2)
            index.add(db_coords)
            radius_sq = self.nonTrivPosDistThres ** 2
            lims, D, I = index.range_search(query_coords, radius_sq)
            self.positives = []
            for i in range(self.num_query):
                start, end = lims[i], lims[i+1]
                self.positives.append(np.sort(I[start:end]))
        return self.positives

    def __getitem__(self, index):
        return self._get_frame(index)

def eval_collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch) == 0:
        return None
    return _pad_and_batch_frames(batch)

def main():
    cfg = load_config('config/config.yaml')

    nu_cfg = cfg['data']['nuscenes']
    bo_cfg = cfg['data']['boreas']

    nonTrivPosDistThres = cfg['runner']['nonTrivPosDistThres']
    posDistThr = cfg['runner']['posDistThr']
    margin = cfg['runner']['margin']
    resize = tuple(cfg['runner']['resize'])
    lr = cfg['runner']['lr']
    step_size = cfg['runner']['step_size']
    gamma = cfg['runner']['gamma']
    num_epochs = cfg['runner']['num_epochs']
    num_workers_train = cfg['runner']['num_workers_train']
    num_workers_test = cfg['runner']['num_workers_test']
    resume_path = cfg['runner'].get('resume_path', None)
    log = cfg['runner']['log']
    resume_scheduler = cfg['runner']['resume_scheduler']

    ckpt_dir = cfg['runner']['ckpt_dir']
    result_dir = cfg['runner']['result_dir']
    log_dir = cfg['runner']['log_dir']

    check_dir(ckpt_dir, result_dir, log_dir)

    print("Loading NuScenes Data...")
    with open(nu_cfg['info_path'], 'rb') as f:
        nu_infos = pickle.load(f)
    
    nu_db_poses = np.load(nu_cfg['database_path'])
    nu_query_poses = np.load(nu_cfg['train_query_path'])
    nu_train_poses = np.concatenate([nu_db_poses, nu_query_poses], axis=0)
    nu_train_infos = [nu_infos[int(pose[0])] for pose in nu_train_poses]

    nu_train_set = JointDrivingDataset(
        infos=nu_train_infos, dataset_poses=nu_train_poses, data_root=nu_cfg['data_root_dir'],
        gaussian_dir=nu_cfg['gaussian_path'], is_train=True, posDistThr=posDistThr, 
        nonTrivPosDistThres=nonTrivPosDistThres, resize=resize
    )

    print("Loading Boreas Data...")
    with open(bo_cfg['info_path'], 'rb') as f:
        bo_infos = pickle.load(f)
        
    bo_train_poses = np.load(bo_cfg['train_index_path'])
    bo_train_infos = [bo_infos[int(pose[0])] for pose in bo_train_poses]

    bo_train_set = JointDrivingDataset(
        infos=bo_train_infos, dataset_poses=bo_train_poses, data_root=bo_cfg['data_root_dir'],
        gaussian_dir=bo_cfg['gaussian_path'], is_train=True, posDistThr=posDistThr, 
        nonTrivPosDistThres=nonTrivPosDistThres, resize=resize
    )

    train_set = ConcatDataset([nu_train_set, bo_train_set])
    train_batch_size = cfg['runner'].get('batch_size', 2) 
    
    train_loader = DataLoader(
        dataset=train_set, batch_size=train_batch_size, shuffle=True, 
        collate_fn=custom_collate_fn, num_workers=num_workers_train, drop_last=True
    )

    print("Initializing Validation Set...")
    whole_val_set = EvalDataset(
        infos=nu_infos, database_path=nu_cfg['database_path'], 
        query_path=nu_cfg['val_query_path'], data_root=nu_cfg['data_root_dir'],
        gaussian_dir=nu_cfg['gaussian_path'], nonTrivPosDistThres=nonTrivPosDistThres, resize=resize
    )
    
    whole_val_loader = DataLoader(
        dataset=whole_val_set, batch_size=train_batch_size, shuffle=False, 
        collate_fn=eval_collate_fn, num_workers=num_workers_test
    )

    model = GaussianFusionNet(hidden_dim=256, output_dim=256, max_range=100.0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    trainer = Trainer(
        model=model, train_loader=train_loader, whole_train_loader=None, 
        whole_val_set=whole_val_set, whole_val_loader=whole_val_loader, 
        device=device, num_epochs=num_epochs, resume_path=resume_path, 
        log=log, log_dir=log_dir, ckpt_dir=ckpt_dir,
        resume_scheduler=resume_scheduler, lr=lr, step_size=step_size, 
        gamma=gamma, margin=margin, nonTrivPosDistThres=nonTrivPosDistThres
    )
    
    trainer.train()

if __name__ == '__main__':
    main()