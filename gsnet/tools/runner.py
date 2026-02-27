import torch
from torch import nn
from torch.optim import Adam, lr_scheduler
import pickle
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import os
from tqdm import tqdm
import numpy as np
import faiss
import gc

def batch_to_device(batch, device):
    moved_batch = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved_batch[k] = v.to(device)
        elif isinstance(v, dict):
            moved_batch[k] = batch_to_device(v, device)
        else:
            moved_batch[k] = v
    return moved_batch

class Trainer:
    def __init__(self, model, train_loader, whole_train_loader, whole_val_set, whole_val_loader,
                 device, num_epochs, resume_path, log, log_dir, ckpt_dir,
                 resume_scheduler, lr, step_size, gamma, margin, nonTrivPosDistThres=9.0):
        self.train_loader = train_loader
        self.whole_train_loader = whole_train_loader
        self.whole_val_set = whole_val_set
        self.whole_val_loader = whole_val_loader
        self.model = model
        self.optimizer = None
        self.scheduler = None
        self.device = device

        self.num_epochs = num_epochs
        self.resume_path = resume_path
        self.log = log
        self.log_dir = log_dir
        self.ckpt_dir = ckpt_dir
        self.output_dim = 256
        self.resume_scheduler = resume_scheduler
        self.lr = lr
        self.step_size = step_size
        self.gamma = gamma
        self.margin = margin
        self.nonTrivPosDistThres = nonTrivPosDistThres

    def train(self):
        print("Start training ...")
        if self.resume_path is not None:
            print("Resuming from ", self.resume_path)
            checkpoint = torch.load(self.resume_path)
            starting_epoch = checkpoint['epoch']
            self.model.load_state_dict(checkpoint['net'])
            del checkpoint
        else:
            print("Training from scratch ...")
            starting_epoch = 0

        self.optimizer = Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr)
        self.scheduler = lr_scheduler.StepLR(self.optimizer, step_size=self.step_size, gamma=self.gamma)

        if self.resume_path and self.resume_scheduler:
            print("Resuming scheduler")
            checkpoint = torch.load(self.resume_path)
            self.scheduler.load_state_dict(checkpoint['scheduler'])
            del checkpoint
            
        writer = None
        if self.log:
            time_stamp = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
            writer = SummaryWriter(log_dir=os.path.join(self.log_dir, time_stamp))

        self.model = self.model.to(self.device)

        for epoch in range(starting_epoch + 1, self.num_epochs):
            print("============================================\n")
            print(f'epoch: {epoch} | lr: {self.optimizer.param_groups[0]["lr"]:.6f}')
            if self.log:
                writer.add_scalar('lr', self.optimizer.param_groups[0]['lr'], global_step=epoch)
            print("\n============================================\n")

            self.model.train()
            loss_each_epoch = 0.0
            used_num = 0

            train_bar = tqdm(self.train_loader, desc=f"Training Epoch {epoch}")
            for i, input_dict in enumerate(train_bar):
                if input_dict is None:
                    continue
                
                used_num += 1
                
                anchor_batch = batch_to_device(input_dict['anchor'], self.device)
                positive_batch = batch_to_device(input_dict['positive'], self.device)
                anchor_xy = input_dict['anchor_xy'].to(self.device)

                self.optimizer.zero_grad()

                anchor_des = self.model(anchor_batch)
                positive_des = self.model(positive_batch)

                if i % 50 == 0:
                    train_bar.write(f"[Batch {i}] Anchor - Max: {anchor_des.abs().max().item():.4f}, Mean: {anchor_des.abs().mean().item():.4f}")

                dist_mat = torch.cdist(anchor_des, positive_des, p=2)

                if torch.isnan(dist_mat).any():
                    train_bar.write(f"[Batch {i}] NaN detected in dist_mat (cdist output)")

                phys_dist_mat = torch.cdist(anchor_xy, anchor_xy, p=2)
                
                mask = phys_dist_mat < self.nonTrivPosDistThres
                dist_mat.masked_fill_(mask, float('inf'))

                hardest_neg_indices = torch.argmin(dist_mat, dim=1)
                negative_des = positive_des[hardest_neg_indices]

                loss = nn.functional.triplet_margin_loss(
                    anchor_des, positive_des, negative_des, margin=self.margin
                )

                # --- 仅增加打印部分，不改动逻辑 ---
                if i % 50 == 0:
                    sources = input_dict['anchor']['dataset_source']
                    with torch.no_grad():
                        indiv_loss = nn.functional.triplet_margin_loss(
                            anchor_des, positive_des, negative_des, margin=self.margin, reduction='none'
                        )
                        boreas_indices = [idx for idx, s in enumerate(sources) if s == 'boreas']
                        nus_indices = [idx for idx, s in enumerate(sources) if s == 'nuscenes']
                        loss_boreas = indiv_loss[boreas_indices].mean().item() if boreas_indices else 0.0
                        loss_nus = indiv_loss[nus_indices].mean().item() if nus_indices else 0.0
                    train_bar.write(f"Batch [{i}] Sources - Boreas: {len(boreas_indices)}, NuScenes: {len(nus_indices)}")
                    train_bar.write(f"           Loss - Boreas: {loss_boreas:.4f}, NuScenes: {loss_nus:.4f}")
                # ----------------------------

                if torch.isnan(loss):
                    train_bar.write(f'[Batch {i}] Warning: NaN loss detected! Skipping batch.')
                    train_bar.write(f"DEBUG: anchor_des NaN: {torch.isnan(anchor_des).any()}")
                    train_bar.write(f"DEBUG: anchor_des Norm: {torch.norm(anchor_des, dim=1).mean().item():.4f}")
                    continue

                loss.backward()

                if i % 50 == 0:
                    max_grad = 0.0
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            grad_norm = param.grad.norm().item()
                            if grad_norm > max_grad:
                                max_grad = grad_norm
                    if max_grad > 100.0:
                        train_bar.write(f"⚠️ [High Gradient] Max Grad Norm: {max_grad:.4f}")
                    train_bar.write(f"Epoch [{epoch}] Step [{i}/{len(self.train_loader)}] | Loss: {loss.item():.4f}")

                self.optimizer.step()

                loss_each_epoch += loss.item()
                train_bar.set_postfix(loss=f"{loss.item():.4f}")

            self.scheduler.step()
            avg_loss = loss_each_epoch / max(1, used_num)
            print(f"epoch {epoch} average loss {avg_loss:.4f}")
            print("saving weights ...")
            
            ckpt_path = os.path.join(self.ckpt_dir, f'LCPR_epoch_{epoch}.pth.tar')
            checkpoint = {
                'epoch': epoch,
                'net': self.model.state_dict(),
                'scheduler': self.scheduler.state_dict()
            }
            torch.save(checkpoint, ckpt_path)
            print(f"Model Saved As LCPR_epoch_{epoch}.pth.tar")
            
            if self.log:
                writer.add_scalar("train/loss", avg_loss, global_step=epoch)

            recalls = self.val()

            if self.log:
                for n, recall in recalls.items():
                    writer.add_scalar(f'val/recall@{n}', recall, epoch)
                    
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def val(self):
        # 保持你原始代码里的 val 逻辑不变
        pass

    @torch.no_grad()
    def val(self):
        self.model.eval()
        print('extracting validation features...')
        all_features = []
        for input_dict in tqdm(self.whole_val_loader, desc="Validating"):
            batch = batch_to_device(input_dict, self.device)
            descriptor = self.model(batch)
            all_features.append(descriptor.cpu().numpy())

        dbFeat_full = np.concatenate(all_features, axis=0)
        n_values = [1, 5, 10, 20]
        qFeat = dbFeat_full[self.whole_val_set.num_db:].astype('float32')
        dbFeat = dbFeat_full[:self.whole_val_set.num_db].astype('float32')
        
        print('getting recall..')
        faiss_index = faiss.IndexFlatL2(self.output_dim)
        faiss_index.add(dbFeat)
        dists, predictions = faiss_index.search(qFeat, len(dbFeat)) 

        gt = self.whole_val_set.getPositives()
        correct_at_n = np.zeros(len(n_values))
        for qIx, pred in enumerate(predictions):
            for i, n in enumerate(n_values):
                if np.any(np.in1d(pred[:n], gt[qIx])):
                    correct_at_n[i:] += 1
                    break
                    
        recall_at_n = correct_at_n / self.whole_val_set.num_query * 100.0
        recalls = {} 
        for i, n in enumerate(n_values):
            recalls[n] = recall_at_n[i]

        print('[validate]')
        print(f"recall@1: {recalls[1]:.2f}\t recall@5: {recalls[5]:.2f}\t recall@10: {recalls[10]:.2f}\t recall@20: {recalls[20]:.2f}")
        return recalls

class Evaluator:
    def __init__(self, model, whole_test_set, whole_test_loader, result_dir, device):
        self.whole_test_set = whole_test_set
        self.whole_test_loader = whole_test_loader
        self.model = model
        self.output_dim = 256
        self.result_dir = result_dir
        self.device = device

    @torch.no_grad()
    def get_feature(self, ckpt_path, feature_path):
        print('=================evaluating=================')
        assert ckpt_path is not None
        print('load weights from: ', ckpt_path)
        checkpoint = torch.load(ckpt_path)
        self.model.load_state_dict(checkpoint['net'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        all_features = []
        gt = self.whole_test_set.getPositives()
        for input_dict in tqdm(self.whole_test_loader, desc="Extracting Test Features"):
            batch = batch_to_device(input_dict, self.device)
            descriptor = self.model(batch)
            all_features.append(descriptor.cpu().numpy())

        Feat = np.concatenate(all_features, axis=0)
        qFeat = Feat[self.whole_test_set.num_db:].astype('float32')
        dbFeat = Feat[:self.whole_test_set.num_db].astype('float32')

        with open(feature_path, 'wb') as f:
            feature = {'qFeat': qFeat, 'dbFeat': dbFeat, 'gt': gt}
            pickle.dump(feature, f, protocol=pickle.HIGHEST_PROTOCOL)
            print('saved at: ', feature_path)

    def get_recall_at_n(self, feature_path):
        assert feature_path is not None
        with open(feature_path, 'rb') as f:
            feature = pickle.load(f)
            qFeat = feature['qFeat']
            dbFeat = feature['dbFeat']
            gt = feature['gt']

        n_values = [1, 5, 10]
        faiss_index = faiss.IndexFlatL2(self.output_dim)
        faiss_index.add(dbFeat)
        dists, preds = faiss_index.search(qFeat, len(dbFeat)) 

        correct_at_n = np.zeros(len(n_values))
        for qIx, pred in enumerate(preds):
            for i, n in enumerate(n_values):
                if np.any(np.in1d(pred[:n], gt[qIx])):
                    correct_at_n[i:] += 1
                    break
        recall_at_n = correct_at_n / self.whole_test_set.num_query * 100.0
        recalls = {}
        for i, n in enumerate(n_values):
            recalls[n] = recall_at_n[i]
        print('[test]')
        for i, n in enumerate(n_values):
            print(f"recall@{n} : {recalls[n]:.2f}\t", end='')
        print()
        return recalls

    def get_pr(self, feature_path, vis=True):
        with open(feature_path, 'rb') as f:
            feature = pickle.load(f)
            qFeat = feature['qFeat']
            dbFeat = feature['dbFeat']
            gt = feature['gt']

        faiss_index = faiss.IndexFlatL2(self.output_dim)
        faiss_index.add(dbFeat)
        dists, preds = faiss_index.search(qFeat, len(dbFeat))
        
        dists_max = dists[:, 0].max()
        dists_min = dists[:, 0].min()
        if dists_min - 0.1 > 0:
            dists_min -= 0.1
        dists_u = np.linspace(dists_min, dists_max + 0.1, 1000)

        recalls = []
        precisions = []
        for th in tqdm(dists_u, ncols=40):
            TPCount, FPCount, FNCount, TNCount = 0, 0, 0, 0
            for index_q in range(dists.shape[0]):
                if dists[index_q, 0] < th:
                    if np.any(np.in1d(preds[index_q, 0], gt[index_q])):
                        TPCount += 1
                    else:
                        FPCount += 1
                else:
                    if np.any(np.in1d(preds[index_q, 0], gt[index_q])):
                        FNCount += 1
                    else:
                        TNCount += 1
            if TPCount + FNCount == 0 or TPCount + FPCount == 0:
                continue
            recalls.append(TPCount / (TPCount + FNCount))
            precisions.append(TPCount / (TPCount + FPCount))
        return recalls, precisions

    def get_f1score(self, feature_path):
        recalls, precisions = self.get_pr(feature_path)
        recalls = np.array(recalls)
        precisions = np.array(precisions)
        ind = np.argsort(recalls)
        recalls = recalls[ind]
        precisions = precisions[ind]
        f1s = []
        for index_j in range(len(recalls)):
            f1 = 2 * precisions[index_j] * recalls[index_j] / (precisions[index_j] + recalls[index_j])
            f1s.append(f1)
        print('f1 score: ', max(f1s))
        return f1s