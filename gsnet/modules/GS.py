import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import spconv.pytorch as spconv
import random
import numpy as np
import math
from typing import Optional, Dict, Tuple, List

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def build_covariance_3d(scale, quat):
    s = torch.diag_embed(scale + 1e-7)
    q = F.normalize(quat, p=2, dim=-1, eps=1e-8)
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    
    R = torch.zeros(*q.shape[:-1], 3, 3, device=q.device)
    R[..., 0, 0] = 1 - 2 * (j**2 + k**2)
    R[..., 0, 1] = 2 * (i*j - r*k)
    R[..., 0, 2] = 2 * (i*k + r*j)
    R[..., 1, 0] = 2 * (i*j + r*k)
    R[..., 1, 1] = 1 - 2 * (i**2 + k**2)
    R[..., 1, 2] = 2 * (j*k - r*i)
    R[..., 2, 0] = 2 * (i*k - r*j)
    R[..., 2, 1] = 2 * (j*k + r*i)
    R[..., 2, 2] = 1 - 2 * (i**2 + j**2)
    
    return R @ s @ s @ R.transpose(-1, -2)

class UncertaintyNet(nn.Module):
    def __init__(self, input_dim=14):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = self.mlp(x)
        return torch.clamp(out, min=0.1, max=5.0)

class ReliabilityScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, opacity, scale, cov2d_det):
        x = torch.cat([opacity, scale, cov2d_det], dim=-1)
        return self.mlp(x)

class VisualAdapter(nn.Module):
    def __init__(self, dim=384, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim)
        nn.init.constant_(self.up.weight, 0.001)
        nn.init.constant_(self.up.bias, 0.0)

    def forward(self, x):
        return x + self.up(self.act(self.down(x)))

class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, dynamic_img_size=True)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.adapter = VisualAdapter(dim=384, bottleneck=64)

    def forward(self, x):
        B, C, H, W = x.shape
        feat = self.backbone.forward_features(x)
        patch_tokens = feat[:, self.backbone.num_prefix_tokens:, :]
        patch_tokens = self.adapter(patch_tokens)
        h, w = H // 14, W // 14
        return patch_tokens.permute(0, 2, 1).reshape(B, 384, h, w)



import torch
import torch.nn as nn
import torch.nn.functional as F

class ProbabilisticExpectationProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.bottleneck_2d = nn.Sequential(
            nn.Conv2d(384, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=1)
        )
        self.layer_norm = nn.LayerNorm(32)
        self.register_buffer('px_offsets', torch.tensor([
            [-2., -2.], [-2., 0.], [-2., 2.],
            [0., -2.],  [0., 0.],  [0., 2.],
            [2., -2.],  [2., 0.],  [2., 2.]
        ]))

    def forward(self, xyz, cov3d, v_feats, ext, intr, uncert_scale, mask):
        B, N, _ = xyz.shape
        BV, C, H, W = v_feats.shape
        V = BV // B
        dev = xyz.device
        
        v_feats_32 = self.bottleneck_2d(v_feats).view(B, V, 32, H, W)
        pts_homo = torch.cat([xyz, torch.ones(B, N, 1, device=dev)], dim=-1)
        
        sum_f = torch.zeros(B, N, 32, device=dev)
        sum_w = torch.zeros(B, N, 1, device=dev)
        cov2d_det_sum = torch.zeros(B, N, 1, device=dev)
        
        for v in range(V):
            cam_pts = torch.bmm(ext[:, v], pts_homo.transpose(1, 2)).transpose(1, 2)
            
            z_depth = cam_pts[..., 2]
            depth_valid = z_depth > 1.5
            tz = z_depth.clamp(min=1.0)
            
            with torch.amp.autocast(device_type='cuda', enabled=False):
                tx_f, ty_f, tz_f = cam_pts[..., 0].float(), cam_pts[..., 1].float(), tz.float()
                fx = intr[:, v, 0, 0].view(B, 1).float()
                fy = intr[:, v, 1, 1].view(B, 1).float()
                
                J = torch.zeros(B, N, 2, 3, device=dev, dtype=torch.float32)
                J[:, :, 0, 0] = fx / tz_f
                J[:, :, 0, 2] = -(fx * tx_f) / (tz_f**2)
                J[:, :, 1, 1] = fy / tz_f
                J[:, :, 1, 2] = -(fy * ty_f) / (tz_f**2)
                
                R_mat = ext[:, v, :3, :3].unsqueeze(1).float()
                cov3d_cam = R_mat @ cov3d.float() @ R_mat.transpose(-1, -2)
                cov2d = J @ cov3d_cam @ J.transpose(-1, -2)
                cov2d = cov2d * uncert_scale.view(B, N, 1, 1).float()

                eps_eye = torch.eye(2, device=dev).view(1, 1, 2, 2) * 1e-2
                cov2d = cov2d + eps_eye
                
                det = cov2d[:, :, 0, 0] * cov2d[:, :, 1, 1] - cov2d[:, :, 0, 1] * cov2d[:, :, 1, 0]
                det = det.clamp(min=1e-6, max=1e6)
                
                inv_cov2d = torch.zeros_like(cov2d)
                inv_cov2d[:, :, 0, 0] = cov2d[:, :, 1, 1] / det
                inv_cov2d[:, :, 1, 1] = cov2d[:, :, 0, 0] / det
                inv_cov2d[:, :, 0, 1] = -cov2d[:, :, 0, 1] / det
                inv_cov2d[:, :, 1, 0] = -cov2d[:, :, 1, 0] / det
                
                inv_cov2d = inv_cov2d.to(xyz.dtype)
                det_f = det.to(xyz.dtype)

            uv_h = torch.bmm(intr[:, v], cam_pts[:, :, :3].transpose(1, 2)).transpose(1, 2)
            uv = uv_h[:, :, :2] / tz.unsqueeze(-1)
            
            final_valid_mask = mask & depth_valid
            
            sampled_feat_acc = torch.zeros(B, N, 32, device=dev)
            weight_acc = torch.zeros(B, N, 1, device=dev)
            
            for offset in self.px_offsets:
                dx = offset.view(1, 1, 2, 1)
                maha_dist = (dx.transpose(-1, -2) @ inv_cov2d @ dx).squeeze(-1).squeeze(-1)
                prob_w = torch.exp(-0.5 * maha_dist.clamp(max=20.0)) * final_valid_mask.float()
                
                grid_u = (uv[:, :, 0] + offset[0]) / (W - 1.0) * 2.0 - 1.0
                grid_v = (uv[:, :, 1] + offset[1]) / (H - 1.0) * 2.0 - 1.0
                grid = torch.stack([grid_u, grid_v], dim=-1).unsqueeze(2)
                
                sampled = F.grid_sample(
                    v_feats_32[:, v], 
                    grid, 
                    align_corners=False, 
                    padding_mode='zeros'
                ).squeeze(-1).transpose(1, 2)
                
                sampled_feat_acc += sampled * prob_w.unsqueeze(-1)
                weight_acc += prob_w.unsqueeze(-1)
            
            valid_v_mask = final_valid_mask.unsqueeze(-1).float()
            
            norm_sampled = sampled_feat_acc / (weight_acc + 1e-6)
            sum_f += self.layer_norm(norm_sampled) * valid_v_mask
            sum_w += valid_v_mask
            cov2d_det_sum += det_f.unsqueeze(-1) * valid_v_mask
            
        final_f = sum_f / (sum_w + 1e-6)
        final_det = cov2d_det_sum / (sum_w + 1e-6)
        
        return final_f, final_det
class SpconvBackbone(nn.Module):
    def __init__(self, in_c, out_c, voxel_size=0.4, max_range=50.0):
        super().__init__()
        self.vs = voxel_size
        self.max_range = max_range
        self.net = spconv.SparseSequential(
            spconv.SubMConv3d(in_c, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            spconv.SubMConv3d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            spconv.SubMConv3d(64, out_c, 3, padding=1), nn.BatchNorm1d(out_c), nn.ReLU()
        )

    def forward(self, xyz, feat, mask):
        B, N, C = feat.shape
        origin = torch.tensor([-self.max_range, -self.max_range, -self.max_range], device=xyz.device)
        v_coo = ((xyz - origin) / self.vs).long().clamp(min=0, max=1000)
        grid_s = [int(self.max_range * 2 / self.vs) + 1] * 3
        
        b_idx = torch.arange(B, device=xyz.device).view(B, 1, 1).expand(B, N, 1)
        b_coo = torch.cat([b_idx, v_coo], dim=-1)
        
        flat_coo = b_coo.view(-1, 4)
        flat_feat = feat.view(-1, C)
        flat_mask = mask.view(-1)
        
        valid_coo = flat_coo[flat_mask]
        valid_feat = flat_feat[flat_mask]
        
        lin = valid_coo[:, 0] * (1024**3) + valid_coo[:, 1] * (1024**2) + valid_coo[:, 2] * 1024 + valid_coo[:, 3]
        unq_lin, inv = torch.unique(lin, return_inverse=True)
        
        c_b = torch.stack([
            unq_lin // (1024**3),
            (unq_lin // (1024**2)) % 1024,
            (unq_lin // 1024) % 1024,
            unq_lin % 1024
        ], dim=1).to(torch.int32)
        
        n_v = unq_lin.shape[0]
        f_b = torch.zeros(n_v, C, device=xyz.device).scatter_add_(0, inv.unsqueeze(1).expand(-1, C), valid_feat)
        cnt = torch.bincount(inv, minlength=n_v).clamp(min=1.0).unsqueeze(1).float()
        f_b = f_b / cnt
        
        s_tensor = spconv.SparseConvTensor(f_b, c_b, grid_s, B)
        out_s = self.net(s_tensor)
        
        out_f = torch.zeros(B * N, out_s.features.shape[-1], device=xyz.device)
        v_indices = out_s.indices
        out_lin = v_indices[:, 0] * (1024**3) + v_indices[:, 1] * (1024**2) + v_indices[:, 2] * 1024 + v_indices[:, 3]
        
        sort_out_lin, perm = out_lin.sort()
        full_lin = b_coo[:, :, 0] * (1024**3) + b_coo[:, :, 1] * (1024**2) + b_coo[:, :, 2] * 1024 + b_coo[:, :, 3]
        full_lin_flat = full_lin.view(-1)
        
        idx = torch.searchsorted(sort_out_lin, full_lin_flat)
        idx_clamped = idx.clamp(max=sort_out_lin.size(0) - 1)
        valid_map = (sort_out_lin[idx_clamped] == full_lin_flat) & flat_mask
        
        out_f[valid_map] = out_s.features[perm[idx_clamped[valid_map]]]
        return out_f.view(B, N, -1) * mask.unsqueeze(-1)

class CrossModalTransformerBlock(nn.Module):
    def __init__(self, dim=256, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.norm1_q = nn.LayerNorm(dim)
        self.norm1_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, q_feat, kv_feat, mask):
        q_norm = self.norm1_q(q_feat)
        kv_norm = self.norm1_kv(kv_feat)
        key_padding_mask = (~mask).contiguous()
        
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
                attn_out, _ = self.cross_attn(
                    query=q_norm, 
                    key=kv_norm, 
                    value=kv_norm, 
                    key_padding_mask=key_padding_mask,
                    need_weights=False 
                )
                x = self.norm2(q_feat + attn_out.to(q_feat.dtype))
                x = x + self.mlp(x)
        return x * mask.unsqueeze(-1)

class PointTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x, mask):
        key_padding_mask = (~mask).contiguous()
        x1 = self.norm1(x).contiguous()
        
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
                attn_out, _ = self.attn(
                    query=x1, 
                    key=x1, 
                    value=x1, 
                    key_padding_mask=key_padding_mask,
                    need_weights=False
                )
                x = x + attn_out.to(x.dtype)
                x2 = self.norm2(x).contiguous()
                x = x + self.mlp(x2)
        return x * mask.unsqueeze(-1)

class GaussianSpatialEncoder(nn.Module):
    def __init__(self, num_heads=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(13, 32),
            nn.GELU(),
            nn.Linear(32, num_heads)
        )

    def forward(self, token_xyz, point_xyz, scale, cov3d):
        B, K, _ = token_xyz.shape
        B, N, _ = point_xyz.shape

        delta_xyz = point_xyz.unsqueeze(1) - token_xyz.unsqueeze(2)
        dist = torch.norm(delta_xyz, dim=-1, keepdim=True)
        direction = delta_xyz / (dist + 1e-6)

        s_expand = scale.unsqueeze(1).expand(B, K, N, 3)

        cov_flat = torch.stack([
            cov3d[..., 0, 0], cov3d[..., 0, 1], cov3d[..., 0, 2],
            cov3d[..., 1, 1], cov3d[..., 1, 2], cov3d[..., 2, 2]
        ], dim=-1)
        cov_expand = cov_flat.unsqueeze(1).expand(B, K, N, 6)

        geo_feat = torch.cat([dist, direction, s_expand, cov_expand], dim=-1)
        bias = self.mlp(geo_feat)
        
        return bias.permute(0, 3, 1, 2)

class GaussianAwareAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q, k, v, bias, mask):
        B, K_len, D = q.shape
        _, N_len, _ = k.shape

        Q = self.q_proj(q).view(B, K_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(k).view(B, N_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(v).view(B, N_len, self.num_heads, self.head_dim).transpose(1, 2)

        mask_bool = mask.view(B, 1, 1, N_len)
        attn_mask = torch.zeros_like(bias)
        attn_mask.masked_fill_(~mask_bool, -10000.0)
        total_bias = bias + attn_mask

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=total_bias)
            out = out.transpose(1, 2).reshape(B, K_len, D)
            return self.out_proj(out)

class PerceiverLayer(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.norm1_q = nn.LayerNorm(dim)
        self.norm1_kv = nn.LayerNorm(dim)
        self.cross_attn = GaussianAwareAttention(dim, num_heads)

        self.norm2 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x, context, bias, mask):
        q = self.norm1_q(x)
        kv = self.norm1_kv(context)
        ca_out = self.cross_attn(q, kv, kv, bias, mask)
        x = x + ca_out

        sa_in = self.norm2(x)
        sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
        x = x + sa_out

        x = x + self.mlp(self.norm3(x))
        return x

class IterativePerceiverAggregator(nn.Module):
    def __init__(self, dim=256, num_tokens=16, num_layers=4, num_heads=8, output_dim=256):
        super().__init__()
        self.num_tokens = num_tokens
        self.scene_tokens = nn.Parameter(torch.randn(1, num_tokens, dim))
        self.token_xyz = nn.Parameter(torch.randn(1, num_tokens, 3))

        self.spatial_encoder = GaussianSpatialEncoder(num_heads)

        self.layers = nn.ModuleList([
            PerceiverLayer(dim, num_heads) for _ in range(num_layers)
        ])

        self.out_mlp = nn.Sequential(
            nn.Linear(num_tokens * dim, dim),
            nn.GELU(),
            nn.Linear(dim, output_dim)
        )

    def forward(self, f_refined, point_xyz, scale, cov3d, mask):
        B = f_refined.shape[0]
        tokens = self.scene_tokens.expand(B, -1, -1)
        t_xyz = self.token_xyz.expand(B, -1, -1)

        bias = self.spatial_encoder(t_xyz, point_xyz, scale, cov3d)

        for layer in self.layers:
            tokens = layer(tokens, f_refined, bias, mask)

        flat_tokens = tokens.reshape(B, -1)
        out = self.out_mlp(flat_tokens)
        return F.normalize(out, p=2, dim=-1, eps=1e-8)

class GaussianFusionNet(nn.Module):
    def __init__(self, hidden_dim=256, output_dim=256, max_range=50.0):
        super().__init__()
        self.max_range = max_range
        self.visual_enc = VisualEncoder()
        self.uncert_net = UncertaintyNet()
        self.proj_layer = ProbabilisticExpectationProjection() 
        self.spconv_enc = SpconvBackbone(14, hidden_dim, max_range=max_range)
        
        self.vis_fuse_proj = nn.Sequential(
            nn.Linear(32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.reliability_scorer = ReliabilityScorer()
        self.cross_modal_fusion = CrossModalTransformerBlock(dim=hidden_dim, num_heads=8)
        self.point_transformer = PointTransformerBlock(dim=hidden_dim, num_heads=4)
        
        self.perceiver_aggregator = IterativePerceiverAggregator(
            dim=hidden_dim, num_tokens=16, num_layers=4, output_dim=output_dim
        )

    def forward(self, batch):
        g, img, ext, intr = batch['gaussians'], batch['images'], batch['extrinsics'], batch['intrinsics']
        B, V, C, H, W = img.shape
        mask = g.abs().sum(-1) > 1e-5
        
        xyz = g[:, :, :3]
        
        # --- 打印 1: 检查原始坐标均值 (确认是否是中心化导致的梯度问题) ---
        if torch.isnan(xyz).any():
            print("\n❌ [NaN] Input XYZ already contains NaN!")
        xyz_mean_val = xyz.mean(dim=(0, 1))
        if xyz_mean_val.abs().max() > 1000:
            print(f"\n⚠️ [Large Coordinates] XYZ mean is very large: {xyz_mean_val.tolist()}")

        scale = torch.clamp(g[:, :, 4:7], 0.01, 10.0)
        quat = g[:, :, 7:11]
        
        cov3d = build_covariance_3d(scale, quat)
        
        v_feats = self.visual_enc(img.view(B * V, C, H, W))
        uncert_scale = self.uncert_net(g)
        
        v_32, avg_cov2d_det = self.proj_layer(xyz, cov3d, v_feats, ext, intr, uncert_scale, mask)
        
        # --- 打印 2: 检查投影层后的特征 ---
        if torch.isnan(v_32).any():
            print("\n❌ [NaN] v_32 (after proj_layer) contains NaN!")

        f_vis_prob = self.vis_fuse_proj(v_32)
        
        xyz_centered = xyz - xyz.mean(dim=1, keepdim=True)
        
        f_geo_input = torch.cat([xyz_centered, g[:, :, 3:]], dim=-1)
        f_geo = self.spconv_enc(xyz_centered, f_geo_input, mask)
        
        opacity = torch.clamp(g[:, :, 11:12], 0.0, 1.0)
        conf = self.reliability_scorer(opacity, scale, avg_cov2d_det)
        
        # --- 打印 3: 检查融合权重 ---
        if torch.isnan(conf).any():
            print("\n❌ [NaN] Reliability conf is NaN!")

        f_vis_gated = f_vis_prob * conf
        f_geo_gated = f_geo * (1.0 - conf)
        
        f_refined = self.cross_modal_fusion(q_feat=f_geo_gated, kv_feat=f_vis_gated, mask=mask)
        f_refined = self.point_transformer(f_refined, mask)
        
        embedding = self.perceiver_aggregator(f_refined, xyz, scale, cov3d, mask=mask)
        
        # --- 打印 4: 检查最终 Embedding ---
        if torch.isnan(embedding).any():
            print("\n❌ [NaN] Final Embedding is NaN!")
            
        return embedding