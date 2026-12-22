import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
import monai
import monai.transforms as transforms


HIERARCHY_MAPPING = {
    "adrenal_glands": [1, 2],
    "autochthon muscles": [4, 5],
    "clavicles": [7, 8],
    "femurs": [13, 14],
    "gluteus muscles": [16, 17, 18, 19, 20, 21],
    "hips": [27, 28],
    "humerus": [29, 30],
    "iliac arteries": [31, 32],
    "iliac veins": [33, 34],
    "iliopsoas muscles": [35, 36],
    "kidneys": [38, 39],
    "lungs": [41, 42, 43, 44, 45],
    "scapulas": [74, 75],
    "vertebrae_C": [81, 82, 83, 84, 85, 86, 87],
    "vertebrae_T": [93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104],
    "vertebrae_L": [88, 89, 90, 91, 92],
    "heart": [22, 23, 24, 25, 26],
    "brain and face": [6, 12],
    "vessels": [31, 32, 48, 33, 34, 37, 47, 3],
    "abdominal organs": [40, 15, 38, 39, 46, 77, 78, 76, 9, 80],
    "thoracic organs": [22, 23, 24, 25, 26, 41, 42, 43, 44, 45, 11],
    "organs": [1, 2, 6, 9, 10, 11, 15, 38, 39, 40, 41, 42, 43, 44, 45, 46, 76, 77, 78, 79, 80, 12],
    "vertebraes": [81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104],
    "muscles": [4, 5, 16, 17, 18, 19, 20, 21, 35, 36],
    "ribs": [49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72],
    "bones": [
        7, 8, 13, 14, 27, 28, 29, 30, 73, 74, 75,
        81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72,
    ],
    "cardiovascular system": [3, 22, 23, 24, 25, 26, 31, 32, 33, 34, 37, 47, 48],
    "gastrointestinal tract": [9, 10, 11, 76, 78],
    "respiratory system": [41, 42, 43, 44, 45, 79],
    "urinary system": [38, 39, 80],
    "digestive system": [11, 78, 76, 9, 15, 46],
    "musculoskeletal system": [
        4, 5, 16, 17, 18, 19, 20, 21, 35, 36, 7, 8, 13, 14, 27, 28, 29, 30,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72,
        73, 74, 75, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104,
    ],
}

PART_5_GROUPS = {
    "organs": [77, 39, 38, 15, 40, 78, 46, 2, 1, 44, 41, 45, 43, 42, 79, 76, 10, 9, 80, 11],
    "vertebrae": list(range(81, 105)),
    "cardiac": [3, 37, 47, 24, 22, 25, 23, 26, 48, 6, 31, 32, 33, 34, 12],
    "muscles": [29, 30, 74, 75, 7, 8, 13, 14, 27, 28, 73, 16, 17, 18, 19, 20, 21, 4, 5, 35, 36],
    "ribs": list(range(49, 73)),
}
assert sorted(sum(PART_5_GROUPS.values(), [])) == list(range(1, 105))


class InitWeights_He(object):
    def __init__(self, neg_slope=1e-2):
        self.neg_slope = neg_slope

    def __call__(self, module):
        if isinstance(module, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            module.weight = nn.init.kaiming_normal_(module.weight, a=self.neg_slope)
            if module.bias is not None:
                module.bias = nn.init.constant_(module.bias, 0)


class BasicResBlock(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size=3, padding=1, stride=1, use_1x1conv=False):
        super().__init__()
        self.conv1 = nn.Conv3d(input_channels, output_channels, kernel_size, stride=stride, padding=padding)
        self.norm1 = nn.InstanceNorm3d(output_channels, affine=True, track_running_stats=False)
        self.act1 = nn.LeakyReLU(inplace=True)

        self.conv2 = nn.Conv3d(output_channels, output_channels, kernel_size, padding=padding)
        self.norm2 = nn.InstanceNorm3d(output_channels, affine=True, track_running_stats=False)
        self.act2 = nn.LeakyReLU(inplace=True)

        self.conv3 = nn.Conv3d(input_channels, output_channels, kernel_size=1, stride=stride) if use_1x1conv else None

    def forward(self, x):
        y = self.act1(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        if self.conv3 is not None:
            x = self.conv3(x)
        return self.act2(y + x)


class Upsample_Layer_nearest(nn.Module):
    def __init__(self, input_channels, output_channels, pool_op_kernel_size, mode="nearest"):
        super().__init__()
        self.conv = nn.Conv3d(input_channels, output_channels, kernel_size=1)
        self.pool_op_kernel_size = pool_op_kernel_size
        self.mode = mode

    def forward(self, x):
        if x.dtype == torch.bfloat16 and self.mode == "nearest":
            b, c, d, h, w = x.shape
            sd, sh, sw = self.pool_op_kernel_size
            x = x.view(b, c, d, 1, h, 1, w, 1).expand(-1, -1, -1, sd, -1, sh, -1, sw)
            x = x.reshape(b, c, d * sd, h * sh, w * sw)
        else:
            x = F.interpolate(x, scale_factor=self.pool_op_kernel_size, mode=self.mode)
        return self.conv(x)


class STUNet(nn.Module):
    def __init__(
        self,
        input_channels,
        num_classes,
        depth=(1, 1, 1, 1, 1, 1),
        dims=(32, 64, 128, 256, 512, 512),
        pool_op_kernel_sizes=None,
        conv_kernel_sizes=None,
    ):
        super().__init__()
        self.use_checkpoint = False
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.weightInitializer = InitWeights_He(1e-2)
        self.final_nonlin = lambda x: x
        self.pool_op_kernel_sizes = pool_op_kernel_sizes
        self.conv_kernel_sizes = conv_kernel_sizes
        self.conv_pad_sizes = [[i // 2 for i in krnl] for krnl in self.conv_kernel_sizes]

        num_pool = len(pool_op_kernel_sizes)
        assert num_pool == len(dims) - 1

        self.conv_blocks_context = nn.ModuleList()
        self.conv_blocks_context.append(
            nn.Sequential(
                BasicResBlock(input_channels, dims[0], self.conv_kernel_sizes[0], self.conv_pad_sizes[0], use_1x1conv=True),
                *[BasicResBlock(dims[0], dims[0], self.conv_kernel_sizes[0], self.conv_pad_sizes[0]) for _ in range(depth[0] - 1)],
            )
        )
        for d in range(1, num_pool + 1):
            self.conv_blocks_context.append(
                nn.Sequential(
                    BasicResBlock(
                        dims[d - 1],
                        dims[d],
                        self.conv_kernel_sizes[d],
                        self.conv_pad_sizes[d],
                        stride=self.pool_op_kernel_sizes[d - 1],
                        use_1x1conv=True,
                    ),
                    *[BasicResBlock(dims[d], dims[d], self.conv_kernel_sizes[d], self.conv_pad_sizes[d]) for _ in range(depth[d] - 1)],
                )
            )

        self.upsample_layers = nn.ModuleList(
            [Upsample_Layer_nearest(dims[-1 - u], dims[-2 - u], pool_op_kernel_sizes[-1 - u]) for u in range(num_pool)]
        )
        self.conv_blocks_localization = nn.ModuleList(
            [
                nn.Sequential(
                    BasicResBlock(dims[-2 - u] * 2, dims[-2 - u], self.conv_kernel_sizes[-2 - u], self.conv_pad_sizes[-2 - u], use_1x1conv=True),
                    *[BasicResBlock(dims[-2 - u], dims[-2 - u], self.conv_kernel_sizes[-2 - u], self.conv_pad_sizes[-2 - u]) for _ in range(depth[-2 - u] - 1)],
                )
                for u in range(num_pool)
            ]
        )
        self.seg_outputs = nn.ModuleList(
            [nn.Conv3d(dims[-2 - ds], num_classes, kernel_size=1) for ds in range(len(self.conv_blocks_localization))]
        )
        self.apply(self.weightInitializer)

    def forward_features(self, x):
        remat = self.use_checkpoint and self.training and torch.is_grad_enabled()
        skips = []
        for stage in self.conv_blocks_context:
            if remat:
                for blk in stage:
                    x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = stage(x)
            skips.append(x)
        skips.pop()
        for up, stage in zip(self.upsample_layers, self.conv_blocks_localization):
            x = torch.cat((up(x), skips.pop()), dim=1)
            if remat:
                for blk in stage:
                    x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = stage(x)
        return x

    def forward(self, x):
        return self.final_nonlin(self.seg_outputs[-1](self.forward_features(x)))


STUNET_SPECS = {
    "STUNet_small": ((1, 1, 1, 1, 1, 1), (16, 32, 64, 128, 256, 256)),
    "STUNet_base": ((1, 1, 1, 1, 1, 1), (32, 64, 128, 256, 512, 512)),
    "STUNet_large": ((2, 2, 2, 2, 2, 2), (64, 128, 256, 512, 1024, 1024)),
    "STUNet_huge": ((3, 3, 3, 3, 3, 3), (96, 192, 384, 768, 1536, 1536)),
}


class PCNet(nn.Module):
    def __init__(
        self,
        img_size,
        in_channels,
        organ_embedding: torch.Tensor,
        backbone: str = "STUNet_large",
        baseline_path: str = None,
        hierarchy_list=None,
    ):
        super().__init__()
        self.backbone_name = backbone
        num_out = organ_embedding.shape[0]
        baseline_head_w, baseline_head_b = None, None

        if backbone in STUNET_SPECS:
            depth, dims = STUNET_SPECS[backbone]
            model = STUNet(
                in_channels,
                105,
                depth=depth,
                dims=dims,
                pool_op_kernel_sizes=((2, 2, 2),) * 5,
                conv_kernel_sizes=((3, 3, 3),) * 6,
            )
            if baseline_path and os.path.isfile(baseline_path):
                ckpt = torch.load(baseline_path, map_location="cpu")
                sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                model.load_state_dict(sd, strict=True)
                baseline_head_w = model.seg_outputs[4].weight.data.clone()
                baseline_head_b = model.seg_outputs[4].bias.data.clone()
            for idx, ch in enumerate(reversed(dims[:-1])):
                model.seg_outputs[idx] = nn.Conv3d(ch, num_out, kernel_size=1, stride=1)
            model.seg_outputs[:-1].requires_grad_(False)
            self.backbone = model
        elif backbone == "swinunetr_small":
            self.backbone = monai.networks.nets.SwinUNETR(img_size=img_size, in_channels=in_channels, out_channels=num_out, feature_size=24)
        elif backbone == "swinunetr_base":
            self.backbone = monai.networks.nets.SwinUNETR(
                img_size=img_size, in_channels=in_channels, out_channels=num_out, feature_size=48, drop_rate=0.1, attn_drop_rate=0.1, dropout_path_rate=0.1
            )
        elif backbone == "swinunetr_large":
            self.backbone = monai.networks.nets.SwinUNETR(img_size=img_size, in_channels=in_channels, out_channels=num_out, feature_size=96)
        elif backbone == "segresnet":
            self.backbone = monai.networks.nets.SegResNet(
                blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=24, in_channels=in_channels, out_channels=num_out, dropout_prob=0.2
            )
        elif backbone == "unet":
            self.backbone = monai.networks.nets.UNet(
                spatial_dims=3, in_channels=in_channels, out_channels=num_out, channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2, norm=monai.networks.layers.Norm.BATCH
            )
        elif backbone == "unet_large":
            self.backbone = monai.networks.nets.UNet(
                spatial_dims=3, in_channels=in_channels, out_channels=num_out, channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2), num_res_units=2, norm=monai.networks.layers.Norm.BATCH
            )
        elif backbone == "unetpp":
            self.backbone = monai.networks.nets.BasicUNetPlusPlus(
                spatial_dims=3, in_channels=in_channels, out_channels=num_out, features=(32, 32, 64, 128, 256, 32), dropout=0, upsample="deconv"
            )
        elif backbone == "vnet":
            self.backbone = monai.networks.nets.VNet(spatial_dims=3, in_channels=in_channels, out_channels=num_out)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        organ_embedding = organ_embedding.float()
        self.register_buffer("organ_embedding", organ_embedding)
        self.register_buffer("prompt_graph", torch.matmul(organ_embedding, organ_embedding.T))

        self.text_encoder = nn.Sequential(
            nn.Linear(512 + organ_embedding.shape[1], 256),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_out),
        )
        self.segmentors = nn.Conv3d(num_out * 2, num_out, kernel_size=1, bias=True)
        self.gap = nn.AdaptiveAvgPool3d(output_size=(8, 8, 8))

        if baseline_head_w is not None:
            self._init_from_baseline_head(baseline_head_w, baseline_head_b, hierarchy_list)

    @torch.no_grad()
    def _init_from_baseline_head(self, w105: torch.Tensor, b105: torch.Tensor, hierarchy_list=None):
        scale = 0.25
        rel_w = (w105 - w105[0:1]) * scale
        rel_b = (b105 - b105[0:1]) * scale
        rel_w[0].copy_((w105[0] - w105[1:].mean(dim=0)) * scale)
        rel_b[0] = (b105[0] - b105[1:].mean(dim=0)) * scale

        new_w = self.backbone.seg_outputs[4].weight.data
        new_b = self.backbone.seg_outputs[4].bias.data
        new_w[:105].copy_(rel_w)
        new_b[:105].copy_(rel_b)
        if hierarchy_list is not None:
            for idx, cids in enumerate(hierarchy_list):
                h_ch = 105 + idx
                if h_ch < new_w.shape[0] and len(cids) > 0:
                    new_w[h_ch].copy_(rel_w[cids].mean(dim=0))
                    new_b[h_ch] = rel_b[cids].mean(dim=0)

        num_out = self.organ_embedding.shape[0]
        self.segmentors.weight.data.zero_()
        self.segmentors.bias.data.zero_()
        for c in range(num_out):
            self.segmentors.weight.data[c, num_out + c, 0, 0, 0] = 1.0
        self.text_encoder[-1].weight.data.mul_(0.01)
        self.text_encoder[-1].bias.data.zero_()
        self.segmentors.weight.data[:, :num_out, 0, 0, 0].normal_(0.0, 1e-3)

    def forward_head(self, x_in):
        x_feat = self.gap(x_in.float() if x_in.dtype == torch.bfloat16 else x_in)
        b = x_in.shape[0]
        x_feat = x_feat.view(b, self.organ_embedding.shape[0], -1).mean(dim=0)
        weight = self.text_encoder(torch.cat([x_feat, self.organ_embedding], dim=1))[:, :, None, None, None]
        x_out = F.conv3d(x_in, weight)
        x_out = F.conv3d(x_out, self.prompt_graph.T.to(dtype=x_out.dtype)[:, :, None, None, None])
        return self.segmentors(torch.cat([x_out, x_in], dim=1))

    def forward(self, x_in):
        x_in = self.backbone(x_in)
        if getattr(self.backbone, "use_checkpoint", False) and self.training and torch.is_grad_enabled():
            return checkpoint(self.forward_head, x_in, use_reentrant=False)
        return self.forward_head(x_in)


def build_hierarchy_graph():
    g = torch.zeros(105, len(HIERARCHY_MAPPING), dtype=torch.float32)
    for i, (_, vals) in enumerate(HIERARCHY_MAPPING.items()):
        g[vals, i] = 1.0
    return g


def hierarchy_supply(onehot, hierarchy_graph):
    w = hierarchy_graph.T.to(dtype=onehot.dtype)[:, :, None, None, None]
    new = F.conv3d(onehot, w)
    return torch.cat([onehot, new.clamp_(0.0, 1.0)], dim=1)


def compute_pcnet_losses(pred, seg, graph):
    y_onehot = torch.zeros((seg.shape[0], 105, *seg.shape[1:]), dtype=torch.float32, device=seg.device)
    y_onehot.scatter_(1, seg.unsqueeze(1), 1.0)
    y_onehot = hierarchy_supply(y_onehot, graph)

    n_ch = pred.shape[1]
    ce_parts, a_parts, ps_parts, ys_parts = [], [], [], []
    for c0 in range(0, n_ch, 35):
        c1 = min(n_ch, c0 + 35)
        pf = pred[:, c0:c1].float()
        yf = y_onehot[:, c0:c1]
        ce_parts.append(F.binary_cross_entropy_with_logits(pf, yf, reduction="sum"))
        ps = torch.sigmoid(pf)
        del pf
        a_parts.append((ps * yf).sum((2, 3, 4)))
        ps_parts.append(ps.sum((2, 3, 4)))
        ys_parts.append(yf.sum((2, 3, 4)))
        del ps
    del y_onehot

    celoss = torch.stack(ce_parts).sum() / float(pred.numel())
    a = torch.cat(a_parts, dim=1)
    count = torch.cat(ys_parts, dim=1)
    b = torch.cat(ps_parts, dim=1) + count + 1e-5
    present = count > 0
    diceloss = ((1.0 - (2.0 * a + 1e-5) / b) * present).sum() / present.sum().clamp_min(1)

    n_base = graph.shape[0]
    pred_sm = torch.sigmoid(pred.float())
    sum_basic = F.conv3d(pred_sm[:, :n_base], graph.T[:, :, None, None, None])
    hcloss = (pred_sm[:, n_base:] - sum_basic).pow(2).mean()
    del pred_sm, sum_basic

    alpha_hcl = 1.0 - diceloss.detach().clamp(0.0, 1.0)
    loss = celoss + diceloss + alpha_hcl * hcloss
    return loss, celoss, diceloss, hcloss


class TotalSegPatchDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, patch_size=96, num_samples=1000, fg_prob=0.75):
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.num_samples = num_samples
        self.fg_prob = fg_prob

        npy_cases = sorted(f[:-7] for f in os.listdir(data_dir) if f.endswith("_ct.npy"))
        if npy_cases:
            self.mode = "npy"
            self.cases = npy_cases
        else:
            self.mode = "nifti"
            self.cases = sorted(
                d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
            )
            self.loader = transforms.LoadImaged(keys=["image_ct", "label"])
        assert len(self.cases) > 0, f"No training cases found in {data_dir}"

        self.transforms = transforms.Compose([
            transforms.ScaleIntensityRanged(
                keys=["image_ct"], a_min=-1000.0, a_max=1000.0, b_min=0.0, b_max=1.0, clip=True
            ),
            transforms.RandShiftIntensityd(keys=["image_ct"], offsets=0.08, prob=0.15),
            transforms.RandGaussianNoised(keys=["image_ct"], prob=0.15, mean=0.0, std=0.03),
            transforms.RandGaussianSmoothd(
                keys=["image_ct"], prob=0.15, sigma_x=(0.25, 1.2), sigma_y=(0.25, 1.2), sigma_z=(0.25, 1.2)
            ),
            transforms.RandAdjustContrastd(keys=["image_ct"], prob=0.15, gamma=(0.75, 1.35)),
        ])

    def __len__(self):
        return self.num_samples

    def _extract_patch(self, ct_arr, seg_arr, fg_path=None):
        p = self.patch_size
        D, H, W = ct_arr.shape

        use_fg = (random.random() < self.fg_prob)
        z0 = y0 = x0 = 0
        if use_fg and fg_path and os.path.exists(fg_path):
            fg_pts = np.load(fg_path)
            if len(fg_pts) > 0:
                cz, cy, cx = fg_pts[random.randrange(len(fg_pts))]
                z0 = int(cz) - p // 2 + random.randint(-p // 4, p // 4)
                y0 = int(cy) - p // 2 + random.randint(-p // 4, p // 4)
                x0 = int(cx) - p // 2 + random.randint(-p // 4, p // 4)
            else:
                use_fg = False
        elif use_fg and fg_path is None:
            fg_idx = np.argwhere(seg_arr > 0)
            if len(fg_idx) > 0:
                cz, cy, cx = fg_idx[random.randrange(len(fg_idx))]
                z0 = int(cz) - p // 2 + random.randint(-p // 4, p // 4)
                y0 = int(cy) - p // 2 + random.randint(-p // 4, p // 4)
                x0 = int(cx) - p // 2 + random.randint(-p // 4, p // 4)
            else:
                use_fg = False

        if not use_fg:
            z0 = random.randint(0, max(0, D - p))
            y0 = random.randint(0, max(0, H - p))
            x0 = random.randint(0, max(0, W - p))

        z0 = max(0, min(z0, max(0, D - p)))
        y0 = max(0, min(y0, max(0, H - p)))
        x0 = max(0, min(x0, max(0, W - p)))

        ct_crop = np.array(ct_arr[z0:z0 + p, y0:y0 + p, x0:x0 + p], dtype=np.float32)
        seg_crop = np.array(seg_arr[z0:z0 + p, y0:y0 + p, x0:x0 + p], dtype=np.int64)

        if ct_crop.shape != (p, p, p):
            pads = []
            for cur in ct_crop.shape:
                rem = p - cur
                b = random.randint(0, rem) if rem > 0 else 0
                pads.append((b, rem - b))
            ct_crop = np.pad(ct_crop, pads, mode="constant", constant_values=-1000.0)
            seg_crop = np.pad(seg_crop, pads, mode="constant", constant_values=0)

        return ct_crop, seg_crop

    def __getitem__(self, idx):
        cid = self.cases[random.randrange(len(self.cases))]
        if self.mode == "npy":
            ct_mm = np.load(os.path.join(self.data_dir, f"{cid}_ct.npy"), mmap_mode="r")
            seg_mm = np.load(os.path.join(self.data_dir, f"{cid}_seg.npy"), mmap_mode="r")
            fg_path = os.path.join(self.data_dir, f"{cid}_fg.npy")
            ct_crop, seg_crop = self._extract_patch(ct_mm, seg_mm, fg_path)
        else:
            cdir = os.path.join(self.data_dir, cid)
            ct_file = "ct_sitk.nii.gz" if os.path.isfile(os.path.join(cdir, "ct_sitk.nii.gz")) else "ct.nii.gz"
            loaded = self.loader({
                "image_ct": os.path.join(cdir, ct_file),
                "label": os.path.join(cdir, "segmentations.nii.gz"),
            })
            ct_np = np.asarray(loaded["image_ct"], dtype=np.float32)
            seg_np = np.asarray(loaded["label"], dtype=np.int64)
            ct_crop, seg_crop = self._extract_patch(ct_np, seg_np, None)

        data = self.transforms({"image_ct": torch.from_numpy(ct_crop)[None], "label": torch.from_numpy(seg_crop)[None]})
        ct_t = data["image_ct"].as_tensor().float() if hasattr(data["image_ct"], "as_tensor") else data["image_ct"].float()
        seg_t = data["label"][0].as_tensor().long() if hasattr(data["label"], "as_tensor") else data["label"][0].long()
        return ct_t, seg_t


def _grid_starts(L, p, stride):
    if L <= p:
        return [0]
    pts = list(range(0, L - p, stride))
    if not pts or pts[-1] != L - p:
        pts.append(L - p)
    return pts


def _summarize_class_scores(sum_vec, cnt_vec):
    scores = (100.0 * sum_vec / cnt_vec.clamp_min(1.0)).tolist()
    per_class = {c: (scores[c] if cnt_vec[c].item() > 0 else float("nan")) for c in range(1, 105)}
    groups = {}
    for gname, cids in PART_5_GROUPS.items():
        vals = [per_class[c] for c in cids if not np.isnan(per_class[c])]
        groups[gname] = round(float(np.mean(vals)), 4) if vals else 0.0
    all_vals = [per_class[c] for c in range(1, 105) if not np.isnan(per_class[c])]
    all_104 = round(float(np.mean(all_vals)), 4) if all_vals else 0.0
    return {"all_104": all_104, "groups": groups}


@torch.no_grad()
def evaluate_totalseg_val(model, val_dir, patch_size, overlap, rank, world_size, device, amp_dtype):
    if not os.path.isdir(val_dir):
        return None
    npy_cases = sorted(f[:-7] for f in os.listdir(val_dir) if f.endswith("_ct.npy"))
    nifti_cases = [] if npy_cases else sorted(d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d)))
    all_cases = npy_cases if npy_cases else nifti_cases
    if not all_cases:
        return None

    was_training = model.training
    model.eval()
    my_cases = all_cases[rank::world_size]
    loader = None if npy_cases else transforms.LoadImaged(keys=["image_ct", "label"])

    strict_sum = torch.zeros(105, dtype=torch.float64, device=device)
    strict_cnt = torch.zeros_like(strict_sum)

    p = patch_size
    stride = max(1, int(round((1.0 - overlap) * p)))
    g1 = torch.exp(-0.5 * (torch.linspace(-2.0, 2.0, p, device=device) ** 2))
    wg_f32 = (g1[:, None, None] * g1[None, :, None] * g1[None, None, :])[None]
    wg_amp = wg_f32.to(amp_dtype)
    classes = torch.arange(1, 105, device=device)[:, None, None, None]

    for cid in my_cases:
        if npy_cases:
            ct = np.load(os.path.join(val_dir, f"{cid}_ct.npy"))
            seg = np.load(os.path.join(val_dir, f"{cid}_seg.npy"))
        else:
            cdir = os.path.join(val_dir, cid)
            ct_file = "ct_sitk.nii.gz" if os.path.isfile(os.path.join(cdir, "ct_sitk.nii.gz")) else "ct.nii.gz"
            loaded = loader({"image_ct": os.path.join(cdir, ct_file), "label": os.path.join(cdir, "segmentations.nii.gz")})
            ct = np.asarray(loaded["image_ct"], dtype=np.float32)
            seg = np.asarray(loaded["label"], dtype=np.int32)

        x = torch.from_numpy(ct).to(device, dtype=torch.float32)
        x.add_(1000.0).div_(2000.0).clamp_(0.0, 1.0)
        D, H, W = x.shape
        pd, ph, pw = max(0, p - D), max(0, p - H), max(0, p - W)
        if pd or ph or pw:
            x = F.pad(x, (0, pw, 0, ph, 0, pd), value=0.0)
        Dp, Hp, Wp = x.shape

        out_buf = torch.zeros((104, Dp, Hp, Wp), dtype=amp_dtype, device=device)
        cnt_buf = torch.zeros((1, Dp, Hp, Wp), dtype=torch.float32, device=device)
        for z in _grid_starts(Dp, p, stride):
            for y in _grid_starts(Hp, p, stride):
                for x0 in _grid_starts(Wp, p, stride):
                    with autocast(dtype=amp_dtype):
                        lg = model(x[None, None, z:z + p, y:y + p, x0:x0 + p])[0, 1:105].to(amp_dtype)
                    out_buf[:, z:z + p, y:y + p, x0:x0 + p].add_(lg * wg_amp)
                    cnt_buf[:, z:z + p, y:y + p, x0:x0 + p].add_(wg_f32)
                    del lg

        truth = torch.from_numpy(seg).to(device, dtype=torch.int32)
        denom_w = cnt_buf[:, :D, :H, :W]
        for i in range(0, 104, 4):
            probs = torch.sigmoid(out_buf[i:i + 4, :D, :H, :W].float() / denom_w)
            gt = (truth == classes[i:i + 4])
            pr_bin = probs > 0.5
            ng = gt.sum((1, 2, 3), dtype=torch.int64).double()
            npred_bin = pr_bin.sum((1, 2, 3), dtype=torch.int64).double()
            both_bin = (gt & pr_bin).sum((1, 2, 3), dtype=torch.int64).double()
            sl = slice(i + 1, i + 5)
            present = ng > 0
            strict_sum[sl] += torch.where(present, 2.0 * both_bin / (ng + npred_bin).clamp_min(1.0), 0.0)
            strict_cnt[sl] += present.double()
        del out_buf, cnt_buf, x, truth

    if world_size > 1:
        dist.all_reduce(strict_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(strict_cnt, op=dist.ReduceOp.SUM)

    if was_training:
        model.train()
    return _summarize_class_scores(strict_sum, strict_cnt)


def make_optimizer(params, args):
    if args.optimizer == "sgd":
        opt = torch.optim.SGD(
            params,
            lr=args.lr,
            momentum=args.momentum,
            nesterov=args.nesterov,
            weight_decay=args.weight_decay,
        )
        return opt, f"SGD(lr={args.lr}, momentum={args.momentum}, nesterov={args.nesterov}, wd={args.weight_decay})"
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    return opt, f"AdamW(lr={args.lr}, wd={args.weight_decay})"


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def parse_args():
    parser = argparse.ArgumentParser(description="PCNet Universal CT Segmentation Training (IEEE TMI 2024)")
    parser.add_argument("--cache_dir", default="./data/TotalSegmentator", help="Directory containing train/ (and optional val/) splits")
    parser.add_argument("--work_dir", default="./outputs/PCNet")
    parser.add_argument(
        "--backbone",
        default="STUNet_large",
        choices=(
            "STUNet_small", "STUNet_base", "STUNet_large", "STUNet_huge",
            "swinunetr_small", "swinunetr_base", "swinunetr_large",
            "segresnet", "unet", "unet_large", "unetpp", "vnet",
        ),
    )
    parser.add_argument("--baseline_weights", default=None, help="Optional pretrained backbone weights (e.g. STU-Net checkpoint)")
    parser.add_argument("--prompt_weight", default="./prompt_weight/clip_RN101_norm_137x512_HCS_large.pth")
    parser.add_argument("--patch_size", type=int, default=96, help="3D input crop size (paper: 96x96x96)")
    parser.add_argument("--batch_size", type=int, default=8, help="Global batch size across GPUs (paper: 8)")
    parser.add_argument("--batch_per_gpu", type=int, default=None, help="Micro-batch size per GPU (auto-computed if omitted)")
    parser.add_argument("--accum_steps", type=int, default=None, help="Gradient accumulation steps (auto-computed if omitted)")
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--nesterov", dest="nesterov", action="store_true", default=True)
    parser.add_argument("--no_nesterov", dest="nesterov", action="store_false")
    parser.add_argument("--weight_decay", type=float, default=3e-5)
    parser.add_argument("--steps_per_epoch", type=int, default=1000, help="Iterations per epoch (paper: 1,000)")
    parser.add_argument("--max_epochs", type=int, default=1000, help="Total training epochs (paper: 1,000)")
    parser.add_argument("--lr", type=float, default=0.01, help="Initial learning rate (paper: 0.01)")
    parser.add_argument("--poly_power", type=float, default=0.9, help="Poly LR exponent: (1 - epoch/max_epochs)^power (paper: 0.9)")
    parser.add_argument("--grad_clip", type=float, default=0.0)
    parser.add_argument("--val_every", type=int, default=50)
    parser.add_argument("--val_overlap", type=float, default=0.5)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--grad_checkpoint", action="store_true")
    return parser.parse_args()


def setup_runtime():
    distributed = "LOCAL_RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device("cuda", local_rank)
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        rank, world = 0, 1

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed = 42 + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    return device, rank, world, distributed


def main():
    args = parse_args()
    device, rank, world, distributed = setup_runtime()

    if args.batch_per_gpu is None:
        args.batch_per_gpu = max(1, args.batch_size // world) if args.batch_size >= world else 1
    if args.accum_steps is None:
        args.accum_steps = max(1, args.batch_size // max(1, args.batch_per_gpu * world))
    global_bs = args.batch_per_gpu * world * args.accum_steps

    ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        print(f"[PCNet Config] backbone={args.backbone} world={world} patch={args.patch_size}^3 "
              f"global_bs={global_bs} args={vars(args)}", flush=True)
    if distributed:
        dist.barrier()

    amp_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = GradScaler(enabled=use_scaler)

    text_emb = torch.load(args.prompt_weight, map_location="cpu").float()
    img_size = (args.patch_size, args.patch_size, args.patch_size)
    h_list = list(HIERARCHY_MAPPING.values())
    model = PCNet(
        img_size=img_size,
        in_channels=1,
        organ_embedding=text_emb,
        backbone=args.backbone,
        baseline_path=args.baseline_weights if rank == 0 else None,
        hierarchy_list=h_list,
    ).to(device)
    if hasattr(model.backbone, "use_checkpoint"):
        model.backbone.use_checkpoint = args.grad_checkpoint

    latest_path = os.path.join(ckpt_dir, "latest.pth")
    metrics_path = os.path.join(args.work_dir, "train_metrics.jsonl")
    start_epoch = 0
    best_dsc = -1.0
    opt_state = None

    if os.path.isfile(latest_path):
        state = torch.load(latest_path, map_location="cpu")
        model.load_state_dict(state["model"], strict=True)
        start_epoch = state.get("epoch", -1) + 1
        best_dsc = state.get("best_dsc", -1.0)
        opt_state = state.get("opt", None)
        if rank == 0:
            print(f"[Resume] {latest_path} start_epoch={start_epoch} best_dsc={best_dsc:.2f}%", flush=True)
        del state
    elif distributed:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    train_model = DDP(model, device_ids=[device.index], broadcast_buffers=False) if distributed else model
    optimizer, opt_tag = make_optimizer(trainable_params, args)
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)
    if rank == 0:
        print(f"[Optimizer] {opt_tag} | trainable_params={sum(p.numel() for p in trainable_params):,} | amp={amp_dtype}", flush=True)

    train_dir = os.path.join(args.cache_dir, "train") if os.path.isdir(os.path.join(args.cache_dir, "train")) else args.cache_dir
    val_dir = os.path.join(args.cache_dir, "val")
    ds = TotalSegPatchDataset(
        train_dir,
        patch_size=args.patch_size,
        num_samples=args.steps_per_epoch * args.accum_steps * args.batch_per_gpu,
    )
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_per_gpu,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )
    graph = build_hierarchy_graph().to(device)

    for epoch in range(start_epoch, args.max_epochs):
        t0 = last = time.monotonic()
        logged = 0
        batches = iter(dl)
        stats = torch.zeros(4, device=device)
        train_model.train()

        lr = args.lr * ((1.0 - epoch / max(1, args.max_epochs)) ** args.poly_power)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        for step in range(1, args.steps_per_epoch + 1):
            optimizer.zero_grad(set_to_none=True)
            step_stats = torch.zeros(4, device=device)

            for micro in range(args.accum_steps):
                sync_ctx = (
                    train_model.no_sync()
                    if (distributed and micro + 1 < args.accum_steps)
                    else nullcontext()
                )
                ct, seg = next(batches)
                ct = ct.to(device, non_blocking=True)
                seg = seg.to(device, non_blocking=True)
                with sync_ctx:
                    amp_ctx = autocast(dtype=amp_dtype) if device.type == "cuda" else nullcontext()
                    with amp_ctx:
                        pred = train_model(ct)
                    loss, ce, dice, hcl = compute_pcnet_losses(pred, seg, graph)
                    del pred
                    scaled = loss / args.accum_steps
                    if use_scaler:
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                step_stats += torch.stack([loss.detach(), ce.detach(), dice.detach(), hcl.detach()])

            if use_scaler:
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                optimizer.step()

            stats += step_stats / args.accum_steps

            if step % 100 == 0 or step == args.steps_per_epoch or (epoch == start_epoch and step == 1):
                avg = stats.clone()
                if distributed:
                    dist.all_reduce(avg, op=dist.ReduceOp.SUM)
                l_v, ce_v, d_v, h_v = (avg / (world * step)).tolist()
                now = time.monotonic()
                sec = (now - last) / (step - logged)
                if rank == 0:
                    print(
                        f"[Ep {epoch:04d}/{args.max_epochs} | Step {step:04d}/{args.steps_per_epoch}] "
                        f"lr={lr:.6f} loss={l_v:.4f} bce={ce_v:.5f} dice={d_v:.4f} hcl={h_v:.4f} "
                        f"{sec:.3f}s/step ({now - t0:.1f}s)",
                        flush=True,
                    )
                last, logged = now, step

        final = (epoch + 1 == args.max_epochs)
        val_res = None
        if ((epoch + 1) % args.val_every == 0 or final) and os.path.isdir(val_dir):
            val_res = evaluate_totalseg_val(model, val_dir, args.patch_size, args.val_overlap, rank, world, device, amp_dtype)

        if rank == 0:
            weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            rec = {"epoch": epoch, "lr": lr, "train_loss": l_v, "train_bce": ce_v, "train_dice": d_v, "train_hcl": h_v}
            if val_res is not None:
                rec["val_all_104"] = val_res["all_104"]
                rec["val_groups"] = val_res["groups"]
                print(f"==> [Ep {epoch:04d} VAL] TotalSeg_all={val_res['all_104']:.2f}% groups={val_res['groups']}", flush=True)
                if val_res["all_104"] > best_dsc:
                    best_dsc = val_res["all_104"]
                    save_atomic({"epoch": epoch, "model": weights, "val": val_res}, os.path.join(ckpt_dir, "best_val.pth"))
            rec["best_dsc"] = best_dsc
            save_atomic(
                {"epoch": epoch, "model": weights, "opt": optimizer.state_dict(), "best_dsc": best_dsc, "args": vars(args)},
                latest_path,
            )
            if final or (epoch + 1) % args.save_every == 0:
                save_atomic({"epoch": epoch, "model": weights, "val": val_res}, os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pth"))
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            del weights

        if distributed:
            b_t = torch.tensor([best_dsc], dtype=torch.float64, device=device)
            dist.broadcast(b_t, src=0)
            best_dsc = float(b_t.item())
            dist.barrier()

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
