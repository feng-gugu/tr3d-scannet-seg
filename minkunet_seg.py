import torch
import torch.nn as nn
import MinkowskiEngine as ME
from MinkowskiEngine.modules.resnet_block import BasicBlock

from mmdet3d.models.builder import HEADS, build_loss
from mmcv.runner import BaseModule


@HEADS.register_module()
class MinkUNetSegHead(BaseModule):
    """U-Net decoder using MinkowskiPoolingTranspose for upsampling.

    Reverses the MaxPooling operations from MinkUNetBackbone so that
    skip-connection coordinates match exactly — no coordinate explosion.

    Architecture (paired with MinkUNetBackbone, 4 pool levels):
        Encoder outputs: [c1(1/2,64), c2(1/4,128), c3(1/8,128), c4(1/16,128)]
        Decoder:
          Unpool3: c4(1/16) → 1/8 + skip c3(128ch) → 256→128
          Unpool2:          → 1/4 + skip c2(128ch) → 256→128
          Unpool1:          → 1/2 + skip c1( 64ch) → 192→128
          Unpool0:          → 1/1                  → 128→ 64
        Final: 1x1 conv 64 → num_classes

    Args:
        in_channels_list (tuple[int]): Encoder output channels fine→coarse.
        decoder_planes (tuple[int]): Output channels per decoder stage.
        num_classes (int): Number of segmentation classes.
        ignore_index (int): Label index ignored by the loss.
        voxel_size (float): Voxel size for mapping point labels to voxels.
        loss_decode (dict): Config for the loss function.
        dimension (int): Spatial dimension (3 for point clouds).
    """

    def __init__(self,
                 in_channels_list,
                 decoder_planes=(128, 128, 128, 64),
                 num_classes=20,
                 ignore_index=20,
                 loss_decode=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=False,
                     class_weight=None,
                     loss_weight=1.0),
                 dimension=3,
                 voxel_size=0.05,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None):
        super(MinkUNetSegHead, self).__init__(init_cfg)

        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.voxel_size = voxel_size
        self.num_stages = len(decoder_planes)
        self.num_skips = len(in_channels_list) - 1
        self.skip_indices = list(range(len(in_channels_list) - 2, -1, -1))

        self.relu = ME.MinkowskiReLU(inplace=True)
        prev_planes = in_channels_list[-1]

        for i in range(self.num_stages):
            d_plane = decoder_planes[i]

            unpool = ME.MinkowskiPoolingTranspose(
                kernel_size=2, stride=2, dimension=dimension)
            setattr(self, f'unpool{i + 1}', unpool)
            setattr(self, f'bntr{i + 1}', ME.MinkowskiBatchNorm(prev_planes))

            if i < self.num_skips:
                skip_ch = in_channels_list[self.skip_indices[i]]
                in_ch = prev_planes + skip_ch
            else:
                in_ch = prev_planes

            downsample = None
            if in_ch != d_plane:
                downsample = nn.Sequential(
                    ME.MinkowskiConvolution(
                        in_ch, d_plane, kernel_size=1, stride=1, dimension=dimension),
                    ME.MinkowskiBatchNorm(d_plane))

            block = nn.Sequential(
                BasicBlock(in_ch, d_plane, stride=1, downsample=downsample,
                           dimension=dimension),
                BasicBlock(d_plane, d_plane, stride=1, dimension=dimension))
            setattr(self, f'block{i + 1}', block)

            prev_planes = d_plane

        self.final = ME.MinkowskiConvolution(
            prev_planes, num_classes, kernel_size=1, bias=True, dimension=dimension)

        self.loss_decode = build_loss(loss_decode)

    def forward(self, x):
        out = x[-1]

        for i in range(self.num_stages):
            unpool = getattr(self, f'unpool{i + 1}')
            bntr = getattr(self, f'bntr{i + 1}')
            block = getattr(self, f'block{i + 1}')

            out = unpool(out)
            out = bntr(out)
            out = self.relu(out)

            if i < self.num_skips:
                skip = x[self.skip_indices[i]]
                out = ME.cat(out, skip)

            out = block(out)

        logits = self.final(out)
        return logits

    def forward_train(self, inputs, img_metas, pts_semantic_mask,
                       points=None, train_cfg=None):
        seg_logits = self.forward(inputs)
        if isinstance(pts_semantic_mask, list):
            pts_semantic_mask = torch.cat(pts_semantic_mask, dim=0)
        losses = self.losses(seg_logits, pts_semantic_mask, points)
        return losses

    def forward_test(self, inputs, img_metas, test_cfg=None):
        return self.forward(inputs)

    def losses(self, seg_logit, seg_label, points=None):
        """Voxel-aligned segmentation loss — vectorized, no per-point loops.

        The model outputs per-voxel logits (sparse tensor) but labels come
        per-point. This method voxelizes point labels using vectorized ops
        and matches them against the output sparse tensor coordinates.
        """
        if points is not None and len(points) > 0:
            vs = self.voxel_size
            num_out = seg_logit.F.shape[0]
            dev = seg_label.device

            # ---- 1. Build (batch, vx, vy, vz) for all points ----
            offsets = [0]
            for p in points:
                offsets.append(offsets[-1] + p.shape[0])
            total_pts = offsets[-1]

            pt_coords = torch.zeros((total_pts, 4), dtype=torch.long, device=dev)
            for i, p in enumerate(points):
                o0, o1 = offsets[i], offsets[i + 1]
                pt_coords[o0:o1, 0] = i
                pt_coords[o0:o1, 1:] = (p[:, :3].to(dev) / vs).floor().long()

            # ---- 2. Deduplicate: first-encountered label per unique voxel ----
            M = 4096
            pt_hash = (pt_coords[:, 0].long() * M * M * M +
                       pt_coords[:, 1].long() * M * M +
                       pt_coords[:, 2].long() * M +
                       pt_coords[:, 3].long())

            uniq_hash, inverse = pt_hash.unique(return_inverse=True)
            num_uniq = uniq_hash.shape[0]

            arange = torch.arange(total_pts, device=dev)
            sort_key = inverse.float() * total_pts + arange.float()
            sorted_idx = sort_key.argsort()
            sorted_inv = inverse[sorted_idx]

            is_first = torch.cat([
                torch.ones(1, dtype=torch.bool, device=dev),
                sorted_inv[1:] != sorted_inv[:-1]
            ])
            first_orig_idx = sorted_idx[is_first]

            uniq_labels = torch.full(
                (num_uniq,), self.ignore_index, dtype=torch.long, device=dev)
            uniq_labels[inverse[first_orig_idx]] = seg_label[first_orig_idx].long()

            # ---- 3. Match output voxels against point-derived voxels ----
            out_coords = seg_logit.C.to(dev)
            out_hash = (out_coords[:, 0].long() * M * M * M +
                        out_coords[:, 1].long() * M * M +
                        out_coords[:, 2].long() * M +
                        out_coords[:, 3].long())

            sorted_uniq, sort_uniq_idx = uniq_hash.sort()
            sorted_out, sort_out_idx = out_hash.sort()

            pos = torch.searchsorted(sorted_uniq, sorted_out)
            safe_pos = pos.clamp(0, num_uniq - 1)
            valid = (pos < num_uniq) & (sorted_uniq[safe_pos] == sorted_out)

            vox_labels = torch.full(
                (num_out,), self.ignore_index, dtype=torch.long, device=dev)
            if valid.any():
                matched_uniq_idx = sort_uniq_idx[safe_pos[valid]]
                matched_labels = uniq_labels[matched_uniq_idx]
                orig_out_idx = sort_out_idx[valid]
                vox_labels[orig_out_idx] = matched_labels.long()
        else:
            vox_labels = seg_label

        # ---- 4. Filter ignore_index and compute loss ----
        keep = vox_labels != self.ignore_index
        logits_f = seg_logit.F[keep]
        labels_f = vox_labels[keep]

        loss = dict()
        if labels_f.numel() > 0:
            loss['loss_sem_seg'] = self.loss_decode(
                logits_f, labels_f, ignore_index=-100)
        else:
            loss['loss_sem_seg'] = torch.tensor(
                0.0, device=seg_logit.F.device)
        return loss
