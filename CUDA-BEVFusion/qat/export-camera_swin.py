# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import sys


import warnings
warnings.filterwarnings("ignore")

import argparse
import os

import onnx
import torch
from onnxsim import simplify
from torchpack.utils.config import configs
from mmcv import Config
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval

from torch import nn
from pytorch_quantization.nn.modules.tensor_quantizer import TensorQuantizer
import lean.quantize as quantize

def parse_args():
    parser = argparse.ArgumentParser(description="Export bevfusion model")
    parser.add_argument('--ckpt', type=str, default='qat/ckpt/bevfusion_ptq.pth')
    parser.add_argument('--fp16', action= 'store_true')
    args = parser.parse_args()
    return args

# ============= 添加这段代码来修复 AttributeError =============
class DataContainer:
    def __init__(self, data, **kwargs):
        self.data = [data]
    def __getitem__(self, index):
        return self.data[index]
# ===========================================================

class SubclassCameraModule(nn.Module):
    def __init__(self, model):
        super(SubclassCameraModule, self).__init__()
        self.model = model

    def forward(self, img, depth):
        B, N, C, H, W = img.size()
        img = img.view(B * N, C, H, W)

        feat = self.model.encoders.camera.backbone(img)
        feat = self.model.encoders.camera.neck(feat)
        if not isinstance(feat, torch.Tensor):
            feat = feat[0]

        BN, C, H, W = map(int, feat.size())
        feat = feat.view(B, int(BN / B), C, H, W)

        def get_cam_feats(self, x, d):
            B, N, C, fH, fW = map(int, x.shape)
            d = d.view(B * N, *d.shape[2:])
            x = x.view(B * N, C, fH, fW)

            d = self.dtransform(d)
            x = torch.cat([d, x], dim=1)
            x = self.depthnet(x)

            depth = x[:, : self.D].softmax(dim=1)
            feat  = x[:, self.D : (self.D + self.C)].permute(0, 2, 3, 1)
            return feat, depth
        
        return get_cam_feats(self.model.encoders.camera.vtransform, feat, depth)

def main():
    args = parse_args()

    model  = torch.load(args.ckpt).module
    suffix = "int8"
    if args.fp16:
        suffix = "fp16"
        quantize.disable_quantization(model).apply()
        
    
    data = torch.load("example-data/example-data.pth")
    img = data["img"].data[0].cuda()
    points = [i.cuda() for i in data["points"].data[0]]
    # # ================= 修改后 (适配我们手动生成的 pth) =================
    # print("Loading manually generated example-data.pth...")
    # data = torch.load("example-data/example-data.pth")
    
    # # 直接获取 Tensor，不再使用 .data[0]
    # img = data["img"].cuda()
    # points = [i.cuda() for i in data["points"]]
    
    # # 如果 img_metas 是一个 list 且包含一个 dict，就取第一个
    # if isinstance(data["img_metas"], list):
    #     img_metas = data["img_metas"][0]
    # else:
    #     img_metas = data["img_metas"]
    # # ==========================================================

    camera_model = SubclassCameraModule(model)
    camera_model.cuda().eval()
    depth = torch.zeros(len(points), img.shape[1], 1, img.shape[-2], img.shape[-1]).cuda()

    # # 关键修改：显式指定 B=1, N=5
    # B = 1
    # N = 5 # 强制指定 5
    # # 注意：img 是 [1, 5, 3, 384, 704]
    # # depth 应该对应 [B*N, D, fH, fW], 但在你的 forward 里是传入原始 depth 
    # # 我们按照 export-camera.py 的原始逻辑构造
    # depth = torch.zeros(B, N, 1, img.shape[-2], img.shape[-1]).cuda()

    downsample_model = model.encoders.camera.vtransform.downsample
    downsample_model.cuda().eval()
    downsample_in = torch.zeros(1, 80, 360, 360).cuda()

    save_root = f"qat/onnx_{suffix}"
    os.makedirs(save_root, exist_ok=True)

    with torch.no_grad():
        camera_backbone_onnx = f"{save_root}/camera.backbone.onnx"
        camera_vtransform_onnx = f"{save_root}/camera.vtransform.onnx"
        TensorQuantizer.use_fb_fake_quant = True
        print(f"Exporting with img shape: {img.shape}") # 应该是 [1, 5, 3, 384, 704]
        print(f"Exporting with depth shape: {depth.shape}") # 应该是 [1, 5, 1, 384, 704]
        torch.onnx.export(
            camera_model,
            (img, depth),
            camera_backbone_onnx,
            input_names=["img", "depth"],
            output_names=["camera_feature", "camera_depth_weights"],
            opset_version=13,
            do_constant_folding=True,
        )

        # onnx_orig = onnx.load(camera_backbone_onnx)
        # onnx_simp, check = simplify(onnx_orig)
        # assert check, "Simplified ONNX model could not be validated"
        # onnx.save(onnx_simp, camera_backbone_onnx)
        # print(f"🚀 The export is completed. ONNX save as {camera_backbone_onnx} 🤗, Have a nice day~")
        # 改为只打印成功信息
        print(f"✅ 原始模型已保存至: {camera_backbone_onnx} (跳过了简化阶段)")

        print(f"Exporting with img shape: {img.shape}") # 应该是 [1, 5, 3, 384, 704]
        print(f"Exporting with depth shape: {depth.shape}") # 应该是 [1, 5, 1, 384, 704]
        torch.onnx.export(
            downsample_model,
            downsample_in,
            camera_vtransform_onnx,
            input_names=["feat_in"],
            output_names=["feat_out"],
            opset_version=13,
            do_constant_folding=True,
        )
        print(f"🚀 The export is completed. ONNX save as {camera_vtransform_onnx} 🤗, Have a nice day~")

if __name__ == "__main__":
    main()
