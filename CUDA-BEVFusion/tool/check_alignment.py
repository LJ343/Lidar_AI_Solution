import torch
import numpy as np
import cv2
import os
import struct

def load_nvidia_tensor(path):
    with open(path, "rb") as f:
        magic = struct.unpack("I", f.read(4))[0]
        ndim = struct.unpack("I", f.read(4))[0]
        dtype = struct.unpack("I", f.read(4))[0]
        shape = tuple(struct.unpack("I" * ndim, f.read(4 * ndim)))
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(shape)
    return data

def project_points():
    root = "example-data"
    
    # 1. 加载数据
    print("Loading tensors...")
    points = load_nvidia_tensor(os.path.join(root, "points.tensor")) # [N, 5]
    lidar2img = load_nvidia_tensor(os.path.join(root, "lidar2image.tensor")) # [1, 5, 4, 4]
    images = load_nvidia_tensor(os.path.join(root, "images.tensor")) # [1, 5, 3, 384, 704]
    
    # 反归一化图像以便显示 (Mean/Std 来自你的代码)
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    
    imgs_vis = (images * std + mean) * 255.0
    imgs_vis = np.clip(imgs_vis, 0, 255).astype(np.uint8)[0] # [5, 3, H, W]
    
    # 2. 投影绘制
    num_cams = 5
    for i in range(num_cams):
        img = imgs_vis[i].transpose(1, 2, 0).copy() # [H, W, 3] BGR
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # 获取当前相机的投影矩阵
        proj_mat = lidar2img[0, i] # [4, 4]
        
        # 准备点云 (N, 4) -> (x, y, z, 1)
        pts_3d = points[:, :3]
        ones = np.ones((pts_3d.shape[0], 1))
        pts_homo = np.hstack((pts_3d, ones)) # [N, 4]
        
        # 投影: [N, 4] @ [4, 4].T -> [N, 4]
        pts_2d_homo = pts_homo @ proj_mat.T
        
        # 深度 check
        depth = pts_2d_homo[:, 2]
        mask = depth > 0.1 # 只保留前方的点
        
        pts_2d = pts_2d_homo[mask]
        pts_2d[:, 0] /= pts_2d[:, 2] # u = x/z
        pts_2d[:, 1] /= pts_2d[:, 2] # v = y/z
        
        # 过滤掉图像外的点
        H, W = img.shape[:2]
        mask_x = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < W)
        mask_y = (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < H)
        valid_mask = mask_x & mask_y
        
        valid_pts = pts_2d[valid_mask]
        
        # 绘制
        for pt in valid_pts:
            cv2.circle(img, (int(pt[0]), int(pt[1])), 1, (0, 255, 0), -1)
            
        cv2.imwrite(f"debug_align_cam{i}.jpg", img)
        print(f"Saved debug_align_cam{i}.jpg with {len(valid_pts)} projected points.")

if __name__ == "__main__":
    project_points()