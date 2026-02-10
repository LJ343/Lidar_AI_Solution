import os
import torch
import pickle
import numpy as np
import cv2
import struct
from pyquaternion import Quaternion

# 1. 保持 DataContainer 定义
class DataContainer:
    def __init__(self, data, **kwargs):
        self.data = [data]
        self._data = data

# 2. NVIDIA 专用 Tensor 保存函数
def save_nvidia_tensor(tensor, path):
    """
    Header: Magic(4B) + Ndim(4B) + Dtype(4B) + Shape(Ndim*4B)
    Magic: 0x33ff1101, Dtype: 3 (Float32)
    """
    if isinstance(tensor, torch.Tensor):
        data = tensor.detach().cpu().numpy().astype(np.float32)
    else:
        data = np.array(tensor, dtype=np.float32)

    magic = 0x33ff1101
    dtype = 3           # Float32
    ndim = len(data.shape)
    shape = data.shape

    with open(path, "wb") as f:
        f.write(struct.pack("I", magic))
        f.write(struct.pack("I", ndim))
        f.write(struct.pack("I", dtype))
        for s in shape:
            f.write(struct.pack("I", s))
        f.write(data.tobytes())
    print(f"✅ 生成: {path:40s} | Shape: {str(shape)}")

# 【新增】专门读取 PCD 文件的函数 (跳过 Header)
def read_point_cloud(path):
    if not os.path.exists(path):
        # 尝试修复路径前缀问题
        if path.startswith("data/"):
            path = path.replace("data/", "")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"无法找到点云文件: {path}")

    # 处理 .bin (KITTI 格式)
    if path.endswith('.bin'):
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    
    # 处理 .pcd (你的格式)
    elif path.endswith('.pcd'):
        with open(path, 'rb') as f:
            while True:
                line = f.readline().strip()
                # 找到 DATA binary 或 DATA ascii 后，下一行才是数据
                if line.startswith(b'DATA'):
                    break
            
            # 读取剩余所有二进制数据
            content = f.read()
            # 根据你的 header: FIELDS x y z intensity -> 4个float
            data = np.frombuffer(content, dtype=np.float32).reshape(-1, 4)
            return data
    else:
        raise ValueError(f"不支持的点云格式: {path}")

def main():
    # --- 配置区 ---
    pkl_path = 'data/custom/custom_infos_val.pkl' 
    data_root = '.'                     
    out_dir = 'example-data'
    # target_size = (704, 384)
    target_size = (1920, 1536)
    
    camera_names = ['CAM_0', 'CAM_1', 'CAM_2', 'CAM_3', 'CAM_4']
    
    cam_resolutions = {
        'CAM_0': (3840, 2160),
        'CAM_1': (1920, 1536),
        'CAM_2': (1920, 1536),
        'CAM_3': (1920, 1536),
        'CAM_4': (1920, 1536)
    }

    os.makedirs(out_dir, exist_ok=True)

    print(f"正在读取 {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    info = data['infos'][0] 
    print(f"使用帧 ID: {info.get('token', 'Unknown')}")

    # ================= 3. 处理图片 (Shape: 1, 5, 3, H, W) =================
    all_imgs = []
    for cam_name in camera_names:
        img_path = os.path.join(data_root, info['cams'][cam_name]['data_path'])
        img = cv2.imread(img_path)
        if img is None: 
            if img_path.startswith("data/"):
                img_path = img_path.replace("data/", "")
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f"找不到图片: {img_path}")
        
        img = cv2.resize(img, target_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        all_imgs.append((img - mean) / std)

    images_tensor = torch.stack(all_imgs, dim=0).unsqueeze(0) 
    save_nvidia_tensor(images_tensor, os.path.join(out_dir, "images.tensor"))

    # ================= 4. 处理点云 (Shape: N, 5) =================
    lidar_path = os.path.join(data_root, info['lidar_path'])
    
    # 【关键修改】使用专门的函数读取，不再直接 np.fromfile
    print(f"正在读取点云: {lidar_path}")
    points_nx4 = read_point_cloud(lidar_path).copy() # <--- 这里加 .copy()
    # points_nx4 = read_point_cloud(lidar_path)

    # ================= 修改开始 =================
    # 【新增】归一化强度。如果你的雷达原始强度是 0-255，必须除以 255 变成 0-1
    # 否则模型会认为这些点是异常噪点，直接忽略，导致检测为 0
    points_nx4[:, 3] /= 255.0 
    # ================= 修改结束 =================
    
    # 补齐到5维 (x,y,z,i,0)
    # 输入 points_nx4 是 [N, 4] -> 输出 points 是 [N, 5]
    points = np.concatenate([points_nx4, np.zeros((points_nx4.shape[0], 1), dtype=np.float32)], axis=1)
    
    save_nvidia_tensor(points, os.path.join(out_dir, "points.tensor"))

    # ================= 5. 处理矩阵 (Shape: 1, 5, 4, 4) =================
    intrinsics, cam2ego, cam2lidar, lidar2cam, lidar2img = [], [], [], [], []
    
    l2e = np.eye(4)
    l2e[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    l2e[:3, 3] = np.array(info['lidar2ego_translation'])
    e2l = np.linalg.inv(l2e)

    for cam_name in camera_names:
        c_info = info['cams'][cam_name]
        orig_w, orig_h = cam_resolutions[cam_name]
        sx = target_size[0] / orig_w
        sy = target_size[1] / orig_h
        
        # 魔法系数 (Magic Factor) - 防止崩溃的关键
        # magic_factor = 0.44 
        magic_factor = 1.00
        sx *= magic_factor
        sy *= magic_factor
        
        itrin = np.eye(4)
        raw_itrin = np.array(c_info['cam_intrinsic'])
        itrin[0, 0] = raw_itrin[0, 0] * sx # fx
        itrin[1, 1] = raw_itrin[1, 1] * sy # fy
        itrin[0, 2] = raw_itrin[0, 2] * sx # cx
        itrin[1, 2] = raw_itrin[1, 2] * sy # cy
        intrinsics.append(itrin)
        
        c2e = np.eye(4)
        c2e[:3, :3] = Quaternion(c_info['sensor2ego_rotation']).rotation_matrix
        c2e[:3, 3] = np.array(c_info['sensor2ego_translation'])
        cam2ego.append(c2e)
        
        c2l = e2l @ c2e
        cam2lidar.append(c2l)
        
        l2c = np.linalg.inv(c2l)
        lidar2cam.append(l2c)
        
        l2i = itrin @ l2c
        lidar2img.append(l2i)

    intrinsics_np = np.stack(intrinsics).astype(np.float32)[None]
    cam2ego_np = np.stack(cam2ego).astype(np.float32)[None]
    cam2lidar_np = np.stack(cam2lidar).astype(np.float32)[None]
    lidar2cam_np = np.stack(lidar2cam).astype(np.float32)[None]
    lidar2img_np = np.stack(lidar2img).astype(np.float32)[None]

    save_nvidia_tensor(intrinsics_np, os.path.join(out_dir, "camera_intrinsics.tensor"))
    save_nvidia_tensor(cam2ego_np, os.path.join(out_dir, "camera2ego.tensor"))
    save_nvidia_tensor(cam2lidar_np, os.path.join(out_dir, "camera2lidar.tensor"))
    save_nvidia_tensor(lidar2cam_np, os.path.join(out_dir, "lidar2camera.tensor"))
    save_nvidia_tensor(lidar2img_np, os.path.join(out_dir, "lidar2image.tensor"))
    save_nvidia_tensor(l2e.astype(np.float32), os.path.join(out_dir, "lidar2ego.tensor"))

    img_aug = np.eye(4).reshape(1, 1, 4, 4).repeat(5, axis=1).astype(np.float32)
    save_nvidia_tensor(img_aug, os.path.join(out_dir, "img_aug_matrix.tensor"))
    
    lidar_aug = np.eye(4).astype(np.float32)
    save_nvidia_tensor(lidar_aug, os.path.join(out_dir, "lidar_aug_matrix.tensor"))

    img_metas_dict = {
        "camera_intrinsics": intrinsics_np[0],
        "camera2ego": cam2ego_np[0],
        "lidar2ego": l2e.astype(np.float32),
        "lidar2camera": lidar2cam_np[0],
        "lidar2image": lidar2img_np[0],
        "img_aug_matrix": img_aug[0],
        "lidar_aug_matrix": lidar_aug,
        "box_type_3d": "LiDAR"
    }

    example_pth = {
        "img": DataContainer(images_tensor.cuda()), 
        "points": DataContainer([torch.from_numpy(points).cuda()]), 
        "img_metas": DataContainer(img_metas_dict)
    }
    torch.save(example_pth, os.path.join(out_dir, "example-data.pth"))
    print("\n🚀 生成完毕！现在点云数据应该没有条纹了。")

if __name__ == "__main__":
    main()