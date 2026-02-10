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
        if path.startswith("data/"):
            path = path.replace("data/", "")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"无法找到点云文件: {path}")

    if path.endswith('.bin'):
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    elif path.endswith('.pcd'):
        with open(path, 'rb') as f:
            while True:
                line = f.readline().strip()
                if line.startswith(b'DATA'):
                    break
            content = f.read()
            data = np.frombuffer(content, dtype=np.float32).reshape(-1, 4)
            return data
    else:
        raise ValueError(f"不支持的点云格式: {path}")

def main():
    # --- 配置区 ---
    pkl_path = 'data/custom/custom_infos_val.pkl' 
    data_root = '.'                     
    out_dir = 'example-data'
    
    # ================= 修改开始：定义两组尺寸 =================
    target_size_pth = (704, 384)       # 用于生成 example.pth
    target_size_tensor = (1920, 1536)  # 用于生成 NVIDIA tensor
    # ================= 修改结束 =================
    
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

    # ==============================================================================
    # 核心逻辑封装：根据传入的 size，计算图像 Tensor 和 变换矩阵
    # ==============================================================================
    def get_cam_data(current_target_size):
        # --- 3. 处理图片 ---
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
            
            # 使用传入的 current_target_size
            img = cv2.resize(img, current_target_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            all_imgs.append((img - mean) / std)

        images_tensor = torch.stack(all_imgs, dim=0).unsqueeze(0)

        # --- 5. 处理矩阵 ---
        intrinsics, cam2ego, cam2lidar, lidar2cam, lidar2img = [], [], [], [], []
        
        l2e = np.eye(4)
        l2e[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix
        l2e[:3, 3] = np.array(info['lidar2ego_translation'])
        e2l = np.linalg.inv(l2e)

        for cam_name in camera_names:
            c_info = info['cams'][cam_name]
            orig_w, orig_h = cam_resolutions[cam_name]
            
            # 使用传入的 current_target_size 计算缩放比例
            sx = current_target_size[0] / orig_w
            sy = current_target_size[1] / orig_h
            
            magic_factor = 1.00
            sx *= magic_factor
            sy *= magic_factor
            
            itrin = np.eye(4)
            raw_itrin = np.array(c_info['cam_intrinsic'])
            itrin[0, 0] = raw_itrin[0, 0] * sx 
            itrin[1, 1] = raw_itrin[1, 1] * sy 
            itrin[0, 2] = raw_itrin[0, 2] * sx 
            itrin[1, 2] = raw_itrin[1, 2] * sy 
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
        
        img_aug = np.eye(4).reshape(1, 1, 4, 4).repeat(5, axis=1).astype(np.float32)
        lidar_aug = np.eye(4).astype(np.float32)

        return (images_tensor, intrinsics_np, cam2ego_np, cam2lidar_np, 
                lidar2cam_np, lidar2img_np, l2e, img_aug, lidar_aug)

    # ==============================================================================
    # 第一步：为 NVIDIA Tensor 生成数据 (使用 target_size_tensor)
    # ==============================================================================
    print(f"--> 正在处理 Tensor 数据，尺寸: {target_size_tensor}")
    (t_images, t_intrinsics, t_c2e, t_c2l, t_l2c, t_l2i, t_l2e, t_img_aug, t_lid_aug) = get_cam_data(target_size_tensor)

    save_nvidia_tensor(t_images, os.path.join(out_dir, "images.tensor"))
    save_nvidia_tensor(t_intrinsics, os.path.join(out_dir, "camera_intrinsics.tensor"))
    save_nvidia_tensor(t_c2e, os.path.join(out_dir, "camera2ego.tensor"))
    save_nvidia_tensor(t_c2l, os.path.join(out_dir, "camera2lidar.tensor"))
    save_nvidia_tensor(t_l2c, os.path.join(out_dir, "lidar2camera.tensor"))
    save_nvidia_tensor(t_l2i, os.path.join(out_dir, "lidar2image.tensor"))
    save_nvidia_tensor(t_l2e.astype(np.float32), os.path.join(out_dir, "lidar2ego.tensor"))
    save_nvidia_tensor(t_img_aug, os.path.join(out_dir, "img_aug_matrix.tensor"))
    save_nvidia_tensor(t_lid_aug, os.path.join(out_dir, "lidar_aug_matrix.tensor"))

    # ================= 4. 处理点云 (独立步骤，只跑一次) =================
    # 点云与图像尺寸无关，保持原来的逻辑
    lidar_path = os.path.join(data_root, info['lidar_path'])
    print(f"正在读取点云: {lidar_path}")
    points_nx4 = read_point_cloud(lidar_path).copy()
    
    # 归一化强度
    points_nx4[:, 3] /= 255.0 
    
    # 补齐到5维
    points = np.concatenate([points_nx4, np.zeros((points_nx4.shape[0], 1), dtype=np.float32)], axis=1)
    
    # 保存点云 Tensor
    save_nvidia_tensor(points, os.path.join(out_dir, "points.tensor"))

    # ==============================================================================
    # 第二步：为 PTH 文件生成数据 (使用 target_size_pth)
    # ==============================================================================
    print(f"--> 正在处理 PTH 数据，尺寸: {target_size_pth}")
    (p_images, p_intrinsics, p_c2e, p_c2l, p_l2c, p_l2i, p_l2e, p_img_aug, p_lid_aug) = get_cam_data(target_size_pth)

    img_metas_dict = {
        "camera_intrinsics": p_intrinsics[0],
        "camera2ego": p_c2e[0],
        "lidar2ego": p_l2e.astype(np.float32),
        "lidar2camera": p_l2c[0],
        "lidar2image": p_l2i[0],
        "img_aug_matrix": p_img_aug[0],
        "lidar_aug_matrix": p_lid_aug,
        "box_type_3d": "LiDAR"
    }

    example_pth = {
        "img": DataContainer(p_images.cuda()), 
        "points": DataContainer([torch.from_numpy(points).cuda()]), # 点云复用上面的结果
        "img_metas": DataContainer(img_metas_dict)
    }
    torch.save(example_pth, os.path.join(out_dir, "example-data.pth"))
    print("\n🚀 生成完毕！Tensor使用大分辨率，PTH使用小分辨率。")

if __name__ == "__main__":
    main()