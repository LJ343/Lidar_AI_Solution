import torch
import numpy as np
import os
import struct

# 您提供的 JSON 数据 (用于真值计算)
JSON_DATA = [
    {
        "camera_internal": {"fx": 1911.8004, "fy": 1911.4993, "cx": 1919.4137, "cy": 1085.2379},
        "width": 3840, "height": 2160,
        "camera_external": [0.044034, -0.996689, -0.068355, 0.008497, 0.035791, 0.069952, -0.996908, 2.122064, 0.998390, 0.041452, 0.038753, -1.364994, 0.0, 0.0, 0.0, 1.0]
    },
    {
        "camera_internal": {"fx": 509.9832, "fy": 509.6944, "cx": 964.0331, "cy": 764.0008},
        "width": 1920, "height": 1536,
        "camera_external": [0.024591, -0.999606, -0.013565, -0.058362, -0.003924, 0.013472, -0.999902, 1.149116, 0.999689, 0.024642, -0.003591, -1.320403, 0.0, 0.0, 0.0, 1.0]
    },
    {
        "camera_internal": {"fx": 510.5452, "fy": 511.0511, "cx": 959.9473, "cy": 767.2709},
        "width": 1920, "height": 1536,
        "camera_external": [0.999983, 0.005720, 0.001210, 0.023230, 0.001381, -0.029903, -0.999552, 2.246305, -0.005681, 0.999536, -0.029911, -0.734322, 0.0, 0.0, 0.0, 1.0]
    },
    {
        "camera_internal": {"fx": 510.1355, "fy": 510.2367, "cx": 958.9423, "cy": 768.2943},
        "width": 1920, "height": 1536,
        "camera_external": [-0.999833, -0.013194, -0.012614, 0.063677, 0.011817, 0.058873, -0.998196, 2.180801, 0.013913, -0.998178, -0.058707, -0.580997, 0.0, 0.0, 0.0, 1.0]
    },
    {
        "camera_internal": {"fx": 1015.3882, "fy": 1015.4632, "cx": 961.1985, "cy": 765.2334},
        "width": 1920, "height": 1536,
        "camera_external": [0.017731, 0.998827, 0.045063, -0.066918, 0.048551, 0.044157, -0.997844, 2.457915, -0.998663, 0.019881, -0.047711, -1.221696, 0.0, 0.0, 0.0, 1.0]
    }
]

def load_nvidia_tensor(path):
    if not os.path.exists(path):
        print(f"❌ 无法找到文件: {path}")
        return None
    with open(path, "rb") as f:
        magic = struct.unpack("I", f.read(4))[0]
        ndim = struct.unpack("I", f.read(4))[0]
        dtype = struct.unpack("I", f.read(4))[0]
        shape = tuple(struct.unpack("I" * ndim, f.read(4 * ndim)))
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(shape)
    return data

def main():
    root = "example-data"
    
    # ================= 1. 验证 img_aug_matrix (应该是单位矩阵) =================
    print(f"\n--- 验证 img_aug_matrix.tensor ---")
    aug_tensor = load_nvidia_tensor(os.path.join(root, "img_aug_matrix.tensor"))
    
    if aug_tensor is not None:
        # 期望是 4x4 单位矩阵
        identity = np.eye(4, dtype=np.float32)
        # aug_tensor shape 通常是 [1, 5, 4, 4]
        is_identity = True
        for i in range(5):
            mat = aug_tensor[0, i]
            if not np.allclose(mat, identity, atol=1e-5):
                is_identity = False
                print(f"❌ Camera {i} 的 Augmentation Matrix 不是单位矩阵！")
                print(mat)
                break
        
        if is_identity:
            print(f"✅ img_aug_matrix 验证通过 (全为单位矩阵，符合 dump_by_pkl.py 逻辑)")

    # ================= 2. 验证 lidar2image (投影矩阵) =================
    print(f"\n--- 验证 lidar2image.tensor ---")
    l2i_tensor = load_nvidia_tensor(os.path.join(root, "lidar2image.tensor"))
    
    # 目标尺寸
    TARGET_W, TARGET_H = 704, 384
    MAGIC_FACTOR = 1.0

    if l2i_tensor is not None:
        for i, cam_data in enumerate(JSON_DATA):
            # 1. 构建缩放后的内参 K
            orig_w = cam_data["width"]
            orig_h = cam_data["height"]
            sx = (TARGET_W / orig_w) * MAGIC_FACTOR
            sy = (TARGET_H / orig_h) * MAGIC_FACTOR
            
            K = np.eye(4)
            K[0, 0] = cam_data["camera_internal"]["fx"] * sx
            K[1, 1] = cam_data["camera_internal"]["fy"] * sy
            K[0, 2] = cam_data["camera_internal"]["cx"] * sx
            K[1, 2] = cam_data["camera_internal"]["cy"] * sy
            
            # 2. 获取 Lidar2Camera 矩阵 (直接使用 JSON 的 camera_external)
            # 注意：上一轮验证说明 JSON 数据很可能已经是 Lidar2Cam 了
            # 因为 tensor(Cam2Lidar) 是 JSON 的逆。
            # 所以这里我们直接用 JSON 数据作为 T_lidar2cam
            Lidar2Cam = np.array(cam_data["camera_external"]).reshape(4, 4)
            
            # 3. 计算理论上的 Lidar2Image
            # P = K * T_lidar2cam
            expected_l2i = K @ Lidar2Cam
            
            # 4. 获取实际 Tensor 值
            actual_l2i = l2i_tensor[0, i]
            
            # 5. 对比
            diff = np.abs(actual_l2i - expected_l2i).max()
            
            if diff < 0.1: # 允许少量浮点误差
                print(f"✅ Camera {i}: 验证通过 (误差 {diff:.4f})")
            else:
                print(f"❌ Camera {i}: 验证失败! 误差 {diff:.4f}")
                print(f"   期望:\n{expected_l2i[:3, :]}")
                print(f"   实际:\n{actual_l2i[:3, :]}")

if __name__ == "__main__":
    main()