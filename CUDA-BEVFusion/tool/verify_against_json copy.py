import torch
import numpy as np
import json
import os
import struct

# 您提供的 JSON 数据
JSON_DATA = [
    {
        "camera_internal": {
            "fx": 1911.8004284815,
            "fy": 1911.4993382887,
            "cx": 1919.4136786982,
            "cy": 1085.2378689507
        },
        "width": 3840,
        "height": 2160,
        "camera_external": [
            0.044034262401725005, -0.9966890406314057, -0.06835541968618314, 0.008497492752188685,
            0.03579118122535935, 0.06995179316074752, -0.9969081387103376, 2.122063794550057,
            0.9983895508387884, 0.04145157211188816, 0.038752965035919004, -1.364993587830429,
            0.0, 0.0, 0.0, 1.0
        ],
        "rowMajor": True
    },
    {
        "camera_internal": {
            "fx": 509.9832406642,
            "fy": 509.6943933421,
            "cx": 964.0331001745,
            "cy": 764.0007851419
        },
        "width": 1920,
        "height": 1536,
        "camera_external": [
            0.024591201274046, -0.9996060364616035, -0.013564617863870419, -0.05836166086393008,
            -0.003923953941350542, 0.013472115551865832, -0.9999015292573182, 1.149115837020856,
            0.9996894130656812, 0.024641974192139156, -0.0035911274730422277, -1.320403418672964,
            0.0, 0.0, 0.0, 1.0
        ],
        "rowMajor": True
    },
    {
        "camera_internal": {
            "fx": 510.545228811,
            "fy": 511.0510726843,
            "cx": 959.9473472386,
            "cy": 767.2709106535
        },
        "width": 1920,
        "height": 1536,
        "camera_external": [
            0.9999828989315899, 0.005719611318455143, 0.0012099982331273895, 0.02323015983807119,
            0.0013805154047586957, -0.029903336837260066, -0.9995518711649066, 2.2463048956297356,
            -0.005680865131895318, 0.9995364502991757, -0.0299107212837561, -0.7343218348556745,
            0.0, 0.0, 0.0, 1.0
        ],
        "rowMajor": True
    },
    {
        "camera_internal": {
            "fx": 510.1355067259,
            "fy": 510.2367174273,
            "cx": 958.9423173562,
            "cy": 768.2943357117
        },
        "width": 1920,
        "height": 1536,
        "camera_external": [
            -0.9998329193053033, -0.013194051993418577, -0.012614373851990268, 0.06367667104250271,
            0.011816754220899282, 0.05887295384570517, -0.9981956947437932, 2.180801185841222,
            0.013912883760891198, -0.9981782771413332, -0.05870727217479937, -0.5809966813179075,
            0.0, 0.0, 0.0, 1.0
        ],
        "rowMajor": True
    },
    {
        "camera_internal": {
            "fx": 1015.3881573058,
            "fy": 1015.463170222,
            "cx": 961.1984689223,
            "cy": 765.2334051341
        },
        "width": 1920,
        "height": 1536,
        "camera_external": [
            0.01773142642258621, 0.9988270057325672, 0.04506319274124346, -0.06691811811604587,
            0.04855099753452826, 0.04415697529558141, -0.9978438252546324, 2.457914582538193,
            -0.9986628691216194, 0.019881049620643833, -0.04771103231577433, -1.2216957053515871,
            0.0, 0.0, 0.0, 1.0
        ],
        "rowMajor": True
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

def compare_matrix(name, actual, expected, atol=1e-3):
    diff = np.abs(actual - expected)
    if np.all(diff < atol):
        print(f"✅ {name} 验证通过")
        return True
    else:
        print(f"❌ {name} 验证失败!")
        print(f"   最大误差: {diff.max()}")
        print(f"   期望值 (Top-left 4x4 subset): \n{expected[:4,:4]}")
        print(f"   实际值 (Top-left 4x4 subset): \n{actual[:4,:4]}")
        return False

def main():
    root_dir = "example-data"
    intrinsics_path = os.path.join(root_dir, "camera_intrinsics.tensor")
    extrinsics_path = os.path.join(root_dir, "camera2lidar.tensor")

    print(f"正在加载 Tensor 文件: {root_dir}")
    tensor_intrinsics = load_nvidia_tensor(intrinsics_path) # [1, 5, 4, 4]
    tensor_extrinsics = load_nvidia_tensor(extrinsics_path) # [1, 5, 4, 4]

    if tensor_intrinsics is None or tensor_extrinsics is None:
        return

    # 目标尺寸 (参考 dump_by_pkl.py)
    TARGET_W, TARGET_H = 704, 384
    # Magic Factor (你在 dump_by_pkl.py 里设置的值，如果是 1.0)
    MAGIC_FACTOR = 1.0 

    print("\n================== 开始验证 ==================")
    
    for i, cam_data in enumerate(JSON_DATA):
        print(f"\n[Camera {i}]")
        
        # 1. 验证外参 (Camera -> LiDAR)
        # JSON 中的 camera_external 应该就是 cam2lidar 矩阵 (4x4 flat list)
        json_ext = np.array(cam_data["camera_external"]).reshape(4, 4)
        tensor_ext = tensor_extrinsics[0, i, :, :]
        
        compare_matrix("外参 (Camera2LiDAR)", tensor_ext, json_ext)

        # 2. 验证内参 (Intrinsics)
        # 需要应用缩放逻辑
        orig_w = cam_data["width"]
        orig_h = cam_data["height"]
        
        sx = (TARGET_W / orig_w) * MAGIC_FACTOR
        sy = (TARGET_H / orig_h) * MAGIC_FACTOR
        
        json_int = cam_data["camera_internal"]
        expected_fx = json_int["fx"] * sx
        expected_fy = json_int["fy"] * sy
        expected_cx = json_int["cx"] * sx
        expected_cy = json_int["cy"] * sy
        
        # Tensor 内参矩阵结构
        # [[fx, 0, cx, 0],
        #  [0, fy, cy, 0],
        #  [0, 0,  1,  0],
        #  [0, 0,  0,  1]]
        tensor_int = tensor_intrinsics[0, i, :, :]
        
        actual_fx = tensor_int[0, 0]
        actual_fy = tensor_int[1, 1]
        actual_cx = tensor_int[0, 2]
        actual_cy = tensor_int[1, 2]
        
        print(f"   内参缩放因子: sx={sx:.4f}, sy={sy:.4f}")
        
        err_fx = abs(actual_fx - expected_fx)
        err_fy = abs(actual_fy - expected_fy)
        err_cx = abs(actual_cx - expected_cx)
        err_cy = abs(actual_cy - expected_cy)
        
        if max(err_fx, err_fy, err_cx, err_cy) < 1.0: # 允许 1 像素误差
            print(f"✅ 内参验证通过")
        else:
            print(f"❌ 内参验证失败!")
            print(f"   fx: 期望 {expected_fx:.2f} vs 实际 {actual_fx:.2f} (diff {err_fx:.2f})")
            print(f"   fy: 期望 {expected_fy:.2f} vs 实际 {actual_fy:.2f} (diff {err_fy:.2f})")
            print(f"   cx: 期望 {expected_cx:.2f} vs 实际 {actual_cx:.2f} (diff {err_cx:.2f})")
            print(f"   cy: 期望 {expected_cy:.2f} vs 实际 {actual_cy:.2f} (diff {err_cy:.2f})")

if __name__ == "__main__":
    main()