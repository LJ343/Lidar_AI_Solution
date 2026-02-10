import struct
import numpy as np

def inspect_official_tensor(file_path):
    with open(file_path, "rb") as f:
        # 1. 读取魔数 (4字节)
        magic = struct.unpack("I", f.read(4))[0]
        # 2. 读取维度数量 ndim (4字节)
        ndim = struct.unpack("I", f.read(4))[0]
        # 3. 读取数据类型 dtype (4字节，通常 0 是 FP32, 1 是 FP16)
        dtype = struct.unpack("I", f.read(4))[0]
        
        # 4. 读取具体的维度数组 (ndim * 4字节)
        shape = struct.unpack("I" * ndim, f.read(ndim * 4))
        
        print(f"文件: {file_path}")
        print(f"魔数 (Magic): {hex(magic)}")
        print(f"维度数量 (ndim): {ndim}")
        print(f"数据类型 (dtype): {dtype}")
        print(f"形状 (shape): {shape}")
        
        # 5. 计算剩余数据大小
        data = np.frombuffer(f.read(), dtype=np.float32)
        print(f"数据前5位: {data[:5]}")
        print(f"总元素个数: {data.size}")

# 试着读取官方随便一个 tensor，比如 camera_intrinsics.tensor
inspect_official_tensor("CUDA-BEVFusion/bevfusion/nuScenes-example-data/lidar2image.tensor")