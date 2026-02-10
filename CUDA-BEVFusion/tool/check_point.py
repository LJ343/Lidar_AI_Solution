import numpy as np
import struct
import os

def check_pcd_stats():
    path = "example-data/points.tensor"
    if not os.path.exists(path):
        print(f"Error: {path} not found")
        return

    print(f"Checking {path}...")
    with open(path, "rb") as f:
        # 读取 Header
        magic = struct.unpack("I", f.read(4))[0]
        ndim = struct.unpack("I", f.read(4))[0]
        dtype = struct.unpack("I", f.read(4))[0]
        # 读取 Shape
        shape = tuple(struct.unpack("I" * ndim, f.read(4 * ndim)))
        # 读取数据
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(shape)
    
    print(f"Shape: {data.shape}") # 应该是 [N, 5]
    
    # 检查 XYZ 范围
    x, y, z = data[:, 0], data[:, 1], data[:, 2]
    intensity = data[:, 3]
    
    print("-" * 30)
    print(f"X Range: {x.min():.2f} ~ {x.max():.2f}")
    print(f"Y Range: {y.min():.2f} ~ {y.max():.2f}")
    print(f"Z Range: {z.min():.2f} ~ {z.max():.2f}")
    print(f"Intensity: {intensity.min():.2f} ~ {intensity.max():.2f}")
    print("-" * 30)
    
    if x.max() > 2000 or x.min() < -2000:
        print("❌ 警告：坐标值极大，可能仍然包含 Header 乱码！")
    else:
        print("✅ 数据范围正常，看起来像是一辆车周围的点云。")

if __name__ == "__main__":
    check_pcd_stats()