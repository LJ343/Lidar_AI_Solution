import numpy as np
import os

# 请替换为您数据集中真实存在的任意一个 PCD 文件路径
pcd_path = "data/custom/scene_2/lidar_point_cloud_0/1760429172.pcd" 

def check_pcd_range():
    print(f"Checking file: {pcd_path}")
    if not os.path.exists(pcd_path):
        print("Error: File not found.")
        return

    try:
        with open(pcd_path, 'rb') as f:
            # 跳过 header
            while True:
                line = f.readline().strip()
                if line == b'DATA binary':
                    break
            content = f.read()
            # 读取数据
            points = np.frombuffer(content, dtype=np.float32).reshape(-1, 4)
            
        # 提取 xyz
        xyz = points[:, :3]
        
        print("-" * 30)
        print(f"Total points: {xyz.shape[0]}")
        print(f"X range: [{xyz[:, 0].min():.2f}, {xyz[:, 0].max():.2f}]")
        print(f"Y range: [{xyz[:, 1].min():.2f}, {xyz[:, 1].max():.2f}]")
        print(f"Z range: [{xyz[:, 2].min():.2f}, {xyz[:, 2].max():.2f}]")
        print("-" * 30)
        
        # 检查是否在 Config 范围内
        cfg_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
        print(f"Config range: {cfg_range}")
        
        # 简单的包含性检查
        in_box_mask = (
            (xyz[:, 0] > cfg_range[0]) & (xyz[:, 0] < cfg_range[3]) &
            (xyz[:, 1] > cfg_range[1]) & (xyz[:, 1] < cfg_range[4]) &
            (xyz[:, 2] > cfg_range[2]) & (xyz[:, 2] < cfg_range[5])
        )
        valid_points = in_box_mask.sum()
        print(f"Points inside Config range: {valid_points} ({valid_points/xyz.shape[0]*100:.2f}%)")
        
        if valid_points == 0:
            print("\n【结论】严重问题！所有点都在配置范围之外！模型当然会报错 N=0！")
        else:
            print("\n【结论】范围看起来还可以，可能是其他问题。")

    except Exception as e:
        print(f"Error reading file: {e}")

if __name__ == "__main__":
    check_pcd_range()