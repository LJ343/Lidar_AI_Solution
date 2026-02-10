import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# 配置路径
root_path = "./data/custom"
pkl_path = "./data/custom/custom_infos_train.pkl"
output_image = "debug_vis.png" # 结果保存为图片

def read_pcd(pcd_path):
    """ 读取 PCD (跳过 header) """
    try:
        with open(pcd_path, 'rb') as f:
            while True:
                line = f.readline().strip()
                if line == b'DATA binary':
                    break
            content = f.read()
            # 假设 x,y,z,i (float32)
            points = np.frombuffer(content, dtype=np.float32)
            points = points.reshape(-1, 4) 
        return points
    except Exception as e:
        print(f"Error reading pcd: {e}")
        return np.zeros((0, 4))

def get_corners(box):
    """ 计算 Box 的 4 个角点 (BEV) """
    # box: x, y, z, dx, dy, dz, yaw
    x, y, z, dx, dy, dz, yaw = box[:7]
    
    # 旋转矩阵 (2D)
    c = np.cos(yaw)
    s = np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    
    # 原始角点 (相对于中心)
    # dx 是长(l)，dy 是宽(w) -> NuScenes 习惯 dx=w, dy=l, dz=h
    # 但我们 converter 里写的是 dx, dy, dz. 通常 dx是x轴方向长度
    corners = np.array([
        [dx/2,  dy/2],
        [dx/2, -dy/2],
        [-dx/2, -dy/2],
        [-dx/2,  dy/2]
    ])
    
    # 旋转 + 平移
    corners_rotated = np.dot(corners, R.T) + np.array([x, y])
    return corners_rotated

def check_data():
    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    infos = data['infos']
    idx = 5  # 查看第 5 帧
    info = infos[idx]
    
    lidar_rel_path = info['lidar_path']
    lidar_path = os.path.join(root_path, lidar_rel_path)
    
    print(f"Checking sample {idx}")
    print(f"Lidar Path: {lidar_path}")
    
    # 1. 读取点云
    points = read_pcd(lidar_path)
    if points.shape[0] == 0: return

    # 2. 准备绘图
    plt.figure(figsize=(12, 12), facecolor='white')
    ax = plt.gca()
    
    # 绘制点云 (只画 x, y)，限制范围以便看清中间
    mask = (np.abs(points[:, 0]) < 60) & (np.abs(points[:, 1]) < 60)
    points_filtered = points[mask]
    
    # 绘制点 (灰色，小点)
    plt.scatter(points_filtered[:, 0], points_filtered[:, 1], s=0.5, c='gray', alpha=0.5, label='Lidar Points')
    
    # 3. 读取并绘制 GT Boxes
    gt_boxes = info['gt_boxes'] 
    print(f"Found {len(gt_boxes)} objects")
    
    for i in range(len(gt_boxes)):
        corners = get_corners(gt_boxes[i])
        # 闭合矩形
        corners = np.vstack([corners, corners[0]])
        plt.plot(corners[:, 0], corners[:, 1], 'r-', linewidth=2) # 红色框
        
        # 画个箭头或标记表示车头 (第一条边通常是前或后)
        # 简单起见，只画中心点
        plt.plot(gt_boxes[i][0], gt_boxes[i][1], 'ro', markersize=2)

    plt.title(f"Sample {idx} - BEV Visualization")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.axis('equal') # 保证比例一致
    plt.grid(True)
    plt.xlim(-50, 50)
    plt.ylim(-50, 50)
    
    # 保存图片
    plt.savefig(output_image, dpi=100)
    print(f"Visualization saved to {output_image}")

if __name__ == "__main__":
    check_data()