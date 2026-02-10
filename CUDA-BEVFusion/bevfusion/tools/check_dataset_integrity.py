import pickle
import os
import numpy as np
import cv2
import argparse
from multiprocessing import Pool
from tqdm import tqdm

def check_one_sample(args):
    """
    单个样本检查函数，用于多进程调用
    """
    info, root_path = args
    
    # 错误收集列表
    errors = []

    # ==========================
    # 1. 检查 LiDAR 点云
    # ==========================
    lidar_rel_path = info['lidar_path']
    # 兼容处理：防止路径重复拼接 (例如 data/custom/data/custom/...)
    if lidar_rel_path.startswith(root_path):
        # 如果 pkl 里已经是完整路径，直接用
        lidar_path = lidar_rel_path
    else:
        # 否则进行拼接
        lidar_path = os.path.join(root_path, lidar_rel_path)

    if not os.path.exists(lidar_path):
        errors.append(f"[Missing LiDAR] {lidar_path}")
    else:
        try:
            # 尝试完整读取 PCD 数据 (模拟训练时的读取逻辑)
            with open(lidar_path, 'rb') as f:
                # 跳过 header
                while True:
                    line = f.readline().strip()
                    if line == b'DATA binary':
                        break
                    if not line:
                        raise ValueError("Unexpected EOF in header")
                # 读取二进制块
                content = f.read()
                # 尝试转为 numpy
                points = np.frombuffer(content, dtype=np.float32)
                if points.size == 0:
                     errors.append(f"[Empty LiDAR] {lidar_path} is empty")
        except Exception as e:
            errors.append(f"[Corrupt LiDAR] {lidar_path} -> {str(e)}")

    # ==========================
    # 2. 检查 Camera 图片
    # ==========================
    if 'cams' in info:
        for cam_name, cam_info in info['cams'].items():
            img_rel_path = cam_info['data_path']
            
            if img_rel_path.startswith(root_path):
                img_path = img_rel_path
            else:
                img_path = os.path.join(root_path, img_rel_path)

            if not os.path.exists(img_path):
                errors.append(f"[Missing Image] {img_path}")
            else:
                try:
                    # 使用 OpenCV 读取，检查是否损坏
                    # cv2.IMREAD_COLOR 会加载图像，如果损坏通常返回 None
                    img = cv2.imread(img_path)
                    if img is None:
                        errors.append(f"[Corrupt Image] {img_path} -> cv2 returned None")
                    else:
                        # 额外检查：有些图虽然能读，但数据是坏的，比如 shape 不对
                        if img.shape[0] == 0 or img.shape[1] == 0:
                            errors.append(f"[Invalid Shape] {img_path} -> {img.shape}")
                except Exception as e:
                    errors.append(f"[Read Error] {img_path} -> {str(e)}")

    return errors

def main():
    parser = argparse.ArgumentParser(description="Check dataset integrity from PKL file")
    parser.add_argument("--pkl", type=str, default="data/custom/custom_infos_train.pkl", help="Path to the .pkl file")
    parser.add_argument("--root", type=str, default=".", help="Dataset root path (usually . or data/custom/)")
    parser.add_argument("--workers", type=int, default=16, help="Number of worker processes")
    args = parser.parse_args()

    print(f"Loading PKL: {args.pkl} ...")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    
    infos = data['infos']
    print(f"Total samples to check: {len(infos)}")
    print(f"Using {args.workers} workers. This might take a while...")

    # 准备参数
    # 如果 PKL 里已经是 'data/custom/...'，这里的 root 建议设为 '.'
    # 如果 PKL 里是 'scene_1/...', 这里的 root 建议设为 'data/custom/'
    # 根据你之前的调试，你的 PKL 现在应该是包含 'data/custom/' 前缀的，所以 root 传 '.' 即可
    task_args = [(info, args.root) for info in infos]

    # 多进程并行检查
    all_errors = []
    with Pool(args.workers) as pool:
        for errors in tqdm(pool.imap_unordered(check_one_sample, task_args), total=len(infos)):
            if errors:
                all_errors.extend(errors)

    print("\n" + "="*50)
    print("Check Finished!")
    print("="*50)

    if len(all_errors) == 0:
        print("✅ GREAT! No corrupt files found.")
    else:
        print(f"❌ FOUND {len(all_errors)} PROBLEMS:")
        for err in all_errors:
            print(err)
        print("="*50)
        print("Please fix/remove these files and regenerate the PKL.")

if __name__ == "__main__":
    main()