import mmcv
import numpy as np
import os
from os import path as osp
import json
import yaml
from pyquaternion import Quaternion

# 1. 定义类别映射
class_names = ['car', 'truck', 'bus', 'bicycle', 'pedestrian']
class_order = [0, 1, 2, 3, 4]
categories = dict(zip(class_names, class_order))

def orthogonalize_matrix(R):
    """
    使用 SVD 将 3x3 矩阵正交化，解决 'Matrix must be orthogonal' 报错
    """
    U, S, Vt = np.linalg.svd(R)
    R_orth = np.dot(U, Vt)
    if np.linalg.det(R_orth) < 0:
        U[:, -1] *= -1
        R_orth = np.dot(U, Vt)
    return R_orth

def create_custom_infos(root_path, info_prefix, version='v1.0-trainval'):
    """
    生成适配 MIT BEVFusion 的 pkl 文件
    """
    config_file = osp.join(root_path, "trainval.yaml")
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    train_scenes = config["train"]
    val_scenes = config["val"]

    train_infos = []
    val_infos = []
    
    all_files = os.listdir(root_path)
    
    for scene in all_files:
        if not scene.startswith("scene_"):
            continue
        if not os.path.isdir(osp.join(root_path, scene)):
            continue

        if scene not in train_scenes and scene not in val_scenes:
            continue

        print(f"Processing scene: {scene}")
        scene_dir = osp.join(root_path, scene)
        point_cloud_dir = osp.join(scene_dir, "lidar_point_cloud_0")
        label_dir = osp.join(scene_dir, "labels")
        camera_config_dir = osp.join(scene_dir, "camera_config")

        if not os.path.exists(point_cloud_dir):
            print(f"Warning: {point_cloud_dir} missing")
            continue

        frames = [os.path.splitext(f)[0] for f in os.listdir(point_cloud_dir) if f.endswith('.pcd') or f.endswith('.bin')]
        frames.sort(key=lambda x: int(x))

        for frame_idx, token in enumerate(frames):
            lidar_filename = token + ".pcd"
            if not os.path.exists(osp.join(point_cloud_dir, lidar_filename)):
                lidar_filename = token + ".bin"
            
            lidar_path = osp.join(point_cloud_dir, lidar_filename)
            label_path = osp.join(label_dir, token + ".txt")
            calib_path = osp.join(camera_config_dir, token + ".json")

            info = {
                'lidar_path': osp.relpath(lidar_path, '.'),
                'token': f"{scene}_{token}",
                'prev': '', 
                'next': '',
                'sweeps': [], 
                'cams': dict(),
                'scene_token': scene,
                'frame_idx': frame_idx,
                'timestamp': float(token), 
                # 【必需字段1】location，防止 KeyError: 'location'
                'location': 'boston-seaport',
                'lidar2ego_translation': [0.0, 0.0, 0.0],
                'lidar2ego_rotation': [1.0, 0.0, 0.0, 0.0], 
                'ego2global_translation': [0.0, 0.0, 0.0],
                'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],
            }

            # 2. 处理相机
            camera_map = {
                '0': 'CAM_0', '1': 'CAM_1', '2': 'CAM_2', '3': 'CAM_3', '4': 'CAM_4'
            }
            
            if os.path.exists(calib_path):
                with open(calib_path, 'r') as f:
                    calib_data = json.load(f)

                if isinstance(calib_data, list):
                    pass
                else:
                    print(f"Error: {calib_path} format unknown")
                    continue

                for cam_id_str, cam_name in camera_map.items():
                    cam_id = int(cam_id_str)
                    if cam_id >= len(calib_data): continue

                    img_path = osp.join(scene_dir, f"camera_image_{cam_id_str}", token + ".png")
                    
                    if not os.path.exists(img_path):
                        continue
                    
                    cam_params = calib_data[cam_id]
                    P_values = cam_params['camera_internal']
                    RT_list = cam_params['camera_external']
                    
                    lidar2cam = np.array(RT_list).reshape(4, 4)
                    cam2lidar = np.linalg.inv(lidar2cam)
                    
                    R_cam2lidar = cam2lidar[:3, :3]
                    T_cam2lidar = cam2lidar[:3, 3]

                    R_orth = orthogonalize_matrix(R_cam2lidar)

                    intrinsic = np.array([
                        [P_values['fx'], 0.0, P_values['cx']],
                        [0.0, P_values['fy'], P_values['cy']],
                        [0.0, 0.0, 1.0]
                    ])

                    cam_info = {
                        'data_path': osp.relpath(img_path, '.'),
                        'type': cam_name,
                        'sensor2lidar_translation': T_cam2lidar.tolist(),
                        'sensor2lidar_rotation': R_orth.tolist(),
                        'cam_intrinsic': intrinsic.tolist(),       
                        'camera_intrinsics': intrinsic.tolist(),  
                        'sensor2ego_translation': T_cam2lidar.tolist(),
                        'sensor2ego_rotation': Quaternion(matrix=R_orth).elements.tolist(), 
                    }
                    info['cams'][cam_name] = cam_info

            # 3. 处理 Labels
            gt_boxes = []
            gt_names = []
            
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        if len(parts) < 8: continue
                        
                        try:
                            x = float(parts[0])
                            y = float(parts[1])
                            z = float(parts[2])
                            dx = float(parts[3]) 
                            dy = float(parts[4]) 
                            dz = float(parts[5]) 
                            yaw = float(parts[6])
                            cls_name = parts[7]
                        except ValueError:
                            continue
                        
                        if cls_name not in class_names:
                            continue
                            
                        # 9维: x, y, z, dx, dy, dz, yaw, vx, vy
                        box_7d = [x, y, z, dx, dy, dz, yaw]
                        gt_boxes.append(box_7d)
                        gt_names.append(cls_name)

            if gt_boxes:
                info['gt_boxes'] = np.array(gt_boxes).astype(np.float32)
                info['gt_names'] = np.array(gt_names)
                # 【必需字段2】gt_velocity， KeyError: 'gt_velocity'
                # 即使没有速度，也要填0，形状是 (N, 2)
                info['gt_velocity'] = np.zeros((len(gt_boxes), 2), dtype=np.float32)
                
                info['valid_flag'] = np.array([True] * len(gt_boxes), dtype=bool)
                info['num_lidar_pts'] = np.zeros(len(gt_boxes), dtype=int)
                # 【必需字段3】num_radar_pts，防止 KeyError
                info['num_radar_pts'] = np.zeros(len(gt_boxes), dtype=int)
            else:
                info['gt_boxes'] = np.zeros((0, 7), dtype=np.float32)
                info['gt_names'] = np.array([])
                info['gt_velocity'] = np.zeros((0, 2), dtype=np.float32)
                info['valid_flag'] = np.array([], dtype=bool)
                info['num_lidar_pts'] = np.array([], dtype=int)
                info['num_radar_pts'] = np.array([], dtype=int)

            if scene in train_scenes:
                train_infos.append(info)
            elif scene in val_scenes:
                val_infos.append(info)

    metadata = dict(version=version)
    
    print(f"Generating training infos: {len(train_infos)} samples")
    data = dict(infos=train_infos, metadata=metadata)
    mmcv.dump(data, osp.join(root_path, f'{info_prefix}_infos_train.pkl'))

    print(f"Generating validation infos: {len(val_infos)} samples")
    data = dict(infos=val_infos, metadata=metadata)
    mmcv.dump(data, osp.join(root_path, f'{info_prefix}_infos_val.pkl'))