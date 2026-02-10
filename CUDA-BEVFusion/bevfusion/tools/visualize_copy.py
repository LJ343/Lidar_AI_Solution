import argparse
import copy
import os
import sys
import mmcv
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from torchpack.utils.config import configs
from tqdm import tqdm

import os
# 强制 Numba 不使用多线程，防止在 4090 上编译死锁
os.environ["NUMBA_NUM_THREADS"] = "1"
# 如果还是卡住，尝试下面这行（禁用 JIT，虽然会变慢，但能跑通）
os.environ["NUMBA_DISABLE_JIT"] = "1"



# 确保在 import mmdet3d 前设置环境，防止死锁
os.environ["OPEN3D_ML_SKIP_TF_OPS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.core.utils import visualize_camera, visualize_lidar, visualize_map
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

def recursive_eval(obj, globals=None):
    if globals is None:
        globals = copy.deepcopy(obj)
    if isinstance(obj, dict):
        for key in obj:
            obj[key] = recursive_eval(obj[key], globals)
    elif isinstance(obj, list):
        for k, val in enumerate(obj):
            obj[k] = recursive_eval(val, globals)
    elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
        obj = eval(obj[2:-1], globals)
        obj = recursive_eval(obj, globals)
    return obj

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", metavar="FILE")
    parser.add_argument("--mode", type=str, default="gt", choices=["gt", "pred"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--bbox-classes", nargs="+", type=int, default=None)
    parser.add_argument("--bbox-score", type=float, default=None)
    parser.add_argument("--map-score", type=float, default=0.5)
    parser.add_argument("--out-dir", type=str, default="viz")
    args, opts = parser.parse_known_args()

    # 加载配置
    configs.load(args.config, recursive=True)
    configs.update(opts)
    cfg = Config(recursive_eval(configs), filename=args.config)

    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.cuda.set_device(0)

    # --- 1. 构建 Dataset (核心修正：pop 掉干扰参数) ---
    print(">>> [DEBUG] 正在准备 Dataset...", flush=True)
    dataset_cfg = copy.deepcopy(cfg.data[args.split])
    
    # 移除会导致 NuScenesDataset 报错的冗余参数
    dataset_cfg.pop('samples_per_gpu', None)
    dataset_cfg.pop('workers_per_gpu', None)
    dataset_cfg.pop('test_mode', None) 
    
    dataset = build_dataset(dataset_cfg)
    print(f">>> [DEBUG] Dataset 构建成功，样本数: {len(dataset)}", flush=True)

    # --- 2. 初始化模型 ---
    model = None
    if args.mode == "pred":
        if args.checkpoint is None:
            print(">>> [ERROR] Pred 模式必须指定 --checkpoint!")
            return
        print(">>> [DEBUG] 正在初始化模型并加载权重...", flush=True)
        model = build_model(cfg.model)
        load_checkpoint(model, args.checkpoint, map_location="cpu")
        model = MMDataParallel(model.cuda(), device_ids=[0])
        model.eval()

    # 创建输出目录
    os.makedirs(args.out_dir, exist_ok=True)

    # --- 3. 核心循环 (跳过 Dataloader，直接使用 Dataset) ---
    print(f">>> [DEBUG] 开始可视化流程，输出目录: {args.out_dir}", flush=True)
    
    for i in tqdm(range(len(dataset))):
        try:
            # 打印当前正在处理的文件，看是不是特定的 .pcd 坏了
            info = dataset.get_data_info(i)
            print(f"\n>>> [DEBUG] 正在处理第 {i} 帧, Token: {info['token']}", flush=True)
            # 关键调试：手动执行 pipeline 而不是直接 dataset[i]
            results = dataset.prepare_test_data(i) 
            # 如果上面这行直接卡死，说明是 dataset 内部逻辑
            # 我们再拆细一点：
            if False: # 这是一个备用方案，如果 prepare_test_data 卡死，请用下面手动跑
                data_info = dataset.get_data_info(i)
                results = dataset.pipeline(data_info)
            print(f">>> [DEBUG] 第 {i} 帧 Pipeline 跑通!", flush=True)
            data = collate([results], samples_per_gpu=1)
            # # 直接通过索引获取单帧数据
            # raw_item = dataset[i]
            # # 手动组装 Batch，避开多进程死锁
            # data = collate([raw_item], samples_per_gpu=1)
        except Exception as e:
            print(f"\n>>> [ERROR] 提取第 {i} 帧失败: {e}")
            continue

        # 数据解包
        metas = data["metas"].data[0][0]
        name = "{}-{}".format(metas["timestamp"], metas["token"])

        # 推理逻辑
        if args.mode == "pred" and model is not None:
            with torch.inference_mode():
                outputs = model(return_loss=False, **data)

        # 处理 Bounding Boxes (GT 或 Pred)
        if args.mode == "gt" and "gt_bboxes_3d" in data:
            bboxes = data["gt_bboxes_3d"].data[0][0].tensor.numpy()
            labels = data["gt_labels_3d"].data[0][0].numpy()
            
            if args.bbox_classes is not None:
                indices = np.isin(labels, args.bbox_classes)
                bboxes = bboxes[indices]
                labels = labels[indices]
            
            bboxes[..., 2] -= bboxes[..., 5] / 2
            bboxes = LiDARInstance3DBoxes(bboxes, box_dim=bboxes.shape[-1])
            
        elif args.mode == "pred" and "boxes_3d" in outputs[0]:
            bboxes = outputs[0]["boxes_3d"].tensor.numpy()
            scores = outputs[0]["scores_3d"].numpy()
            labels = outputs[0]["labels_3d"].numpy()

            if args.bbox_classes is not None:
                indices = np.isin(labels, args.bbox_classes)
                bboxes = bboxes[indices]
                scores = scores[indices]
                labels = labels[indices]

            if args.bbox_score is not None:
                indices = scores >= args.bbox_score
                bboxes = bboxes[indices]
                scores = scores[indices]
                labels = labels[indices]

            bboxes[..., 2] -= bboxes[..., 5] / 2
            bboxes = LiDARInstance3DBoxes(bboxes, box_dim=bboxes.shape[-1])
        else:
            bboxes = None
            labels = None

        # 处理 BEV Map
        if args.mode == "gt" and "gt_masks_bev" in data:
            masks = data["gt_masks_bev"].data[0].numpy().astype(bool)
        elif args.mode == "pred" and "masks_bev" in outputs[0]:
            masks = outputs[0]["masks_bev"].numpy() >= args.map_score
        else:
            masks = None

        # --- 渲染图像 ---
        if "img" in data:
            for k, image_path in enumerate(metas["filename"]):
                # 兼容路径查找
                if not os.path.exists(image_path):
                    image_path = os.path.join(cfg.dataset_root, image_path)
                
                if os.path.exists(image_path):
                    image = mmcv.imread(image_path)
                    cam_dir = os.path.join(args.out_dir, f"camera-{k}")
                    os.makedirs(cam_dir, exist_ok=True)
                    visualize_camera(
                        os.path.join(cam_dir, f"{name}.png"),
                        image,
                        bboxes=bboxes,
                        labels=labels,
                        transform=metas["lidar2image"][k],
                        classes=cfg.object_classes,
                    )

        # --- 渲染点云 ---
        if "points" in data:
            lidar = data["points"].data[0][0].numpy()
            lidar_dir = os.path.join(args.out_dir, "lidar")
            os.makedirs(lidar_dir, exist_ok=True)
            visualize_lidar(
                os.path.join(lidar_dir, f"{name}.png"),
                lidar,
                bboxes=bboxes,
                labels=labels,
                xlim=[cfg.point_cloud_range[d] for d in [0, 3]],
                ylim=[cfg.point_cloud_range[d] for d in [1, 4]],
                classes=cfg.object_classes,
            )

        # --- 渲染地图 ---
        if masks is not None:
            map_dir = os.path.join(args.out_dir, "map")
            os.makedirs(map_dir, exist_ok=True)
            visualize_map(os.path.join(map_dir, f"{name}.png"), masks, classes=cfg.map_classes)

    print("\n>>> 可视化完成！结果已存入:", args.out_dir)

if __name__ == "__main__":
    main()