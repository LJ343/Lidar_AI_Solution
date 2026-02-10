import argparse
import copy
import os
import warnings
import numpy as np
import sys

import mmcv
import torch
from torchpack.utils.config import configs
from torchpack import distributed as dist
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import get_dist_info, init_dist, load_checkpoint, wrap_fp16_model
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.utils import recursive_eval



#  自定义评估逻辑 
def limit_period(val, offset=0.5, period=np.pi):
    """将角度限制在 [-pi, pi]"""
    return val - np.floor(val / period + offset) * period

def calc_ap(recalls, precisions):
    """计算 AP"""
    recalls = np.concatenate(([0.], recalls, [1.]))
    precisions = np.concatenate(([0.], precisions, [0.]))
    for i in range(precisions.size - 1, 0, -1):
        precisions[i - 1] = np.maximum(precisions[i - 1], precisions[i])
    i = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[i + 1] - recalls[i]) * precisions[i + 1])
    return ap

def get_cls_results(dataset, outputs, class_name):
    """从 dataset 和 outputs 中提取特定类别的 GT 和 Pred"""
    gt_boxes_list = []
    pred_boxes_list = []
    pred_scores_list = []
    
    # 获取类别索引
    if class_name not in dataset.CLASSES:
        return [], [], []
    cls_id = dataset.CLASSES.index(class_name)
    
    for i in range(len(dataset)):
        # 1. 提取 GT (从 dataset.data_infos 获取)
        gt_info = dataset.data_infos[i]
        
        # 兼容不同的 pkl 结构
        if 'gt_names' in gt_info:
            mask = gt_info['gt_names'] == class_name
            gt_box = gt_info['gt_boxes'][mask]
        elif 'annos' in gt_info: 
            mask = gt_info['annos']['name'] == class_name
            gt_box = gt_info['annos']['gt_boxes_3d'][mask]
        else:
            gt_box = np.zeros((0, 7))

        # 只取前7维几何信息 (x, y, z, dx, dy, dz, yaw)
        if len(gt_box) > 0:
            gt_box = gt_box[:, :7] 
        gt_boxes_list.append(gt_box)
        
        # 2. 提取 Pred (从 outputs 获取)
        pred_info = outputs[i]
        if 'pts_bbox' in pred_info:
            pred_info = pred_info['pts_bbox']

        # 处理不同格式 (Tensor vs Numpy)
        boxes_3d = pred_info['boxes_3d']
        if hasattr(boxes_3d, 'tensor'): boxes_3d = boxes_3d.tensor.numpy()
        elif isinstance(boxes_3d, torch.Tensor): boxes_3d = boxes_3d.numpy()
        
        scores_3d = pred_info['scores_3d']
        if isinstance(scores_3d, torch.Tensor): scores_3d = scores_3d.numpy()
        
        labels_3d = pred_info['labels_3d']
        if isinstance(labels_3d, torch.Tensor): labels_3d = labels_3d.numpy()
        
        # 提取对应类别的预测
        pred_mask = labels_3d == cls_id
        pred_boxes_list.append(boxes_3d[pred_mask])
        pred_scores_list.append(scores_3d[pred_mask])
        
    return gt_boxes_list, pred_boxes_list, pred_scores_list

def custom_eval_map(dataset, outputs):
    """核心评估函数入口"""
    print("\n" + "="*20 + " Custom NuScenes Evaluation " + "="*20)
    
    CLASSES = dataset.CLASSES
    DIST_THRS = [0.5, 1.0, 2.0, 4.0]
    
    # 打印表头
    header = f"{'Class':<12} | {'mAP':<6} | {'AP@0.5m':<7} | {'AP@1.0m':<7} | {'AP@2.0m':<7} | {'AP@4.0m':<7} | {'TransErr':<8} | {'ScaleErr':<8} | {'OrientErr':<8}"
    print(header)
    print("-" * 125)
    
    mean_ap_all = 0.0
    valid_cls = 0
    
    for name in CLASSES:
        gt_list, pred_list, score_list = get_cls_results(dataset, outputs, name)
        
        # 评估逻辑 (eval_class_distance 内联)
        metrics = {d: {'tp': [], 'fp': [], 'scores': [], 'errors': {'trans': [], 'scale': [], 'orient': []}} for d in DIST_THRS}
        total_gt = 0
        
        for i in range(len(gt_list)):
            gt = gt_list[i]
            pred = pred_list[i]
            scores = score_list[i]
            total_gt += len(gt)
            
            if len(pred) == 0:
                continue
                
            if len(gt) == 0:
                for d in DIST_THRS:
                    metrics[d]['tp'].append(np.zeros(len(pred)))
                    metrics[d]['fp'].append(np.ones(len(pred)))
                    metrics[d]['scores'].append(scores)
                continue
                
            gt_xy = gt[:, :2]
            pred_xy = pred[:, :2]
            dists = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)
            
            for d_thr in DIST_THRS:
                tp = np.zeros(len(pred))
                fp = np.zeros(len(pred))
                
                min_dist = dists.min(axis=1)
                min_gt_idx = dists.argmin(axis=1)
                gt_covered = np.zeros(len(gt), dtype=bool)
                sort_idx = np.argsort(-scores)
                
                for p_idx in sort_idx:
                    dist = min_dist[p_idx]
                    gt_idx = min_gt_idx[p_idx]
                    
                    if dist < d_thr and not gt_covered[gt_idx]:
                        tp[p_idx] = 1
                        gt_covered[gt_idx] = True
                        metrics[d_thr]['errors']['trans'].append(dist)
                        l_diff = abs(pred[p_idx, 3] - gt[gt_idx, 3])
                        w_diff = abs(pred[p_idx, 4] - gt[gt_idx, 4])
                        h_diff = abs(pred[p_idx, 5] - gt[gt_idx, 5])
                        metrics[d_thr]['errors']['scale'].append(1 - (1 / (1 + l_diff + w_diff + h_diff)))
                        err_o = limit_period(pred[p_idx, 6] - gt[gt_idx, 6], period=np.pi)
                        metrics[d_thr]['errors']['orient'].append(abs(err_o))
                    else:
                        fp[p_idx] = 1
                
                metrics[d_thr]['tp'].append(tp)
                metrics[d_thr]['fp'].append(fp)
                metrics[d_thr]['scores'].append(scores)
        
        # 计算结果
        res_dict = {}
        for d in DIST_THRS:
            if len(metrics[d]['scores']) == 0:
                ap = 0.0
            else:
                cat_tp = np.concatenate(metrics[d]['tp'])
                cat_fp = np.concatenate(metrics[d]['fp'])
                cat_scores = np.concatenate(metrics[d]['scores'])
                sort_inds = np.argsort(-cat_scores)
                cat_tp = cat_tp[sort_inds]
                cat_fp = cat_fp[sort_inds]
                tp_cumsum = np.cumsum(cat_tp)
                fp_cumsum = np.cumsum(cat_fp)
                recalls = tp_cumsum / max(total_gt, 1e-6)
                precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
                ap = calc_ap(recalls, precisions)
            
            res_dict[f'AP@{d}m'] = ap
            for err_type in ['trans', 'scale', 'orient']:
                errs = metrics[d]['errors'][err_type]
                res_dict[f'{err_type}_err'] = np.mean(errs) if len(errs) > 0 else 1.0

        if total_gt == 0:
            continue
            
        cls_map = sum([res_dict[f'AP@{d}m'] for d in DIST_THRS]) / len(DIST_THRS)
        mean_ap_all += cls_map
        valid_cls += 1
        
        row = f"{name:<12} | {cls_map*100:<6.2f} | {res_dict['AP@0.5m']*100:<7.2f} | {res_dict['AP@1.0m']*100:<7.2f} | {res_dict['AP@2.0m']*100:<7.2f} | {res_dict['AP@4.0m']*100:<7.2f} | {res_dict['trans_err']:<8.3f} | {res_dict['scale_err']:<8.3f} | {res_dict['orient_err']:<8.3f}"
        print(row)
        
    print("-" * 125)
    if valid_cls > 0:
        print(f"Overall mAP: {mean_ap_all / valid_cls * 100:.2f}")
    else:
        print("No valid classes found.")
    print("="*60 + "\n")

# ===========================================================================
#  自定义评估逻辑 - 结束
# ===========================================================================


def parse_args():
    parser = argparse.ArgumentParser(description="MMDet test (and eval) a model")
    parser.add_argument("config", help="test config file path")
    parser.add_argument("checkpoint", help="checkpoint file")
    parser.add_argument("--out", help="output result file in pickle format")
    parser.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Whether to fuse conv and bn, this will slightly increase"
        "the inference speed",
    )
    parser.add_argument(
        "--format-only",
        action="store_true",
        help="Format the output results without perform evaluation. It is"
        "useful when you want to format the result to a specific format and "
        "submit it to the test server",
    )
    # 评价类型
    parser.add_argument(
        "--eval",
        type=str,
        nargs="+",
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC',
    )
    # 显示
    parser.add_argument("--show", default=True, action="store_true", help="show results")
    parser.add_argument("--show-dir", help="directory where results will be saved")
    parser.add_argument(
        "--gpu-collect",
        action="store_true",
        help="whether to use gpu to collect results.",
    )
    parser.add_argument(
        "--tmpdir",
        help="tmp directory used for collecting results from multiple "
        "workers, available when gpu-collect is not specified",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="whether to set deterministic options for CUDNN backend.",
    )
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file. If the value to "
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        "Note that the quotation marks are necessary and that no white space "
        "is allowed.",
    )
    parser.add_argument(
        "--options",
        nargs="+",
        action=DictAction,
        help="custom options for evaluation, the key-value pair in xxx=yyy "
        "format will be kwargs for dataset.evaluate() function (deprecate), "
        "change to --eval-options instead.",
    )
    parser.add_argument(
        "--eval-options",
        nargs="+",
        action=DictAction,
        help="custom options for evaluation, the key-value pair in xxx=yyy "
        "format will be kwargs for dataset.evaluate() function",
    )
    parser.add_argument(
        "--launcher",
        choices=["none", "pytorch", "slurm", "mpi"],
        default="none",
        help="job launcher",
    )
    parser.add_argument("--local_rank", type=int, default=0)
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            "--options and --eval-options cannot be both specified, "
            "--options is deprecated in favor of --eval-options"
        )
    if args.options:
        warnings.warn("--options is deprecated in favor of --eval-options")
        args.eval_options = args.options
    return args


def main():
    args = parse_args()
    # dist.init()

    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(dist.local_rank())

    assert args.out or args.eval or args.format_only or args.show or args.show_dir, (
        "Please specify at least one operation (save/eval/format/show the "
        'results / save the results) with the argument "--out", "--eval"'
        ', "--format-only", "--show" or "--show-dir"'
    )

    if args.eval and args.format_only:
        raise ValueError("--eval and --format_only cannot be both specified")

    if args.out is not None and not args.out.endswith((".pkl", ".pickle")):
        raise ValueError("The output file must be a pkl file.")

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    print(cfg)

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # set cudnn_benchmark
    if cfg.get("cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop("samples_per_gpu", 1) for ds_cfg in cfg.data.test]
        )
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    # distributed = True
    # 如果你是 torchpack dist-run 启动的，这里应该检测环境，或者根据 args.launcher 判断
    # 但为了配合你之前发给我的代码，这里我们不强制改 distributed 逻辑，假设你已经在 dist-run 下
    distributed = False
    if 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1:
        distributed = True

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
    )

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu")
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if "CLASSES" in checkpoint.get("meta", {}):
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    else:
        model.CLASSES = dataset.CLASSES

    if not distributed:
        model = MMDataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
        )
        outputs = multi_gpu_test(model, data_loader, args.tmpdir, args.gpu_collect)

    rank, _ = get_dist_info()
    if rank == 0:
        if args.out:
            print(f"\nwriting results to {args.out}")
            mmcv.dump(outputs, args.out)
        
      
        # 替换原有的 dataset.evaluate 调用
        if args.eval:
            # 自定义评估函数，绕过 NuScenes 官方库
            custom_eval_map(dataset, outputs)


if __name__ == "__main__":
    main()