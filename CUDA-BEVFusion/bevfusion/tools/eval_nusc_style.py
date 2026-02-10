import pickle
import numpy as np
import torch
import argparse
import sys
import os

# 强制刷新输出
def print_flush(msg):
    print(msg)
    sys.stdout.flush()

print_flush(">>> Script started...")

# 定义你的类别
CLASSES = ['car', 'truck', 'bus', 'bicycle', 'pedestrian']

def parse_args():
    parser = argparse.ArgumentParser(description='NuScenes Style Evaluator for Custom Dataset')
    parser.add_argument('--gt', default='data/custom/custom_infos_val.pkl', help='Ground Truth pickle file')
    parser.add_argument('--res', default='box.pkl', help='Prediction result pickle file')
    return parser.parse_args()

def load_pkl(path):
    print_flush(f"Loading: {path}")
    if not os.path.exists(path):
        print_flush(f"Error: File not found: {path}")
        sys.exit(1)
    with open(path, 'rb') as f:
        return pickle.load(f)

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

def get_cls_results(gt_infos, pred_infos, class_name):
    """提取特定类别的 GT 和 Pred"""
    gt_boxes_list = []
    pred_boxes_list = []
    pred_scores_list = []
    
    for i in range(len(gt_infos)):
        # 1. 提取 GT
        gt_info = gt_infos[i]
        # 兼容不同的 pkl 结构
        if 'gt_names' in gt_info:
            mask = gt_info['gt_names'] == class_name
            gt_box = gt_info['gt_boxes'][mask]
        elif 'annos' in gt_info: # 有些 pkl 放在 annos 里
            mask = gt_info['annos']['name'] == class_name
            gt_box = gt_info['annos']['gt_boxes_3d'][mask]
        else:
            continue # 无法识别结构

        # 取前7维: x, y, z, dx, dy, dz, yaw
        if len(gt_box) > 0:
            gt_box = gt_box[:, :7] 
        gt_boxes_list.append(gt_box)
        
        # 2. 提取 Pred
        if isinstance(pred_infos, list):
            pred_info = pred_infos[i]
        elif isinstance(pred_infos, dict):
            pred_info = pred_infos['results'][i] # 某些结构可能不同
            
        # 兼容 pts_bbox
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
        
        # 找到对应类别的 ID
        if class_name in CLASSES:
            cls_id = CLASSES.index(class_name)
            pred_mask = labels_3d == cls_id
            pred_boxes_list.append(boxes_3d[pred_mask])
            pred_scores_list.append(scores_3d[pred_mask])
        else:
            pred_boxes_list.append(np.array([]))
            pred_scores_list.append(np.array([]))
        
    return gt_boxes_list, pred_boxes_list, pred_scores_list

def eval_class_distance(gt_boxes_list, pred_boxes_list, pred_scores_list, dist_thrs):
    metrics = {d: {'tp': [], 'fp': [], 'scores': [], 'errors': {'trans': [], 'scale': [], 'orient': []}} for d in dist_thrs}
    total_gt = 0
    
    for i in range(len(gt_boxes_list)):
        gt = gt_boxes_list[i]
        pred = pred_boxes_list[i]
        scores = pred_scores_list[i]
        total_gt += len(gt)
        
        if len(pred) == 0:
            continue
            
        if len(gt) == 0:
            for d in dist_thrs:
                metrics[d]['tp'].append(np.zeros(len(pred)))
                metrics[d]['fp'].append(np.ones(len(pred)))
                metrics[d]['scores'].append(scores)
            continue
            
        gt_xy = gt[:, :2]
        pred_xy = pred[:, :2]
        dists = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)
        
        for d_thr in dist_thrs:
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
            
    results = {}
    for d in dist_thrs:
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
        
        results[f'AP@{d}m'] = ap
        for err_type in ['trans', 'scale', 'orient']:
            errs = metrics[d]['errors'][err_type]
            results[f'{err_type}_err'] = np.mean(errs) if len(errs) > 0 else 1.0

    return results, total_gt

def main():
    args = parse_args()
    
    gt_data = load_pkl(args.gt)
    gt_infos = gt_data['infos'] if 'infos' in gt_data else gt_data
    
    pred_infos = load_pkl(args.res)
    
    print_flush(f"GT samples: {len(gt_infos)}")
    print_flush(f"Pred samples: {len(pred_infos)}")
    
    DIST_THRS = [0.5, 1.0, 2.0, 4.0]
    
    # 简单的格式化打印，替代 AsciiTable
    print_flush("\n" + "="*125)
    header = f"{'Class':<12} | {'mAP':<6} | {'AP@0.5m':<7} | {'AP@1.0m':<7} | {'AP@2.0m':<7} | {'AP@4.0m':<7} | {'TransErr':<8} | {'ScaleErr':<8} | {'OrientErr':<8}"
    print_flush(header)
    print_flush("-" * 125)
    
    mean_ap_all = 0.0
    valid_cls = 0
    
    for name in CLASSES:
        gt_list, pred_list, score_list = get_cls_results(gt_infos, pred_infos, name)
        res, num_gt = eval_class_distance(gt_list, pred_list, score_list, DIST_THRS)
        
        if num_gt == 0:
            continue
            
        cls_map = sum([res[f'AP@{d}m'] for d in DIST_THRS]) / len(DIST_THRS)
        mean_ap_all += cls_map
        valid_cls += 1
        
        row = f"{name:<12} | {cls_map*100:<6.2f} | {res['AP@0.5m']*100:<7.2f} | {res['AP@1.0m']*100:<7.2f} | {res['AP@2.0m']*100:<7.2f} | {res['AP@4.0m']*100:<7.2f} | {res['trans_err']:<8.3f} | {res['scale_err']:<8.3f} | {res['orient_err']:<8.3f}"
        print_flush(row)
        
    print_flush("-" * 125)
    if valid_cls > 0:
        print_flush(f"Overall mAP: {mean_ap_all / valid_cls * 100:.2f}")
    else:
        print_flush("No valid classes found.")

if __name__ == '__main__':
    main()