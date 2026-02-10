import json
import re
import matplotlib
# 适配 SSH 远程无界面环境
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from collections import defaultdict
import os

# ================= 配置区域 =================
# 输入日志路径
log_file = "runs/run-52d713f2-d813253f/20260202_175155.log.json"
# 图片保存路径
img_save_path = "runs/run-52d713f2-d813253f/combined_map_analysis.png"

# 需要提取的类别名称
class_names = ['car', 'truck', 'bus', 'bicycle', 'pedestrian']
# ===========================================

# 确保输出目录存在
os.makedirs(os.path.dirname(img_save_path), exist_ok=True)

# 数据存储: {class_name: {epoch: value}}
category_data = defaultdict(dict)
overall_map = {} # {epoch: value}

print(f"正在解析日志: {log_file} ...")

with open(log_file, "r") as f:
    lines = f.readlines()

current_epoch = None

for line in lines:
    line = line.strip()
    if not line: continue

    # --- 情况 A: 解析 JSON 行 (获取 Epoch 和 总体 mAP) ---
    if line.startswith("{"):
        try:
            data = json.loads(line)
            # 更新当前 Epoch
            if "epoch" in data:
                current_epoch = int(data["epoch"])
            
            # 提取 Overall mAP (JSON中通常是val模式下的mean_ap)
            if data.get("mode") == "val" and "mean_ap" in data:
                val = float(data["mean_ap"])
                # 注意：JSON中通常是0-1的小数，表格是0-100。统一转换为0-100
                if val <= 1.0:
                    val *= 100
                overall_map[current_epoch] = val
        except json.JSONDecodeError:
            pass
        continue

    # --- 情况 B: 解析文本表格 (获取各类别 mAP) ---
    # 匹配格式例如: "car          | 90.63  | ..."
    # 只有当 current_epoch 已知时才解析
    if current_epoch is not None:
        parts = [p.strip() for p in line.split('|')]
        if len(parts) >= 2:
            cls_name = parts[0]
            if cls_name in class_names:
                try:
                    score = float(parts[1])
                    category_data[cls_name][current_epoch] = score
                except ValueError:
                    pass

# === 开始绘图 ===
plt.figure(figsize=(14, 8))

# 1. 绘制各类别细分曲线 (彩色，细线)
# 定义一些颜色，避免颜色不够
colors = plt.cm.tab10.colors 

for idx, name in enumerate(class_names):
    if name not in category_data:
        continue
    
    # 获取该类别的数据并按 Epoch 排序
    epochs = sorted(category_data[name].keys())
    values = [category_data[name][e] for e in epochs]
    
    color = colors[idx % len(colors)]
    plt.plot(epochs, values, marker='o', markersize=4, 
             label=f'{name}', color=color, alpha=0.8, linewidth=1.5)

    # 标注数值 (字体较小)
    for x, y in zip(epochs, values):
        plt.text(x, y + 0.5, f"{y:.1f}", ha='center', va='bottom', 
                 fontsize=8, color=color)

# 2. 绘制总体 mAP (黑色，粗虚线，位于最上层)
if overall_map:
    ov_epochs = sorted(overall_map.keys())
    ov_values = [overall_map[e] for e in ov_epochs]
    
    # zorder=10 确保画在其他线上面
    plt.plot(ov_epochs, ov_values, color='black', linestyle='--', 
             marker='x', markersize=8, linewidth=3, 
             label='Overall mAP', zorder=10)
    
    # 标注数值 (黑色，加粗，字体稍大)
    for x, y in zip(ov_epochs, ov_values):
        plt.text(x, y + 1.0, f"{y:.1f}", ha='center', va='bottom', 
                 fontsize=10, fontweight='bold', color='black', 
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

# === 图表美化 ===
plt.title(f"NuScenes Detection Performance (Log: {os.path.basename(log_file)})", fontsize=14)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("mAP / AP (%)", fontsize=12)
plt.grid(True, linestyle=':', alpha=0.6)

# 设置 X 轴刻度为整数
all_epochs = sorted(list(set(overall_map.keys()).union(*[d.keys() for d in category_data.values()])))
if all_epochs:
    plt.xticks(range(min(all_epochs), max(all_epochs)+1))

plt.legend(loc='lower right', frameon=True, shadow=True, fancybox=True)
plt.tight_layout()

# 保存图片
plt.savefig(img_save_path, dpi=120)
print(f"✅ 图表绘制成功！已保存至: {img_save_path}")
