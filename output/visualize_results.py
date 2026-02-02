import os
import re
import matplotlib.pyplot as plt
from pathlib import Path

def get_latest_log():
    output_dir = Path("output")
    if not output_dir.exists():
        return None
    log_files = list(output_dir.glob("*/log.txt"))
    if not log_files:
        return None
    return sorted(log_files, key=os.path.getmtime)[-1]

def parse_log(log_path):
    metrics = {
        'epoch': [],
        'train_loss': [], 'val_loss': [],
        'train_seg_iou': [], 'val_seg_iou': [],
        'train_seg_acc': [], 'val_seg_acc': [],
        'train_inst_f1': [], 'val_inst_f1': [],
        'train_inst_acc': [], 'val_inst_acc': [],
        'train_bottom_iou': [], 'val_bottom_iou': [],
        'train_bottom_acc': [], 'val_bottom_acc': []
    }
    
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    epochs = re.findall(r"Now start epoch (\d+)", content)
    metrics['epoch'] = [int(e) for e in epochs]
    
    # 扩展提取规则，加入所有 _acc 参数
    patterns = {
        'train_loss': r"train_loss\s*:\s*([\d\.]+)",
        'val_loss': r"val_loss\s*:\s*([\d\.]+)",
        'train_seg_iou': r"train_seg_iou\s*:\s*([\d\.]+)",
        'val_seg_iou': r"val_seg_iou\s*:\s*([\d\.]+)",
        'train_seg_acc': r"train_seg_acc\s*:\s*([\d\.]+)",
        'val_seg_acc': r"val_seg_acc\s*:\s*([\d\.]+)",
        'train_inst_f1': r"train_inst_f1\s*:\s*([\d\.]+)",
        'val_inst_f1': r"val_inst_f1\s*:\s*([\d\.]+)",
        'train_inst_acc': r"train_inst_acc\s*:\s*([\d\.]+)",
        'val_inst_acc': r"val_inst_acc\s*:\s*([\d\.]+)",
        'train_bottom_iou': r"train_bottom_iou\s*:\s*([\d\.]+)",
        'val_bottom_iou': r"val_bottom_iou\s*:\s*([\d\.]+)",
        'train_bottom_acc': r"train_bottom_acc\s*:\s*([\d\.]+)",
        'val_bottom_acc': r"val_bottom_acc\s*:\s*([\d\.]+)",
    }
    
    for key, pattern in patterns.items():
        metrics[key] = [float(val) for val in re.findall(pattern, content)]
        
    min_len = len(metrics['epoch'])
    for key in metrics:
        min_len = min(min_len, len(metrics[key]))
    
    for key in metrics:
        metrics[key] = metrics[key][:min_len]
        
    return metrics

def plot_metrics(metrics, save_path):
    epochs = metrics['epoch']
    
    plt.figure(figsize=(16, 15))
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei'] 
        plt.rcParams['axes.unicode_minus'] = False
    except:
        pass
    
    # 1. 语义分割 准确率 (Seg Acc)
    plt.subplot(3, 2, 1)
    plt.plot(epochs, metrics['train_seg_acc'], 'g-', marker='.', label='Train Seg Acc')
    plt.plot(epochs, metrics['val_seg_acc'], 'm--', marker='.', label='Val Seg Acc')
    plt.title('语义分割准确率 (Segmentation Accuracy)')
    plt.ylabel('Accuracy')
    plt.legend(); plt.grid(True)

    # 2. 语义分割 IoU
    plt.subplot(3, 2, 2)
    plt.plot(epochs, metrics['train_seg_iou'], 'b-', marker='.', label='Train Seg IoU')
    plt.plot(epochs, metrics['val_seg_iou'], 'r--', marker='.', label='Val Seg IoU')
    plt.title('语义分割 IoU (Segmentation IoU)')
    plt.ylabel('IoU')
    plt.legend(); plt.grid(True)

    # 3. 实例分割 准确率 (Inst Acc)
    plt.subplot(3, 2, 3)
    plt.plot(epochs, metrics['train_inst_acc'], 'g-', marker='.', label='Train Inst Acc')
    plt.plot(epochs, metrics['val_inst_acc'], 'm--', marker='.', label='Val Inst Acc')
    plt.title('实例分割准确率 (Instance Accuracy)')
    plt.ylabel('Accuracy')
    plt.legend(); plt.grid(True)

    # 4. 实例分割 F1
    plt.subplot(3, 2, 4)
    plt.plot(epochs, metrics['train_inst_f1'], 'b-', marker='.', label='Train Inst F1')
    plt.plot(epochs, metrics['val_inst_f1'], 'r--', marker='.', label='Val Inst F1')
    plt.title('实例分割 F1 分数 (Instance F1)')
    plt.ylabel('F1 Score')
    plt.legend(); plt.grid(True)

    # 5. 底面识别 准确率 (Bottom Acc)
    plt.subplot(3, 2, 5)
    plt.plot(epochs, metrics['train_bottom_acc'], 'g-', marker='.', label='Train Bottom Acc')
    plt.plot(epochs, metrics['val_bottom_acc'], 'm--', marker='.', label='Val Bottom Acc')
    plt.title('底面识别准确率 (Bottom Accuracy)')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy')
    plt.legend(); plt.grid(True)

    # 6. 底面识别 IoU
    plt.subplot(3, 2, 6)
    plt.plot(epochs, metrics['train_bottom_iou'], 'b-', marker='.', label='Train Bottom IoU')
    plt.plot(epochs, metrics['val_bottom_iou'], 'r--', marker='.', label='Val Bottom IoU')
    plt.title('底面识别 IoU (Bottom IoU)')
    plt.xlabel('Epoch'); plt.ylabel('IoU')
    plt.legend(); plt.grid(True)

    plt.suptitle(f"AAGNet 训练精度可视化分析\n(最新日志: {save_path})", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    print(f"包含准确率的可视化图表已保存至: {save_path}")

if __name__ == "__main__":
    log_file = get_latest_log()
    if not log_file:
        print("未找到任何 log.txt 文件！")
    else:
        data = parse_log(log_file)
        if not data['epoch']:
            print("日志中未解析到有效数据。")
        else:
            save_path = log_file.parent / "training_accuracy_analysis.png"
            plot_metrics(data, str(save_path))