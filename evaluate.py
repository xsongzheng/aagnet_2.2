import os
import argparse
import torch
import json
from tqdm import tqdm
import numpy as np
from torchmetrics.classification import (
    MulticlassAccuracy, 
    BinaryAccuracy, 
    BinaryF1Score, 
    BinaryJaccardIndex, 
    MulticlassJaccardIndex,
    BinaryAveragePrecision
)

from dataloader.mfinstseg import MFInstSegDataset
from models.inst_segmentors import AAGNetSegmentor
from utils.misc import seed_torch
from utils.data_utils import load_statistics

def evaluate():
    parser = argparse.ArgumentParser(description="AAGNet 模型测试脚本")
    parser.add_argument("--weights", type=str, required=True, help="模型权重路径 (.pth)")
    parser.add_argument("--dataset", type=str, required=True, help="数据集根目录")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="推理设备")
    parser.add_argument("--batch_size", type=int, default=1, help="测试时的 Batch Size")
    args = parser.parse_args()

    # 1. 基础配置 (需与训练对齐)
    config = {
        "edge_attr_dim": 12,
        "node_attr_dim": 10,
        "edge_attr_emb": 64,
        "node_attr_emb": 64,
        "edge_grid_dim": 0, 
        "node_grid_dim": 7,
        "edge_grid_emb": 0, 
        "node_grid_emb": 64,
        "num_layers": 3,
        "delta": 2,
        "mlp_ratio": 2,
        "drop": 0.25, 
        "drop_path": 0.25, 
        "head_hidden_dim": 64,
        "conv_on_edge": False,
        "use_uv_gird": True,
        "use_edge_attr": True,
        "use_face_attr": True,
        "architecture": "AAGNetGraphEncoder",
        "dataset_type": "full",
    }

    seed_torch(42)
    device = torch.device(args.device)
    n_classes = MFInstSegDataset.num_classes(config['dataset_type'])

    # 2. 加载模型
    print(f"正在构建模型并加载权重: {args.weights}")
    model = AAGNetSegmentor(
        num_classes=n_classes,
        arch=config['architecture'],
        edge_attr_dim=config['edge_attr_dim'], 
        node_attr_dim=config['node_attr_dim'], 
        edge_attr_emb=config['edge_attr_emb'], 
        node_attr_emb=config['node_attr_emb'],
        edge_grid_dim=config['edge_grid_dim'], 
        node_grid_dim=config['node_grid_dim'], 
        edge_grid_emb=config['edge_grid_emb'], 
        node_grid_emb=config['node_grid_emb'], 
        num_layers=config['num_layers'], 
        delta=config['delta'],
        mlp_ratio=config['mlp_ratio'], 
        drop=config['drop'], 
        drop_path=config['drop_path'], 
        head_hidden_dim=config['head_hidden_dim'],
        conv_on_edge=config['conv_on_edge'],
        use_uv_gird=config['use_uv_gird'],
        use_edge_attr=config['use_edge_attr'],
        use_face_attr=config['use_face_attr'],
    )
    
    try:
        state_dict = torch.load(args.weights, map_location=device)
        model.load_state_dict(state_dict)
        print("权重加载成功！")
    except Exception as e:
        print(f"权重加载失败: {e}")
        return
    model = model.to(device).eval()

    # 3. 手动加载数据
    print(f"正在从 {args.dataset} 加载测试数据...")
    graphs_json = os.path.join(args.dataset, "graphs.json")
    label_dir = os.path.join(args.dataset, "labels")

    if not os.path.exists(graphs_json):
        print(f"!!! 错误: 找不到 graphs.json: {graphs_json}")
        return
    if not os.path.exists(label_dir):
        print(f"!!! 错误: 找不到 labels 目录: {label_dir}")
        return

    with open(graphs_json, 'r') as f:
        all_graphs_data = json.load(f)
    graphs_mem = {entry[0]: entry[1] for entry in all_graphs_data}

    available_labels = [f.replace(".json", "") for f in os.listdir(label_dir) if f.endswith(".json")]
    matched_files = [fn for fn in available_labels if fn in graphs_mem]
    
    print(f"检测到标注文件: {len(available_labels)} | 检测到图数据: {len(graphs_mem)} | 匹配成功: {len(matched_files)}")

    if len(matched_files) == 0:
        print("!!! 匹配成功样本为 0。请检查文件名。")
        return

    class CustomTestDataset(MFInstSegDataset):
        def __init__(self, root_dir, matched_files, graphs_mem, config):
            import pathlib
            self.path = pathlib.Path(root_dir)
            self.data = matched_files
            self.graphs_mem = graphs_mem
            self.dataset_type = config['dataset_type']
            self.normalization_attribute = True
            self.center_and_scale_grid = False
            self.random_rotate = False
            self.transform = None
            self.stat = load_statistics(self.path.joinpath('attr_stat.json'))
            self.dataset = None

    test_dataset = CustomTestDataset(args.dataset, matched_files, graphs_mem, config)
    test_loader = test_dataset.get_dataloader(batch_size=args.batch_size, shuffle=False)

    # 4. 初始化 7 个指标
    metrics = {
        "Seg_Acc": MulticlassAccuracy(num_classes=n_classes).to(device),
        "Seg_mIoU": MulticlassJaccardIndex(num_classes=n_classes).to(device),
        "Inst_Acc": BinaryAccuracy().to(device),
        "Inst_F1": BinaryF1Score().to(device),
        "Inst_AP": BinaryAveragePrecision().to(device),
        "Bottom_Acc": BinaryAccuracy().to(device),
        "Bottom_mIoU": BinaryJaccardIndex().to(device)
    }

    # 5. 测试循环
    print(f"------------- 开始评估 ({len(matched_files)} 样本) -------------")
    with torch.no_grad():
        for data in tqdm(test_loader, desc="Evaluation"):
            graphs = data["graph"].to(device)
            inst_label = data["inst_labels"].to(device).long()
            seg_label = graphs.ndata["seg_y"]
            bottom_label = graphs.ndata["bottom_y"].to(device).long()

            seg_pred, inst_pred, bottom_pred = model(graphs)

            metrics["Seg_Acc"].update(seg_pred, seg_label)
            metrics["Seg_mIoU"].update(seg_pred, seg_label)
            metrics["Inst_Acc"].update(inst_pred, inst_label)
            metrics["Inst_F1"].update(inst_pred, inst_label)
            metrics["Inst_AP"].update(inst_pred, inst_label)
            metrics["Bottom_Acc"].update(bottom_pred, bottom_label)
            metrics["Bottom_mIoU"].update(bottom_pred, bottom_label)

    # 6. 打印结果
    print("\n" + "="*45)
    print(f"{'Metric Name':20} | {'Value':10}")
    print("-" * 45)
    for name, metric in metrics.items():
        print(f"{name:20} | {metric.compute().item():.4f}")
    print("="*45)

if __name__ == "__main__":
    evaluate()
