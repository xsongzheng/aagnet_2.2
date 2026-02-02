import os
import json
import torch
import pickle
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path

# 导入项目内的组件
from models.inst_segmentors import AAGNetSegmentor
from utils.data_utils import load_one_graph, standardization, center_and_scale, load_statistics
from dataset.AAGExtractor import AAGExtractor

class AAGNetTester:
    def __init__(self, weight_path, device='cpu', dataset_type='full'):
        self.device = torch.device(device)
        self.dataset_type = dataset_type
        self.num_classes = 25 if dataset_type == 'full' else 7
        
        # 1. 初始化模型 - 严格对齐您的训练日志参数
        self.model = AAGNetSegmentor(
            num_classes=self.num_classes,
            arch='AAGNetGraphEncoder',
            edge_attr_dim=12,
            node_attr_dim=10,
            edge_attr_emb=64,
            node_attr_emb=64,
            edge_grid_dim=0,
            node_grid_dim=7,
            edge_grid_emb=0,
            node_grid_emb=64,
            num_layers=3,
            delta=2,
            mlp_ratio=2,
            drop=0.25,
            drop_path=0.25,
            head_hidden_dim=64,
            conv_on_edge=False,    # <--- 修复点：必须显式设为 False，与训练日志一致
            use_uv_gird=True,
            use_edge_attr=True,
            use_face_attr=True,
        ).to(self.device)

        # 2. 加载权重
        print(f"正在加载模型权重: {weight_path}")
        # 使用 strict=False 可以增加容错性，但参数对齐才是根本解决办法
        state_dict = torch.load(weight_path, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        # 3. 加载标准化统计数据
        stat_path = "weights/attr_stat.json"
        if os.path.exists(stat_path):
            self.stat = load_statistics(stat_path)
        else:
            self.stat = None
            print("警告: 未找到 attr_stat.json，将不进行标准化")

        # 4. 加载属性提取配置 (STEP 解析必需)
        schema_path = "feature_lists/all.json"
        if os.path.exists(schema_path):
            with open(schema_path, 'r') as f:
                self.schema = json.load(f)
        else:
            raise FileNotFoundError(f"未找到属性配置文件: {schema_path}")

    @torch.no_grad()
    def test_single_file(self, file_path):
        """支持直接输入 .step/.stp 或 .pkl 文件"""
        file_path = Path(file_path)
        fn = file_path.stem
        
        if file_path.suffix.lower() in ['.step', '.stp']:
            # 1. 如果是 STEP 文件，先提取 AAG 图结构数据
            # 这里的 AAGExtractor 会自动应用您之前修改的“索引对齐”逻辑
            extractor = AAGExtractor(file_path, self.schema)
            data = extractor.process()
        else:
            # 2. 如果是 PKL 文件，直接加载
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        
        # 转换成 DGL 图对象
        sample = load_one_graph(fn, data)
        
        if self.stat:
            sample = standardization(sample, self.stat)
        
        sample = center_and_scale(sample)
        
        graph = sample['graph'].to(self.device)
        seg_pred, inst_pred, bottom_pred = self.model(graph)
        
        seg_results = seg_pred.argmax(dim=1).cpu().numpy().tolist()
        inst_results = (torch.sigmoid(inst_pred) > 0.5).int().cpu().numpy().squeeze().tolist()
        bottom_results = (torch.sigmoid(bottom_pred) > 0.5).int().cpu().numpy().flatten().tolist()
        
        seg_dict = {str(i): int(val) for i, val in enumerate(seg_results)}
        bottom_dict = {str(i): int(val) for i, val in enumerate(bottom_results)}
        
        formatted_result = [
            f"{fn}.step",
            {
                "seg": seg_dict,
                "inst": inst_results,
                "bottom": bottom_dict
            }
        ]
        return fn, formatted_result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="test_results")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    tester = AAGNetTester(args.weights, device=args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    input_path = Path(args.data_dir)
    if input_path.is_file():
        test_files = [input_path]
    else:
        # 同时搜索 step 和 pkl 文件
        test_files = sorted(list(input_path.glob("*.st*p")) + list(input_path.glob("*.pkl")))

    print(f"🔍 共发现 {len(test_files)} 个待测试文件")

    success, failed = [], []

    for file_path in tqdm(test_files):
        try:
            fn, result = tester.test_single_file(file_path)

            save_path = Path(args.output_dir) / f"{fn}.json"
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump([result], f, indent=4, ensure_ascii=False)

            success.append(fn)

        except Exception as e:
            print(f"❌ 测试失败: {file_path.name} | {e}")
            failed.append({
                "file": file_path.name,
                "error": str(e)
            })

    # ===== 保存测试汇总 =====
    summary = {
        "total": len(test_files),
        "success": len(success),
        "failed": len(failed),
        "success_files": success,
        "failed_files": failed
    }

    with open(Path(args.output_dir) / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("✅ 测试完成")
    print(f"成功: {len(success)} | 失败: {len(failed)}")
    print(f"结果目录: {args.output_dir}")


if __name__ == "__main__":
    main()