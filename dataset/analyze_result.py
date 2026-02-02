import json
import numpy as np
import sys
import os
from pathlib import Path

# 一个简单的辅助类，用于同时输出到屏幕和文件
class Tee(object):
    def __init__(self, name, mode):
        self.file = open(name, mode, encoding='utf-8')
        self.stdout = sys.stdout
        sys.stdout = self
    def __del__(self):
        sys.stdout = self.stdout
        self.file.close()
    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
    def flush(self):
        self.file.flush()
        self.stdout.flush()

def analyze_gaag(json_path):
    path_obj = Path(json_path)
    if not path_obj.exists():
        print(f"Error: JSON file not found at {json_path}")
        return

    # 生成输出文件名：原文件名_analysis.txt
    output_filename = f"{path_obj.stem}_analysis.txt"
    # 输出路径设为和输入文件同一目录
    output_path = path_obj.parent / output_filename
    
    print(f"Analyzing {json_path}...")
    print(f"Output will be saved to {output_path}")
    
    # 开启“分流器”，捕获后续所有 print 内容
    tee = Tee(str(output_path), 'w')
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 1. 基础拓扑统计
        graph = data['graph']
        num_faces = graph['num_nodes']
        edges = graph['edges']  # [source_indices, target_indices]
        num_edges = len(edges[0])

        print("\n" + "="*40)
        print(f"ANALYSIS REPORT FOR: {path_obj.name}")
        print("="*40)
        
        print("\n[TOPOLOGY SUMMARY]")
        print("-" * 20)
        print(f"Total Faces (Nodes): {num_faces}")
        print(f"Total Adjacencies (Edges): {num_edges}")
        if num_faces > 0:
            print(f"Avg Degree: {num_edges / num_faces:.2f}")

        # 2. 面属性分析 (Face Attributes)
        face_attrs = np.array(data['graph_face_attr'])
        face_grids = np.array(data['graph_face_grid'])

        print("\n[FACE DATA]")
        print("-" * 20)
        print(f"Attribute Matrix Shape: {face_attrs.shape} (Num_Faces x Num_Features)")
        print(f"UV Grid Shape: {face_grids.shape} (Num_Faces x Channels x U x V)")
        
        # 统计面类型分布 (假设前几维是类型One-Hot)
        if len(face_attrs) > 0:
            attr_names = ["Plane", "Cylinder", "Cone", "Sphere", "Torus", "Area", "Rational"]
            print("\n  Face Type Distribution (Count):")
            for i, name in enumerate(attr_names):
                if i < face_attrs.shape[1]:
                    # 统计该属性大于0.5的面有多少个
                    count = np.sum(face_attrs[:, i] > 0.5)
                    print(f"    {name:<10}: {count}")

            print("\n  Example Face 0 Attributes:")
            full_attr_names = attr_names + ["Centroid_X", "Centroid_Y", "Centroid_Z"]
            for i, val in enumerate(face_attrs[0]):
                name = full_attr_names[i] if i < len(full_attr_names) else f"Feat_{i}"
                if abs(val) > 1e-4: # 只打印非零值
                    print(f"    {name:<15}: {val:.4f}")

        # 3. 边属性分析 (Edge Attributes)
        edge_attrs = np.array(data['graph_edge_attr'])
        edge_grids = np.array(data['graph_edge_grid'])

        print("\n[EDGE DATA]")
        print("-" * 20)
        print(f"Attribute Matrix Shape: {edge_attrs.shape} (Num_Edges x Num_Features)")
        print(f"UV Grid Shape: {edge_grids.shape} (Num_Edges x Channels x U)")

        if len(edge_attrs) > 0:
            edge_attr_names = ["Concave", "Convex", "Smooth", "Length", "Circular", "Closed"]
            print("\n  Edge Type Distribution (Count):")
            for i, name in enumerate(edge_attr_names):
                if i < edge_attrs.shape[1]:
                    count = np.sum(edge_attrs[:, i] > 0.5)
                    print(f"    {name:<10}: {count}")

    except Exception as e:
        print(f"Error during analysis: {e}")
    finally:
        # 恢复标准输出，关闭文件
        del tee

if __name__ == "__main__":
    # 这里修改为你刚才生成的那个JSON文件路径
    # 例如：C:\Users\admin\Desktop\ec2410_0003.json
    # 如果不想硬编码，也可以改成 sys.argv[1] 从命令行传参
    target_json = r"C:\Users\admin\Desktop\cube.json" 
    
    analyze_gaag(target_json)