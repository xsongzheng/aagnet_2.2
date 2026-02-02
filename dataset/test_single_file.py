# dataset/test_single_file.py
import json
import os
from pathlib import Path
from dataset.AAGExtractor import AAGExtractor

def load_json(pathname):
    with open(pathname, "r") as fp:
        return json.load(fp)1

def main():
    # --- 配置区域 ---
    # 输入文件路径 (请修改为你需要的文件路径)
    step_file_path = r"F:\vscode\database-100\steps\01_00093.step"
    # 特征配置文件路径
    feature_list_path = r"feature_lists/all.json"
    # ----------------
    
    # 获取文件名（不带扩展名）
    step_path_obj = Path(step_file_path)
    file_stem = step_path_obj.stem
    output_filename = f"{file_stem}.json"

    # 1. 加载配置
    if not os.path.exists(feature_list_path):
        print(f"Error: Feature list not found at {feature_list_path}")
        return
    feature_schema = load_json(feature_list_path)

    # 2. 初始化提取器
    if not step_path_obj.exists():
        print(f"Error: STEP file not found at {step_file_path}")
        return
        
    print(f"Processing: {step_file_path}")
    extractor = AAGExtractor(step_file_path, feature_schema)

    # 3. 执行提取
    try:
        result = extractor.process()
        
        # 4. 打印统计信息
        print("\nExtraction Success!")
        print("-" * 30)
        print(f"File Name: {file_stem}")
        print(f"Number of nodes (faces): {result['graph']['num_nodes']}")
        print(f"Number of edges: {len(result['graph']['edges'][0])}")
        
        if result['graph_face_attr']:
            print(f"Face attributes dim: {len(result['graph_face_attr'][0])}")

        # 5. 保存结果（使用源文件名命名）
        output_file = step_path_obj.parent / output_filename
        # 或者如果你想保存到当前目录，用下面这行：
        # output_file = output_filename 
        
        with open(output_file, 'w', encoding='utf8') as fp:
            json.dump(result, fp, indent=4, ensure_ascii=False)
            
        print(f"\nResult saved to: {os.path.abspath(output_file)}")

    except Exception as e:
        print(f"Error during extraction: {e}")

if __name__ == "__main__":
    main()