import os
import json
import shutil
from pathlib import Path
from tqdm import tqdm

# ================= 配置区 =================
# 1. 标注 JSON 文件所在的目录
LABEL_DIR = r"F:\vscode\project\AAGNet-main\data2\labels" 

# 2. 原始 STEP 文件所在的目录
STEP_DIR = r"F:\vscode\project\AAGNet-main\data2\steps"   

# 3. 自动分类后的存放根目录
OUTPUT_ROOT = r"F:\vscode\project\AAGNet-main\data2\classified_by_label"

# AAGNet 标准特征名称映射 (0-24)
FEAT_NAMES = [
    'chamfer', 'through_hole', 'triangular_passage', 
    'rectangular_passage', '6sides_passage',
    'triangular_through_slot', 'rectangular_through_slot', 
    'circular_through_slot', 'rectangular_through_step', 
    '2sides_through_step', 'slanted_through_step', 
    'Oring', 'blind_hole', 'triangular_pocket', 
    'rectangular_pocket', '6sides_pocket', 
    'circular_end_pocket', 'rectangular_blind_slot', 
    'vertical_circular_end_blind_slot', 'horizontal_circular_end_blind_slot',
    'triangular_blind_step', 'circular_blind_step', 
    'rectangular_blind_step', 'round', 'stock'
]
# ==========================================

def auto_classify():
    label_path = Path(LABEL_DIR)
    step_path = Path(STEP_DIR)
    output_path = Path(OUTPUT_ROOT)
    
    if not label_path.exists():
        print(f"错误: 标注目录不存在 {LABEL_DIR}")
        return

    # 获取所有 JSON 标注文件
    json_files = list(label_path.glob("*.json"))
    print(f"🔍 发现 {len(json_files)} 个标注文件，准备开始自动归类...")

    # 用于统计每个类别分了多少个零件
    stats = {i: 0 for i in range(25)}
    
    for j_file in tqdm(json_files, desc="分类进度"):
        try:
            with open(j_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 解析您的标注格式: [[filename, {seg, inst, bottom}]]
            # 注意：某些格式可能是单层列表或字典，这里做了兼容处理
            if isinstance(data, list) and len(data) > 0:
                content = data[0][1]
            else:
                continue
                
            seg_dict = content.get('seg', {})
            
            # 提取该零件包含的所有唯一特征 ID
            # 我们将所有的值转为 int，并排除背景类 (24: stock)
            unique_feats = set(int(v) for v in seg_dict.values())
            if 24 in unique_feats: 
                unique_feats.remove(24)
            
            if not unique_feats:
                continue # 该零件除了背景没有其他特征，跳过
                
            # 寻找对应的 STEP 文件
            stem = j_file.stem
            source_step = None
            # 尝试多种可能的后缀
            for ext in ['.step', '.stp', '.STEP', '.STP']:
                potential_step = step_path / (stem + ext)
                if potential_step.exists():
                    source_step = potential_step
                    break
            
            if not source_step:
                # 如果没找到，尝试从 JSON 里的文件名获取
                original_name = data[0][0]
                potential_step = step_path / original_name
                if potential_step.exists():
                    source_step = potential_step
            
            if not source_step:
                # 依然没找到，记录并跳过
                continue

            # 一个零件可能包含多种特征，将其拷贝到每一个对应的特征文件夹中
            for feat_id in unique_feats:
                if feat_id >= len(FEAT_NAMES): 
                    continue
                
                # 文件夹命名格式：01_through_hole
                feat_folder_name = f"{feat_id:02d}_{FEAT_NAMES[feat_id]}"
                target_dir = output_path / feat_folder_name
                target_dir.mkdir(parents=True, exist_ok=True)
                
                # 执行复制 (使用 copy2 保留文件时间戳)
                shutil.copy2(source_step, target_dir / source_step.name)
                stats[feat_id] += 1
                
        except Exception as e:
            print(f"\n❌ 处理文件 {j_file.name} 时出错: {e}")

    # 输出统计报告
    print("\n" + "="*30)
    print("      自动分类统计报告")
    print("="*30)
    total_copies = 0
    for i in range(25):
        if stats[i] > 0:
            print(f"特征 {i:02d} [{FEAT_NAMES[i]:<20}]: {stats[i]} 个零件")
            total_copies += stats[i]
    print("-" * 30)
    print(f"总计完成 {total_copies} 次文件拷贝归类。")
    print(f"输出目录: {OUTPUT_ROOT}")
    print("="*30)

if __name__ == "__main__":
    auto_classify()