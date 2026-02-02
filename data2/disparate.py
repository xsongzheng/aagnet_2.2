import os
import ijson
import pickle # 使用 pickle 保存，训练时加载速度最快
from tqdm import tqdm

input_file = r'F:\vscode\t2\aag\graphs.json'
output_dir = r'F:\vscode\t2\aag\parts'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print(f"开始拆分文件到: {output_dir}")

with open(input_file, 'rb') as f:
    # 流式读取每一个零件数据 [name, data]
    # 使用 use_float=True 避免生成 Decimal 类型，确保与 PyTorch/NumPy 兼容
    objects = ijson.items(f, 'item', use_float=True) 
    
    count = 0
    for part_entry in tqdm(objects, desc="拆分进度"):
        name = part_entry[0]
        data = part_entry[1]
        
        # 保存为单独的 pickle 文件
        output_path = os.path.join(output_dir, f"{name}.pkl")
        with open(output_path, 'wb') as out_f:
            pickle.dump(data, out_f)
            
        count += 1

print(f"\n拆分完成！共生成 {count} 个零件文件。")