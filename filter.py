import os
import shutil

folder_a = r"F:\vscode\project\AAGNet-main\data2\labels"
folder_b = r"F:\vscode\part1"
output_folder = r"F:\vscode\project\AAGNet-main\data2\steps"  # 可选：存放筛选结果

os.makedirs(output_folder, exist_ok=True)

# 1. 获取 folder_a 中的文件名（不含扩展名）
names_in_a = {
    os.path.splitext(filename)[0]
    for filename in os.listdir(folder_a)
    if os.path.isfile(os.path.join(folder_a, filename))
}

# 2. 遍历 folder_b，筛选同名文件
for filename in os.listdir(folder_b):
    file_path = os.path.join(folder_b, filename)

    if not os.path.isfile(file_path):
        continue

    name_without_ext = os.path.splitext(filename)[0]

    if name_without_ext in names_in_a:
        # 方式一：复制到新文件夹
        shutil.copy(file_path, output_folder)

        # 方式二（可选）：直接打印
        print(f"匹配到文件: {filename}")
