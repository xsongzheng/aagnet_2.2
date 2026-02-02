import os
import sys

def list_filenames_without_extension(folder_path):
    """
    打印指定文件夹中所有文件的名称（不含扩展名）
    """
    if not os.path.isdir(folder_path):
        print(f"错误: 路径 '{folder_path}' 不是一个有效的文件夹。")
        return

    for filename in os.listdir(folder_path):
        full_path = os.path.join(folder_path, filename)
        # 只处理文件，忽略子文件夹
        if os.path.isfile(full_path):
            name_without_ext = os.path.splitext(filename)[0]
            print(name_without_ext)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python list_filenames_without_ext.py <文件夹路径>")
        sys.exit(1)

    folder = sys.argv[1]
    list_filenames_without_extension(folder)