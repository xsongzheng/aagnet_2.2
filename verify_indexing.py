
import os
import json
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Extend.TopologyUtils import TopologyExplorer

def verify_topology(step_dir, json_dir):
    error_list = []
    for json_file in os.listdir(json_dir):
        if not json_file.endswith('.json'): continue
        
        # 1. 读取 JSON 中的面数
        with open(os.path.join(json_dir, json_file), 'r') as f:
            data = json.load(f)
            seg_labels = data[0][1]['seg']
            json_face_count = len(seg_labels)
            
        # 2. 读取 STEP 中的面数
        step_file = os.path.join(step_dir, json_file.replace('.json', '.step')) # 假设文件名对应
        if not os.path.exists(step_file): continue
        
        reader = STEPControl_Reader()
        reader.ReadFile(step_file)
        reader.TransferRoots()
        shape = reader.OneShape()
        
        topo = TopologyExplorer(shape)
        actual_face_count = len(list(topo.faces()))
        
        if json_face_count != actual_face_count:
            error_list.append(f"{json_file}: JSON({json_face_count}) != STEP({actual_face_count})")
        else:
            print(f"{json_file}: OK")
            
    return error_list

if __name__ == "__main__":
    step_dir = r"F:\vscode\project\AAGNet-main\data2\steps"
    json_dir = r"F:\vscode\project\AAGNet-main\data2\labels"
    verify_topology(step_dir, json_dir)
