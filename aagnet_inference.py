import os
import time
import json
import argparse
import numpy as np
import torch
import dgl

from dataset.AAGExtractor import AAGExtractor
from dataset.topologyCheker import TopologyChecker
from models.inst_segmentors import AAGNetSegmentor
from utils.data_utils import load_one_graph, load_json_or_pkl, load_statistics
from utils.data_utils import standardization

class AAGNetInference:
    def __init__(self, weight_path="./weights/weight_on_MFInstseg.pth", 
                 attr_stat_path="./weights/attr_stat.json",
                 feature_list_path='./feature_lists/all.json',
                 device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        print(f"Using device: {self.device}")

        self.feat_names = ['chamfer', 'through_hole', 'triangular_passage', 'rectangular_passage', '6sides_passage',
                           'triangular_through_slot', 'rectangular_through_slot', 'circular_through_slot',
                           'rectangular_through_step', '2sides_through_step', 'slanted_through_step', 'Oring', 'blind_hole',
                           'triangular_pocket', 'rectangular_pocket', '6sides_pocket', 'circular_end_pocket',
                           'rectangular_blind_slot', 'v_circular_end_blind_slot', 'h_circular_end_blind_slot',
                           'triangular_blind_step', 'circular_blind_step', 'rectangular_blind_step', 'round', 'stock'
                          ]
        
        self.attribute_schema = load_json_or_pkl(feature_list_path)
        self.stat = load_statistics(attr_stat_path)
        self.inst_thres = 0.5
        self.bottom_thres = 0.5
        self.eps = 1e-6

        # Initialize model
        self.model = AAGNetSegmentor(arch='AAGNetGraphEncoder',
                                    num_classes=len(self.feat_names),
                                    edge_attr_dim=12, node_attr_dim=10, 
                                    edge_attr_emb=64, node_attr_emb=64,
                                    edge_grid_dim=0, node_grid_dim=7,
                                    edge_grid_emb=0, node_grid_emb=64,
                                    num_layers=3, delta=2, mlp_ratio=2,
                                    drop=0., drop_path=0.,
                                    head_hidden_dim=64,
                                    conv_on_edge=False)
        
        print(f"Loading weights from {weight_path}...")
        model_param = torch.load(weight_path, map_location='cpu')
        self.model.load_state_dict(model_param)
        self.model = self.model.to(self.device)
        self.model.eval()
        print("Model initialized successfully.")

    def infer(self, step_file_path):
        if not os.path.exists(step_file_path):
            print(f"Error: File {step_file_path} not found.")
            return None

        start_time = time.time()
        
        # 1. Extract AAG
        print(f"Extracting AAG from {step_file_path}...")
        try:
            aagExt = AAGExtractor(step_file_path, self.attribute_schema)
            aag = aagExt.process()
        except Exception as e:
            print(f"Error during AAG extraction: {e}")
            return None
        
        # 2. Preprocess
        sample = load_one_graph(step_file_path, aag)
        sample = standardization(sample, self.stat)
        graph = sample["graph"].to(self.device)
        
        # 3. Model Inference
        with torch.no_grad():
            seg_out, inst_out, bottom_out = self.model(graph)
            
            # 4. Post-processing
            face_logits = seg_out.cpu().numpy()
            
            # inst_out is a list for batching, here we only have one graph
            inst_out = inst_out[0].sigmoid()
            adj = (inst_out > self.inst_thres).cpu().numpy().astype('int32')
            
            bottom_out = bottom_out.sigmoid()
            bottom_logits = (bottom_out > self.bottom_thres).cpu().numpy()
            
            # Clustering instances
            proposals = []
            used_flags = np.zeros(adj.shape[0], dtype=bool)
            for row_idx, row in enumerate(adj):
                if used_flags[row_idx]:
                    continue
                if np.sum(row) <= self.eps: # stock face
                    continue
                
                proposal = []
                for col_idx, item in enumerate(row):
                    if used_flags[col_idx]:
                        continue
                    if item:
                        proposal.append(col_idx)
                        used_flags[col_idx] = True
                
                if len(proposal) > 0:
                    proposals.append(proposal)
            
            # Map to feature names
            results = []
            for instance in proposals:
                # Voting for class
                sum_inst_logit = np.sum(face_logits[instance], axis=0)
                inst_logit = np.argmax(sum_inst_logit)
                
                if inst_logit == 24: # stock
                    continue
                
                inst_name = self.feat_names[inst_logit]
                
                # Identify bottom faces
                bottom_faces = [idx for idx in instance if bottom_logits[idx]]
                
                results.append({
                    "feature_type": inst_name,
                    "faces": [int(i) for i in instance],
                    "bottom_faces": [int(i) for i in bottom_faces]
                })
        
        end_time = time.time()
        print(f"Inference completed in {end_time - start_time:.2f} seconds.")
        return results

def main():
    parser = argparse.ArgumentParser(description="AAGNet Inference on STEP files")
    parser.add_argument("--input", type=str, required=True, help="Path to the input STEP file")
    parser.add_argument("--output", type=str, default="inference_result.json", help="Path to save the result JSON")
    parser.add_argument("--weights", type=str, default="./weights/weight_on_MFInstseg.pth", help="Path to model weights")
    args = parser.parse_args()

    inference = AAGNetInference(weight_path=args.weights)
    results = inference.infer(args.input)
    
    if results is not None:
        print("\nDetected Machining Features:")
        print("-" * 30)
        for i, res in enumerate(results):
            print(f"{i+1}. Type: {res['feature_type']}, Faces: {res['faces']}, Bottom Faces: {res['bottom_faces']}")
        
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
        print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()

