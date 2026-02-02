import os
import sys
import shutil
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QPushButton, QHBoxLayout, 
    QVBoxLayout, QGridLayout, QFileDialog, QLabel, QListWidget, QGroupBox, QStatusBar, QScrollArea
)
from PyQt5.QtCore import Qt

from OCC.Display.backend import load_backend
load_backend("qt-pyqt5")
import OCC.Display.qtDisplay as qtDisplay
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect import IFSelect_RetDone

# 导入项目工具
from dataset.AAGExtractor import scale_solid_to_unit_box

class PartClassifier(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AAGNet 多特征零件分类工具 V1.1")
        self.setGeometry(100, 100, 1300, 850)
        
        self.current_folder = None
        self.file_list = []
        self.current_idx = -1
        self.export_base_dir = "classified_data"
        
        self.feat_names = [
            'chamfer (倒角)', 'through_hole (通孔)', 'triangular_passage (三角通孔)', 
            'rectangular_passage (矩形通孔)', '6sides_passage (六边形通孔)',
            'triangular_through_slot (三角通槽)', 'rectangular_through_slot (矩形通槽)', 
            'circular_through_slot (圆弧通槽)', 'rectangular_through_step (矩形通阶)', 
            '2sides_through_step (两面通阶)', 'slanted_through_step (斜面通阶)', 
            'Oring (O型圈槽)', 'blind_hole (盲孔)', 'triangular_pocket (三角型腔)', 
            'rectangular_pocket (矩形型腔)', '6sides_pocket (六面型腔)', 
            'circular_end_pocket (圆端型腔)', 'rectangular_blind_slot (矩形盲槽)', 
            'vertical_circular_end_blind_slot (垂直圆端盲槽)', 'horizontal_circular_end_blind_slot (水平型圆端盲槽)',
            'triangular_blind_step (三角盲阶)', 'circular_blind_step (圆弧盲阶)', 
            'rectangular_blind_step (矩形盲阶)', 'round (圆角)'
        ]
        
        self.initUI()
        
    def initUI(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        
        # --- 左侧：文件列表 & 导航 ---
        left_panel = QVBoxLayout()
        btn_open = QPushButton("1. 选择文件夹")
        btn_open.setStyleSheet("height: 40px; font-weight: bold; background-color: #e9ecef;")
        btn_open.clicked.connect(self.select_folder)
        left_panel.addWidget(btn_open)
        
        self.list_widget = QListWidget()
        self.list_widget.itemClicked.connect(self.on_item_clicked)
        left_panel.addWidget(self.list_widget)
        
        nav_layout = QHBoxLayout()
        btn_prev = QPushButton("上一件 (A)")
        btn_prev.clicked.connect(self.prev_file)
        btn_next = QPushButton("下一件 (D)")
        btn_next.clicked.connect(self.next_file)
        nav_layout.addWidget(btn_prev)
        nav_layout.addWidget(btn_next)
        left_panel.addLayout(nav_layout)
        
        layout.addLayout(left_panel, 1)
        
        # --- 中间：3D 视图 ---
        self.canvas = qtDisplay.qtViewer3d(self)
        layout.addWidget(self.canvas, 4)
        self.canvas.InitDriver()
        self.display = self.canvas._display
        
        # --- 右侧：24 类分类按钮 ---
        right_panel = QVBoxLayout()
        right_panel.addWidget(QLabel("2. 标记特征 (支持多选，点击即复制):"))
        
        # 使用滚动区域，防止按钮过多超出屏幕
        scroll = QScrollArea()
        scroll_content = QWidget()
        grid_layout = QGridLayout(scroll_content)
        
        for i, name in enumerate(self.feat_names):
            clean_name = name.split(' ')[0]
            btn = QPushButton(clean_name)
            btn.setToolTip(name)
            btn.setMinimumHeight(35)
            btn.setStyleSheet("QPushButton { background-color: #ffffff; border: 1px solid #ced4da; }"
                              "QPushButton:pressed { background-color: #28a745; color: white; }")
            btn.clicked.connect(lambda checked, n=clean_name: self.classify_current(n))
            grid_layout.addWidget(btn, i // 2, i % 2)
            
        scroll.setWidget(scroll_content)
        scroll.setWidgetResizable(True)
        right_panel.addWidget(scroll)
        
        info_group = QGroupBox("操作指南")
        info_vbox = QVBoxLayout()
        info_vbox.addWidget(QLabel("- 一个零件有多种特征时，依次点击对应按钮即可"))
        info_vbox.addWidget(QLabel("- 每次点击都会将文件【副本】存入目标文件夹"))
        info_vbox.addWidget(QLabel("- 分类完成后，请手动点击【下一件】或按 D"))
        info_group.setLayout(info_vbox)
        right_panel.addWidget(info_group)
        
        layout.addLayout(right_panel, 2)
        
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        
    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择 STEP 零件目录")
        if not folder: return
        self.current_folder = folder
        self.file_list = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.step', '.stp'))])
        self.list_widget.clear()
        self.list_widget.addItems(self.file_list)
        if self.file_list:
            self.load_file(0)
            
    def load_file(self, idx):
        if not (0 <= idx < len(self.file_list)): return
        self.current_idx = idx
        self.list_widget.setCurrentRow(idx)
        file_path = os.path.join(self.current_folder, self.file_list[idx])
        
        reader = STEPControl_Reader()
        if reader.ReadFile(file_path) == IFSelect_RetDone:
            reader.TransferRoots()
            shape = reader.OneShape()
            try:
                self.current_solid = scale_solid_to_unit_box(shape)
            except:
                self.current_solid = shape
                
            self.display.EraseAll()
            self.display.DisplayShape(self.current_solid, update=True)
            self.display.View_Iso()
            self.display.FitAll()
            self.statusBar.showMessage(f"当前零件: {self.file_list[idx]} [{idx+1}/{len(self.file_list)}]", 0)
            
    def classify_current(self, category):
        if self.current_idx == -1: return
        
        target_dir = Path(self.export_base_dir) / category
        target_dir.mkdir(parents=True, exist_ok=True)
        
        source_path = os.path.join(self.current_folder, self.file_list[self.current_idx])
        dest_path = target_dir / self.file_list[self.current_idx]
        
        shutil.copy2(source_path, dest_path)
        
        # 强力视觉提示
        self.statusBar.showMessage(f"✅ 已存入: {category} (您可以继续标记其他特征)", 3000)
        
    def next_file(self):
        if self.current_idx + 1 < len(self.file_list):
            self.load_file(self.current_idx + 1)
        else:
            self.statusBar.showMessage("已到达最后一个零件")

    def prev_file(self):
        if self.current_idx - 1 >= 0:
            self.load_file(self.current_idx - 1)

    def on_item_clicked(self, item):
        self.load_file(self.list_widget.row(item))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_D:
            self.next_file()
        elif event.key() == Qt.Key_A:
            self.prev_file()
        super().keyPressEvent(event)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PartClassifier()
    window.show()
    sys.exit(app.exec_())