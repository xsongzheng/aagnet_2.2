import os
import sys
import json
import time
import shutil
from pathlib import Path

from OCC.Display.backend import load_backend
from OCC.Display.OCCViewer import rgb_color
from OCC.Core.AIS import AIS_ColoredShape
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Extend.TopologyUtils import TopologyExplorer
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QHBoxLayout, QGridLayout, 
    QVBoxLayout, QDialog, QFileDialog, QMessageBox, QListWidget, 
    QLabel, QComboBox, QGroupBox, QSplitter, QShortcut, QLineEdit, QCheckBox
)
from PyQt5.QtGui import QKeySequence
from PyQt5.QtCore import Qt, QTimer

load_backend("qt-pyqt5")
import OCC.Display.qtDisplay as qtDisplay

from dataset.AAGExtractor import scale_solid_to_unit_box
from utils.data_utils import load_body_from_step

class FeatureAnnotator(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AAGNet 3D 标注工具 V4.5")
        self.setGeometry(10, 35, 2520, 1340)
        
        self.current_step_path = None
        self.solid = None
        self.ais_shape = None
        self.faces_list = []
        self.face_labels = {} 
        self.selected_side_indices = set()   
        self.selected_bottom_indices = set() 
        self.history_records = []
        self.last_clicked_id = -1
        self.editing_record_idx = -1  # 当前正在编辑的记录索引，-1 表示新增模式
        
        # 新增：用于“下一个”功能的文件列表追踪
        self.all_step_files = []
        self.current_file_idx = -1
        
        # 路径常量
        self.AAGNET_PATH = "data2/labels"
        self.NEW_FEAT_PATH = "data2/new_feature_labels"
        self.STEPS_PATH = "data2/steps"
        self.NEW_FEAT_STEPS_PATH = "data2/new_feature_steps"
        
        self.aagnet_feat_names = [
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
            'rectangular_blind_step (矩形盲阶)', 'round (圆角)', 'stock (毛坯/背景)'
        ]
        
        self.custom_feat_names = [
            'contour (轮廓特征)', 'through_contour_hole (贯穿轮廓孔)', 'blind_hole_custom (盲孔（不贯穿）)',
            'plane (平面)', 'round (圆角)', 'chamfer (倒角)', 'stock (毛坯/背景)'
        ]
        
        self.feat_names = self.aagnet_feat_names # 默认使用 AAGNet 标准集
        
        # 新增：5 槽位路径管理
        self.slot_paths = [self.AAGNET_PATH, self.NEW_FEAT_PATH, "", "", ""]
        
        self.initUI()
    
    def initUI(self):
        # 使用 QSplitter 允许用户自由调整三个面板的大小
        self.main_layout = QHBoxLayout(self)
        self.splitter = QSplitter(Qt.Horizontal)

        # --- 1. 左侧控制面板 ---
        control_panel_widget = QWidget()
        control_panel = QVBoxLayout(control_panel_widget)
        
        # 新增：零件名称显示
        name_group = QGroupBox("当前零件")
        name_layout = QVBoxLayout()
        self.file_name_label = QLabel("尚未加载")
        self.file_name_label.setWordWrap(True)
        self.file_name_label.setStyleSheet("color: #0056b3; font-weight: bold;")
        name_layout.addWidget(self.file_name_label)
        name_group.setLayout(name_layout)
        control_panel.addWidget(name_group)

        help_group = QGroupBox("标注指令 & 快捷键")
        self.help_layout = QVBoxLayout()
        self.help_label_mouse = QLabel("● 单击：侧面 (黑) | Ctrl+单：底 (红) | Alt+单：相切传播")
        self.help_label_enter = QLabel("● Enter：保存并跳转 | 双击记录：编辑特征")
        self.help_label_shortcuts = QLabel("● 1-5：快捷键 | Esc：取消编辑/清空 | Delete：删除")
        self.help_label_save = QLabel("● Ctrl + S：保存 | Ctrl + N：下一个 | Ctrl + B：上一个")
        self.help_label_next = QLabel("● Ctrl + N：保存并加载下一个零件")
        self.help_label_delete = QLabel("● Delete：删除选中的记录")
        self.help_label_file = QLabel("● Ctrl + O：加载零件 | Ctrl + P：标记问题")
        
        self.help_layout.addWidget(self.help_label_mouse)
        self.help_layout.addWidget(self.help_label_enter)
        self.help_layout.addWidget(self.help_label_shortcuts)
        self.help_layout.addWidget(self.help_label_save)
        self.help_layout.addWidget(self.help_label_next)
        self.help_layout.addWidget(self.help_label_delete)
        self.help_layout.addWidget(self.help_label_file)
        
        help_group.setLayout(self.help_layout)
        control_panel.addWidget(help_group)

        file_group = QGroupBox("标注工作流管理 (多槽位读写)")
        file_layout = QVBoxLayout()
        
        # 1. 数据集与全局设置
        top_settings = QHBoxLayout()
        top_settings.addWidget(QLabel("当前模式:"))
        self.combo_dataset = QComboBox()
        self.combo_dataset.addItems(["AAGNet 标准集", "自定义特征集"])
        self.combo_dataset.currentIndexChanged.connect(self.on_dataset_changed)
        top_settings.addWidget(self.combo_dataset)
        
        self.cb_sync_step = QCheckBox("同步保存 STEP (至 /steps 子目录)")
        self.cb_sync_step.setChecked(True)
        top_settings.addWidget(self.cb_sync_step)
        file_layout.addLayout(top_settings)

        # 2. 5 个路径槽位
        self.slot_edits = []
        for i in range(5):
            slot_layout = QHBoxLayout()
            label = QLabel(f"槽位 {i+1}{' (默认)' if i==0 else ''}:")
            label.setFixedWidth(70)
            
            edit = QLineEdit(self.slot_paths[i])
            self.slot_edits.append(edit)
            
            btn_browse = QPushButton("...")
            btn_browse.setFixedWidth(30)
            btn_browse.clicked.connect(lambda checked, e=edit: self.browse_folder(e))
            
            btn_save_this = QPushButton(f"保存至槽 {i+1}")
            btn_save_this.setFixedWidth(80)
            btn_save_this.setStyleSheet("font-size: 11px;")
            btn_save_this.clicked.connect(lambda checked, idx=i: self.save_to_slot(idx))
            
            slot_layout.addWidget(label)
            slot_layout.addWidget(edit)
            slot_layout.addWidget(btn_browse)
            slot_layout.addWidget(btn_save_this)
            file_layout.addLayout(slot_layout)

        # 3. 导航按钮
        nav_layout = QGridLayout()
        btn_load = QPushButton("加载零件 (Ctrl+O)")
        btn_load.clicked.connect(self.load_step)
        
        self.btn_next = QPushButton("下一个 (Ctrl+N, 保存至槽1)")
        self.btn_next.setStyleSheet("background-color: #e7f3ff; font-weight: bold;")
        self.btn_next.clicked.connect(self.load_next_step)
        self.btn_next.setEnabled(False)
        
        self.btn_prev = QPushButton("上一个 (Ctrl+B, 保存至槽1)")
        self.btn_prev.clicked.connect(self.load_prev_step)
        self.btn_prev.setEnabled(False)
        
        btn_load_anno = QPushButton("加载指定 JSON")
        btn_load_anno.clicked.connect(self.load_existing_annotation)
        
        btn_problem = QPushButton("标记问题件 (Ctrl+P)")
        btn_problem.setStyleSheet("color: #dc3545; font-weight: bold;")
        btn_problem.clicked.connect(self.mark_as_problematic)
        
        self.btn_migrate = QPushButton("从 AAGNet 迁移 (至槽1)")
        self.btn_migrate.clicked.connect(self.migrate_from_aagnet)
        
        nav_layout.addWidget(btn_load, 0, 0)
        nav_layout.addWidget(self.btn_prev, 0, 1)
        nav_layout.addWidget(self.btn_next, 1, 0)
        nav_layout.addWidget(btn_load_anno, 1, 1)
        nav_layout.addWidget(btn_problem, 2, 0)
        nav_layout.addWidget(self.btn_migrate, 2, 1)
        
        file_layout.addLayout(nav_layout)
        file_group.setLayout(file_layout)
        control_panel.addWidget(file_group)
        
        label_group = QGroupBox("当前特征设置")
        layout = QVBoxLayout()
        layout.addWidget(QLabel("特征类型:"))
        self.combo_type = QComboBox()
        self.combo_type.addItems(self.feat_names)
        self.combo_type.setCurrentIndex(1)
        layout.addWidget(self.combo_type)
        
        layout.addWidget(QLabel("实例 ID:"))
        self.inst_id_input = QComboBox()
        self.inst_id_input.setEditable(True)
        self.inst_id_input.addItems([str(i) for i in range(100)])
        self.inst_id_input.setCurrentText("0")
        layout.addWidget(self.inst_id_input)
        
        self.btn_commit = QPushButton("保存特征并跳转 (Enter)")
        self.btn_commit.setStyleSheet("background-color: #28a745; color: white; height: 50px; font-weight: bold;")
        self.btn_commit.clicked.connect(self.commit_feature)
        layout.addWidget(self.btn_commit)
        
        # 新增：智能匹配按钮
        self.btn_pattern_match = QPushButton("识别并复制相同特征 (Pattern Match)")
        self.btn_pattern_match.setStyleSheet("background-color: #17a2b8; color: white; font-weight: bold; height: 40px;")
        self.btn_pattern_match.clicked.connect(self.find_and_clone_similar_features)
        layout.addWidget(self.btn_pattern_match)
        
        label_group.setLayout(layout)
        control_panel.addWidget(label_group)
        
        stat_group = QGroupBox("实时状态")
        stat_layout = QVBoxLayout()
        self.counter_label = QLabel("已选择: 0 侧 | 0 底")
        
        # 新增：显示选中面 ID 的标签
        self.side_ids_label = QLabel("侧面 IDs: --")
        self.side_ids_label.setWordWrap(True)
        self.side_ids_label.setStyleSheet("color: #555; font-size: 11px; background-color: #f8f9fa; border: 1px solid #ddd;")
        self.side_ids_label.setMaximumHeight(80) # 限制最大高度，防止无限挤压窗口
        
        self.bottom_ids_label = QLabel("底面 IDs: --")
        self.bottom_ids_label.setWordWrap(True)
        self.bottom_ids_label.setStyleSheet("color: #a00; font-size: 11px; background-color: #fff5f5; border: 1px solid #fcc;")
        self.bottom_ids_label.setMaximumHeight(80)

        self.id_display_label = QLabel("当前 Face ID: --")
        self.id_display_label.setStyleSheet("color: #d63384; font-weight: bold;")
        
        stat_layout.addWidget(self.counter_label)
        stat_layout.addWidget(self.side_ids_label)
        stat_layout.addWidget(self.bottom_ids_label)
        stat_layout.addWidget(self.id_display_label)
        stat_group.setLayout(stat_layout)
        control_panel.addWidget(stat_group)
        
        self.status_label = QLabel("等待加载...")
        control_panel.addWidget(self.status_label)
        control_panel.addStretch()

        # --- 2. 中间 3D 画布 ---
        self.canvas = qtDisplay.qtViewer3d(self)
        self.canvas.setMinimumSize(600, 400) # 允许更小的缩放
        
        # 拦截右键点击：保存并跳转
        self.original_canvas_mouse_press = self.canvas.mousePressEvent
        self.canvas.mousePressEvent = self.on_canvas_mouse_press

        # --- 3. 右侧列表面板 ---
        list_panel_widget = QWidget()
        list_panel = QVBoxLayout(list_panel_widget)
        list_panel.addWidget(QLabel("标注记录 (点击回显):"))
        self.anno_list = QListWidget()
        # 允许横向滚动，防止文字被切断
        self.anno_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.anno_list.currentRowChanged.connect(self.on_record_selection_changed)
        self.anno_list.itemDoubleClicked.connect(self.load_feature_for_edit) # 双击编辑
        list_panel.addWidget(self.anno_list)
        
        btn_delete = QPushButton("删除选中标注 (Delete)")
        btn_delete.setStyleSheet("background-color: #dc3545; color: white;")
        btn_delete.clicked.connect(self.delete_selected_annotation)
        list_panel.addWidget(btn_delete)

        # 将三个部分加入拆分器
        self.splitter.addWidget(control_panel_widget)
        self.splitter.addWidget(self.canvas)
        self.splitter.addWidget(list_panel_widget)
        
        # 设置初始伸缩比例：左1, 中5, 右2 (给列表更多初始宽度)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setStretchFactor(2, 2)

        self.main_layout.addWidget(self.splitter)
        self.setLayout(self.main_layout)
        
        self.canvas.InitDriver()
        self.display = self.canvas._display
        self.display.register_select_callback(self.on_face_selected)
        
        # 绑定强效快捷键 (防止焦点干扰)
        self.setup_shortcuts()
        
        # 初始化数据集状态
        self.on_dataset_changed(0)

    def setup_shortcuts(self):
        """设置全局快捷键，不受输入框焦点影响"""
        # 1, 2, 3, 4, 5 快捷键绑定到统一的处理函数
        QShortcut(QKeySequence("1"), self).activated.connect(lambda: self.on_number_key(1))
        QShortcut(QKeySequence("2"), self).activated.connect(lambda: self.on_number_key(2))
        QShortcut(QKeySequence("3"), self).activated.connect(lambda: self.on_number_key(3))
        QShortcut(QKeySequence("4"), self).activated.connect(lambda: self.on_number_key(4))
        QShortcut(QKeySequence("5"), self).activated.connect(lambda: self.on_number_key(5))
        QShortcut(QKeySequence("6"), self).activated.connect(lambda: self.on_number_key(6))
        
        # 功能快捷键
        QShortcut(QKeySequence("Return"), self).activated.connect(self.commit_feature)
        QShortcut(QKeySequence("Enter"), self).activated.connect(self.commit_feature)
        QShortcut(QKeySequence("Ctrl+S"), self).activated.connect(self.save_labels)
        QShortcut(QKeySequence("Ctrl+N"), self).activated.connect(self.load_next_step)
        QShortcut(QKeySequence("Ctrl+B"), self).activated.connect(self.load_prev_step)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self.load_step)
        QShortcut(QKeySequence("Ctrl+P"), self).activated.connect(self.mark_as_problematic)
        QShortcut(QKeySequence("Delete"), self).activated.connect(self.delete_selected_annotation)
        QShortcut(QKeySequence("Esc"), self).activated.connect(self.cancel_edit_or_selection)

    def on_canvas_mouse_press(self, event):
        """画布鼠标点击处理：右键视为保存特征并跳转"""
        if event.button() == Qt.RightButton:
            if self.selected_side_indices or self.selected_bottom_indices:
                self.commit_feature()
                self.status_label.setText("通过右键保存并跳转成功")
        else:
            # 其他按键调用原始处理函数（保证点击选中正常工作）
            self.original_canvas_mouse_press(event)

    def browse_folder(self, line_edit_obj):
        """浏览并选择文件夹"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择文件夹", line_edit_obj.text())
        if dir_path:
            line_edit_obj.setText(dir_path)

    def on_number_key(self, num):
        """根据当前数据集执行不同的数字快捷键逻辑"""
        idx = num - 1
        if self.combo_dataset.currentIndex() == 0:
            # AAGNet 标准集: 1->通孔(1), 2->盲孔(12), 3->圆角(23)
            mapping = {1: 1, 2: 12, 3: 23}
            if num in mapping:
                target_idx = mapping[num]
                if target_idx < len(self.feat_names):
                    self.quick_switch_type(target_idx, self.feat_names[target_idx])
        else:
            # 自定义新增特征集: 1->轮廓, 2->贯穿孔, 3->盲孔, 4->平面, 5->圆角, 6->倒角
            if idx < len(self.feat_names):
                self.quick_switch_type(idx, self.feat_names[idx])

    def on_dataset_changed(self, index):
        """当切换数据集目标时，动态更新特征列表和快捷键说明，并重置标注状态"""
        # 1. 检查是否已有记录，防止误操作导致进度丢失
        if self.history_records:
            res = QMessageBox.question(self, "确认切换", 
                                     "切换数据集目标将清空当前界面的标注记录，是否继续？", 
                                     QMessageBox.Yes | QMessageBox.No)
            if res == QMessageBox.No:
                # 阻止切换，将 index 改回上一个值 (这部分逻辑略复杂，简单处理建议直接重置或在 UI 上引导)
                # 为了不干扰用户体验，这里我们假定用户知道自己在切换，或者在后面执行清空
                pass

        # 2. 执行状态重置
        if self.faces_list:
            self.face_labels = {i: {'type': 24, 'inst': -1, 'is_bottom': False} for i in range(len(self.faces_list))}
            self.history_records.clear()
            self.anno_list.clear()
            self.selected_side_indices.clear()
            self.selected_bottom_indices.clear()
            self.inst_id_input.setCurrentText("0")
            self.refresh_face_colors()

        # 3. 更新特征集定义
        if index == 0:
            self.feat_names = self.aagnet_feat_names
            self.help_label_shortcuts.setText("● 1：通孔 | 2：盲孔 | 3：圆角")
            # 自动切换槽位预览 (仅作提示，不强制覆盖用户手动输入的路径)
            if self.slot_edits[0].text() == self.NEW_FEAT_PATH:
                self.slot_edits[0].setText(self.AAGNET_PATH)
        else:
            self.feat_names = self.custom_feat_names
            self.help_label_shortcuts.setText("● 1:轮廓 | 2:贯穿孔 | 3:盲孔 | 4:平面 | 5:圆角 | 6:倒角")
            if self.slot_edits[0].text() == self.AAGNET_PATH:
                self.slot_edits[0].setText(self.NEW_FEAT_PATH)
        
        # 更新下拉列表内容 (阻塞信号以防触发其他逻辑)
        self.combo_type.blockSignals(True)
        self.combo_type.clear()
        self.combo_type.addItems(self.feat_names)
        if index == 0: self.combo_type.setCurrentIndex(1) 
        else: self.combo_type.setCurrentIndex(0)
        self.combo_type.blockSignals(False)
            
        self.status_label.setText(f"已切换数据集至: {self.combo_dataset.currentText()}")

        # 4. 尝试自动加载新数据集下该零件的已有标注
        if self.current_step_path:
            stem = Path(self.current_step_path).stem
            # 优先使用槽位 1 的路径
            base_dir = self.slot_edits[0].text()
            potential_json = Path(base_dir) / (stem + ".json")
            
            if potential_json.exists():
                self.load_annotation_from_path(potential_json)
                self.status_label.setText(f"已自动加载指定目录下的现有标注")
            else:
                # 如果 UI 指定路径没有，尝试检查另一个标准路径
                alt_dir = self.AAGNET_PATH if index == 1 else self.NEW_FEAT_PATH
                alt_json = Path(alt_dir) / (stem + ".json")
                if alt_json.exists():
                    self.load_annotation_from_path(alt_json)
                    self.status_label.setText(f"已从备选目录加载标注")

    def quick_switch_type(self, index, name):
        self.combo_type.setCurrentIndex(index)
        self.status_label.setText(f"已切换至: {name}")

    def paintEvent(self, event):
        if hasattr(self, 'display'): self.display.View.MustBeResized()
        super().paintEvent(event)

    def force_view_refresh(self):
        if hasattr(self, 'display'):
            self.display.View.MustBeResized()
            self.display.View.Update()
            if self.solid: self.display.FitAll()

    def keyPressEvent(self, event):
        # 原有的 keyPressEvent 逻辑现在主要通过 setup_shortcuts 处理
        # 这里保留 super() 调用以维持默认行为
        super().keyPressEvent(event)

    def load_step(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "加载 STEP", "", "*.st*p")
        if not file_path: return
        
        # 记录并扫描同目录下的文件
        folder = Path(file_path).parent
        # 获取所有 step 文件并自然排序
        self.all_step_files = sorted([str(f) for f in folder.glob("*.st*p")], key=lambda x: x.lower())
        
        # 寻找当前文件在列表中的位置
        try:
            self.current_file_idx = self.all_step_files.index(str(Path(file_path).absolute()))
        except:
            # 处理路径不一致的情况
            self.current_file_idx = -1
            for i, p in enumerate(self.all_step_files):
                if Path(p).name == Path(file_path).name:
                    self.current_file_idx = i
                    break
        
        self.btn_next.setEnabled(len(self.all_step_files) > 1)
        self.btn_prev.setEnabled(len(self.all_step_files) > 1)
        self._do_load_logic(file_path)

    def load_prev_step(self):
        """保存当前结果至槽位 1 并加载上一个文件"""
        if self.history_records:
            self.save_to_slot(0, silent=True)
            
        if not self.all_step_files:
            return
            
        if self.current_file_idx - 1 >= 0:
            self.current_file_idx -= 1
            prev_path = self.all_step_files[self.current_file_idx]
            self._do_load_logic(prev_path)
        else:
            QMessageBox.information(self, "提示", "这已经是当前文件夹第一个零件了")

    def load_next_step(self):
        """保存当前结果至槽位 1 并加载下一个文件"""
        # 1. 如果有未保存的标注，自动触发槽位 1 保存
        if self.history_records:
            self.save_to_slot(0, silent=True)
            
        # 2. 寻找下一个索引
        if not self.all_step_files:
            QMessageBox.information(self, "提示", "请先手动加载一个零件以确定文件夹范围")
            return
            
        if self.current_file_idx + 1 < len(self.all_step_files):
            self.current_file_idx += 1
            next_path = self.all_step_files[self.current_file_idx]
            self._do_load_logic(next_path)
        else:
            QMessageBox.information(self, "结束", "这已经是当前文件夹最后一个零件了")

    def _do_load_logic(self, file_path):
        """核心加载逻辑"""
        self.current_step_path = file_path
        print(f"正在优化加载: {file_path}")
        start_t = time.time()
        
        # 1. 采用 webBack.py 风格的快速加载
        from OCC.Core.STEPControl import STEPControl_Reader
        from OCC.Core.IFSelect import IFSelect_RetDone
        from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_SHELL
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Compound, topods

        reader = STEPControl_Reader()
        if reader.ReadFile(file_path) != IFSelect_RetDone:
            QMessageBox.critical(self, "错误", "无法解析 STEP 文件")
            return
            
        reader.TransferRoots()
        raw_shape = reader.OneShape()
        
        # 2. 优化：通过重新组合 FACE 来物理过滤杂线 (比 Sewing 更快)
        builder = BRep_Builder()
        comp = TopoDS_Compound()
        builder.MakeCompound(comp)
        
        explorer = TopExp_Explorer(raw_shape, TopAbs_FACE)
        face_count = 0
        while explorer.More():
            builder.Add(comp, explorer.Current())
            explorer.Next()
            face_count += 1
        
        if face_count == 0:
            clean_shape = raw_shape
        else:
            clean_shape = comp
            
        # 3. 几何居中
        # 修复 AssertionError: 显式类型转换确保 occwl 兼容性
        try:
            # 必须显式转为 Compound，否则 occwl 在某些 pythonocc 版本下无法识别类型
            final_comp = topods.Compound(clean_shape)
            self.solid = scale_solid_to_unit_box(final_comp)
        except Exception as e:
            print(f"居中缩放失败(回退): {e}")
            self.solid = clean_shape

        topo = TopologyExplorer(self.solid)
        self.faces_list = list(topo.faces())
        
        # 重置状态
        self.face_labels = {i: {'type': 24, 'inst': -1, 'is_bottom': False} for i in range(len(self.faces_list))}
        self.selected_side_indices.clear()
        self.selected_bottom_indices.clear()
        self.anno_list.clear()
        self.history_records.clear()
        self.inst_id_input.setCurrentText("0")
        
        # 显示渲染
        self.display.EraseAll()
        self.ais_shape = AIS_ColoredShape(self.solid)
        self.display.Context.Display(self.ais_shape, True)
        self.display.SetSelectionModeFace()
        self.display.Context.Activate(self.ais_shape, 4)
        self.display.View_Iso()
        
        self.force_view_refresh()
        # 延迟 FitAll 确保渲染窗口已准备好
        QTimer.singleShot(200, self.force_view_refresh)
        
        end_t = time.time()
        print(f"加载完成！耗时: {end_t - start_t:.2f}s | 面数: {len(self.faces_list)}")
        self.file_name_label.setText(os.path.basename(file_path))
        self.status_label.setText(f"已加载: {os.path.basename(file_path)} ({len(self.faces_list)} 面)")
        self.id_display_label.setText("当前 Face ID: --")
        self.update_counter()

        # 自动检测是否存在标注文件 (遍历 5 个槽位)
        stem = Path(file_path).stem
        
        load_path = None
        for i, edit in enumerate(self.slot_edits):
            path_str = edit.text().strip()
            if not path_str: continue
            
            potential = Path(path_str) / (stem + ".json")
            if potential.exists():
                load_path = potential
                self.status_label.setText(f"在槽位 {i+1} 中发现现有标注")
                break

        if load_path:
            res = QMessageBox.question(self, "发现标注", 
                                     f"检测到零件 {stem} 在 {load_path.parent.name} 中已有标注文件，是否加载？", 
                                     QMessageBox.Yes | QMessageBox.No)
            if res == QMessageBox.Yes:
                self.load_annotation_from_path(load_path)

    def refresh_face_colors(self, highlighted_indices=None):
        if not self.ais_shape: return
        self.ais_shape.ClearCustomAspects()
        for idx, info in self.face_labels.items():
            if info['inst'] != -1:
                face = self.faces_list[idx]
                color = rgb_color(1, 0, 0) if info['is_bottom'] else rgb_color(0, 0.4, 1)
                self.ais_shape.SetCustomColor(face, color)
        for idx in self.selected_side_indices:
            self.ais_shape.SetCustomColor(self.faces_list[idx], rgb_color(0, 0, 0))
        for idx in self.selected_bottom_indices:
            self.ais_shape.SetCustomColor(self.faces_list[idx], rgb_color(1, 0, 0)) 
        if highlighted_indices:
            for idx in highlighted_indices:
                self.ais_shape.SetCustomColor(self.faces_list[idx], rgb_color(0, 1, 0))
        self.display.Context.Redisplay(self.ais_shape, True)

    def update_counter(self):
        sides = sorted(list(self.selected_side_indices))
        bottoms = sorted(list(self.selected_bottom_indices))
        self.counter_label.setText(f"已选择: {len(sides)} 侧 | {len(bottoms)} 底")
        self.side_ids_label.setText(f"侧面 IDs: {','.join(map(str, sides)) if sides else '--'}")
        self.bottom_ids_label.setText(f"底面 IDs: {','.join(map(str, bottoms)) if bottoms else '--'}")

    def on_record_selection_changed(self, curr_row):
        if 0 <= curr_row < len(self.history_records):
            record = self.history_records[curr_row]
            self.refresh_face_colors(highlighted_indices=record['faces'])
            self.status_label.setText(f"正在浏览 ID {record['inst_id']}")

    def on_face_selected(self, selected_shapes, *args):
        if not selected_shapes: return
        is_ctrl = QApplication.keyboardModifiers() == Qt.ControlModifier
        is_alt = QApplication.keyboardModifiers() == Qt.AltModifier
        
        new_indices = set()
        for shape in selected_shapes:
            if shape.ShapeType() == TopAbs_FACE:
                for idx, face in enumerate(self.faces_list):
                    if face.IsSame(shape):
                        if is_alt:
                            # 触发相切传播
                            self.status_label.setText("正在计算相切传播...")
                            QApplication.processEvents()
                            tangent_set = self.get_tangent_faces(idx)
                            new_indices.update(tangent_set)
                            self.status_label.setText(f"相切传播选中了 {len(tangent_set)} 个面")
                        else:
                            new_indices.add(idx)
                        break
        
        for idx in new_indices:
            self.last_clicked_id = idx
            if idx in self.selected_side_indices: self.selected_side_indices.remove(idx)
            elif idx in self.selected_bottom_indices: self.selected_bottom_indices.remove(idx)
            else:
                if is_ctrl: self.selected_bottom_indices.add(idx)
                else: self.selected_side_indices.add(idx)
                
        self.id_display_label.setText(f"当前 Face ID: {self.last_clicked_id}")
        self.refresh_face_colors()
        self.update_counter()

    def get_next_inst_id(self):
        """获取下一个可用的实例 ID (最大 ID + 1)"""
        existing_ids = [r['inst_id'] for r in self.history_records]
        return max(existing_ids) + 1 if existing_ids else 0

    def commit_feature(self):
        if not self.selected_side_indices and not self.selected_bottom_indices: return
        f_type = self.combo_type.currentIndex()
        f_name = self.feat_names[f_type].split(' ')[0]
        i_id_str = self.inst_id_input.currentText()
        if not i_id_str: i_id_str = "0"
        i_id = int(i_id_str)
        
        all_faces = sorted(list(self.selected_side_indices | self.selected_bottom_indices))
        
        if self.editing_record_idx != -1:
            # --- 编辑模式：更新现有记录 ---
            old_record = self.history_records[self.editing_record_idx]
            # 先清除旧的面关联信息
            for f_idx in old_record['faces']:
                # 获取当前背景索引
                stock_idx = 24 if self.combo_dataset.currentIndex() == 0 else 6
                self.face_labels[f_idx] = {'type': stock_idx, 'inst': -1, 'is_bottom': False}
            
            # 更新记录内容
            self.history_records[self.editing_record_idx] = {'inst_id': i_id, 'faces': all_faces}
        else:
            # --- 新增模式 ---
            self.history_records.append({'inst_id': i_id, 'faces': all_faces})
        
        # 统一写入 face_labels
        for idx in self.selected_side_indices:
            self.face_labels[idx] = {'type': f_type, 'inst': i_id, 'is_bottom': False}
        for idx in self.selected_bottom_indices:
            self.face_labels[idx] = {'type': f_type, 'inst': i_id, 'is_bottom': True}
        
        # 刷新右侧 QListWidget 显示
        self.refresh_annotation_list()
        
        # 重置 UI 状态
        self.selected_side_indices.clear()
        self.selected_bottom_indices.clear()
        
        # 无论是否是编辑模式，提交后都自动跳转到下一个可用 ID
        next_id = self.get_next_inst_id()
        self.inst_id_input.setCurrentText(str(next_id))
        
        self.editing_record_idx = -1
        self.btn_commit.setText("保存特征并跳转 (Enter)")
        self.btn_commit.setStyleSheet("background-color: #28a745; color: white; height: 50px; font-weight: bold;")
        self.status_label.setText("特征已更新/保存")
        self.refresh_face_colors()
        self.update_counter()

    def get_face_signature(self, face):
        """获取面的几何指纹：(类型, 面积)"""
        from OCC.Core.GProp import GProp_GProps
        from OCC.Core.BRepGProp import brepgprop_SurfaceProperties
        from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
        
        try:
            props = GProp_GProps()
            brepgprop_SurfaceProperties(face, props)
            area = props.Mass()
            
            surf = BRepAdaptor_Surface(face)
            stype = surf.GetType()
            
            return (stype, round(area, 4))
        except:
            return (-1, 0.0)

    def find_and_clone_similar_features(self):
        """智能匹配：寻找与当前选中特征几何一致的所有重复特征并自动标注"""
        if not self.selected_side_indices and not self.selected_bottom_indices:
            QMessageBox.warning(self, "提醒", "请先手动选出一个特征作为模板")
            return

        # 1. 保存当前选择作为模板指纹
        template_side_indices = list(self.selected_side_indices)
        template_bottom_indices = list(self.selected_bottom_indices)
        
        template_side_sigs = [self.get_face_signature(self.faces_list[i]) for i in template_side_indices]
        template_bottom_sigs = [self.get_face_signature(self.faces_list[i]) for i in template_bottom_indices]
        
        # 2. 先提交当前的特征（作为第一个实例）
        self.commit_feature()
        
        # 3. 准备匹配环境
        from collections import Counter
        target_all_sigs = Counter(template_side_sigs + template_bottom_sigs)
        target_bottom_sigs_counter = Counter(template_bottom_sigs)
        
        # 4. 获取所有未标注的面
        stock_idx = 24 if self.combo_dataset.currentIndex() == 0 else 5
        unlabeled_indices = [i for i, info in self.face_labels.items() if info['inst'] == -1]
        
        if not unlabeled_indices:
            self.status_label.setText("匹配完成：没有更多未标注的面")
            return

        # 5. 建立未标注面的邻接关系 (基于拓扑边)
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_EDGE
        from OCC.Core.TopoDS import topods
        
        edge_to_faces = {}
        for idx in unlabeled_indices:
            face = self.faces_list[idx]
            exp = TopExp_Explorer(face, TopAbs_EDGE)
            while exp.More():
                edge = topods.Edge(exp.Current())
                e_hash = edge.HashCode(10000000)
                if e_hash not in edge_to_faces: edge_to_faces[e_hash] = []
                edge_to_faces[e_hash].append(idx)
                exp.Next()
        
        adj = {idx: set() for idx in unlabeled_indices}
        for faces in edge_to_faces.values():
            for f1 in faces:
                for f2 in faces:
                    if f1 != f2:
                        adj[f1].add(f2)
        
        # 6. 搜索连通分量并进行匹配
        visited = {idx: False for idx in unlabeled_indices}
        new_features_count = 0
        
        # 优化 ID 分配逻辑：确保从当前所有记录中最大的 ID 之后开始分配，防止冲突合并
        existing_ids = [r['inst_id'] for r in self.history_records]
        current_inst_id = max(existing_ids) + 1 if existing_ids else 0
        
        f_type = self.combo_type.currentIndex()
        
        # 获取当前特征包含的总面数
        target_face_count = len(template_side_indices) + len(template_bottom_indices)
        
        for idx in unlabeled_indices:
            if visited[idx]: continue
            
            # 找到一个连通块
            cluster = []
            queue = [idx]
            visited[idx] = True
            while queue:
                curr = queue.pop(0)
                cluster.append(curr)
                for neighbor in adj.get(curr, []):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            
            # 如果连通块的面数不匹配，直接跳过
            if len(cluster) != target_face_count:
                continue
                
            # 计算该连通块的指纹集
            cluster_sigs = [self.get_face_signature(self.faces_list[f_idx]) for f_idx in cluster]
            cluster_sigs_counter = Counter(cluster_sigs)
            
            # 7. 核心匹配：指纹集合是否完全一致
            if cluster_sigs_counter == target_all_sigs:
                # 匹配成功！自动分配侧面和底面
                # 策略：按照指纹在模板底面中的出现次数分配
                rem_bottom_sigs = Counter(target_bottom_sigs_counter)
                
                for f_idx in cluster:
                    sig = self.get_face_signature(self.faces_list[f_idx])
                    is_bottom = False
                    if rem_bottom_sigs[sig] > 0:
                        is_bottom = True
                        rem_bottom_sigs[sig] -= 1
                    
                    self.face_labels[f_idx] = {'type': f_type, 'inst': current_inst_id, 'is_bottom': is_bottom}
                
                self.history_records.append({'inst_id': current_inst_id, 'faces': sorted(cluster)})
                current_inst_id += 1
                new_features_count += 1
        
        # 8. 更新 UI 和结果
        if new_features_count > 0:
            self.refresh_annotation_list()
            self.inst_id_input.setCurrentText(str(current_inst_id))
            self.refresh_face_colors()
            self.update_counter()
            self.status_label.setText(f"智能匹配完成：自动标注了 {new_features_count} 个重复特征")
            QMessageBox.information(self, "识别成功", f"除了当前特征外，又自动找到了 {new_features_count} 个完全一致的重复特征。")
        else:
            self.status_label.setText("未找到其他匹配的重复特征")

    def refresh_annotation_list(self):
        """重新根据 history_records 刷新右侧列表"""
        self.anno_list.blockSignals(True)
        self.anno_list.clear()
        for record in self.history_records:
            i_id = record['inst_id']
            faces = record['faces']
            if not faces: continue
            f_type = self.face_labels[faces[0]]['type']
            f_name = self.feat_names[f_type].split(' ')[0]
            
            sides = sorted([f for f in faces if not self.face_labels[f]['is_bottom']])
            bottoms = sorted([f for f in faces if self.face_labels[f]['is_bottom']])
            
            remark = f"ID {i_id}: {f_name}"
            if sides: 
                remark += f" (侧:{','.join(map(str, sides))})"
            if bottoms: 
                remark += f" (底:{','.join(map(str, bottoms))})"
            self.anno_list.addItem(remark)
        self.anno_list.blockSignals(False)

    def delete_selected_annotation(self):
        curr_row = self.anno_list.currentRow()
        if curr_row < 0: return
        record = self.history_records.pop(curr_row)
        stock_idx = 24 if self.combo_dataset.currentIndex() == 0 else 6
        for idx in record['faces']:
            self.face_labels[idx] = {'type': stock_idx, 'inst': -1, 'is_bottom': False}
        self.anno_list.takeItem(curr_row)
        
        # 删除后同步更新实例 ID 输入框
        self.inst_id_input.setCurrentText(str(self.get_next_inst_id()))
        
        self.refresh_face_colors()

    def save_labels(self, silent=False):
        """默认保存至槽位 1 (Ctrl+S)"""
        self.save_to_slot(0, silent=silent)

    def save_to_slot(self, slot_idx, silent=False):
        """核心保存逻辑：将标注保存至指定槽位，并可选同步 STEP"""
        if not self.current_step_path: 
            if not silent: QMessageBox.warning(self, "提醒", "请先加载零件")
            return
        
        target_dir = self.slot_edits[slot_idx].text().strip()
        if not target_dir:
            if not silent: QMessageBox.warning(self, "提醒", f"槽位 {slot_idx+1} 路径为空")
            return
            
        # 校验：确保背景/毛坯在不同集下的索引正确
        stock_idx = 24 if self.combo_dataset.currentIndex() == 0 else 6
        
        seg_dict = {}
        for i, info in self.face_labels.items():
            seg_dict[str(i)] = info['type'] if info['inst'] != -1 else stock_idx
            
        bottom_dict = {str(i): (1 if info['is_bottom'] else 0) for i, info in self.face_labels.items()}
        num = len(self.faces_list)
        inst_matrix = [[0]*num for _ in range(num)]
        for i in range(num):
            for j in range(num):
                if i == j: inst_matrix[i][j] = 1
                elif self.face_labels[i]['inst'] != -1 and self.face_labels[i]['inst'] == self.face_labels[j]['inst']:
                    inst_matrix[i][j] = 1
        data = [os.path.basename(self.current_step_path), {"seg": seg_dict, "inst": inst_matrix, "bottom": bottom_dict}]
        
        save_msg = ""
        # 1. 保存标注 JSON
        try:
            p_target = Path(target_dir)
            p_target.mkdir(parents=True, exist_ok=True)
            save_path = p_target / (Path(self.current_step_path).stem + ".json")
            with open(save_path, 'w') as f:
                json.dump([data], f, indent=4)
            save_msg += f"JSON 已保存至槽位 {slot_idx+1}"
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存 JSON 失败: {str(e)}")
            return

        # 2. 同步 STEP 文件 (如果开启)
        if self.cb_sync_step.isChecked():
            try:
                steps_dir = p_target / "steps"
                steps_dir.mkdir(parents=True, exist_ok=True)
                dest_step_path = steps_dir / Path(self.current_step_path).name
                if not dest_step_path.exists():
                    shutil.copy2(self.current_step_path, dest_step_path)
                    save_msg += f"\nSTEP 已同步至 {steps_dir.name}/"
            except Exception as e:
                save_msg += f"\nSTEP 同步失败: {str(e)}"

        if not silent:
            self.status_label.setText(save_msg.replace("\n", " | "))
            QMessageBox.information(self, "成功", save_msg)
        else:
            self.status_label.setText(f"已自动保存至槽位 {slot_idx+1}")

    def load_existing_annotation(self):
        if not self.solid:
            QMessageBox.warning(self, "提醒", "请先加载 STEP 零件")
            return
        
        # 默认打开槽位 1 的目录
        default_dir = self.slot_edits[0].text()
        json_path, _ = QFileDialog.getOpenFileName(self, "选择标注文件", default_dir, "*.json")
        if json_path:
            self.load_annotation_from_path(json_path)

    def load_annotation_from_path(self, path):
        try:
            with open(path, 'r') as f:
                raw_data = json.load(f)
            
            # 解析格式: [[filename, {seg, inst, bottom}]]
            content = raw_data[0][1]
            seg_dict = content['seg']
            inst_matrix = content['inst']
            bottom_dict = content['bottom']
            
            num = len(self.faces_list)
            if len(inst_matrix) != num:
                QMessageBox.warning(self, "错误", "标注文件与当前零件面数不匹配！")
                return

            # 重置当前状态
            self.history_records.clear()
            self.anno_list.clear()
            self.face_labels = {i: {'type': 24, 'inst': -1, 'is_bottom': False} for i in range(num)}
            
            # 聚类还原实例 (使用简单的并查集或连通域搜索)
            visited = [False] * num
            current_inst_id = 0
            
            for i in range(num):
                if visited[i]: continue
                
                # 检查该面是否被标注过 (type 24 是 stock/背景)
                f_type = int(seg_dict.get(str(i), 24))
                if f_type == 24: 
                    visited[i] = True
                    continue
                
                # 寻找属于同一个实例的所有面
                cluster = []
                for j in range(num):
                    if inst_matrix[i][j] == 1:
                        cluster.append(j)
                        visited[j] = True
                
                if not cluster: continue
                
                # 创建记录
                cluster.sort()
                f_name = self.feat_names[f_type].split(' ')[0]
                sides = []
                bottoms = []
                
                for idx in cluster:
                    is_bottom = bool(bottom_dict.get(str(idx), 0))
                    self.face_labels[idx] = {'type': f_type, 'inst': current_inst_id, 'is_bottom': is_bottom}
                    if is_bottom: bottoms.append(idx)
                    else: sides.append(idx)
                
                self.history_records.append({'inst_id': current_inst_id, 'faces': cluster})
                current_inst_id += 1
            
            self.refresh_annotation_list()
            self.inst_id_input.setCurrentText(str(current_inst_id))
            self.refresh_face_colors()
            QMessageBox.information(self, "加载成功", f"成功还原了 {len(self.history_records)} 个特征记录。")
            
        except Exception as e:
            QMessageBox.critical(self, "加载失败", f"解析标注文件出错: {str(e)}")

    def load_feature_for_edit(self, item):
        """双击记录，加载特征进行编辑"""
        idx = self.anno_list.row(item)
        if idx < 0: return
        
        self.editing_record_idx = idx
        record = self.history_records[idx]
        
        # 清空当前选择，加载记录中的面
        self.selected_side_indices.clear()
        self.selected_bottom_indices.clear()
        
        for f_idx in record['faces']:
            info = self.face_labels[f_idx]
            if info['is_bottom']:
                self.selected_bottom_indices.add(f_idx)
            else:
                self.selected_side_indices.add(f_idx)
        
        # 恢复 UI 设置
        first_face_info = self.face_labels[record['faces'][0]]
        self.combo_type.setCurrentIndex(first_face_info['type'])
        self.inst_id_input.setCurrentText(str(record['inst_id']))
        
        self.btn_commit.setText("完成编辑并覆盖 (Enter)")
        self.btn_commit.setStyleSheet("background-color: #ffc107; color: black; height: 50px; font-weight: bold;")
        self.status_label.setText(f"正在编辑特征 ID {record['inst_id']} (Esc 取消)")
        self.refresh_face_colors()
        self.update_counter()

    def get_tangent_faces(self, start_face_idx, tolerance=0.1):
        """相切传播算法：寻找所有与起始面相切的面"""
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_EDGE
        from OCC.Core.TopoDS import topods

        tangent_indices = {start_face_idx}
        queue = [start_face_idx]
        
        # 构建边到面的映射，加速查找
        edge_to_faces = {}
        for f_idx, face in enumerate(self.faces_list):
            exp = TopExp_Explorer(face, TopAbs_EDGE)
            while exp.More():
                edge = topods.Edge(exp.Current())
                e_hash = edge.HashCode(10000000)
                if e_hash not in edge_to_faces: edge_to_faces[e_hash] = []
                edge_to_faces[e_hash].append(f_idx)
                exp.Next()

        while queue:
            curr_idx = queue.pop(0)
            curr_face = self.faces_list[curr_idx]
            
            exp = TopExp_Explorer(curr_face, TopAbs_EDGE)
            while exp.More():
                edge = topods.Edge(exp.Current())
                e_hash = edge.HashCode(10000000)
                
                neighbor_indices = [i for i in edge_to_faces.get(e_hash, []) if i != curr_idx]
                for next_idx in neighbor_indices:
                    if next_idx not in tangent_indices:
                        if self.are_faces_tangent(curr_face, self.faces_list[next_idx], edge, tolerance):
                            tangent_indices.add(next_idx)
                            queue.append(next_idx)
                exp.Next()
        return tangent_indices

    def are_faces_tangent(self, face1, face2, edge, tolerance):
        """检查两个面在共享边处是否相切"""
        from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve2d
        from OCC.Core.BRepLProp import BRepLProp_SLProps
        from OCC.Core.BRep import BRep_Tool
        
        try:
            first, last = BRep_Tool.Range(edge)
            mid = (first + last) / 2.0
            
            # 面 1 法向
            c2d1 = BRepAdaptor_Curve2d(edge, face1)
            p2d1 = c2d1.Value(mid)
            surf1 = BRepAdaptor_Surface(face1)
            props1 = BRepLProp_SLProps(surf1, p2d1.X(), p2d1.Y(), 1, 0.01)
            if not props1.IsNormalDefined(): return False
            n1 = props1.Normal()
            
            # 面 2 法向
            c2d2 = BRepAdaptor_Curve2d(edge, face2)
            p2d2 = c2d2.Value(mid)
            surf2 = BRepAdaptor_Surface(face2)
            props2 = BRepLProp_SLProps(surf2, p2d2.X(), p2d2.Y(), 1, 0.01)
            if not props2.IsNormalDefined(): return False
            n2 = props2.Normal()
            
            angle = n1.Angle(n2)
            return angle < tolerance or abs(angle - 3.14159) < tolerance
        except:
            return False

    def cancel_edit_or_selection(self):
        """取消编辑模式或清空当前选择"""
        self.selected_side_indices.clear()
        self.selected_bottom_indices.clear()
        self.editing_record_idx = -1
        self.btn_commit.setText("保存特征并跳转 (Enter)")
        self.btn_commit.setStyleSheet("background-color: #28a745; color: white; height: 50px; font-weight: bold;")
        self.status_label.setText("已取消编辑/清空选择")
        # 取消编辑后，将 ID 恢复为下一个可用 ID
        self.inst_id_input.setCurrentText(str(self.get_next_inst_id()))
        self.refresh_face_colors()
        self.update_counter()

    def migrate_from_aagnet(self):
        """核心迁移逻辑：将 AAGNet 标准标注映射到自定义特征标注"""
        if not self.current_step_path:
            QMessageBox.warning(self, "提醒", "请先加载 STEP 零件")
            return
            
        stem = Path(self.current_step_path).stem
        json_path = Path(self.AAGNET_PATH) / (stem + ".json")
        
        if not json_path.exists():
            QMessageBox.warning(self, "未找到", f"未在 {self.AAGNET_PATH} 中找到对应的标准标注文件")
            return

        # 1. 切换到自定义特征集 (触发 UI 更新)
        self.combo_dataset.setCurrentIndex(1)
        
        try:
            with open(json_path, 'r') as f:
                raw_data = json.load(f)
            
            content = raw_data[0][1]
            seg_dict = content['seg']
            inst_matrix = content['inst']
            bottom_dict = content['bottom']
            
            num = len(self.faces_list)
            # 2. 状态重置（确保是空的自定义集）
            self.history_records.clear()
            self.anno_list.clear()
            self.face_labels = {i: {'type': 6, 'inst': -1, 'is_bottom': False} for i in range(num)} # 6 是自定义集中的 stock

            # 3. 定义映射逻辑
            # [1, 2, 3, 4] -> through_contour_hole (Index 1)
            MAP_TO_THROUGH = [1, 2, 3, 4]
            # [5-22] -> blind_hole_custom (Index 2)
            MAP_TO_BLIND = list(range(5, 23))
            
            # 新增：细化修辞特征映射
            # 0: chamfer -> chamfer (Custom Index 5)
            # 23: round -> fillet (Custom Index 4)

            visited = [False] * num
            current_inst_id = 0
            
            for i in range(num):
                if visited[i]: continue
                
                old_type = int(seg_dict.get(str(i), 24))
                
                # 映射判断
                new_type = -1
                if old_type in MAP_TO_THROUGH:
                    new_type = 1 # through_contour_hole
                elif old_type in MAP_TO_BLIND:
                    new_type = 2 # blind_hole_custom
                elif old_type == 0:
                    new_type = 5 # chamfer
                elif old_type == 23:
                    new_type = 4 # fillet
                
                # 如果是背景或其他，跳过
                if new_type == -1:
                    visited[i] = True
                    continue
                
                # 4. 寻找属于同一个实例的所有面 (基于旧的 inst 矩阵)
                cluster = []
                for j in range(num):
                    if inst_matrix[i][j] == 1:
                        cluster.append(j)
                        visited[j] = True
                
                if not cluster: continue
                
                cluster.sort()
                for idx in cluster:
                    is_bottom = bool(bottom_dict.get(str(idx), 0))
                    self.face_labels[idx] = {'type': new_type, 'inst': current_inst_id, 'is_bottom': is_bottom}
                
                self.history_records.append({'inst_id': current_inst_id, 'faces': cluster})
                current_inst_id += 1
            
            # 5. 更新 UI
            self.refresh_annotation_list()
            self.inst_id_input.setCurrentText(str(current_inst_id))
            self.refresh_face_colors()
            self.status_label.setText(f"迁移成功！已自动转换 {len(self.history_records)} 个特征")
            QMessageBox.information(self, "迁移成功", f"已基于 AAGNet 标注完成映射转换。\n注意：圆角、倒角、平面、轮廓特征需要手动补标。")
            
        except Exception as e:
            QMessageBox.critical(self, "迁移失败", f"转换过程中出错: {str(e)}")

    def mark_as_problematic(self):
        if not self.current_step_path:
            QMessageBox.warning(self, "提醒", "当前未加载任何零件")
            return
        
        target_dir = Path("data2/problematic_parts")
        target_dir.mkdir(parents=True, exist_ok=True)
        
        source_path = Path(self.current_step_path)
        dest_path = target_dir / source_path.name
        
        try:
            shutil.copy2(source_path, dest_path)
            QMessageBox.information(self, "已记录", f"零件已保存至问题件文件夹：\n{dest_path}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    ex = FeatureAnnotator()
    ex.show()
    sys.exit(app.exec_())
