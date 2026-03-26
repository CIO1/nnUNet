import os
import json
import shutil
import numpy as np
import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from os.path import join, basename, splitext, abspath


# -------------------------- 核心工具函数 --------------------------
def get_file_extension(file_path, normalize_tiff=True):
    """获取文件扩展名（统一tiff为tif）"""
    ext = splitext(file_path)[1].lower()
    if normalize_tiff and ext == ".tiff":
        return ".tif"
    return ext


def check_image_format_consistency(src_dir):
    """检查目录内图片格式是否统一"""
    valid_exts = [".bmp", ".png", ".tif", ".tiff"]
    image_files = [f for f in os.listdir(src_dir) if get_file_extension(f) in valid_exts]

    if not image_files:
        return False, "目录内无有效图片（支持bmp/png/tif/tiff）"

    base_ext = get_file_extension(image_files[0])
    for f in image_files:
        ext = get_file_extension(f)
        if ext != base_ext:
            return False, f"图片格式不统一：{f} 是 {ext}，基准格式是 {base_ext}"

    return True, base_ext


def read_image_with_chinese_path(img_path):
    """读取支持中文路径的图片（解决cv2.imread中文路径问题）"""
    try:
        # 转为绝对路径，统一斜杠
        img_path = abspath(img_path).replace("\\", "/")
        # 读取图片（支持中文路径）
        img_buffer = np.fromfile(img_path, dtype=np.uint8)
        img = cv2.imdecode(img_buffer, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"无法读取图片：{img_path}（文件不存在/格式损坏）")
        return img
    except Exception as e:
        raise ValueError(f"读取图片失败：{e}")


def detect_image_channels(src_dir):
    """自动检测图片通道数（兼容所有通道数，避免索引越界）"""
    valid_exts = [".bmp", ".png", ".tif", ".tiff"]
    image_files = [f for f in os.listdir(src_dir) if get_file_extension(f) in valid_exts]
    if not image_files:
        return 1  # 默认单通道

    # 读取第一张图片检测通道数（处理中文路径）
    img_file = image_files[0]
    img_path = join(src_dir, img_file)
    try:
        img = read_image_with_chinese_path(img_path)
        # 处理不同通道数场景
        if len(img.shape) == 2:
            return 1  # 单通道（灰度图）
        elif len(img.shape) == 3:
            if img.shape[2] == 3:
                return 3  # RGB三通道
            elif img.shape[2] == 4:
                # RGBA四通道，nnUNet按RGB处理（忽略alpha通道）
                return 3
            else:
                # 其他通道数（如2），统一按单通道处理
                return 1
        else:
            # 1D等异常通道数，按单通道处理
            return 1
    except Exception as e:
        raise ValueError(f"检测图片通道数失败：{e}")


def get_channel_desc(channel_count):
    """根据通道数返回描述文字（避免索引越界）"""
    if channel_count == 3:
        return "RGB三通道"
    else:
        return "单通道（含非标准通道数兼容）"


def extract_all_label_classes(json_dir):
    """扫描所有labelme JSON，提取所有标注类别并自动分配灰度值"""
    all_classes = set()
    json_files = [f for f in os.listdir(json_dir) if f.endswith(".json")]

    if not json_files:
        raise ValueError("JSON标签目录内无有效labelme JSON文件！")

    # 提取所有类别名称
    for json_file in json_files:
        json_path = join(json_dir, json_file)
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for shape in data["shapes"]:
                    class_name = shape["label"].strip()
                    if class_name:  # 跳过空标签
                        all_classes.add(class_name)
        except Exception as e:
            raise ValueError(f"读取JSON文件失败：{json_file} → {e}")

    # 排序并分配灰度值：background=0，其他类别按字母序分配1、2、3...
    sorted_classes = sorted(list(all_classes))
    label_mapping = {"background": 0}  # 背景固定为0
    for idx, class_name in enumerate(sorted_classes):
        label_mapping[class_name] = idx + 1  # label0=1, label1=2...

    return label_mapping


# -------------------------- 核心功能函数 --------------------------
def create_nnunet_directory_structure(base_path, task_id, task_name):
    """创建nnUNet v2标准数据集目录结构"""
    task_dir = join(base_path, f"Dataset{task_id:03d}_{task_name}")
    dirs = [join(task_dir, "imagesTr"), join(task_dir, "labelsTr"), join(task_dir, "imagesTs")]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    return task_dir


def split_and_rename_files(src_dir, tr_dir, ts_dir, split_ratio=0.0, suffix="_0000"):
    """按比例拆分文件并命名为nnUNet v2格式（保留通道数）"""
    is_consistent, ext = check_image_format_consistency(src_dir)
    if not is_consistent:
        raise ValueError(ext)

    valid_exts = [".bmp", ".png", ".tif", ".tiff"]
    file_list = [f for f in os.listdir(src_dir) if get_file_extension(f) in valid_exts]
    total_count = len(file_list)
    ts_count = int(total_count * split_ratio)
    tr_count = total_count - ts_count
    tr_files = file_list[:tr_count]
    ts_files = file_list[tr_count:]

    # 重命名并复制训练集（保留原通道数/格式，处理中文路径）
    renamed_tr = []
    for idx, file_name in enumerate(tr_files):
        case_name = f"case{idx:04d}{suffix}{ext}"
        src_path = join(src_dir, file_name)
        dst_path = join(tr_dir, case_name)
        # 复制文件（支持中文路径）
        try:
            shutil.copy2(src_path, dst_path)
            renamed_tr.append((file_name, case_name))
        except Exception as e:
            raise ValueError(f"复制图片失败：{file_name} → {e}")

    # 重命名并复制测试集
    renamed_ts = []
    for idx, file_name in enumerate(ts_files):
        case_idx = tr_count + idx
        case_name = f"case{case_idx:04d}{suffix}{ext}"
        src_path = join(src_dir, file_name)
        dst_path = join(ts_dir, case_name)
        try:
            shutil.copy2(src_path, dst_path)
            renamed_ts.append((file_name, case_name))
        except Exception as e:
            raise ValueError(f"复制图片失败：{file_name} → {e}")

    return renamed_tr, renamed_ts, ext


def generate_multi_class_mask_from_labelme_json(json_path, mask_save_path, label_mapping):
    """从labelme JSON生成多类别mask（自动映射灰度值）"""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 创建单通道空白mask（背景=0）
        img_height = data["imageHeight"]
        img_width = data["imageWidth"]
        mask = np.zeros((img_height, img_width), dtype=np.uint8)

        # 按类别填充对应灰度值
        for shape in data["shapes"]:
            class_name = shape["label"].strip()
            class_value = label_mapping[class_name]  # 自动映射的灰度值
            points = np.array(shape["points"], dtype=np.int32)
            cv2.fillPoly(mask, [points], color=class_value)

        # 保存mask（支持中文路径）
        try:
            _, ext = splitext(mask_save_path)
            retval, im_buf_arr = cv2.imencode(ext, mask)
            im_buf_arr.tofile(mask_save_path)
        except Exception as e:
            raise ValueError(f"保存mask失败：{e}")

        return True
    except Exception as e:
        print(f"生成mask失败：{e}")
        return False


def generate_nnunet_v2_dataset_json(task_dir, task_name, tr_cases, ts_cases, img_ext, label_mapping, channel_count):
    """生成nnUNet v2 dataset.json（自动适配通道数/多类别）"""
    # 自动设置channel_names（兼容非标准通道数）
    if channel_count == 3:
        channel_names = {"0": "R", "1": "G", "2": "B"}  # RGB
    else:
        channel_names = {"0": "Image"}  # 单通道（含兼容场景）

    dataset_json = {
        "channel_names": channel_names,
        "labels": label_mapping,  # 自动生成的多类别映射
        "numTraining": len(tr_cases),
        "file_ending": img_ext
    }

    # TIFF格式自动添加ReaderWriter
    if img_ext in [".tif", ".tiff"]:
        dataset_json["overwrite_image_reader_writer"] = "SimpleITKIO"

    # 保存dataset.json
    json_path = join(task_dir, "dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=4, ensure_ascii=False)
    return json_path


# -------------------------- 可视化界面类 --------------------------
class nnUNetV2DatasetCreator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("nnUNet v2数据集生成工具")
        self.geometry("800x600")
        self.resizable(False, False)

        # 仅保留核心变量
        self.raw_img_dir = tk.StringVar()
        self.json_label_dir = tk.StringVar()
        self.task_id = tk.StringVar(value="123")
        self.task_name = tk.StringVar(value="AutoDetect")
        self.nnUNet_raw_path = tk.StringVar()
        self.split_ratio = tk.StringVar(value="0.0")

        # 自动读取nnUNet_raw环境变量
        self._init_nnunet_path()
        # 创建简化界面
        self._create_widgets()

    def _init_nnunet_path(self):
        """初始化nnUNet_raw路径"""
        nnunet_raw = os.environ.get('nnUNet_raw')
        if nnunet_raw:
            self.nnUNet_raw_path.set(nnunet_raw)

    def _create_widgets(self):
        """创建极简界面（仅核心配置）"""
        # 1. 路径选择区域
        frame_path = ttk.LabelFrame(self, text="路径配置（支持中文路径）")
        frame_path.pack(fill="x", padx=20, pady=10)

        ttk.Label(frame_path, text="原始图片目录：").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        ttk.Entry(frame_path, textvariable=self.raw_img_dir, width=60).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(frame_path, text="选择", command=self._select_raw_img_dir).grid(row=0, column=2, padx=5, pady=5)

        ttk.Label(frame_path, text="JSON标签目录：").grid(row=1, column=0, padx=5, pady=5, sticky="w")
        ttk.Entry(frame_path, textvariable=self.json_label_dir, width=60).grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(frame_path, text="选择", command=self._select_json_label_dir).grid(row=1, column=2, padx=5, pady=5)

        ttk.Label(frame_path, text="nnUNet_raw目录：").grid(row=2, column=0, padx=5, pady=5, sticky="w")
        ttk.Entry(frame_path, textvariable=self.nnUNet_raw_path, width=60).grid(row=2, column=1, padx=5, pady=5)
        ttk.Button(frame_path, text="选择", command=self._select_nnunet_raw_dir).grid(row=2, column=2, padx=5, pady=5)

        # 2. 任务基础配置
        frame_task = ttk.LabelFrame(self, text="任务配置")
        frame_task.pack(fill="x", padx=20, pady=10)

        ttk.Label(frame_task, text="数据集ID：").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        ttk.Entry(frame_task, textvariable=self.task_id, width=15).grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(frame_task, text="数据集名称：").grid(row=0, column=2, padx=5, pady=5, sticky="w")
        ttk.Entry(frame_task, textvariable=self.task_name, width=15).grid(row=0, column=3, padx=5, pady=5)

        ttk.Label(frame_task, text="测试集比例：").grid(row=0, column=4, padx=5, pady=5, sticky="w")
        ttk.Entry(frame_task, textvariable=self.split_ratio, width=8).grid(row=0, column=5, padx=5, pady=5)
        ttk.Label(frame_task, text="（0=全部训练集）").grid(row=0, column=6, padx=5, pady=5, sticky="w")

        # 3. 日志显示区域
        frame_log = ttk.LabelFrame(self, text="处理日志（自动检测信息）")
        frame_log.pack(fill="both", expand=True, padx=20, pady=10)

        self.log_text = tk.Text(frame_log, height=15, width=90)
        self.log_text.pack(padx=5, pady=5)

        # 4. 执行按钮
        ttk.Button(self, text="开始生成nnUNet v2数据集", command=self._run_dataset_creation).pack(pady=10)

    def _select_raw_img_dir(self):
        """选择原始图片目录并自动检测通道数（处理中文路径）"""
        dir_path = filedialog.askdirectory(title="选择原始图片目录（支持中文）")
        if dir_path:
            self.raw_img_dir.set(dir_path)
            # 自动检测并日志输出（修复索引越界）
            try:
                channels = detect_image_channels(dir_path)
                channel_desc = get_channel_desc(channels)
                self._log(f"✅ 自动检测图片通道数：{channels}通道（{channel_desc}）")
            except Exception as e:
                self._log(f"⚠️  通道数检测提示：{e}")

    def _select_json_label_dir(self):
        """选择JSON标签目录"""
        dir_path = filedialog.askdirectory(title="选择labelme JSON标签目录（支持中文）")
        if dir_path:
            self.json_label_dir.set(dir_path)
            # 预扫描类别并日志输出
            try:
                label_mapping = extract_all_label_classes(dir_path)
                self._log(f"✅ 自动提取标注类别：{label_mapping}")
            except Exception as e:
                self._log(f"⚠️  类别扫描提示：{e}")

    def _select_nnunet_raw_dir(self):
        """选择nnUNet_raw目录"""
        dir_path = filedialog.askdirectory(title="选择nnUNet_raw目录（支持中文）")
        if dir_path:
            self.nnUNet_raw_path.set(dir_path)

    def _log(self, msg):
        """日志输出"""
        self.log_text.insert(tk.END, f"{msg}\n")
        self.log_text.see(tk.END)
        self.update()

    def _run_dataset_creation(self):
        """执行全自动数据集生成（最终修复版）"""
        # 1. 基础校验
        if not self.raw_img_dir.get():
            messagebox.showerror("错误", "请选择原始图片目录！")
            return
        if not self.json_label_dir.get():
            messagebox.showerror("错误", "请选择JSON标签目录！")
            return
        if not self.nnUNet_raw_path.get():
            messagebox.showerror("错误", "请选择nnUNet_raw目录！")
            return
        if not self.task_id.get().isdigit():
            messagebox.showerror("错误", "数据集ID必须是数字！")
            return

        # 校验测试集比例
        try:
            split_ratio = float(self.split_ratio.get())
            if not (0.0 <= split_ratio <= 1.0):
                messagebox.showerror("错误", "测试集比例必须在0~1之间！")
                return
        except ValueError:
            messagebox.showerror("错误", "测试集比例必须是数字（如0.2）！")
            return

        try:
            # 2. 解析基础配置
            task_id = int(self.task_id.get())
            task_name = self.task_name.get().strip()
            raw_img_dir = self.raw_img_dir.get()
            json_label_dir = self.json_label_dir.get()
            nnunet_raw = self.nnUNet_raw_path.get()

            self._log("=" * 60)
            self._log("开始全自动生成nnUNet v2数据集...")
            self._log(f"数据集ID：{task_id} | 名称：{task_name} | 测试集比例：{split_ratio}")

            # 3. 自动检测核心信息
            self._log("🔍 开始自动检测...")
            # 3.1 检测图片格式
            is_format_consistent, img_ext = check_image_format_consistency(raw_img_dir)
            if not is_format_consistent:
                raise ValueError(img_ext)
            self._log(f"✅ 图片格式检测：统一格式为 {img_ext}")

            # 3.2 检测图片通道数（修复索引越界）
            channel_count = detect_image_channels(raw_img_dir)
            channel_desc = get_channel_desc(channel_count)
            self._log(f"✅ 通道数检测：{channel_count}通道（{channel_desc}）")

            # 3.3 自动提取多类别映射
            label_mapping = extract_all_label_classes(json_label_dir)
            self._log(f"✅ 多类别映射自动生成：{label_mapping}")

            # 4. 创建目录结构
            self._log("📁 创建nnUNet v2目录结构...")
            task_dir = create_nnunet_directory_structure(nnunet_raw, task_id, task_name)
            self._log(f"✅ 数据集目录：{task_dir}")

            # 5. 拆分并重命名图片
            self._log("📸 拆分并重命名图片...")
            images_tr_dir = join(task_dir, "imagesTr")
            images_ts_dir = join(task_dir, "imagesTs")
            renamed_tr, renamed_ts, img_ext = split_and_rename_files(
                raw_img_dir, images_tr_dir, images_ts_dir, split_ratio=split_ratio
            )
            self._log(f"✅ 图片拆分完成：训练集{len(renamed_tr)}张，测试集{len(renamed_ts)}张")

            # 6. 生成多类别mask
            self._log("🎨 生成多类别mask...")
            labels_tr_dir = join(task_dir, "labelsTr")
            json_files = [f for f in os.listdir(json_label_dir) if f.endswith(".json")]
            tr_count = len(renamed_tr)
            json_tr_files = json_files[:tr_count]
            mask_success_count = 0

            for idx, json_file in enumerate(json_tr_files):
                mask_name = f"case{idx:04d}{img_ext}"
                json_path = join(json_label_dir, json_file)
                mask_path = join(labels_tr_dir, mask_name)

                if generate_multi_class_mask_from_labelme_json(json_path, mask_path, label_mapping):
                    mask_success_count += 1
                    self._log(f"✅ 生成mask：{json_file} → {mask_name}")
                else:
                    self._log(f"⚠️  生成mask失败：{json_file}")

            self._log(f"✅ mask生成完成：成功{mask_success_count}/{len(json_tr_files)}")

            # 7. 生成v2 dataset.json（自动适配）
            self._log("📝 生成nnUNet v2 dataset.json...")
            tr_cases = [case[1] for case in renamed_tr]
            ts_cases = [case[1] for case in renamed_ts]
            dataset_json_path = generate_nnunet_v2_dataset_json(
                task_dir, task_name, tr_cases, ts_cases, img_ext,
                label_mapping=label_mapping, channel_count=channel_count
            )
            self._log(f"✅ dataset.json保存：{dataset_json_path}")

            # 8. 完成
            self._log("=" * 60)
            self._log("🎉 全流程完成！生成的数据集可直接用于nnUNet v2训练")
            self._log(f"📌 最终路径：{task_dir}")
            self._log(f"📊 统计：{len(renamed_tr)}训练集 + {len(renamed_ts)}测试集 | {len(label_mapping) - 1}个分割类别")
            messagebox.showinfo("成功", "数据集生成完成！\n日志已显示详细信息")

        except Exception as e:
            self._log(f"❌ 处理失败：{str(e)}")
            messagebox.showerror("错误", f"处理失败：{str(e)}")


# -------------------------- 运行程序 --------------------------
if __name__ == "__main__":
    try:
        import cv2
    except ImportError:
        print("请先安装依赖：pip install opencv-python numpy")
        exit(1)

    app = nnUNetV2DatasetCreator()
    app.mainloop()