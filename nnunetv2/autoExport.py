import os
import json
import shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from os.path import join, basename, splitext, abspath, isfile, isdir
from pathlib import Path
from typing import Tuple, Union
import time  # 新增：时间戳相关

import numpy as np
import onnx
import onnxruntime
import torch

# ===================== 正确导入（对齐官方代码） =====================
from batchgenerators.utilities.file_and_folder_operations import load_json
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.utilities.file_path_utilities import get_output_folder


# ===================== 核心工具函数（自动读取/处理尺寸+时间戳） =====================
def get_dataset_and_plans_info(dataset_name_or_id: Union[int, str], config: str = "2d") -> tuple:
    """
    读取plans.json和dataset.json，返回关键信息+模型目录路径
    :return: (channel_num, class_num, total_class_num, raw_h, raw_w, model_dir)
    """
    dataset_name = maybe_convert_to_dataset_name(dataset_name_or_id)
    model_dir = get_output_folder(dataset_name, "nnUNetTrainer", "nnUNetPlans", config)

    if not isdir(model_dir):
        raise RuntimeError(f"找不到数据集 {dataset_name} 配置 {config} 的模型目录: {model_dir}")

    # 读取dataset.json（获取通道数、类别数）
    dataset_json_path = join(model_dir, "dataset.json")
    if not isfile(dataset_json_path):
        raise FileNotFoundError(f"dataset.json不存在: {dataset_json_path}")
    dataset_json = load_json(dataset_json_path)
    channel_num = len(dataset_json["channel_names"].keys())  # 输入通道数
    total_class_num = len(dataset_json["labels"].keys())  # 总类别数（含背景）
    class_num = total_class_num - 1  # 前景类别数

    # 读取plans.json（获取推理尺寸）
    plans_path = join(model_dir, "plans.json")
    if not isfile(plans_path):
        raise FileNotFoundError(f"plans.json不存在: {plans_path}")
    plans = load_json(plans_path)
    patch_size = plans['configurations'][config]['patch_size']

    # 提取h/w（兼容2D/3D）
    if len(patch_size) == 3:  # 3D (d, h, w)
        raw_h, raw_w = patch_size[1], patch_size[2]
    else:  # 2D (h, w)
        raw_h, raw_w = patch_size[0], patch_size[1]

    return channel_num, class_num, total_class_num, raw_h, raw_w, model_dir


def round_to_32_multiple(size: int) -> int:
    """将数值向上取整到最近的32的倍数"""
    if size % 32 == 0:
        return size
    return ((size // 32) + 1) * 32


def generate_input_shape(channel_num: int, raw_h: int, raw_w: int, batch_size: int = 1) -> tuple:
    """生成合规的[b,c,h,w]尺寸"""
    h_processed = round_to_32_multiple(raw_h)
    w_processed = round_to_32_multiple(raw_w)
    return (batch_size, channel_num, h_processed, w_processed)


def get_timestamp() -> str:
    """生成时间戳字符串（格式：YYYYMMDD_HHMMSS）"""
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


# ===================== 核心导出逻辑（时间戳命名+自动输出目录） =====================
def export_onnx_model(
        dataset_name_or_id: Union[int, str],
        output_dir: Path,
        configurations: Tuple[str] = ("2d", "3d_lowres", "3d_fullres", "3d_cascade_fullres"),
        trainer: str = "nnUNetTrainer",
        plans_identifier: str = "nnUNetPlans",
        folds: Tuple[Union[int, str], ...] = (0, 1, 2, 3, 4),
        strict: bool = True,
        save_checkpoints: Tuple[str, ...] = ("checkpoint_final.pth",),
        output_names: tuple[str, ...] = None,
        verbose: bool = False,
        log_callback=None,
        custom_input_shape: tuple = None,
        enable_dynamic_dim: bool = True
) -> None:
    def log(msg):
        if log_callback:
            log_callback(msg)
        else:
            print(msg)

    # 生成时间戳（避免文件覆盖）
    timestamp = get_timestamp()
    if not output_names:
        # 给输出文件名添加时间戳
        output_names = tuple([f"{checkpoint[:-4]}_{timestamp}.onnx" for checkpoint in save_checkpoints])

    dataset_name = maybe_convert_to_dataset_name(dataset_name_or_id)
    log(f"开始导出数据集 {dataset_name} 的ONNX模型...")
    log(f"📌 输入尺寸: {custom_input_shape} | 动态维度: {enable_dynamic_dim} | 时间戳: {timestamp}")

    for c in configurations:
        log(f"\n===== 处理配置: {c} =====")
        trainer_output_dir = get_output_folder(dataset_name, trainer, plans_identifier, c)

        if not isdir(trainer_output_dir):
            if strict:
                raise RuntimeError(f"{dataset_name} missing model for configuration {c}")
            else:
                log(f"跳过 {c} (模型文件夹不存在)")
                continue

        # 读取配置文件（仅用于日志和配置保存）
        dataset_json = load_json(join(trainer_output_dir, "dataset.json"))
        plans = load_json(join(trainer_output_dir, 'plans.json'))
        foreground_intensity_properties = plans['foreground_intensity_properties_per_channel']

        # 初始化预测器
        predictor = nnUNetPredictor()

        for checkpoint_name, output_name in zip(save_checkpoints, output_names):
            log(f"加载 checkpoint: {checkpoint_name}")
            predictor.initialize_from_trained_model_folder(
                model_training_output_dir=trainer_output_dir,
                use_folds=folds,
                checkpoint_name=checkpoint_name,
            )

            list_of_parameters = predictor.list_of_parameters
            network = predictor.network
            config = predictor.configuration_manager

            for fold, params in zip(folds, list_of_parameters):
                log(f"处理 Fold {fold}...")
                network.load_state_dict(params)
                network.eval()

                # 输出目录处理（基于用户指定的根目录）
                tempname='outputmodel_'+c
                curr_output_dir = Path(output_dir) / tempname / f"fold_{fold}"
                curr_output_dir.mkdir(parents=True, exist_ok=True)  # 不再删除原有目录，避免误删
                log(f"输出目录: {curr_output_dir}")

                # 使用用户输入的合规尺寸
                b, ch, h, w = custom_input_shape
                rand_input = torch.rand((b, ch, h, w))
                log(f"使用输入尺寸: (b={b}, c={ch}, h={h}, w={w})")

                # 动态维度配置（默认开启）
                dynamic_axes = None
                if enable_dynamic_dim:
                    dynamic_axes = {
                        "input": {0: "batch_size", 2: "height", 3: "width"},
                        "output": {0: "batch_size", 2: "height", 3: "width"}
                    }
                    log("✅ 开启动态维度：batch_size/height/width均可变")

                # 前向传播
                torch_output = network(rand_input)

                # 导出ONNX（带时间戳）
                onnx_path = curr_output_dir / output_name
                log(f"开始导出ONNX文件: {onnx_path}")
                torch.onnx.export(
                    network,
                    rand_input,
                    onnx_path,
                    export_params=True,
                    verbose=verbose,
                    input_names=["input"],
                    output_names=["output"],
                    dynamic_axes=dynamic_axes,
                    do_constant_folding=False,  # 减少浮点差异
                    opset_version=12,  # 固定opset版本
                    keep_initializers_as_inputs=True,
                )

                # 验证ONNX模型
                log("验证ONNX模型合法性...")
                onnx_model = onnx.load(onnx_path)
                onnx.checker.check_model(onnx_model)

                # ONNX Runtime验证
                log("ONNX Runtime前向验证...")
                ort_session = onnxruntime.InferenceSession(
                    str(onnx_path),
                    providers=["CPUExecutionProvider"]
                )
                ort_inputs = {ort_session.get_inputs()[0].name: rand_input.numpy()}
                ort_outs = ort_session.run(None, ort_inputs)

                # 精度校验
                try:
                    np.testing.assert_allclose(
                        torch_output.detach().cpu().numpy(),
                        ort_outs[0],
                        rtol=1e-03,
                        atol=1e-05,
                        verbose=True,
                    )
                    log("✅ Torch与ONNX输出精度一致")
                except AssertionError as e:
                    log(f"⚠️ WARN: Fold {fold} - Torch vs ONNX输出存在差异:\n{e}")
                    log("导出继续，请验证管线一致性！")

                # 保存配置文件（带时间戳）
                config_filename = f"config_{timestamp}.json"
                config_dict = {
                    "configuration": c,
                    "fold": fold,
                    "export_timestamp": timestamp,
                    "model_parameters": {
                        "input_shape": custom_input_shape,
                        "enable_dynamic_dim": enable_dynamic_dim,
                        "patch_size": config.patch_size,
                        "spacing": config.spacing,
                        "normalization_schemes": config.normalization_schemes,
                    },
                    "dataset_parameters": {
                        "dataset_name": dataset_name,
                        "num_channels": len(dataset_json["channel_names"].keys()),
                        "num_classes": len(dataset_json["labels"].keys()) - 1,
                        "total_classes_with_background": len(dataset_json["labels"].keys()),
                        "class_names": {v: k for k, v in dataset_json["labels"].items()},
                    },
                }
                config_path = curr_output_dir / config_filename
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(config_dict, f, indent=4)
                log(f"✅ 保存配置文件: {config_path}")

                log(f"✅ 成功导出: {onnx_path}")

    log("\n===== 导出流程完成 =====")


# ===================== UI界面类（刷新自动填充输出目录） =====================
class nnUNetONNXExporterUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("nnUNet ONNX 导出工具")
        self.geometry("900x800")
        self.resizable(False, False)

        # 初始化变量
        self.dataset_id_var = tk.StringVar(value="001")
        self.output_dir_var = tk.StringVar(value=os.getcwd())
        self.folds_var = tk.StringVar(value="0")
        self.config_var = tk.StringVar(value="2d")
        self.checkpoint_var = tk.StringVar(value="checkpoint_final.pth")
        self.custom_shape_var = tk.StringVar(value="1,1,512,512")
        self.enable_dynamic_dim_var = tk.BooleanVar(value=True)
        self.channel_num_var = tk.StringVar(value="")
        self.class_num_var = tk.StringVar(value="")
        self.total_class_num_var = tk.StringVar(value="")

        # 创建UI组件
        self._create_widgets()
        # 启动时自动加载默认尺寸（加异常处理）
        self._auto_load_default_info()

    def _create_widgets(self):
        """创建UI布局"""
        main_frame = ttk.Frame(self, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 1. 数据集ID输入
        ttk.Label(main_frame, text="1. 数据集ID/名称:").grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        ttk.Entry(main_frame, textvariable=self.dataset_id_var, width=30).grid(row=0, column=1, sticky=tk.W,
                                                                               pady=(0, 10))
        ttk.Button(
            main_frame, text="刷新数据集信息",
            command=self._auto_load_default_info
        ).grid(row=0, column=2, sticky=tk.W, padx=(10, 0))

        # 2. 数据集信息显示
        ttk.Label(main_frame, text="2. 数据集信息:").grid(row=1, column=0, sticky=tk.W, pady=(0, 10))
        info_frame = ttk.Frame(main_frame)
        info_frame.grid(row=1, column=1, sticky=tk.W, pady=(0, 10))
        ttk.Label(info_frame, text=f"输入通道数: ").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(info_frame, textvariable=self.channel_num_var, foreground="blue").grid(row=0, column=1, sticky=tk.W,
                                                                                         padx=(5, 20))
        ttk.Label(info_frame, text=f"前景类别数: ").grid(row=0, column=2, sticky=tk.W)
        ttk.Label(info_frame, textvariable=self.class_num_var, foreground="blue").grid(row=0, column=3, sticky=tk.W,
                                                                                       padx=(5, 20))
        ttk.Label(info_frame, text=f"总类别数（含背景）: ").grid(row=0, column=4, sticky=tk.W)
        ttk.Label(info_frame, textvariable=self.total_class_num_var, foreground="red").grid(row=0, column=5,
                                                                                            sticky=tk.W, padx=(5, 0))

        # 3. 输出目录选择（刷新后自动填充模型目录）
        ttk.Label(main_frame, text="3. 输出目录:").grid(row=2, column=0, sticky=tk.W, pady=(0, 10))
        ttk.Entry(main_frame, textvariable=self.output_dir_var, width=50).grid(row=2, column=1, sticky=tk.W,
                                                                               pady=(0, 10))
        ttk.Button(main_frame, text="浏览", command=self._select_output_dir).grid(row=2, column=2, sticky=tk.W,
                                                                                  padx=(10, 0))

        # 4. 模型配置选择
        ttk.Label(main_frame, text="4. 模型配置:").grid(row=3, column=0, sticky=tk.W, pady=(0, 10))
        config_combobox = ttk.Combobox(
            main_frame, textvariable=self.config_var,
            values=["2d", "3d_lowres", "3d_fullres", "3d_cascade_fullres"],
            width=27
        )
        config_combobox.grid(row=3, column=1, sticky=tk.W, pady=(0, 10))
        ttk.Label(main_frame, text="(选择要导出的模型配置)").grid(row=3, column=2, sticky=tk.W, padx=(10, 0))

        # 5. Fold选择
        ttk.Label(main_frame, text="5. 导出Fold:").grid(row=4, column=0, sticky=tk.W, pady=(0, 10))
        ttk.Entry(main_frame, textvariable=self.folds_var, width=30).grid(row=4, column=1, sticky=tk.W, pady=(0, 10))
        ttk.Label(main_frame, text="(逗号分隔，例: 0 或 0,1,2)").grid(row=4, column=2, sticky=tk.W, padx=(10, 0))

        # 6. Checkpoint名称
        ttk.Label(main_frame, text="6. Checkpoint:").grid(row=5, column=0, sticky=tk.W, pady=(0, 10))
        ttk.Entry(main_frame, textvariable=self.checkpoint_var, width=30).grid(row=5, column=1, sticky=tk.W,
                                                                               pady=(0, 10))
        ttk.Label(main_frame, text="(默认: checkpoint_final.pth)").grid(row=5, column=2, sticky=tk.W, padx=(10, 0))

        # 7. 输入尺寸（自动生成）
        ttk.Label(main_frame, text="7. 输入尺寸 [b,c,h,w]:").grid(row=6, column=0, sticky=tk.W, pady=(0, 10))
        ttk.Entry(main_frame, textvariable=self.custom_shape_var, width=30, foreground="green").grid(row=6, column=1,
                                                                                                     sticky=tk.W,
                                                                                                     pady=(0, 10))
        ttk.Label(main_frame, text="(h/w已自动处理为32倍数)").grid(row=6, column=2, sticky=tk.W, padx=(10, 0))

        # 8. 动态维度开关（默认勾选）
        ttk.Label(main_frame, text="8. 动态维度设置:").grid(row=7, column=0, sticky=tk.W, pady=(0, 10))
        ttk.Checkbutton(
            main_frame, text="开启动态维度 (batch/height/width可变) [默认开启]",
            variable=self.enable_dynamic_dim_var
        ).grid(row=7, column=1, sticky=tk.W, pady=(0, 10))

        # 9. 导出按钮
        export_btn = ttk.Button(main_frame, text="开始导出", command=self._start_export, style="Accent.TButton")
        export_btn.grid(row=8, column=0, columnspan=3, pady=(20, 20))

        # 10. 日志输出区域
        ttk.Label(main_frame, text="导出日志:").grid(row=9, column=0, sticky=tk.W)
        self.log_text = tk.Text(main_frame, width=100, height=25, wrap=tk.WORD, font=("Consolas", 9))
        self.log_text.grid(row=10, column=0, columnspan=3)
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.grid(row=10, column=3, sticky=tk.NS)
        self.log_text.config(yscrollcommand=scrollbar.set)

        # 样式调整
        self.style = ttk.Style()
        self.style.configure("Accent.TButton", font=("Arial", 10, "bold"))

    def _select_output_dir(self):
        """选择输出目录"""
        dir_path = filedialog.askdirectory(title="选择输出目录")
        if dir_path:
            self.output_dir_var.set(dir_path)

    def _log(self, msg):
        """日志输出到文本框"""
        self.log_text.insert(tk.END, f"{msg}\n")
        self.log_text.see(tk.END)
        self.update()

    def _auto_load_default_info(self):
        """刷新数据集信息，自动填充输出目录到模型文件夹"""
        try:
            # 清空日志（仅首次）
            if self.log_text.get(1.0, tk.END).strip() == "":
                self._log("===== 启动自动加载数据集配置 =====")

            # 获取用户输入的数据集ID和配置
            dataset_id = self.dataset_id_var.get().strip()
            config = self.config_var.get().strip()

            if not dataset_id:
                raise ValueError("请先输入数据集ID/名称")

            # 读取数据集和plans信息（包含模型目录）
            self._log(f"正在读取数据集 {dataset_id} 配置 {config} 的信息...")
            channel_num, class_num, total_class_num, raw_h, raw_w, model_dir = get_dataset_and_plans_info(dataset_id,
                                                                                                          config)

            # 显示通道数/类别数
            self.channel_num_var.set(str(channel_num))
            self.class_num_var.set(str(class_num))
            self.total_class_num_var.set(str(total_class_num))
            self._log(
                f"📊 数据集信息 - 输入通道数: {channel_num} | 前景类别数: {class_num} | 总类别数（含背景）: {total_class_num}")
            self._log(f"📏 原始推理尺寸 - h={raw_h}, w={raw_w}")
            self._log(f"📁 模型所在目录: {model_dir}")

            # 生成合规尺寸 [b=1, c=通道数, h=32倍数, w=32倍数]
            input_shape = generate_input_shape(channel_num, raw_h, raw_w, batch_size=1)
            input_shape_str = ",".join(map(str, input_shape))

            # 填充到UI输入框
            self.custom_shape_var.set(input_shape_str)
            self._log(f"✅ 生成合规输入尺寸: {input_shape_str} (b,c,h,w)")

            # 自动填充输出目录到模型文件夹（和pth同目录）
            self.output_dir_var.set(model_dir)
            self._log(f"✅ 自动设置输出目录为模型文件夹: {model_dir}")

            # 提示成功
            messagebox.showinfo("加载成功",
                                f"数据集信息加载完成：\n输入通道数: {channel_num}\n前景类别数: {class_num}\n总类别数（含背景）: {total_class_num}\n原始尺寸: h={raw_h}, w={raw_w}\n合规尺寸: {input_shape_str}\n输出目录: {model_dir}")
        except Exception as e:
            err_msg = f"加载数据集信息失败: {str(e)}\n请检查数据集ID/配置是否正确，或模型是否已训练"
            self._log(f"❌ {err_msg}")
            messagebox.showwarning("加载提示", err_msg)

    def _parse_custom_shape(self, shape_str):
        """解析自定义尺寸并验证h/w为32倍数"""
        try:
            shape = tuple(map(int, shape_str.strip().split(",")))
            if len(shape) != 4:
                raise ValueError("尺寸格式错误，需为4个数字（b,c,h,w）")

            b, c, h, w = shape
            # 验证h/w为32的倍数
            if h % 32 != 0 or w % 32 != 0:
                raise ValueError(f"h={h} 或 w={w} 不是32的倍数（nnUNet要求）")
            # 验证数值合法性
            if b <= 0 or c <= 0 or h <= 0 or w <= 0:
                raise ValueError("尺寸数值必须大于0")

            return shape
        except Exception as e:
            raise ValueError(f"解析/验证尺寸失败: {str(e)}")

    def _start_export(self):
        """开始导出"""
        try:
            # 清空日志
            self.log_text.delete(1.0, tk.END)
            self._log("===== 开始nnUNet ONNX导出（全自动+时间戳版） =====")

            # 解析输入参数
            dataset_id = self.dataset_id_var.get().strip()
            output_dir = Path(self.output_dir_var.get().strip())
            folds = tuple(map(int, self.folds_var.get().strip().split(",")))
            configs = (self.config_var.get().strip(),)
            checkpoint = self.checkpoint_var.get().strip()

            # 解析并验证自定义尺寸
            custom_shape_str = self.custom_shape_var.get().strip()
            custom_shape = self._parse_custom_shape(custom_shape_str)
            self._log(f"✅ 输入尺寸验证通过: {custom_shape} (b,c,h,w)")

            # 动态维度开关（默认开启）
            enable_dynamic_dim = self.enable_dynamic_dim_var.get()

            # 基础参数验证
            if not dataset_id:
                raise ValueError("数据集ID/名称不能为空")
            if not output_dir:
                raise ValueError("输出目录不能为空")

            # 执行导出（带时间戳命名）
            export_onnx_model(
                dataset_name_or_id=dataset_id,
                output_dir=output_dir,
                configurations=configs,
                folds=folds,
                save_checkpoints=(checkpoint,),
                log_callback=self._log,
                custom_input_shape=custom_shape,
                enable_dynamic_dim=enable_dynamic_dim
            )

            messagebox.showinfo("成功", "ONNX模型导出完成！文件已添加时间戳，不会被覆盖。")

        except Exception as e:
            err_msg = f"导出失败: {str(e)}"
            self._log(f"❌ {err_msg}")
            messagebox.showerror("错误", err_msg)


# ===================== 主函数 =====================
if __name__ == '__main__':
    # 检查依赖
    try:
        import nnunetv2
        import batchgenerators
    except ImportError as e:
        messagebox.showerror("依赖缺失", f"请安装必要依赖:\n{e}")
    else:
        app = nnUNetONNXExporterUI()
        app.mainloop()