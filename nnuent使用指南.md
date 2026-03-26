# nnUNet 使用指南

<a id="top"></a>
<details>
<summary><b>TODO LIST🤜:</b></summary>

- [✅]数据处理工具实现自动寻址
- [✅]导出工具自动识别 输入\输出tensor大小
- [✅]导出工具可针对3d数据进行导出
- [  ]环境安装增加docker配置指南
- [  ]增加对RES和MAMBA模型的适配
</details>

<details>
<summary><b>目录📑</b></summary>

- [1. 环境安装](#1-环境安装)  
- [2. 数据处理](#2-数据处理)
- [3. 数据规划和预处理](#3-数据规划和预处理)
- [4. 训练模型](#4-训练模型)
- [5. 模型导出](#5-模型导出)
- [6. 推理](#6-推理)
- [7. 评估](#7-评估)
- [8. 高级用法](#8-高级用法)
- [9. 参考资料](#9-参考资料)
- [10.报错解决方法](#10-问题报错)
</details>
<a id="安装指南"></a>

## 1. 环境安装
### 使用 Conda 创建环境

首先，确保你已经安装了 Conda（推荐使用 Miniconda 或 Anaconda）。

1. 创建一个新的 Conda 环境：
   ```
   conda create -n nnunet python=3.10
   ```

2. 激活环境：
   ```
   conda activate nnunet
   ```
3. 配置环境：
    ```
    官方源：
    pip install torch==2.3.0+cu118 torchvision==0.18.0+cu118 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118

    华为源：
     pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://repo.huaweicloud.com/repository/pypi/simple/  --extra-index-url https://repo.huaweicloud.com/pytorch/whl/cu118/

    ```

1. 将nnunetv2内嵌入conda环境：
   ```bash
   cd nnUNet
   pip install -e .
   ```
   <span style="color:red;">push:</span>如果有修改源码需要重新运行`pip install -e .`将修改后的代码嵌入到conda环境
2. 验证安装：
   ```
   nnUNetv2_plan_and_preprocess -h
   ```
<p align="right"><a href="#top">⬆ 返回顶部</a></p>



## 2. 数据处理
nnUNet data下已创建三个文件夹：
- `nnUNet_raw`：原始数据集存储位置
- `nnUNet_preprocessed`：预处理数据集存储位置
- `nnUNet_results`：训练结果和模型存储位置
### 数据分类工具（目前仅有2d）
因为nnuent的数据集需要以特定的形式命名(详细可见[dataset_format.md](./documentation/dataset_format.md))，这里通过编写一个tool直接进行处理\
\
运行[`nnunetv2\dataSet_Tool.py`](./nnunetv2/dataSet_Tool.py)\
![](./asset/datasetTool.png)
- `原始图片目录`：原始数据集图片存储位置\
 -- 仅支持`bmp，tif，tiff，png`格式；\
 -- JPG 为了缩小体积，会强制模糊高频细节（边缘、角落、小目标）故不使用此格式进行训练。

- `json标签目录`：原始数据集json存储位置\
  --标签label需要以"0"、“1”、"2"、…… 、“n”字母排序过去\
  --由于训练的时候背景像数值需要设置为0，故对应的mask像数值映射为(背景->0, 0->1 , 1->2 , .... , n->n+1)\
![label.img](./asset/label.png)

- `nnUNet_raw`：上面创建的data文件夹内nnUNet_raw文件夹
<p align="right"><a href="#top">⬆ 返回顶部</a></p>

## 3. 数据规划和预处理
### 规划实验用于生成训练需要的plans.josn文件
1.提取数据集指纹
```bash
nnUNetv2_extract_fingerprint -d DATASET_ID
```
2.运行实验规划：
```bash
nnUNetv2_plan_experiment -d DATASET_ID -c CONFIGURATION
```
其中：
- `DATASET_ID`：数据集 ID（例如 001）
- `CONFIGURATION`：配置（2d, 3d_fullres, 3d_lowres, 3d_cascade_fullres）

3.预处理数据：
```bash
nnUNetv2_preprocess -d DATASET_ID -c CONFIGURATION --verify_dataset_integrity
```
#### <span style="color:red;">push:</span> 
如果是第一次进行可以将上面3步直接进行整合，使用`nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity`
<p align="right"><a href="#top">⬆ 返回顶部</a></p>


## 4. 训练模型
### 训练命令
训练模型：
```bash
nnUNetv2_train DATASET_ID CONFIGURATION FOLD --npz
```
例如：
```bash
nnUNetv2_train 001 2d 0 --npz
```
#### 可添加参数：
| **参数位置 / 名称** | **作用** |
| :--- | :--- |
| dataset_name_or_id（第 1 个参数） | 指定要训练的「数据集标识」 |
| configuration（第 2 个参数） | 指定训练的「模型配置（如2d、3d_fullres、3d_lowres）」 |
| fold（第 3 个参数） | 指定 5 折交叉验证的「折数」,只能填 0-4 之间的整数,想完成 5 折训练需要分别跑fold=0/1/2/3/4 |
| -tr | 指定训练用的「核心训练器类」,默认nnUNetTrainer |
| -p  | 指定训练用的「计划文件标识」，默认nnUNetPlans |
| -device | 指定训练运行的「设备类型」，默认cuda |
| --npz |保存验证集的「softmax 概率图」为 npz 文件，默认False |
| --c | 「续训」：从最新的 checkpoint 继续训练，默认False |
| --val | 「仅验证」：不训练，只运行验证，默认False |
| --val_best | 用「精度最高的权重（checkpoint_best.pth）」做验证，默认False |
<p align="right"><a href="#top">⬆ 返回顶部</a></p>


## 5.模型导出(目前仅限标准的unet模型，未适配res和mamba)
![](./asset/06vuv-3u86g.gif)
### 模型准备
确保已完成 nnUNet 模型训练，目录结构如下：
```bash
nnUNet_results/
└── Dataset123_TaskName/
    └── nnUNetTrainer__nnUNetPlans__2d/
        ├── dataset.json          # 数据集配置
        ├── plans.json            # 网络结构配置
        └── fold_0/
            └── checkpoint_final.pth   # 模型权重
```
### 启动程序[autoExport.py](./nnunetv2/autoExport.py)
```bash
python autoExport.py
```
### 基本操作流程
```bash
1. 输入数据集ID
        ⬇
2. 点击"刷新数据集信息"
    --输出目录:更新为nnUNet_results/数据集ID/outputModel
    --输入尺寸:根据训练的plans.json和dayaset.json进行自动配置
        ⬇
3. 选择配置(默认2d)
        ⬇
4. 点击"开始导出"
```
<p align="right"><a href="#top">⬆ 返回顶部</a></p>


## 6. 推理

### 运行推理

在测试数据上运行推理：
```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_ID -c CONFIGURATION -f all --save_probabilities
```

其中：
- `INPUT_FOLDER`：测试图像文件夹
- `OUTPUT_FOLDER`：输出文件夹
- `-f all`：使用所有折的模型进行集成
- `--save_probabilities`：是否保存「类别概率图」（不是最终 mask，是每个像素属于各类别的概率值）
- `--verbose`：是否打印「详细日志」（比如预处理步骤、模型加载情况）
- `--continue_prediction`：是否「继续之前中断的预测」（不覆盖已生成的结果，只预测没完成的）
- `--disable_progress_bar`：是否禁用「进度条」

例如：
```bash
nnUNetv2_predict -i /path/to/test/images -o /path/to/predictions -d 001 -c 2d -f all --save_probabilities
```
<p align="right"><a href="#top">⬆ 返回顶部</a></p>

## 7. 评估

### 评估预测结果

使用 Dice 系数等指标评估：
```bash
nnUNetv2_evaluate_folder -ref /path/to/gt -pred /path/to/predictions -l 1 2 3
```

其中 `-l` 指定要评估的标签。
<p align="right"><a href="#top">⬆ 返回顶部</a></p>


## 8. 高级用法

### 使用预训练模型

下载和使用预训练模型：
```bash
nnUNetv2_find_best_configuration DATASET_ID -c CONFIGURATION
```
<p align="right"><a href="#top">⬆ 返回顶部</a></p>

## 9. 参考资料

- [nnUNet 官方文档](./documentation/)
- [nnUNet v2 GitHub](https://github.com/MIC-DKFZ/nnUNet)
<p align="right"><a href="#top">⬆ 返回顶部</a></p>

---

## 10. 报错解决方法
- > **🚨 训练错误：NumPy版本不兼容（2.x vs 1.x）**
   <details>
    <summary><b>完整报错</b></summary>

      A module that was compiled using NumPy 1.x cannot be run in
      NumPy 2.2.6 as it may crash. To support both 1.x and 2.x
      versions of NumPy, modules must be compiled with NumPy 2.0.
      Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.

      If you are a user of the module, the easiest solution will be to
      downgrade to 'numpy<2' or try to upgrade the affected module.
      We expect that some modules will need time to support NumPy 2.

      Traceback (most recent call last):  File "D:\Ananconda3\envs\nnunet\lib\runpy.py", line 196, in _run_module_as_main
         return _run_code(code, main_globals, None,
      File "D:\Ananconda3\envs\nnunet\lib\runpy.py", line 86, in _run_code
         exec(code, run_globals)
      File "D:\Ananconda3\envs\nnunet\Scripts\nnUNetv2_train.exe\__main__.py", line 2, in <module>
         from nnunetv2.run.run_training import run_training_entry
      File "F:\nnUnet_docker\nnUNet\nnunetv2\run\run_training.py", line 12, in <module>
         from nnunetv2.run.load_pretrained_weights import load_pretrained_weights
      File "F:\nnUnet_docker\nnUNet\nnunetv2\run\load_pretrained_weights.py", line 2, in <module>
         from torch._dynamo import OptimizedModule
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\__init__.py", line 64, in <module>
         torch.manual_seed = disable(torch.manual_seed)
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\decorators.py", line 50, in disable
         return DisableContext()(fn)
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\eval_frame.py", line 410, in __call__
         (filename is None or trace_rules.check(fn))
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\trace_rules.py", line 3378, in check
         return check_verbose(obj, is_inlined_call).skipped
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\trace_rules.py", line 3361, in check_verbose
         rule = torch._dynamo.trace_rules.lookup_inner(
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\trace_rules.py", line 3442, in lookup_inner
         rule = get_torch_obj_rule_map().get(obj, None)
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\trace_rules.py", line 2782, in get_torch_obj_rule_map
         obj = load_object(k)
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\trace_rules.py", line 2811, in load_object
         val = _load_obj_from_str(x[0])
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\_dynamo\trace_rules.py", line 2795, in _load_obj_from_str
         return getattr(importlib.import_module(module), obj_name)
      File "D:\Ananconda3\envs\nnunet\lib\importlib\__init__.py", line 126, in import_module
         return _bootstrap._gcd_import(name[level:], package, level)
      File "D:\Ananconda3\envs\nnunet\lib\site-packages\torch\nested\_internal\nested_tensor.py", line 417, in <module>
         values=torch.randn(3, 3, device="meta"),
      D:\Ananconda3\envs\nnunet\lib\site-packages\torch\nested\_internal\nested_tensor.py:417: UserWarning: Failed to initialize NumPy: _ARRAY_API not found (Triggered internally at ..\torch\csrc\utils\tensor_numpy.cpp:84.)
      values=torch.randn(3, 3, device="meta"),
   </details>
   <details>
    <summary><b>解决方法：</b></summary>
      降级numpy到 2.x version以下

         `pip install "numpy<2"`
   </details>