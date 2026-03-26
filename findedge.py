import cv2
import numpy as np
import os
from pathlib import Path
from datetime import datetime


class ImageJFindEdges:
    """精确模拟 ImageJ 的 Find Edges 功能"""

    def __init__(self):
        self.sobel_x = np.array([[-1, 0, 1],
                                 [-2, 0, 2],
                                 [-1, 0, 1]], dtype=np.float32)
        self.sobel_y = np.array([[-1, -2, -1],
                                 [0, 0, 0],
                                 [1, 2, 1]], dtype=np.float32)

    def find_edges(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("图像读取失败！")

        if len(image.shape) == 2:
            result = self._sobel_channel(image)
            return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

        b, g, r = cv2.split(image)
        b_edge = self._sobel_channel(b)
        g_edge = self._sobel_channel(g)
        r_edge = self._sobel_channel(r)

        return cv2.merge([b_edge, g_edge, r_edge])

    def _sobel_channel(self, channel: np.ndarray) -> np.ndarray:
        img_float = channel.astype(np.float32)
        gx = cv2.filter2D(img_float, -1, self.sobel_x, borderType=cv2.BORDER_REPLICATE)
        gy = cv2.filter2D(img_float, -1, self.sobel_y, borderType=cv2.BORDER_REPLICATE)
        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        result = np.clip(magnitude, 0, 255).astype(np.uint8)
        return result


class BatchProcessor:
    """批量图像处理工具"""

    SUPPORTED_FORMATS = ['.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff']

    def __init__(self, input_folder: str, output_folder: str):
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.detector = ImageJFindEdges()

        self.success_count = 0
        self.fail_count = 0
        self.fail_files = []

    def find_image_files(self) -> list:
        """查找所有支持的图像文件"""
        image_files = []
        for ext in self.SUPPORTED_FORMATS:
            image_files.extend(self.input_folder.glob(f'*{ext}'))
            image_files.extend(self.input_folder.glob(f'*{ext.upper()}'))
        return sorted(image_files)

    def cv2_imread_chinese_path(self, file_path: str) -> np.ndarray:
        """兼容中文路径的图像读取"""
        try:
            with open(file_path, 'rb') as f:
                file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
            return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"   ❌ 读取失败：{e}")
            return None

    def cv2_imwrite_chinese_path(self, file_path: str, image: np.ndarray) -> bool:
        """
        兼容中文路径的图像保存
        关键：使用绝对路径 + 编码为 bytes 再保存
        """
        try:
            # 确保是绝对路径
            file_path = os.path.abspath(file_path)

            # 根据扩展名选择编码格式
            ext = Path(file_path).suffix.lower()
            if ext in ['.bmp', '.png']:
                encode_param = []
            elif ext in ['.jpg', '.jpeg']:
                encode_param = [cv2.IMWRITE_JPEG_QUALITY, 100]
            elif ext in ['.tif', '.tiff']:
                encode_param = []
            else:
                encode_param = []

            # 编码为 bytes
            success, encoded = cv2.imencode(ext, image, encode_param)

            if not success:
                print(f"   ❌ 编码失败")
                return False

            # 写入文件
            with open(file_path, 'wb') as f:
                f.write(encoded)

            # 验证文件是否真正写入
            if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                return True
            else:
                print(f"   ❌ 文件写入验证失败")
                return False

        except Exception as e:
            print(f"   ❌ 保存失败：{e}")
            return False

    def process_single_image(self, input_path: Path, output_path: Path) -> bool:
        """处理单张图像"""
        try:
            # 读取
            img = self.cv2_imread_chinese_path(str(input_path))
            if img is None:
                return False

            # 处理
            result = self.detector.find_edges(img)

            # 保存（使用兼容中文路径的方法）
            success = self.cv2_imwrite_chinese_path(str(output_path), result)

            return success

        except Exception as e:
            print(f"   ❌ 处理失败：{e}")
            return False

    def process_all(self) -> dict:
        """批量处理所有图像"""
        print("\n" + "=" * 60)
        print("🚀 ImageJ Find Edges 批量处理")
        print("=" * 60)
        print(f"📁 输入文件夹：{self.input_folder}")
        print(f"📁 输出文件夹：{self.output_folder}")
        print("=" * 60 + "\n")

        # 验证输入文件夹
        if not self.input_folder.exists():
            print(f"❌ 输入文件夹不存在：{self.input_folder}")
            return {'success': 0, 'fail': 0, 'files': []}

        # 创建输出文件夹
        try:
            self.output_folder.mkdir(parents=True, exist_ok=True)
            print(f"✅ 输出文件夹已创建/确认：{self.output_folder}")
        except Exception as e:
            print(f"❌ 无法创建输出文件夹：{e}")
            return {'success': 0, 'fail': 0, 'files': []}

        # 查找图像文件
        image_files = self.find_image_files()
        total = len(image_files)

        if total == 0:
            print("⚠️  未找到支持的图像文件！")
            print(f"   支持的格式：{', '.join(self.SUPPORTED_FORMATS)}")
            print(f"\n📂 输入文件夹内容：")
            for item in self.input_folder.iterdir():
                print(f"   - {item.name}")
            return {'success': 0, 'fail': 0, 'files': []}

        print(f"📊 找到 {total} 张图像，开始处理...\n")

        # 处理每张图像
        for i, img_path in enumerate(image_files, 1):
            print(f"[{i}/{total}] 处理：{img_path.name}", end=" ")

            # 生成输出路径
            output_path = self.output_folder / img_path.name

            # 处理
            success = self.process_single_image(img_path, output_path)

            if success:
                self.success_count += 1
                # 验证文件是否存在
                if output_path.exists():
                    size = os.path.getsize(output_path)
                    print(f"✅ ({size} 字节)")
                else:
                    print(f"⚠️  (文件未找到)")
            else:
                self.fail_count += 1
                self.fail_files.append(img_path.name)
                print("❌")

        # 输出统计
        self._print_summary()

        return {
            'success': self.success_count,
            'fail': self.fail_count,
            'files': self.fail_files
        }

    def _print_summary(self):
        """打印处理摘要"""
        print("\n" + "=" * 60)
        print("📊 处理完成摘要")
        print("=" * 60)
        print(f"✅ 成功：{self.success_count} 张")
        print(f"❌ 失败：{self.fail_count} 张")

        if self.success_count + self.fail_count > 0:
            print(f"📈 成功率：{self.success_count / (self.success_count + self.fail_count) * 100:.1f}%")

        if self.fail_files:
            print(f"\n⚠️  失败文件列表：")
            for f in self.fail_files:
                print(f"   - {f}")

        print(f"\n📁 输出位置：{self.output_folder}")
        print(f"🔍 输出文件数：{len(list(self.output_folder.glob('*')))}")
        print("=" * 60)


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("\n" + "🎨" * 30)
    print("   ImageJ Find Edges 批量处理工具")
    print("🎨" * 30 + "\n")

    # ============ 在这里直接设置路径 ============
    INPUT_FOLDER = r'F:\ImageDataSet\Radiator\prep(1)'
    OUTPUT_FOLDER = r'F:\ImageDataSet\Radiator\images_findedge'
    # ===========================================

    print(f"📂 输入：{INPUT_FOLDER}")
    print(f"📂 输出：{OUTPUT_FOLDER}\n")

    # 开始处理
    processor = BatchProcessor(INPUT_FOLDER, OUTPUT_FOLDER)
    result = processor.process_all()

    # 打开输出文件夹
    if result['success'] > 0:
        try:
            os.startfile(OUTPUT_FOLDER)
            print("\n📁 已打开输出文件夹")
        except:
            print(f"\n📁 输出文件夹路径：{OUTPUT_FOLDER}")

    print("\n✨ 处理完成！\n")