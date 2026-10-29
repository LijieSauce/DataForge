"""
LabelMe OBB 转换工具 - LabelMeOBBConverter
将 LabelMe 旋转框标注（rotation）转换为 YOLO OBB 格式

功能：
1. 支持 LabelMe rotation 类型标注
2. 输出 YOLO OBB 格式：class x1 y1 x2 y2 x3 y3 x4 y4（归一化）
3. 支持单个文件处理和批量处理

作者：可爱的猫娘AI (๑•̀ㅂ•́)و✧
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Union, Dict, Tuple, List


class LabelMeOBBConverter:
    """
    LabelMe OBB 转换工具

    主要功能：
    - 读取 LabelMe JSON 标注（rotation 类型）
    - 转换为 YOLO OBB 格式（4个归一化角点坐标）
    - 支持单个文件处理和批量处理

    使用示例：
        class_mapping = {"目标": 0, "车辆": 1}

        converter = LabelMeOBBConverter(class_mapping=class_mapping)

        # 单个文件
        converter.copy_image_with_obb("anno.json", "image.jpg", "output/")

        # 批量处理
        converter.batch_copy_images_with_obb("source_dir/", "output/")
    """

    IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def __init__(self, class_mapping: Dict[str, int]):
        """
        参数:
            class_mapping: 类别名称到ID的映射，例如 {"目标": 0, "车辆": 1}
        """
        if not isinstance(class_mapping, dict):
            raise ValueError(f"class_mapping必须是字典类型，当前类型: {type(class_mapping)}")
        if not class_mapping:
            raise ValueError("class_mapping不能为空字典")

        self.class_mapping = class_mapping

        print(f"喵~ OBB转换工具初始化完成！ฅ^•ﻌ•^ฅ")
        print(f"  类别映射: {self.class_mapping}")

    # ==================== 私有辅助方法 ====================

    def _get_class_id(self, label: str) -> Optional[int]:
        """根据 label 获取类别ID，空 label 返回 None（负样本）"""
        if not label or label.strip() == "":
            return None
        if label not in self.class_mapping:
            raise ValueError(
                f"未知的类别名称: '{label}'\n"
                f"当前支持的类别: {list(self.class_mapping.keys())}\n"
                f"请检查标注文件中的label字段，或更新class_mapping字典"
            )
        return self.class_mapping[label]

    def _load_json_and_image(self, json_path: Union[str, Path],
                             image_path: Union[str, Path]) -> Tuple[dict, np.ndarray, int, int]:
        """加载 JSON 标注文件和对应图像，返回 (data, image, height, width)"""
        json_path = Path(json_path)
        image_path = Path(image_path)

        if not json_path.exists():
            raise FileNotFoundError(f"找不到JSON文件: {json_path}")
        if not image_path.exists():
            raise FileNotFoundError(f"找不到图像文件: {image_path}")

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            raise ValueError(f"读取JSON文件失败: {json_path}, 错误: {str(e)}")

        image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"读取图像文件失败: {image_path}")

        img_height, img_width = image.shape[:2]
        return data, image, img_height, img_width

    def _shape_to_yolo_obb(self, shape: dict, img_width: int,
                           img_height: int) -> Optional[str]:
        """
        将 LabelMe rotation shape 转换为 YOLO OBB 格式

        返回: "class_id x1 y1 x2 y2 x3 y3 x4 y4"（归一化），失败返回 None
        """
        shape_type = shape.get('shape_type', '')
        points = shape.get('points', [])
        label = shape.get('label', '')

        class_id = self._get_class_id(label)
        if class_id is None:
            return None

        if shape_type != 'rotation' or len(points) != 4:
            return None

        coords = []
        for x, y in points:
            xn = max(0.0, min(1.0, x / img_width))
            yn = max(0.0, min(1.0, y / img_height))
            coords.append(f"{xn:.6f}")
            coords.append(f"{yn:.6f}")

        return f"{class_id} {' '.join(coords)}"

    def _shape_to_yolo(self, shape: dict, img_width: int,
                       img_height: int) -> Optional[str]:
        """
        将 LabelMe rectangle 矩形框转换为普通 YOLO 格式。

        兼容两个对角点和四个矩形角点两种数据结构。本方法从全部点计算
        水平外接矩形，再将中心坐标、宽度和高度归一化到 0 至 1。

        返回:
            "class_id center_x center_y width height"；格式不匹配时返回 None。
        """
        shape_type = shape.get('shape_type', '')
        points = shape.get('points', [])
        label = shape.get('label', '')

        class_id = self._get_class_id(label)
        if class_id is None:
            return None

        if shape_type != 'rectangle' or len(points) not in {2, 4}:
            return None

        # 从全部角点取坐标极值，兼容两点顺序颠倒及四点矩形结构。
        x_coordinates = [point[0] for point in points]
        y_coordinates = [point[1] for point in points]
        left = max(0.0, min(float(img_width), min(x_coordinates)))
        right = max(0.0, min(float(img_width), max(x_coordinates)))
        top = max(0.0, min(float(img_height), min(y_coordinates)))
        bottom = max(0.0, min(float(img_height), max(y_coordinates)))

        center_x = ((left + right) / 2.0) / img_width
        center_y = ((top + bottom) / 2.0) / img_height
        width = (right - left) / img_width
        height = (bottom - top) / img_height

        return (
            f"{class_id} {center_x:.6f} {center_y:.6f} "
            f"{width:.6f} {height:.6f}"
        )

    @staticmethod
    def _normalize_output_format(output_format: str) -> str:
        """校验并统一输出格式参数，仅允许普通 YOLO 或旋转框 OBB。"""
        normalized_format = str(output_format).strip().upper()
        if normalized_format not in {'YOLO', 'OBB'}:
            raise ValueError(
                f"output_format 必须是 'YOLO' 或 'OBB'，当前值: {output_format!r}"
            )
        return normalized_format

    # ==================== 公共接口方法 ====================

    def copy_image_with_obb(self, json_path: Union[str, Path], image_path: Union[str, Path],
                            output_dir: Union[str, Path], output_format: str = 'OBB') -> dict:
        """
        单个文件处理：整图复制 + OBB标注转换

        参数:
            json_path: LabelMe JSON 标注文件路径
            image_path: 对应图像文件路径
            output_dir: 输出目录，自动创建 images/ 和 labels/ 子目录

        返回:
            result: {success, image_path, label_path, num_objects, skipped}
        """
        print(f"\n喵~ 开始处理单个文件：{Path(json_path).name} (•ω•)")

        normalized_format = self._normalize_output_format(output_format)
        data, image, img_height, img_width = self._load_json_and_image(json_path, image_path)

        output_path = Path(output_dir)
        output_images = output_path / 'images'
        output_labels = output_path / 'labels'
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        stem = Path(image_path).stem

        # 保存图像
        output_img_path = output_images / f"{stem}.jpg"
        success, encoded = cv2.imencode('.jpg', image)
        if not success:
            raise RuntimeError(f"图像编码失败: {output_img_path}")
        encoded.tofile(str(output_img_path))

        # 转换标注
        shapes = data.get('shapes', [])
        if not shapes:
            raise ValueError(f"JSON文件中没有标注对象: {json_path}")

        output_label_path = output_labels / f"{stem}.txt"
        num_objects = 0
        skipped = 0

        with open(output_label_path, 'w', encoding='utf-8') as f:
            for shape in shapes:
                # 一次转换仅生成 output_format 指定的一种标签格式。
                if normalized_format == 'YOLO':
                    label_line = self._shape_to_yolo(shape, img_width, img_height)
                else:
                    label_line = self._shape_to_yolo_obb(shape, img_width, img_height)

                if label_line:
                    f.write(label_line + '\n')
                    num_objects += 1
                else:
                    skipped += 1

        result = {
            'success': True,
            'image_path': str(output_img_path),
            'label_path': str(output_label_path),
            'num_objects': num_objects,
            'skipped': skipped
        }

        print(f"✓ 完成！标注: {num_objects}个目标", end="")
        if skipped > 0:
            print(f", 跳过: {skipped}个未转换标注", end="")
        print(" ฅ^•ﻌ•^ฅ")

        return result

    def batch_copy_images_with_obb(self, source_dir: Union[str, Path],
                                   output_dir: Union[str, Path],
                                   output_format: str = 'OBB') -> dict:
        """
        批量处理：整图复制 + OBB标注转换

        参数:
            source_dir: 源目录，包含 JSON 标注文件和对应图像
            output_dir: 输出目录，自动创建 images/ 和 labels/ 子目录

        返回:
            result: {total, success, failed, total_objects, total_skipped, failed_files}
        """
        normalized_format = self._normalize_output_format(output_format)
        source_path = Path(source_dir)

        if not source_path.exists():
            raise FileNotFoundError(f"源目录不存在: {source_dir}")

        json_files = sorted(source_path.glob('*.json'))
        if not json_files:
            raise ValueError(f"源目录中没有找到JSON文件: {source_dir}")

        print(
            f"\n喵~ 开始批量{normalized_format}转换！"
            f"找到 {len(json_files)} 个JSON文件 (๑•̀ㅂ•́)و✧"
        )

        total = len(json_files)
        success_count = 0
        failed_count = 0
        total_objects = 0
        total_skipped = 0
        failed_files: List[dict] = []

        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                image_path = source_path / data['imagePath']
                result = self.copy_image_with_obb(
                    json_file,
                    image_path,
                    output_dir,
                    output_format=normalized_format
                )

                success_count += 1
                total_objects += result['num_objects']
                total_skipped += result['skipped']

            except Exception as e:
                failed_count += 1
                failed_files.append({'file': json_file.name, 'error': str(e)})
                print(f"✗ 处理失败: {json_file.name}, 错误: {str(e)} (╥﹏╥)")

        result = {
            'total': total,
            'success': success_count,
            'failed': failed_count,
            'total_objects': total_objects,
            'total_skipped': total_skipped,
            'failed_files': failed_files
        }

        print(f"\n喵呜~ 批量处理完成！✧(≖ ◡ ≖✿)")
        print(f"  总计: {total} | 成功: {success_count} | 失败: {failed_count}")
        print(f"  总目标数: {total_objects} | 跳过标注: {total_skipped}")
        print(f"  输出目录: {output_dir}")

        return result


# ==================== 使用示例 ====================

if __name__ == '__main__':
    class_mapping = {"目标": 0}

    converter = LabelMeOBBConverter(class_mapping=class_mapping)

    try:
        result = converter.batch_copy_images_with_obb(
            source_dir=r"E:\DataForge\输出\标定1",
            output_dir=r"E:\DataForge\输出\按钮_HBB",
            output_format="YOLO"
        )
        print(f"\n批量转换结果: {result}")
    except Exception as e:
        print(f"批量转换出错: {e}")
