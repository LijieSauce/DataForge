"""
Roboflow YOLOv11 导出格式转换器 - RoboflowToYOLO
将 Roboflow 平台导出的 YOLOv11 格式数据集转换为项目统一的 YOLO 格式

功能：
1. 识别 Roboflow 导出特征：根目录 data.yaml + train/valid/test 下各含 images/labels
2. 类别 ID 重映射：原类别ID -> 类别名 -> 新类别ID（keep_labels 顺序决定新ID）
3. split 映射遵循家族现状行为：train->train、valid/val->val、test->val
4. 磁盘上不存在的 split 不报错，输出中保留对应的空目录
5. 标注坐标数值原样保留，只重映射类别ID，不干涉任何标注内容
6. 无标注/无保留标注的图片不跳过：作为训练负样本保留（图片照常复制，标注写空 txt，
   与"标注丢失"明确区分开）

作者：可爱的猫娘AI (๑•̀ㅂ•́)و✧
"""

import shutil
from pathlib import Path
from typing import List

import yaml

from src.serve.formatConversion.BaseToYOLO import BaseToYOLO


# 支持的图片扩展名（与清洗器 data_cleaner 的口味保持一致）
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


class RoboflowToYOLO(BaseToYOLO):
    """Roboflow YOLOv11 导出格式转换器

    与 CocoToYOLO/VocToYOLO/YoloToYOLO 的关系：
    - 继承 BaseToYOLO 的目录结构创建、图片复制、yaml 更新骨架
    - 针对两个 Roboflow 源格式的客观差异做子类重写（不动基类一行代码）：
      1. Roboflow 的 yaml 文件名叫 data.yaml（基类认的是 dataset.yaml）
      2. Roboflow 导出可能只有 train 没有 valid（基类强制要求两者都存在）

    使用示例：
        # keep_labels 传 data.yaml 里全部类别名（原样保留，不合并不删减）
        converter = RoboflowToYOLO(
            input_path="数据集/纸团/plastic bag.v1i.yolov11",
            output_path="输出/纸团_plastic_bag",
            keep_labels=['HDPE Plastic', 'LDPE', ...],
        )
        converter.convert()
    """

    def __init__(self, input_path: str, output_path: str, keep_labels: List[str]):
        """构造参数与家族完全统一，直接走基类初始化。"""
        super().__init__(input_path, output_path, keep_labels)

    # ==================== 子类重写：输入校验 ====================

    def _validate_input(self):
        """验证 Roboflow 导出的输入数据集。

        与基类 _validate_input 的差异（Roboflow 源格式的客观差异）：
        - yaml 文件名认 data.yaml 而不是 dataset.yaml
        - 只强制要求 train 目录存在，valid 缺失时允许继续
          （输出结构由 _create_output_structure 无条件建 train/val 空目录兜底）
        """
        if not self.input_path.exists():
            raise FileNotFoundError(f"输入路径不存在: {self.input_path}")

        yaml_path = self.input_path / "data.yaml"
        if not yaml_path.exists():
            raise FileNotFoundError(f"缺少 Roboflow 的 data.yaml 文件: {yaml_path}")

        # 只要求 train 存在；valid/test 缺失不阻断（输出会留空目录）
        train_path = self._find_split_path("train")
        if not train_path:
            raise FileNotFoundError("找不到train目录")

    # ==================== 转换主流程 ====================

    def convert(self):
        """执行 Roboflow YOLOv11 到统一 YOLO 格式的转换。"""
        # 1. 建输出结构（train/val 的 images+labels，缺失的 split 自动为空目录）
        self._create_output_structure()

        # 2. 读 Roboflow 的 data.yaml，构建 原类别ID -> 类别名 映射
        old_names = self._read_roboflow_names()

        # 3. 按家族现状行为转换：train->train、val(兼容valid)->val
        for split in ["train", "val"]:
            self._convert_split(split, old_names)

        # 4. 家族现状行为：test 的内容汇入输出的 val
        test_path = self._find_split_path("test")
        if test_path:
            self._convert_split("test", old_names, output_split="val")

        # 5. 生成输出 dataset.yaml（供清洗器读取类别名做中文显示）
        self._update_dataset_yaml()

        print(f"转换完成！输出路径: {self.output_path}")

    def _read_roboflow_names(self) -> dict:
        """读取 data.yaml 的 names 字段，返回 原类别ID -> 类别名 映射。

        兼容两种写法（与 YoloToYOLO 的兼容逻辑一致）：
        - names 为列表：下标即类别ID
        - names 为字典：key 即类别ID
        """
        yaml_path = self.input_path / "data.yaml"
        with open(yaml_path, 'r', encoding='utf-8') as f:
            input_yaml = yaml.safe_load(f)

        names = input_yaml.get('names')
        if names is None:
            raise ValueError("data.yaml中缺少names字段")

        if isinstance(names, list):
            return {idx: name for idx, name in enumerate(names)}
        if isinstance(names, dict):
            return names
        raise ValueError(f"data.yaml的names字段类型不支持: {type(names)}")

    def _convert_split(self, split: str, old_names: dict, output_split: str = None):
        """转换单个数据集划分。

        Args:
            split: 输入划分名（train/val/test，val 会自动兼容 valid 目录名）
            old_names: 原类别ID -> 类别名 映射
            output_split: 输出划分名（默认与 split 相同）
        """
        if output_split is None:
            output_split = split

        split_path = self._find_split_path(split)
        if not split_path:
            return

        # Roboflow yolov11 导出结构：split/images 放图片，split/labels 放同名 txt
        images_dir = split_path / "images"
        labels_dir = split_path / "labels"
        if not images_dir.exists():
            print(f"【警告】找不到{split}的images目录，跳过该划分")
            return

        # 遍历图片（文件名保持原样，含 Roboflow 哈希后缀）
        for img_path in sorted(images_dir.iterdir()):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            # 读取原标注（Roboflow 本身已是 YOLO 5 列 HBB 格式，无需解析坐标）
            # 无标注文件 / 标注被 keep_labels 全部过滤的图片不跳过：
            # 作为训练负样本保留（图片照常复制，标注写入空 txt，与"标注丢失"明确区分开）
            label_path = labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                yolo_lines = self._remap_label_lines(label_path, old_names)
            else:
                yolo_lines = []

            # 复制图片（copy2 保留元数据，与家族一致）
            dst_img = self.output_path / "images" / output_split / img_path.name
            shutil.copy2(img_path, dst_img)

            # 写入重映射类别ID后的标注（yolo_lines 为空时写出空 txt 文件 -> 负样本）
            dst_label = self.output_path / "labels" / output_split / (img_path.stem + ".txt")
            with open(dst_label, 'w', encoding='utf-8') as f:
                f.writelines(yolo_lines)

    def _remap_label_lines(self, label_path: Path, old_names: dict) -> List[str]:
        """把一份原标注 txt 的每行做类别ID重映射，返回新 txt 的行列表。

        坐标数值原样保留，仅按家族输出风格格式化为 6 位小数。
        异常行的处理：打印警告并跳过该行，不中断整体转换。
        """
        lines_out = []
        with open(label_path, 'r', encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 5:
                    print(f"【警告】{label_path.name} 存在非5列的行，已跳过: {line}")
                    continue

                try:
                    old_cls_id = int(parts[0])
                    xc, yc, bw, bh = (float(v) for v in parts[1:])
                except ValueError:
                    print(f"【警告】{label_path.name} 存在无法解析的行，已跳过: {line}")
                    continue

                # 类别ID超出 names 范围时丢弃该行
                if old_cls_id not in old_names:
                    print(f"【警告】{label_path.name} 类别ID {old_cls_id} 不在names中，已跳过")
                    continue

                # 类别名不在 keep_labels 里 -> 该框不保留（丢弃）
                old_name = old_names[old_cls_id]
                if old_name not in self.label_map:
                    continue

                new_cls_id = self.label_map[old_name]
                lines_out.append(
                    f"{new_cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"
                )
        return lines_out

    # ==================== 子类重写：yaml 更新 ====================

    def _update_dataset_yaml(self):
        """生成输出的 dataset.yaml。

        与基类 _update_dataset_yaml 的唯一差异：
        读取来源是 Roboflow 的 data.yaml（而不是 dataset.yaml）。
        其余行为（nc/names/train/val 字段更新、删除 test 字段）与基类完全一致。
        """
        yaml_path = self.output_path / "dataset.yaml"

        input_yaml_path = self.input_path / "data.yaml"
        with open(input_yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        # 更新类别信息
        data['nc'] = len(self.keep_labels)
        data['names'] = self.keep_labels

        # 更新路径
        data['train'] = 'images/train'
        data['val'] = 'images/val'

        # 移除test路径（如果有）
        if 'test' in data:
            del data['test']

        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False)




if __name__ == "__main__":
    # 测试用例：Roboflow YOLOv11 导出格式转换
    converter = RoboflowToYOLO(
        input_path=r"E:\item\DataForge\数据集\围网V1\fence detection 2.v7i.yolov11",
        output_path=r"E:\item\DataForge\输出\围网_暂存",
        keep_labels=['bend', 'damage', 'hole'],
    )
    converter.convert()