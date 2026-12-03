"""
LabelMe 格式转换器 - LabelMeToYOLO
将 LabelMe（及 X-AnyLabeling 等 LabelMe 变体工具）导出的数据集转换为项目统一的 YOLO 格式

背景与动机：
1. 家族现有的 CocoToYOLO/VocToYOLO/RoboflowToYOLO/YoloToYOLO 都无法直接吃下
   "每张图片配一个独立 LabelMe json、全部平铺在一个目录、无 train/val 划分"
   的数据集（例如：数据集/裂缝_手，文件名虽带 .rf. 字样，但 json 内容实为 LabelMe 格式）
2. 本转换器补上这块拼图：平铺 LabelMe -> 家族统一 YOLO 输出结构

功能与约定：
1. 输入：一个平铺目录，内含图片（jpg/jpeg/png）与同名 .json 标注（LabelMe 结构：
   version/shapes/imagePath/imageWidth/imageHeight ...）
2. 只转换有 json 标注的图片：没有 json 的图片直接跳过，不作为训练负样本带入输出
   （未标注图片是否该当负样本由调用方自行决定，本转换器不替人做主）
   - json 存在但 shapes 为空（打开过标注工具却没画框）同样跳过，性质同上
3. 划分：匹配成功的图片随机打乱后按 val_ratio 划分为 train/val，
   val_ratio 由构造参数传入（默认 0.3 即三七分），绝不写死
4. 形状：仅支持 rectangle 矩形框，同时兼容 2 点（对角线两点）与
   4 点（四角）两种写法，统一取外接矩形再转 YOLO 归一化中心点格式
5. 类别：沿用家族 keep_labels 机制——标签名不在 keep_labels 中的框丢弃；
   若一张图的框被 keep_labels 全部过滤，图片仍保留并写入空 txt（负样本，
   与"没有 json 的标注丢失图片"明确区分开，与 RoboflowToYOLO 行为一致）
6. 输出：images/train、images/val、labels/train、labels/val + dataset.yaml，
   与家族其他转换器的输出结构完全一致，可直接交给清洗器/训练流程使用

作者：可爱的猫娘AI (๑•̀ㅂ•́)و✧
"""

import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from src.serve.formatConversion.BaseToYOLO import BaseToYOLO


# 支持的图片扩展名（与清洗器 data_cleaner、RoboflowToYOLO 的口味保持一致）
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


class LabelMeToYOLO(BaseToYOLO):
    """LabelMe 平铺格式转项目统一 YOLO 格式的转换器

    与家族其他转换器的关系：
    - 继承 BaseToYOLO 的目录结构创建、图片复制、归一化坐标计算、yaml 写出骨架
    - 针对 LabelMe 平铺数据集的客观差异做子类重写（不动基类一行代码）：
      1. 输入没有 dataset.yaml，也没有 train/val 目录（基类校验不适用，需重写）
      2. 输入是"一图一 json"的 LabelMe 结构，不是 COCO/VOC/YOLO txt
      3. 划分不来自输入数据集本身，而是转换时按 val_ratio 随机划分
    """

    def __init__(self, input_path: str, output_path: str, keep_labels: List[str],
                 val_ratio: float = 0.3, seed: int = None):
        """构造参数与家族保持统一，额外增加划分相关参数。

        Args:
            input_path: 输入数据集路径（平铺的 LabelMe json + 图片）
            output_path: 输出数据集路径
            keep_labels: 要保留的标签列表（大小写敏感），由调用方传入，不写死
            val_ratio: 验证集比例，默认 0.3 即三七分（train:val = 7:3），
                       作为参数传入，调用方可随意调整，不在代码里写死
            seed: 随机划分的种子；传入固定值可让划分结果可复现，None 则完全随机
        """
        # 参数合法性先行校验（放在 super().__init__ 之前，
        # 因为基类初始化会立刻触发 _validate_input，避免带着坏参数走完校验）
        if not (0.0 <= val_ratio < 1.0):
            raise ValueError(f"val_ratio 必须在 [0.0, 1.0) 区间内，当前为: {val_ratio}")

        # 保存划分参数，供 convert 阶段使用
        self.val_ratio = val_ratio
        self.seed = seed

        # 走基类统一初始化：路径转换、label_map 构建、_validate_input
        super().__init__(input_path, output_path, keep_labels)

    # ==================== 子类重写：输入校验 ====================

    def _validate_input(self):
        """验证 LabelMe 平铺数据集的输入。

        与基类 _validate_input 的差异（LabelMe 平铺格式的客观差异）：
        - 不要求 dataset.yaml（输入是标注工具直接导出的目录，没有 yaml）
        - 不要求 train/val 目录（划分由本转换器按 val_ratio 随机生成）
        - 只要求：输入路径存在、是目录、且能找到至少一个 .json 标注文件
        """
        if not self.input_path.exists():
            raise FileNotFoundError(f"输入路径不存在: {self.input_path}")
        if not self.input_path.is_dir():
            raise NotADirectoryError(f"输入路径不是目录: {self.input_path}")

        # 只要能找到 json 就认可输入；图片缺失放到逐图匹配阶段再警告
        json_files = list(self.input_path.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"输入目录下找不到任何 .json 标注文件: {self.input_path}")

    # ==================== 转换主流程 ====================

    def convert(self):
        """执行 LabelMe 平铺格式到统一 YOLO 格式的转换。"""
        # 1. 建输出结构（train/val 的 images+labels，与家族输出完全一致）
        self._create_output_structure()

        # 2. 扫描输入目录，把 json 与图片配对（无 json 的图片不参与，直接跳过）
        pairs = self._collect_pairs()

        # 3. 随机打乱后按 val_ratio 划分 train/val（seed 可复现）
        split_pairs = self._split_pairs(pairs)

        # 4. 逐划分、逐图转换：解析 LabelMe -> YOLO 行，复制图片，写标注 txt
        for split in ["train", "val"]:
            self._convert_split(split, split_pairs[split])

        # 5. 生成输出 dataset.yaml（输入没有 yaml，直接新建而非改写）
        self._update_dataset_yaml()

        # 6. 汇总报告：让调用方一眼看清跳过了什么、转出了什么
        n_total_json = len(list(self.input_path.glob("*.json")))
        n_train = len(split_pairs["train"])
        n_val = len(split_pairs["val"])
        print(f"转换完成！输出路径: {self.output_path}")
        print(f"  输入 json 总数: {n_total_json}，参与转换: {len(pairs)}"
              f"（train: {n_train} / val: {n_val}）")
        print(f"  未参与转换 = 无对应图片 / json 解析失败 / 空标注（详见上方警告）")

    # ==================== 内部步骤：json 与图片配对 ====================

    def _collect_pairs(self) -> List[Tuple[Path, Path]]:
        """扫描输入目录，把每个有内容的 LabelMe json 和对应图片配成对。

        返回:
            [(json_path, img_path), ...] 列表，只包含"json 有标注 且 找得到图片"的对

        跳过规则（均打印警告/说明，不中断整体转换）：
        - json 解析失败 -> 跳过
        - json 的 shapes 为空 -> 跳过（打开过标注工具却没画框，性质同未标注）
        - 按 imagePath / 同名都找不到图片文件 -> 跳过
        """
        # 先给图片建索引：文件名全名 -> 路径，以及 stem -> 路径（用于兜底匹配）
        img_by_name: Dict[str, Path] = {}
        img_by_stem: Dict[str, Path] = {}
        for p in sorted(self.input_path.iterdir()):
            # 只认目录下的普通文件，且扩展名在白名单里
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img_by_name[p.name] = p
            # stem 重复时以后者为准（正常数据集不会出现同名不同扩展名并存的极端情况）
            img_by_stem[p.stem] = p

        pairs: List[Tuple[Path, Path]] = []

        # 遍历所有 json（只看输入目录顶层，与平铺结构对应）
        for json_path in sorted(self.input_path.glob("*.json")):
            # json 结构损坏时跳过该文件，不让单个坏文件拖垮整个转换
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                print(f"【警告】{json_path.name} 解析失败，已跳过: {e}")
                continue

            # 空标注（shapes 为空）与"没标"性质相同，按约定跳过
            shapes = data.get('shapes') or []
            if not shapes:
                print(f"【跳过】{json_path.name} 的 shapes 为空（无任何框），已跳过")
                continue

            # 优先用 LabelMe 的 imagePath 字段定位图片（可能带相对子路径，取文件名部分）
            image_path_str = data.get('imagePath') or ''
            img_path = img_by_name.get(Path(image_path_str).name)

            # imagePath 对不上时退回"同名不同扩展名"匹配（json 与图片同 stem）
            if img_path is None:
                img_path = img_by_stem.get(json_path.stem)

            # 两条路都找不到图片就只能放弃这一条（图片缺失无法转换）
            if img_path is None:
                print(f"【警告】{json_path.name} 找不到对应图片"
                      f"（imagePath: {image_path_str or '无'}），已跳过")
                continue

            pairs.append((json_path, img_path))

        return pairs

    # ==================== 内部步骤：随机划分 ====================

    def _split_pairs(self, pairs: List[Tuple[Path, Path]]) -> Dict[str, List[Tuple[Path, Path]]]:
        """把配对列表随机打乱后按 val_ratio 划分成 train/val 两份。

        Args:
            pairs: _collect_pairs 的返回结果

        Returns:
            {"train": [...], "val": [...]} 两个划分的配对列表

        说明：
        - 使用独立的 random.Random(self.seed) 实例，不去污染全局随机状态
        - n_val 用 round 计算；样本极少时（如总数为 1~2 张）round 后可能为 0，
          此时全部落入 train，属预期行为，不做强行拆分
        """
        # 种子固定时划分可复现；种子为 None 时等价于每次随机
        rng = random.Random(self.seed)
        shuffled = list(pairs)
        rng.shuffle(shuffled)

        # 四舍五入得到验证集数量（val_ratio 已在构造时校验过合法性）
        n_val = int(round(len(shuffled) * self.val_ratio))

        return {
            "train": shuffled[n_val:],
            "val": shuffled[:n_val],
        }

    # ==================== 内部步骤：单个划分转换 ====================

    def _convert_split(self, split: str, split_pairs: List[Tuple[Path, Path]]):
        """转换一个划分：解析标注、复制图片、写出 txt。

        Args:
            split: 输出划分名（train/val）
            split_pairs: 该划分的 [(json_path, img_path), ...] 列表
        """
        for json_path, img_path in split_pairs:
            # 解析该 json 的全部有效框，转成 YOLO 格式行
            # （框被 keep_labels 全部过滤时返回空列表 -> 写空 txt 作负样本，
            #   与"没有 json 的标注丢失"明确区分开，与家族行为一致）
            yolo_lines = self._parse_shapes_to_yolo_lines(json_path)

            # 复制图片（copy2 保留元数据，与家族一致；文件名保持原样）
            dst_img = self.output_path / "images" / split / img_path.name
            shutil.copy2(img_path, dst_img)

            # 写入标注 txt（yolo_lines 为空时写出空 txt 文件 -> 负样本）
            dst_label = self.output_path / "labels" / split / (img_path.stem + ".txt")
            with open(dst_label, 'w', encoding='utf-8') as f:
                f.writelines(yolo_lines)

    # ==================== 内部步骤：LabelMe shapes 解析 ====================

    def _parse_shapes_to_yolo_lines(self, json_path: Path) -> List[str]:
        """把一份 LabelMe json 的 shapes 解析成 YOLO 标注行列表。

        处理规则：
        - 仅支持 shape_type == 'rectangle'，其他类型打印警告并跳过该框
        - 2 点写法：视为对角线两点 (x1,y1)/(x2,y2)
          4 点写法：视为四角点，统一取 min/max 得到外接矩形
          （两种写法都归约成外接矩形，不区分来源工具）
        - 标签名不在 keep_labels 中 -> 该框丢弃（家族统一的过滤行为）
        - 保留的框按 keep_labels 的顺序重映射类别 ID

        Returns:
            YOLO 格式行列表，如 ["0 0.512345 0.334567 0.102030 0.203040\\n", ...]
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 图片宽高来自 json 自身字段（LabelMe 导出时记录，YoloToYOLO 家族无此负担）
        img_width = data.get('imageWidth')
        img_height = data.get('imageHeight')
        if not img_width or not img_height:
            print(f"【警告】{json_path.name} 缺少 imageWidth/imageHeight，已整图跳过")
            return []

        lines_out: List[str] = []

        for shape in data.get('shapes', []):
            shape_type = shape.get('shape_type')

            # 只处理矩形框；分割多边形/折线等类型不在本转换器的职责范围内
            if shape_type != 'rectangle':
                print(f"【警告】{json_path.name} 存在暂不支持的形状类型 "
                      f"'{shape_type}'，该框已跳过")
                continue

            label = shape.get('label')
            points = shape.get('points') or []

            # 类别名不在 keep_labels 里 -> 该框不保留（丢弃）
            if label not in self.label_map:
                continue

            # 点数异常（既不是 2 点也不是 4 点）无法还原矩形，跳过该框
            if len(points) not in (2, 4):
                print(f"【警告】{json_path.name} 标签 '{label}' 的矩形点数为 "
                      f"{len(points)}（应为 2 或 4），该框已跳过")
                continue

            # 统一归约成外接矩形 (x1, y1, x2, y2)，兼容 2 点对角线与 4 点四角两种写法
            xs = [float(p[0]) for p in points]
            ys = [float(p[1]) for p in points]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)

            # 复用基类的坐标归一化：像素 xyxy -> 归一化中心点 xc/yc/w/h
            xc, yc, bw, bh = self._normalize_bbox(
                [x1, y1, x2, y2], img_width, img_height, format="xyxy"
            )

            # 按家族输出风格格式化为 6 位小数
            new_cls_id = self.label_map[label]
            lines_out.append(
                f"{new_cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"
            )

        return lines_out

    # ==================== 子类重写：yaml 更新 ====================

    def _update_dataset_yaml(self):
        """生成输出的 dataset.yaml。

        与基类 _update_dataset_yaml 的差异：
        输入是平铺的 LabelMe 目录，没有可读取的源 yaml，
        因此直接新建 yaml（nc/names/train/val 四个字段），
        字段含义与基类产出的 yaml 完全一致。
        """
        yaml_path = self.output_path / "dataset.yaml"

        # 字段与家族输出的 yaml 保持一致：类别数、类别名、train/val 相对路径
        data = {
            'nc': len(self.keep_labels),
            'names': list(self.keep_labels),
            'train': 'images/train',
            'val': 'images/val',
        }

        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False)


if __name__ == "__main__":
    # 测试用例：LabelMe 平铺格式（裂缝_手）转换
    converter = LabelMeToYOLO(
        input_path=r"E:\item\DataForge\数据集\反光衣_手动标注",
        output_path=r"E:\item\DataForge\输出\反光衣V2",
        keep_labels=['vest'],
        val_ratio=0.3,
        seed=42,
    )
    converter.convert()
