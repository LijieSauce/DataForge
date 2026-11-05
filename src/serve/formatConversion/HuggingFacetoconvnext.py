import shutil
from pathlib import Path
from typing import Dict, List, Optional

# ============================================================
# 🔧 常量配置区
# ============================================================

# 识别为图片的扩展名（统一按小写比较），扫描与复制时按此过滤；
# README.md / .gitattributes / .cache 等非图片文件会被自动排除
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")


class HuggingFacetoconvnext:
    """HuggingFace imagefolder 分类数据集转规范化分类结构（供 ConvNeXt 等分类训练使用）

    职责单一：仅做目录规范化与图片复制，不包含任何 train/val 拆分（分流）逻辑，
    分流由独立的分流器负责。
    """

    def __init__(self, input_path: str, output_path: str,
                 keep_labels: Optional[List[str]] = None):
        """
        初始化转换器

        Args:
            input_path: 输入数据集路径（HuggingFace 下载得到的 imagefolder 结构，
                        如：数据集/HumanActivityDataset/ActivityDataset_clean/<类别>/*.jpg）
            output_path: 输出数据集路径（规范化后的一层类别结构：输出/<类别>/*.jpg）
            keep_labels: 要保留的类别名列表（大小写敏感，需与类别文件夹名完全一致）；
                        None 表示自动扫描并保留全部类别
        """
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        # keep_labels 可能为 None，类别扫描延迟到 convert() 阶段进行
        self.keep_labels = keep_labels

        # 初始化即验证输入，尽早暴露路径错误（对齐 BaseToYOLO 的校验时机）
        self._validate_input()

    # ------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------

    def _validate_input(self):
        """验证输入路径存在且是目录"""
        if not self.input_path.exists():
            raise FileNotFoundError(f"输入路径不存在: {self.input_path}")
        if not self.input_path.is_dir():
            raise NotADirectoryError(f"输入路径不是目录: {self.input_path}")

    def _is_image(self, path: Path) -> bool:
        """判断路径是否为受支持的图片文件（按扩展名小写比较）"""
        return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS

    def _dir_has_images(self, directory: Path) -> bool:
        """判断目录的直接子级中是否存在图片文件"""
        try:
            return any(self._is_image(p) for p in directory.iterdir())
        except (PermissionError, OSError):
            # 无权限或 IO 异常的目录按"无图片"处理，跳过即可
            return False

    def _find_class_root(self) -> Path:
        """
        定位"类别根目录"（各类别文件夹的父目录）。

        HuggingFace imagefolder 数据集常带一层包装目录（本数据集为
        ActivityDataset_clean），规范化输出时需要剥掉这层包装。
        查找规则：
            1. input_path 的子目录中已能直接看到图片 → input_path 本身就是类别根
            2. 否则进入 input_path 下唯一的非隐藏子目录再找一层（处理一层包装）
            3. 仍找不到则报错
        """
        # 情况 1：input_path 直接就是类别根（子目录里有图片）
        if any(self._dir_has_images(d) for d in self.input_path.iterdir() if d.is_dir()):
            return self.input_path

        # 情况 2：剥一层包装目录后查找（如 ActivityDataset_clean）；
        # 排除 .cache 之类的隐藏目录，避免误判
        sub_dirs = [d for d in self.input_path.iterdir()
                    if d.is_dir() and not d.name.startswith(".")]
        if len(sub_dirs) == 1 and any(
            self._dir_has_images(d) for d in sub_dirs[0].iterdir() if d.is_dir()
        ):
            return sub_dirs[0]

        raise FileNotFoundError(
            f"未能在输入路径中定位类别根目录（找不到 <类别>/*.jpg 结构）: {self.input_path}"
        )

    def _scan_classes(self, class_root: Path) -> Dict[str, List[Path]]:
        """
        扫描类别根目录，收集各类别的图片文件。

        Args:
            class_root: 类别根目录（各类别文件夹的父目录）

        Returns:
            dict：{类别名: [该类别下所有图片的 Path 列表]}
                 图片按文件名排序，保证扫描结果可复现
        """
        classes: Dict[str, List[Path]] = {}
        for class_dir in sorted(class_root.iterdir()):
            # 只处理目录，跳过散落在类别根的 README.md 等杂项文件
            if not class_dir.is_dir():
                continue
            images = sorted(p for p in class_dir.iterdir() if self._is_image(p))
            if images:
                classes[class_dir.name] = images
        return classes

    # ------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------

    def convert(self):
        """执行转换：定位类别根 → 扫描 → 过滤类别 → 逐张复制 → 输出统计"""
        # 1. 定位类别根（自动剥掉 HuggingFace 的包装层）
        class_root = self._find_class_root()
        print(f"📁 类别根目录: {class_root}")

        # 2. 扫描全部类别
        classes = self._scan_classes(class_root)
        if not classes:
            raise FileNotFoundError(f"类别根目录下未扫描到任何图片: {class_root}")

        # 3. 类别过滤：keep_labels=None 时保留全部；否则按列表顺序过滤，
        #    出现数据集中不存在的类别名时直接报错，避免静默丢失
        if self.keep_labels is None:
            kept = dict(classes)
        else:
            missing = [name for name in self.keep_labels if name not in classes]
            if missing:
                raise ValueError(f"keep_labels 中存在数据集里没有的类别: {missing}")
            kept = {name: classes[name] for name in self.keep_labels}

        total = sum(len(v) for v in kept.values())
        print(f"📊 共 {len(kept)} 个类别、{total} 张图片待复制")

        # 4. 逐类别复制图片到输出目录（copy2 保留时间戳等元数据，原始数据不动）
        errors = []
        for class_name, images in kept.items():
            dst_dir = self.output_path / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in images:
                try:
                    shutil.copy2(src, dst_dir / src.name)
                except Exception as e:  # 单张失败不中断整体，最后统一汇报
                    errors.append((src, e))

        # 5. 汇总复制结果
        if errors:
            print(f"⚠️ 有 {len(errors)} 张图片复制失败：")
            for src, err in errors[:10]:
                print(f"   - {src.name}: {err}")
            if len(errors) > 10:
                print(f"   ... 还有 {len(errors) - 10} 个")
        else:
            print("\n🎉 全部完成，零错误！")

        # 打印输出目录的实际类别分布，方便与源数据逐类核对
        print("\n📁 最终类别分布：")
        for class_name in kept:
            dst_dir = self.output_path / class_name
            actual = sum(1 for p in dst_dir.iterdir() if self._is_image(p))
            print(f"   {class_name}: {actual} 张")

        print(f"\n✨ 转换完成！输出路径: {self.output_path}")


if __name__ == "__main__":
    # 调用示例：HuggingFace 原始下载数据 → 规范化分类结构
    input_path = Path(r"E:\item\DataForge\数据集\HumanActivityDataset")
    output_path = Path(r"E:\item\DataForge\输出\HumanActivityDataset")
    # keep_labels=None：自动保留全部类别（如需筛选类别，传入类别名列表即可）
    keep_labels = None

    converter = HuggingFacetoconvnext(input_path, output_path, keep_labels)
    converter.convert()
