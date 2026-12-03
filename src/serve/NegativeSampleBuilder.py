"""
负样本构建器 - NegativeSampleBuilder
从"纯图片目录"（无标注要求）随机抽取图片作为 YOLO 训练负样本并入目标数据集

背景与动机：
1. 目标检测训练中出现顽固误检时（如把手/脚/地面误识别为目标类），标准对策是
   补充"背景负样本"：含干扰物但不含目标类的图片，让模型学到"这些内容不是目标"
2. 负样本不需要标注（恰好相反：删除/不提供标注正是负样本的定义），因此任何
   "图片内容符合干扰物方向"的图片目录都可以作为来源，标注质量好坏无关紧要
3. Ultralytics YOLO 对负样本的约定：images/ 下有图片而 labels/ 下对应 txt 为空
   （0 字节）或不存在，训练时自动视为背景图。本项目清洗器家族将"空 txt 负样本"
   与"标注丢失"明确区分，故本工具统一写 0 字节空 txt（语义明确，避免被误清洗）

功能与约定：
1. 输入：一个图片目录（递归扫描其中的 jpg/jpeg/png）
2. 抽取：随机打乱后抽 total 张，按 val_ratio 比例分配到目标数据集的
   images/train 与 images/val，labels 同名写 0 字节空 txt
3. 防重名：所有图片统一加 prefix 前缀（多来源并入同一数据集时互不覆盖）；
   目标已存在同名图片或标签时跳过（重跑幂等，不重复入库）
4. 不触碰目标数据集的既有图片与标签，dataset.yaml 无需变更（负样本不引入新类别）
5. 类别无关：本工具只负责图片复制与空标签创建，不解析、不校验任何标注内容
   （来源数据集的标注文件一律不复制——"删标注"正是负样本的构成方式）

作者：可爱的猫娘AI (๑•̀ㅂ•́)و✧
"""

import random
import shutil
from pathlib import Path
from typing import List, Tuple

# 支持的图片扩展名（与清洗器 data_cleaner、转换器家族的口味保持一致）
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


class NegativeSampleBuilder:
    """从纯图片目录抽取负样本并入 YOLO 数据集的工具

    与 formatConversion 转换器家族的关系：
    - 转换器家族处理"有标注数据的格式转换"，本工具处理"无标注数据的负样本扩充"，
      属于数据准备的另一条腿，故与 data_cleaner 等数据处理工具并列放在 serve 下
    """

    def __init__(self, source_dir: str, dataset_root: str, total: int,
                 prefix: str, val_ratio: float = 0.2, seed: int = None):
        """构造参数。

        Args:
            source_dir: 源图片目录（递归扫描其中的图片文件）
            dataset_root: 目标 YOLO 数据集根目录（含 images/ 与 labels/ 子目录）
            total: 要抽取的负样本总数（注意：背景图占训练集比例过高会压低
                   真实目标召回，一般建议不超过正样本总量的 10%~30%）
            prefix: 文件名前缀（防各来源之间重名，如 "neg_hand"）
            val_ratio: 分配到 val 的比例（默认 0.2，即 train:val = 8:2）
            seed: 随机种子；传入固定值可复现抽取结果，None 则完全随机
        """
        # 参数合法性先行校验，避免带着坏参数走到一半才失败
        if total <= 0:
            raise ValueError(f"total 必须为正整数，当前为: {total}")
        if not (0.0 <= val_ratio < 1.0):
            raise ValueError(f"val_ratio 必须在 [0.0, 1.0) 区间内，当前为: {val_ratio}")

        self.source_dir = Path(source_dir)
        self.dataset_root = Path(dataset_root)
        self.total = total
        self.prefix = prefix
        self.val_ratio = val_ratio
        self.seed = seed

    def _scan_source_images(self) -> List[Path]:
        """递归扫描源目录下全部图片文件。

        Returns:
            图片文件路径列表

        Raises:
            FileNotFoundError: 源目录不存在
        """
        if not self.source_dir.is_dir():
            raise FileNotFoundError(f"源图片目录不存在: {self.source_dir}")
        # 递归收集全部图片（按扩展名过滤，rglob 天然覆盖子目录）
        return [p for p in self.source_dir.rglob('*')
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]

    def build(self) -> Tuple[int, int, int]:
        """执行负样本抽取与入库主流程。

        流程：扫描源图 -> 随机抽取 -> 按 val_ratio 划分 -> 复制图片 +
        写空 txt（已存在则跳过） -> 打印对账汇总

        Returns:
            (train 入库数, val 入库数, 跳过数)
        """
        # ---------- 第 1 步：扫描源图片并校验数量 ----------
        all_images = self._scan_source_images()
        if len(all_images) < self.total:
            raise ValueError(
                f"源目录图片不足: 需要 {self.total} 张，实际只有 {len(all_images)} 张"
            )

        # ---------- 第 2 步：随机抽取 ----------
        # random.Random(seed) 独立于全局随机态，seed 固定时抽取结果可复现
        rng = random.Random(self.seed)
        picked = rng.sample(all_images, self.total)

        # ---------- 第 3 步：按 val_ratio 划分 train/val ----------
        val_count = round(self.total * self.val_ratio)
        train_items = picked[: self.total - val_count]
        val_items = picked[self.total - val_count:]

        # ---------- 第 4 步：复制图片 + 写空 txt ----------
        train_done = val_done = skipped = 0
        for split, items in (("train", train_items), ("val", val_items)):
            img_dir = self.dataset_root / "images" / split
            lbl_dir = self.dataset_root / "labels" / split
            for src in items:
                # 加前缀改名，防不同来源之间文件名撞车
                new_name = f"{self.prefix}_{src.name}"
                img_dst = img_dir / new_name
                lbl_dst = lbl_dir / (Path(new_name).stem + ".txt")
                # 同名图片或标签任一已存在即视为入库过，跳过（重跑幂等）
                if img_dst.exists() or lbl_dst.exists():
                    skipped += 1
                    continue
                # copy2 保留原文件元数据（时间戳等）
                shutil.copy2(src, img_dst)
                # 0 字节空 txt：本项目对"负样本"的明确语义（区别于"标注丢失"）
                lbl_dst.touch()
                if split == "train":
                    train_done += 1
                else:
                    val_done += 1

        # ---------- 第 5 步：结果对账汇总 ----------
        print("=" * 60)
        print(f"源目录图片总数 : {len(all_images)}")
        print(f"计划抽取       : {self.total}")
        print(f"train 入库     : {train_done}")
        print(f"val 入库       : {val_done}")
        print(f"跳过（已存在） : {skipped}")
        print("=" * 60)
        return train_done, val_done, skipped


if __name__ == "__main__":
    # 使用示例：Oxford Hand 数据集（已实际审核通过：4069 图/4069 标注一一对应、
    # 图片为真实场景人物+手+地面，CC-BY-4.0）抽取 200 张负样本并入 aqw_yolo，
    # train 160 / val 40（8:2），固定 seed 保证抽取结果可复现
    builder = NegativeSampleBuilder(
        source_dir=r"C:\Users\mato\AppData\Local\Temp\ds_audit\hand\Hand\train\images",
        dataset_root=r"E:\item\DataForge\数据集\aqw_yolo",
        total=200,
        prefix="neg_hand",
        val_ratio=0.2,
        seed=42,
    )
    builder.build()
