"""
去重审核模块 - 非交互逻辑先行冒烟测试（测试先行）

对应模块：src/serve/deduplicator.py（CopyNCE 两段式找重 + OpenCV 人工审核工具）
本测试只覆盖模块的非交互纯逻辑四件套，交互窗口（cv2 按键审核）不进
自动化，由需求方在真实数据上人工验收：
1. 分组逻辑：配对 -> 连通分量（含跨子集配对），组内/组间排序确定性
2. 白名单判定：已审组内未标记 -> 待删；未审组 -> 完全不动
3. 删除执行：图片 + 同子集 labels 同步删；无标注图容错不报错
4. 跨子集 label 路径映射：train/val 各自对应 labels/{subset}/{stem}.txt

假数据集构造（程序生成小图，输出目录固定在 test/out 下，测后保留供目检；
每次运行先清空重建，属测试自身产物）：
  images/train/dup_a1.jpg（彩条图）        labels/train/dup_a1.txt（1 行标注）
  images/train/dup_a2.jpg（同图上下翻转）  无标注
  images/val/dup_a3.jpg（同图灰度）        无标注 —— 与 train 图构成跨子集重复
  images/train/solo_b1.jpg（另一颜色块）   无标注

注意：本测试不跑找重模型（分组/白名单/删除均为纯逻辑验证），不联网，
不触碰 输出/围网破损V2，不创建、不修改测试输出目录以外的任何文件。
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

# 让中文输出在 Windows 控制台尽量不乱码（GBK 控制台下 print 中文会抛异常或乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2
import numpy as np

# 项目根目录（test/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 去重模块所在目录（src/serve 下的工具为独立平铺脚本，直接以目录方式 import）
MODULE_DIR = PROJECT_ROOT / "src" / "serve"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import deduplicator  # noqa: E402  （sys.path 注入后 import）

# 假数据集输出目录（固定放 test/out 下，测试后保留供人工目检）
FAKE_DATASET_DIR = PROJECT_ROOT / "test" / "out" / "dedup_module_smoke" / "fake_dataset"


def make_color_strip_image(seed: int) -> np.ndarray:
    """程序生成一张 64x64 彩条测试图（不同 seed 得到不同底色，保证文件内容存在）。"""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=3, dtype=np.uint8)
    img = np.empty((64, 64, 3), dtype=np.uint8)
    for col in range(64):
        # 竖向彩条：每列颜色在底色附近轻微抖动，形成可辨别的图案
        img[:, col] = np.clip(base.astype(int) + ((col % 8) * 8), 0, 255)
    return img


def write_image(path: Path, img: np.ndarray) -> None:
    """兼容中文路径的图片写入（cv2.imwrite 不支持中文路径，改用内存编码）。"""
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError(f"图片编码失败: {path}")
    buf.tofile(str(path))


class DedupModuleSmokeTest(unittest.TestCase):
    """去重模块非交互四件套：分组 / 白名单 / 同步删除 / 跨子集路径。"""

    @classmethod
    def setUpClass(cls):
        """构造假数据集（清空重建输出目录；不触碰真实数据集）。"""
        if FAKE_DATASET_DIR.exists():
            shutil.rmtree(FAKE_DATASET_DIR)
        for subset in ("train", "val"):
            (FAKE_DATASET_DIR / "images" / subset).mkdir(parents=True, exist_ok=True)
            (FAKE_DATASET_DIR / "labels" / subset).mkdir(parents=True, exist_ok=True)

        # train: dup_a1（彩条图，带标注）+ dup_a2（同图上下翻转，无标注）
        img_a1 = make_color_strip_image(seed=1)
        write_image(FAKE_DATASET_DIR / "images" / "train" / "dup_a1.jpg", img_a1)
        write_image(FAKE_DATASET_DIR / "images" / "train" / "dup_a2.jpg",
                    np.flipud(img_a1).copy())
        # val: dup_a3（同图灰度，无标注）—— 与 train 图构成跨子集重复关系
        img_a3 = cv2.cvtColor(img_a1, cv2.COLOR_BGR2GRAY)
        write_image(FAKE_DATASET_DIR / "images" / "val" / "dup_a3.jpg",
                    cv2.cvtColor(img_a3, cv2.COLOR_GRAY2BGR))
        # train: solo_b1（另一种颜色块，无标注）
        write_image(FAKE_DATASET_DIR / "images" / "train" / "solo_b1.jpg",
                    make_color_strip_image(seed=2))

        # 仅 dup_a1 带标注（一行 YOLO 格式：类别0 + 归一化框）
        label_path = FAKE_DATASET_DIR / "labels" / "train" / "dup_a1.txt"
        label_path.write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")

    def test_build_groups_connectivity(self):
        """分组逻辑：链式配对聚成连通分量，组内组间排序确定，孤立图不成组。"""
        # a1-a2、a1-a3 构成链（含跨子集配对 train<->val），b1-b2 为另一独立对
        pairs = [
            ("train/dup_a1.jpg", "train/dup_a2.jpg"),
            ("train/dup_a1.jpg", "val/dup_a3.jpg"),
            ("train/solo_b1.jpg", "val/solo_b2.jpg"),
        ]
        groups = deduplicator.build_groups(pairs)

        # 组内按 key 字典序排序；组间按组内最小 key 排序（a... < s...）
        self.assertEqual(
            groups,
            [
                ["train/dup_a1.jpg", "train/dup_a2.jpg", "val/dup_a3.jpg"],
                ["train/solo_b1.jpg", "val/solo_b2.jpg"],
            ],
        )

        # 无配对时返回空列表
        self.assertEqual(deduplicator.build_groups([]), [])

    def test_compute_to_delete_whitelist(self):
        """白名单判定：已审组内未标记的全部待删；未审组完全不动。"""
        groups = [
            ["train/dup_a1.jpg", "train/dup_a2.jpg", "val/dup_a3.jpg"],
            ["train/solo_b1.jpg", "val/solo_b2.jpg"],
        ]
        # 组0 已审核且标记保留 dup_a1；组1 未审核
        kept_marks = {0: {"train/dup_a1.jpg"}}
        reviewed = {0}

        to_delete = deduplicator.compute_to_delete(groups, kept_marks, reviewed)

        # 组0：未标记的 dup_a2 / dup_a3 待删
        self.assertEqual(to_delete, {"train/dup_a2.jpg", "val/dup_a3.jpg"})

        # 未审组不产生任何删除（整组不动）
        to_delete_none = deduplicator.compute_to_delete(
            groups, kept_marks, set()
        )
        self.assertEqual(to_delete_none, set())

    def test_cross_subset_label_path(self):
        """跨子集 label 路径映射：train/val 各自对应 labels/{subset}/{stem}.txt。"""
        self.assertEqual(
            deduplicator.get_label_path(FAKE_DATASET_DIR, "train/dup_a1.jpg"),
            FAKE_DATASET_DIR / "labels" / "train" / "dup_a1.txt",
        )
        self.assertEqual(
            deduplicator.get_label_path(FAKE_DATASET_DIR, "val/dup_a3.jpg"),
            FAKE_DATASET_DIR / "labels" / "val" / "dup_a3.txt",
        )

        # 顺带验证扫描：4 张图全部被扫到且按 key 排序
        keys = deduplicator.scan_all_images(FAKE_DATASET_DIR)
        self.assertEqual(
            keys,
            [
                "train/dup_a1.jpg",
                "train/dup_a2.jpg",
                "train/solo_b1.jpg",
                "val/dup_a3.jpg",
            ],
        )

    def test_delete_image_and_label_sync(self):
        """删除执行：图片与同子集标注同步删；无标注图只打印提示不报错。

        注意：本测试按 unittest 默认字母序最后执行，删除的文件不影响前面的用例。
        """
        # 1) 删除无标注图（train/dup_a2）：图片消失，不报错，无对应标注可删
        deduplicator.delete_image_and_label(
            FAKE_DATASET_DIR, "train/dup_a2.jpg"
        )
        self.assertFalse(
            (FAKE_DATASET_DIR / "images" / "train" / "dup_a2.jpg").exists()
        )

        # 2) 删除带标注图（train/dup_a1）：图片与标注一起消失
        deduplicator.delete_image_and_label(
            FAKE_DATASET_DIR, "train/dup_a1.jpg"
        )
        self.assertFalse(
            (FAKE_DATASET_DIR / "images" / "train" / "dup_a1.jpg").exists()
        )
        self.assertFalse(
            (FAKE_DATASET_DIR / "labels" / "train" / "dup_a1.txt").exists()
        )

        # 3) 其余文件（val 图、solo 图）不受影响
        self.assertTrue(
            (FAKE_DATASET_DIR / "images" / "val" / "dup_a3.jpg").exists()
        )
        self.assertTrue(
            (FAKE_DATASET_DIR / "images" / "train" / "solo_b1.jpg").exists()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
