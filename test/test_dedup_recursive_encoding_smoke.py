"""
recursive 编码链路最小实现测试（imagededup CNN 递归嵌入 + 误配诊断）

历史定位：
本测试验证的 recursive 全局嵌入链路（imagededup CNN encode_images
recursive=True + key 规范化）曾为 deduplicator 的找重实现；因单段全局
嵌入存在系统性偏差，该链路已被 CopyNCE 两段式取代
（见 test/test_copynce_smoke.py），本测试保留作为该链路的验证记录。

链路说明（验证官方调用姿势与 key 对齐逻辑）：
1. 7 张样例（组1/组2 -> train，组3 -> val）+ 随机 100 张（train）
   只读复制进 test/out 工作目录（嵌套结构验证 recursive 递归扫描；
   原数据集零改动）
2. CNN() 实例创建：设备硬断言必须为 cuda（不准 CPU）
3. encode_images(image_dir=..., recursive=True)：key 规范为正斜杠后
   应与 107 张图的 "subset/文件名" 格式精确对齐
4. find_duplicates(encoding_map=..., min_similarity_threshold=0.85)
5. 检出预期：3 组样例全部检出（组1 镜像 1/1、组2 一模一样 1/1、
   组3 灰度 3/3）

误配诊断设计：固定种子 42 随机抽 100 张混入考卷，打印其内部误配对数、
连通组数、最大组规模——该诊断暴露了单段全局链路的系统性偏差
（随机 100 张内部即有 26 对误判），是切换两段式方案的直接数据依据。
误配统计只打印不断言（属实验观察数据）；硬断言保持：
cuda 设备、key 对齐、3 组样例检出。

注意：输出目录每次运行清空重建（测试自身产物）；真实数据集零改动；
107 张 GPU 编码数秒完成。
"""

from __future__ import annotations

import random
import shutil
import sys
import unittest
from pathlib import Path

# 让中文输出在 Windows 控制台尽量不乱码（GBK 控制台下 print 中文会抛异常或乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from imagededup.methods import CNN

# 项目根目录（test/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 样例图源目录（只读，绝不修改其中任何文件）
SRC_DIR = PROJECT_ROOT / "输出" / "围网破损V2" / "images" / "train"
# 最小实现测试输出目录（固定放 test/out 下，每次运行清空重建）
WORK_DIR = PROJECT_ROOT / "test" / "out" / "dedup_recursive_smoke" / "work_images"

# CNN 余弦相似度阈值（与 deduplicator.py 的 CNN_SIMILARITY_THRESHOLD 一致）
CNN_SIMILARITY_THRESHOLD = 0.85
# 允许处理的图片扩展名（与 deduplicator.py 口径一致）
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# 误配诊断抽样配置：固定种子保证每次运行可复现
RANDOM_SEED = 42
RANDOM_COUNT = 100

# 3 组已知答案样例（与 test_dedup_smoke.py 同一份考卷，关系由需求方人工确认）
SAMPLE_GROUPS = [
    {
        "name": "组1-镜像",
        "files": [
            "3_jpg.rf.b38a3633abc5f6f936bcc25b37197a73.jpg",
            "3_jpg.rf.31253b2a6d82d2d3dabe1762d90db956.jpg",
        ],
        # 组1/组2 复制进 train 子目录
        "subset": "train",
    },
    {
        "name": "组2-完全相同",
        "files": [
            "3HHgC_jpg.rf.d56aeca8e0a9bc0a1ede9e4651ef7f14.jpg",
            "3HHgC_jpg.rf.7bb3187e18043d85bd790f639e8868a7.jpg",
        ],
        "subset": "train",
    },
    {
        "name": "组3-灰度",
        "files": [
            "images-4_jpeg_jpg.rf.12fc83cc28ad2868dc6b200481780a5f.jpg",
            "images-4_jpeg_jpg.rf.20482fe24452ad7c658b1db2903b6167.jpg",
            "images-4_jpeg_jpg.rf.f8064b9589671d55aacd12d0d93c0b01.jpg",
        ],
        # 组3 放 val 子目录：构造嵌套结构验证 recursive 递归扫描
        "subset": "val",
    },
]

# 3 组样例的预期 key 集合（"subset/文件名" 格式，随机 100 张的 key 在运行时并入）
EXPECTED_KEYS = {
    f"{g['subset']}/{fname}" for g in SAMPLE_GROUPS for fname in g["files"]
}


def result_to_pairs(duplicates: dict) -> set:
    """把 find_duplicates 的返回值转为无向配对集合（参照 test_dedup_smoke.py）。"""
    pairs = set()
    for key, dup_list in duplicates.items():
        for other in dup_list:
            pairs.add(tuple(sorted((key, other))))
    return pairs


def group_expected_pairs(group: dict) -> set:
    """计算某组的预期重复对（组内两两配对，无向，key 为 subset/文件名）。"""
    files = [f"{group['subset']}/{fname}" for fname in group["files"]]
    return {
        tuple(sorted((files[i], files[j])))
        for i in range(len(files))
        for j in range(i + 1, len(files))
    }


def largest_components(pairs: set, nodes: set, top: int = 5) -> list:
    """计算 nodes 内部配对构成的连通分量，返回按规模降序的前 top 个组大小。

    用于误配诊断：完全不同的图若被阈值过松误配，会在此处表现为大组。
    """
    adjacency = {}
    for a, b in pairs:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    visited = set()
    sizes = []
    for node in nodes:
        if node in visited:
            continue
        stack = [node]
        size = 0
        visited.add(node)
        while stack:
            cur = stack.pop()
            size += 1
            for nxt in adjacency.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        sizes.append(size)
    sizes.sort(reverse=True)
    return sizes[:top]


class RecursiveEncodingSmokeTest(unittest.TestCase):
    """recursive 编码链路最小实现测试 + 随机 100 张误配诊断。"""

    @classmethod
    def setUpClass(cls):
        """完整链路一次性跑通：复制样例与随机图 -> 创建实例 -> 编码 -> 检索 -> 诊断。"""
        # 1) 重建工作目录
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)

        # 2) 复制 7 张样例图（组1/组2 -> train，组3 -> val）
        copied = set()
        for group in SAMPLE_GROUPS:
            for fname in group["files"]:
                if fname in copied:
                    continue  # 防御性去重（组间理论不重复）
                src = SRC_DIR / fname
                if not src.exists():
                    raise FileNotFoundError(f"样例图不存在，请核对路径: {src}")
                dest_dir = WORK_DIR / group["subset"]
                dest_dir.mkdir(exist_ok=True)
                shutil.copy2(src, dest_dir / fname)
                copied.add(fname)
        print(f"\n[准备] 已复制 {len(copied)} 张样例图（train/val 嵌套结构）")

        # 3) 固定种子随机抽 100 张不同图（排除样例），与样例混放进 train/
        all_names = {
            f.name for f in SRC_DIR.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        }
        sample_names = {fname for g in SAMPLE_GROUPS for fname in g["files"]}
        candidates = sorted(all_names - sample_names)
        if len(candidates) < RANDOM_COUNT:
            raise RuntimeError(
                f"可抽样图片不足 {RANDOM_COUNT} 张（实际 {len(candidates)}）"
            )
        rng = random.Random(RANDOM_SEED)
        cls.random_names = sorted(rng.sample(candidates, RANDOM_COUNT))
        for fname in cls.random_names:
            shutil.copy2(SRC_DIR / fname, WORK_DIR / "train" / fname)
        print(f"[诊断] 已随机抽取 {RANDOM_COUNT} 张混入 train/（种子 {RANDOM_SEED}）")

        # 4) 创建 CNN 实例——设备必须为 cuda（不准 CPU，硬断言）
        cls.cnn = CNN()
        print(f"[设备] Device = {cls.cnn.device}")
        if cls.cnn.device.type != "cuda":
            raise AssertionError(
                f"CNN 设备为 {cls.cnn.device}，不是 cuda！禁止在 CPU 上跑去重编码"
            )

        # 5) recursive 编码：key 为相对 image_dir 的路径（Windows 反斜杠）
        raw_encoding = cls.cnn.encode_images(
            image_dir=str(WORK_DIR), recursive=True
        )
        print(f"[编码] 原始 key 示例: {sorted(raw_encoding.keys())[:2]}")

        # 6) key 规范化：反斜杠 -> 正斜杠，对齐 "subset/文件名" 格式
        cls.encoding = {k.replace("\\", "/"): v for k, v in raw_encoding.items()}
        # 预期全集 = 7 张样例 + 100 张随机图
        cls.expected_all_keys = EXPECTED_KEYS | {f"train/{f}" for f in cls.random_names}

        # 7) 检索重复
        cls.duplicates = cls.cnn.find_duplicates(
            encoding_map=cls.encoding,
            min_similarity_threshold=CNN_SIMILARITY_THRESHOLD,
        )
        cls.pairs = result_to_pairs(cls.duplicates)

        # 8) 样例检出对照表（供肉眼核对）
        print("=" * 60)
        print(" 检出对照表（recursive 编码链路）")
        print("-" * 60)
        for group in SAMPLE_GROUPS:
            expected = group_expected_pairs(group)
            hit = len(expected & cls.pairs)
            print(f" {group['name']}（{group['subset']}）: {hit}/{len(expected)} 对检出")

        # 9) 误配诊断统计：随机 100 张之间 / 与样例的配对情况
        random_keys = {f"train/{f}" for f in cls.random_names}
        cls.random_keys = random_keys
        intra_pairs = {
            p for p in cls.pairs if p[0] in random_keys and p[1] in random_keys
        }
        cross_pairs = {
            p for p in cls.pairs if (p[0] in random_keys) != (p[1] in random_keys)
        }
        comp_sizes = largest_components(intra_pairs, random_keys)
        print("-" * 60)
        print(f" [误配诊断] 随机 100 张内部误配对: {len(intra_pairs)}")
        print(f" [误配诊断] 随机图与样例图交叉配对: {len(cross_pairs)}")
        print(f" [误配诊断] 100 张内部连通组数: "
              f"{len(comp_sizes) and sum(1 for s in comp_sizes if s > 1)} 个（非平凡组）")
        print(f" [误配诊断] 100 张内部最大组规模 Top5: {comp_sizes}")
        print("=" * 60)

    def test_gpu_device_is_cuda(self):
        """设备硬断言：CNN 实例必须运行在 cuda 上（不准 CPU）。"""
        self.assertEqual(self.cnn.device.type, "cuda", "禁止 CPU 编码！")

    def test_encoding_keys_aligned(self):
        """key 对齐断言：规范化后的 key 集合与 107 张图的 subset/文件名 完全一致。"""
        self.assertEqual(
            set(self.encoding.keys()), self.expected_all_keys,
            f"实际 key 数: {len(self.encoding)}，预期: {len(self.expected_all_keys)}",
        )

    def test_all_groups_detected(self):
        """检出断言：3 组样例全部检出（与 test_dedup_smoke.py 第二轮实测一致）。"""
        for group in SAMPLE_GROUPS:
            expected = group_expected_pairs(group)
            missed = expected - self.pairs
            self.assertEqual(
                missed, set(),
                f"{group['name']} 漏检: {missed}（recursive 链路不应改变检出能力）",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
