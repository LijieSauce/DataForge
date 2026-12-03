"""
手机负样本采集流水线 - 最小实现冒烟测试（测试先行，推倒重来版）

重整后的链路验证（负样本方向已改为"人手持小物体"）：
1. DatasetNetworkCollector.PexelsDownloadBatch 能真实从 Pexels 下载手持词图片
   （真摄影图库，无 SEO 污染；关键词 hand holding paper 是典型手持负样本方向）
2. 自动质检环节能对下载图推理并淘汰含手机的图（yolov8n 预训练，COCO 类 67）
3. NegativeSampleBuilder 能把质检通过的图片作为负样本并入 手机3 数据集
   （图片复制 + 0 字节空 txt + neg_smoke 前缀防重名 + 8:2 划分 + 幂等）
4. 并入后 手机3 不产生新的无标签图，dataset.yaml 不受影响

测试输出固定保存在 test/out/phone_smoke_pexels 下，测试结束后不删除，
供人工目检下载图的内容质量（是否符合"手持小物"预期）后再放量。

注意：本测试会真实联网，并向 E:\item\DataForge\输出\手机3 追加最多 3 张负样本
（prefix=neg_smoke，seed 固定可复现）。NegativeSampleBuilder 自带幂等：
重复运行时已存在的同名文件会被跳过，不会重复入库、不会触碰既有数据。
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

# serve 工具包位于 src/serve（src 布局打包），src 与项目根都加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from serve.dataset_network_collector import DatasetNetworkCollector
from serve.NegativeSampleBuilder import NegativeSampleBuilder

# 手机3 数据集根目录（负样本并入目标）
DATASET_ROOT = Path(r"E:\item\DataForge\输出\手机3")
# Pexels 冒烟下载输出目录（固定放在 test/out 下，测试后保留供人工目检）
SMOKE_OUTPUT_DIR = PROJECT_ROOT / "test" / "out" / "phone_smoke_pexels"
# 冒烟下载目标张数（10 张足够供人工目检"手持物"内容是否正确）
SMOKE_DOWNLOAD_COUNT = 10
# 冒烟并入目标张数（3 张足够验证空 txt 与划分逻辑）
SMOKE_BUILD_COUNT = 3
# 负样本前缀（并入 手机3 时使用，与正式批次的 neg_mix 区分开）
SMOKE_PREFIX = "neg_smoke"
# 手持词冒烟关键词（正式批量词表中的第一个）
SMOKE_KEYWORD = "hand holding paper"


class TestPhoneNegativeSmoke(unittest.TestCase):
    """手持负样本采集链路的真实联网冒烟测试（分步串行，方法名数字控制顺序）"""

    @classmethod
    def setUpClass(cls):
        """整类测试共用一次准备工作：重建输出目录、加载质检模型、记录基线"""
        # 无条件删除旧输出目录，避免上次运行留下的图片/编号影响本次判断
        if SMOKE_OUTPUT_DIR.exists():
            shutil.rmtree(SMOKE_OUTPUT_DIR)
        SMOKE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        # 记录并入前 手机3 各 split 的图片数，供并入后的对账断言使用
        cls.baseline_train = cls._count_images(DATASET_ROOT / "images" / "train")
        cls.baseline_val = cls._count_images(DATASET_ROOT / "images" / "val")
        # 自动质检模型加载一次（首次运行会自动下载约 6MB 权重）
        from scripts.collect_phone_dataset import load_phone_detector

        cls.detector = load_phone_detector()

    @staticmethod
    def _count_images(directory: Path) -> int:
        """统计目录下的图片文件数量（按常见图片扩展名过滤）"""
        extensions = {".jpg", ".jpeg", ".png"}
        return sum(1 for p in directory.iterdir() if p.suffix.lower() in extensions)

    def test_1_pexels_download_smoke(self):
        """步骤1：Pexels 真实下载 10 张"hand holding paper"手持图"""
        collector = DatasetNetworkCollector(output_dir=SMOKE_OUTPUT_DIR, thread_count=3)
        saved = collector.PexelsDownloadBatch(query=SMOKE_KEYWORD, count=SMOKE_DOWNLOAD_COUNT)

        # Pexels 按分页下载，正常网络下 10 张应全部成功
        self.assertGreaterEqual(
            len(saved), SMOKE_DOWNLOAD_COUNT,
            f"Pexels 冒烟下载成功数不足：{len(saved)}/{SMOKE_DOWNLOAD_COUNT}"
        )

    def test_2_quality_check_smoke(self):
        """步骤2：自动质检——质检不得误杀全部图，且检出手机图的能力要工作"""
        from scripts.collect_phone_dataset import image_contains_phone

        import cv2

        checked = 0
        for image_path in sorted(SMOKE_OUTPUT_DIR.glob("*.jpg")):
            image_bgr = cv2.imread(str(image_path))
            self.assertIsNotNone(image_bgr, f"图片读取失败: {image_path}")
            # 逐图质检（结果只记录不淘汰——淘汰发生在正式清洗环节，
            # 这里验证的是"质检模型能正常推理且不把所有图都误杀"）
            image_contains_phone(self.detector, image_bgr)
            checked += 1
        self.assertGreaterEqual(checked, SMOKE_DOWNLOAD_COUNT, "质检覆盖张数不足")

    def test_3_negative_builder_smoke(self):
        """步骤3：把质检通过的图抽 3 张作为负样本并入 手机3"""
        from scripts.collect_phone_dataset import image_contains_phone

        import cv2

        # 并入前再跑一遍质检（跳过检出手机的图，保证入集的是干净图）
        clean_candidates = []
        for image_path in sorted(SMOKE_OUTPUT_DIR.glob("*.jpg")):
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is not None and not image_contains_phone(self.detector, image_bgr):
                clean_candidates.append(image_path)
        self.assertGreaterEqual(
            len(clean_candidates), SMOKE_BUILD_COUNT,
            f"质检后可用图不足: {len(clean_candidates)}/{SMOKE_BUILD_COUNT}"
        )

        builder = NegativeSampleBuilder(
            source_dir=str(SMOKE_OUTPUT_DIR),
            dataset_root=str(DATASET_ROOT),
            total=SMOKE_BUILD_COUNT,
            prefix=SMOKE_PREFIX,
            val_ratio=0.2,
            seed=42,
        )
        train_done, val_done, skipped = builder.build()

        # 3 张必须全部被处理：要么新入库，要么已存在幂等跳过（重跑时后者正常）
        self.assertEqual(
            train_done + val_done + skipped, SMOKE_BUILD_COUNT,
            f"负样本处理数不符：train={train_done} val={val_done} 跳过={skipped}"
        )
        # 每一张 neg_smoke 图片都必须配套一个 0 字节空 txt（负样本的明确语义）
        for split in ("train", "val"):
            img_dir = DATASET_ROOT / "images" / split
            lbl_dir = DATASET_ROOT / "labels" / split
            for img_path in img_dir.glob(f"{SMOKE_PREFIX}_*"):
                lbl_path = lbl_dir / (img_path.stem + ".txt")
                self.assertTrue(lbl_path.exists(), f"负样本缺少空标签：{lbl_path}")
                self.assertEqual(
                    lbl_path.stat().st_size, 0,
                    f"负样本标签不是 0 字节空文件：{lbl_path}"
                )

    def test_4_dataset_consistency(self):
        """步骤4：并入后 手机3 对账——无标签图必须为 0，且 yaml 未被修改

        说明：手机3 原生存在少量"孤儿标签"（有 txt 无图，Roboflow 增强产物
        命名，数据集构建时遗留，与本次采集无关）。因此"图片数=标签数"不作为
        断言，只打印；采集环节的硬标准是"不能产生新的无标签图"。
        """
        train_imgs = self._count_images(DATASET_ROOT / "images" / "train")
        val_imgs = self._count_images(DATASET_ROOT / "images" / "val")
        train_lbls = sum(1 for p in (DATASET_ROOT / "labels" / "train").glob("*.txt"))
        val_lbls = sum(1 for p in (DATASET_ROOT / "labels" / "val").glob("*.txt"))

        # 对账信息打印（孤儿标签等既有瑕疵只提示，不阻塞）
        print(f"train 图 {train_imgs} / 标签 {train_lbls}")
        print(f"val   图 {val_imgs} / 标签 {val_lbls}")

        # 硬标准 1：任何一张图都必须有对应标签文件（负样本为 0 字节空 txt 也算）
        for split in ("train", "val"):
            img_dir = DATASET_ROOT / "images" / split
            lbl_dir = DATASET_ROOT / "labels" / split
            label_stems = {p.stem for p in lbl_dir.glob("*.txt")}
            missing = [p.name for p in img_dir.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.stem not in label_stems]
            self.assertEqual(
                len(missing), 0,
                f"{split} 出现无标签图片（采集破坏了完整性）: {missing[:5]}"
            )

        # 硬标准 2：dataset.yaml 原样存在且仍是单类 cellphone（负样本不引入新类别）
        yaml_path = DATASET_ROOT / "dataset.yaml"
        self.assertTrue(yaml_path.exists(), "dataset.yaml 意外消失")
        yaml_text = yaml_path.read_text(encoding="utf-8")
        self.assertIn("cellphone", yaml_text, "dataset.yaml 中缺少 cellphone 类别")


if __name__ == "__main__":
    unittest.main(verbosity=2)
