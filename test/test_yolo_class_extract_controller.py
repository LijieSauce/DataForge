"""验证 YOLOClassExtractor 的进度回调 - 不依赖 Qt 事件循环。

构造一个最小 YOLO 数据集，跑 extract_dataset，断言：
    1. progress_callback 被回调，且 current 单调递增到 total；
    2. total 等于所有分割的标注文件总数；
    3. 类别过滤和重映射结果正确。
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.serve.YOLOClassExtractor import YOLOClassExtractor


def _make_dataset(root: Path) -> None:
    """造一个含 train/valid 的最小数据集：3 个标注文件，混合类别。"""
    # train: 两个文件，类别 0/3 混合
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    (root / "train" / "images" / "a.jpg").write_bytes(b"fake")
    (root / "train" / "images" / "b.jpg").write_bytes(b"fake")
    # a.txt 含目标类别 3，应被保留并重映射为 1
    (root / "train" / "labels" / "a.txt").write_text(
        "3 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n", encoding="utf-8"
    )
    # b.txt 只有类别 9（非目标），应被整体跳过
    (root / "train" / "labels" / "b.txt").write_text(
        "9 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )

    # valid: 一个文件，含目标类别 0，重映射为 0
    (root / "valid" / "images").mkdir(parents=True)
    (root / "valid" / "labels").mkdir(parents=True)
    (root / "valid" / "images" / "c.jpg").write_bytes(b"fake")
    (root / "valid" / "labels" / "c.txt").write_text(
        "0 0.4 0.4 0.3 0.3\n", encoding="utf-8"
    )


def test_progress_callback_and_extract():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "src"
        output = tmp_path / "out"
        _make_dataset(source)

        progress_log = []

        def on_progress(current, total):
            progress_log.append((current, total))

        # 提取类别 0->0, 3->1
        extractor = YOLOClassExtractor(class_mapping={0: 0, 3: 1})
        result = extractor.extract_dataset(
            source_dir=source,
            output_dir=output,
            progress_callback=on_progress,
        )

        # --- 断言进度回调 ---
        assert progress_log, "progress_callback 从未被调用"
        totals = {t for _, t in progress_log}
        assert totals == {3}, f"total 应恒为 3（标注文件总数），实际: {totals}"
        currents = [c for c, _ in progress_log]
        assert currents == sorted(currents), "current 应单调递增"
        assert currents[-1] == 3, f"current 应走满到 3，实际: {currents[-1]}"

        # --- 断言提取结果 ---
        # train 保留 a（含 0 和 3 两个框），跳过 b；valid 保留 c（1 个框）
        assert result["total_images"] == 2, f"应保留 2 张图，实际 {result['total_images']}"
        assert result["total_boxes"] == 3, f"应保留 3 个框，实际 {result['total_boxes']}"

        # 重映射校验：a.txt 中 3->1, 0->0
        a_out = (output / "train" / "labels" / "a.txt").read_text(encoding="utf-8")
        out_classes = sorted(line.split()[0] for line in a_out.splitlines() if line.strip())
        assert out_classes == ["0", "1"], f"重映射结果异常: {out_classes}"

        # b.txt 不应出现在输出中
        assert not (output / "train" / "labels" / "b.txt").exists(), "非目标类别文件不应输出"

        print("✓ 进度回调与提取结果均符合预期")


if __name__ == "__main__":
    test_progress_callback_and_extract()
    print("全部断言通过 (๑•̀ㅂ•́)و✧")
