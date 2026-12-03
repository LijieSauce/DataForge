"""
图片数据集去重 - imagededup 最小实现冒烟测试

任务背景：
围网破损V2 训练集中存在大量"同一原图的不同变体"（镜像 / 灰度 / 缩放），
疑似数据增强导致的克隆重复，担心纳入训练拉低模型质量。在正式编写去重
清洗工具之前，先做本最小实现测试，用需求方人工确认的"已知答案"样例当
考卷，实测 imagededup 两种方法（PHash 感知哈希 / CNN 深度嵌入）的检出
能力，为后续正式去重方案选型提供依据。

样例考卷（3 组 7 张，均来自 输出/围网破损V2/images/train，关系由需求方
人工确认）：
- 组1（2 张）：一模一样 + 水平镜像
    3_jpg.rf.b38a3633abc5f6f936bcc25b37197a73.jpg
    3_jpg.rf.31253b2a6d82d2d3dabe1762d90db956.jpg
  考点：pHash 对镜像变换不鲁棒，预期可能漏检；CNN 预期能扛住
- 组2（2 张）：纯一模一样
    3HHgC_jpg.rf.d56aeca8e0a9bc0a1ede9e4651ef7f14.jpg
    3HHgC_jpg.rf.7bb3187e18043d85bd790f639e8868a7.jpg
  考点：基线题，两种方法都应检出
- 组3（3 张）：一模一样 + 灰度
    images-4_jpeg_jpg.rf.12fc83cc28ad2868dc6b200481780a5f.jpg
    images-4_jpeg_jpg.rf.20482fe24452ad7c658b1db2903b6167.jpg
    images-4_jpeg_jpg.rf.f8064b9589671d55aacd12d0d93c0b01.jpg
  考点：pHash 基于亮度信息，灰度化理论上不影响它，应能检出

测试方法：
1. 将 7 张样例图"只读复制"到 test/out/dedup_smoke/work_images/
   （imagededup 的 find_duplicates 按 image_dir 整目录扫描，因此需要
   一个只含样例图的工作目录；原数据集目录零改动、零删除）
2. PHash.find_duplicates：汉明距离阈值 10（imagededup 文档默认口径）
3. CNN：先用 encode_images 把 7 张图编码成嵌入向量（只算一次），
   再按三档余弦相似度阈值 0.9 / 0.85 / 0.8 复用同一份嵌入分别找重
   （0.9 为上轮实测对照基线；0.85/0.8 为放宽档，取自 imagededup 官方
   benchmarks 的近重复推荐区间 0.5~0.9）
4. 将 PHash 与三档 CNN 的配对结果与预期分组比对，控制台打印
   "检出/漏检"对照表，并对每一档做跨组误配检查（不同组的图被互相
   配对 = 阈值过松的误杀风险信号，正式选型的关键依据）
5. 用 PIL 将每组样例横向拼接成对比拼图，保存到 test/out/dedup_smoke/
   供人工目检

断言设计（观察与验证分离，避免把"预期可能失败"写成硬断言）：
- 组2、组3 的 PHash：硬断言（pHash 基线能力，检不出即测试失败）
- 组1 的 PHash：不做硬断言，仅打印观察结果（pHash 漏镜像属已知局限，
  漏检不是测试失败，而是本次测试要记录的实验数据）
- 组1 镜像与组2 基线的 CNN：硬断言要求在每一档阈值下都检出
  （放宽阈值只会更松，出现倒退即实现异常）
- 核心命题：至少存在一档候选阈值，使 CNN 3/3 组全检出且无跨组误配

预期结论：
- 若 0.85 或 0.8 档做到"3 组全检出且零跨组误配" -> 正式去重方案可单用 CNN
- 若三档都做不到 -> 正式方案转双方法并集策略（PHash 抓灰度、CNN 抓镜像）

测试输出固定保存在 test/out/dedup_smoke 下，结束后不删除，供人工目检
（与 test_negative_dataset_smoke / test_phone_dataset_smoke 的约定一致；
每次运行会先清空重建该目录，属测试自身产物，非数据集文件）。

注意：
1. 本测试真实联网：CNN 首次运行需下载 MobileNetV3-Small 预训练权重
   （约 10MB），缓存到用户目录的 torch hub 缓存，不在项目内落盘
2. 除 test/out/dedup_smoke 下的复制图与拼图外，不创建、不修改、不删除
   任何文件，不触碰 输出/围网破损V2
3. 运行方式（项目根目录下的 .venv 环境）：
   .venv\Scripts\python.exe test\test_dedup_smoke.py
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

# imagededup 是第三方库（依赖 PyTorch），由 .venv 环境提供
from imagededup.methods import CNN, PHash
from PIL import Image, ImageDraw, ImageFont

# 项目根目录（test/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 样例图源目录（只读，绝不修改其中任何文件）
SRC_DIR = PROJECT_ROOT / "输出" / "围网破损V2" / "images" / "train"
# 冒烟输出目录（固定放 test/out 下，测试后保留供人工目检）
OUT_DIR = PROJECT_ROOT / "test" / "out" / "dedup_smoke"
# 参与去重计算的工作图目录（样例图的只读复制体，imagededup 按目录扫描）
WORK_DIR = OUT_DIR / "work_images"

# PHash 汉明距离阈值（0~64，越小越严格；10 为 imagededup 文档默认口径）
PHASH_MAX_DISTANCE = 10
# CNN 余弦相似度阈值梯度：0.9 为上轮实测对照基线；0.85/0.8 为放宽档
# （imagededup 官方 benchmarks 的近重复推荐区间为 0.5~0.9；上轮实测 0.9 漏灰度对）
CNN_SIMILARITY_CANDIDATES = [0.9, 0.85, 0.8]

# 3 组已知答案样例：文件名与组内关系均由需求方人工确认，不做任何额外推测
SAMPLE_GROUPS = [
    {
        "name": "组1-镜像",
        "note": "一模一样+水平镜像",
        "files": [
            "3_jpg.rf.b38a3633abc5f6f936bcc25b37197a73.jpg",
            "3_jpg.rf.31253b2a6d82d2d3dabe1762d90db956.jpg",
        ],
    },
    {
        "name": "组2-完全相同",
        "note": "一模一样",
        "files": [
            "3HHgC_jpg.rf.d56aeca8e0a9bc0a1ede9e4651ef7f14.jpg",
            "3HHgC_jpg.rf.7bb3187e18043d85bd790f639e8868a7.jpg",
        ],
    },
    {
        "name": "组3-灰度",
        "note": "一模一样+灰度",
        "files": [
            "images-4_jpeg_jpg.rf.12fc83cc28ad2868dc6b200481780a5f.jpg",
            "images-4_jpeg_jpg.rf.20482fe24452ad7c658b1db2903b6167.jpg",
            "images-4_jpeg_jpg.rf.f8064b9589671d55aacd12d0d93c0b01.jpg",
        ],
    },
]


def short_name(fname: str) -> str:
    """把超长 Roboflow 文件名缩短为可读形式，便于控制台对齐展示。

    规则：保留前 14 字符 + ... + 末 12 字符（哈希尾巴），中间省略。
    """
    if len(fname) <= 30:
        return fname
    return fname[:14] + "..." + fname[-12:]


def expected_pairs_of_group(group: dict) -> list[tuple[str, str]]:
    """计算某组的"预期重复对"清单（组内两两配对，无向，文件名排序后成对）。

    组1/组2 为 2 张图 -> 1 对；组3 为 3 张图 -> 3 对。
    """
    files = group["files"]
    pairs: list[tuple[str, str]] = []
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            pairs.append(tuple(sorted((files[i], files[j]))))
    return pairs


def result_to_pairs(duplicates: dict) -> set[tuple[str, str]]:
    """把 imagededup find_duplicates 的返回值转为"无向配对集合"。

    imagededup 返回 {文件名: [与之重复的文件名列表]}，同一对关系会在
    两个方向的 key 下各出现一次，排序成对后天然去重，方便与预期比对。
    """
    pairs: set[tuple[str, str]] = set()
    for fname, dup_list in duplicates.items():
        for other in dup_list:
            pairs.add(tuple(sorted((fname, other))))
    return pairs


def group_hit_stats(group: dict, result_pairs: set[tuple[str, str]]) -> tuple[int, int, list]:
    """统计某组在某方法结果下的命中情况。

    返回 (组内预期对数, 实际检出对数, 漏检对列表)，
    漏检对列表元素为 (文件名A, 文件名B) 元组。
    """
    expected = expected_pairs_of_group(group)
    hit = [p for p in expected if p in result_pairs]
    missed = [p for p in expected if p not in result_pairs]
    return len(expected), len(hit), missed


def hit_verdict(e_total: int, e_hit: int, e_missed: list) -> str:
    """构造"命中数/总数 检出/漏检明细"格式的结论字符串（对照表用）。"""
    if e_hit == e_total:
        return f"{e_hit}/{e_total} 检出"
    detail = ",".join(short_name(a) + "<->" + short_name(b) for a, b in e_missed)
    return f"{e_hit}/{e_total} 漏检:{detail}"


def cross_group_pairs_of(result_pairs: set[tuple[str, str]]) -> list[tuple[str, str, int, int]]:
    """从配对结果里找出"跨组误配对"（两个文件分属不同样例组）。

    跨组误配 = 阈值过松把本不重复的不同图判成重复，是正式去重时的
    误杀风险信号；返回 [(文件A, 文件B, A所在组号, B所在组号)]。
    """
    # 文件名 -> 组号映射（样例文件名全局唯一，工作目录里也只有这 7 张图）
    fname_to_group: dict[str, int] = {}
    for idx, group in enumerate(SAMPLE_GROUPS, start=1):
        for fname in group["files"]:
            fname_to_group[fname] = idx
    cross: list[tuple[str, str, int, int]] = []
    for a, b in result_pairs:
        ga, gb = fname_to_group.get(a), fname_to_group.get(b)
        if ga is not None and gb is not None and ga != gb:
            cross.append((a, b, ga, gb))
    return cross


def load_cn_font(size: int):
    """尝试加载 Windows 自带中文字体（微软雅黑/黑体）用于拼图中文标注。

    全部失败时回退 PIL 内置默认字体（仅拉丁字符，中文会显示为方块，
    但 Windows 11 必有 msyh.ttc，实际几乎不会走到该回退分支）。
    """
    for name in ("msyh.ttc", "msyh.ttf", "simhei.ttf"):
        candidate = Path("C:/Windows/Fonts") / name
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def build_group_collage(group: dict, save_path: Path, verdict_phash: str, verdict_cnn: str) -> None:
    """把一组样例图横向拼接成对比拼图，顶部标题条写明组名、关系与两方法结论。

    结构：顶部 64px 标题条（黑字白底）+ 下方横向排开的等高缩略图，
    图间留 8px 白缝；统一缩放到高度 320px 便于肉眼对比。
    """
    target_h = 320  # 缩略图统一高度（像素）
    gap = 8         # 图片间与边距的留白（像素）
    bar_h = 64      # 顶部标题条高度（像素）

    imgs = []
    for fname in group["files"]:
        img = Image.open(WORK_DIR / fname).convert("RGB")
        # 等比缩放到统一高度，保持宽高比
        w = int(img.width * target_h / img.height)
        imgs.append(img.resize((w, target_h)))

    total_w = sum(im.width for im in imgs) + gap * (len(imgs) + 1)
    canvas = Image.new("RGB", (total_w, bar_h + target_h + gap), "white")
    draw = ImageDraw.Draw(canvas)
    font = load_cn_font(18)  # 标题条信息变长（含三档 CNN 结论摘要），字号 22->18 防止溢出画布
    title = f"{group['name']}  [{group['note']}]  |  PHash: {verdict_phash}  |  CNN: {verdict_cnn}"
    draw.text((gap, 18), title, fill="black", font=font)

    x = gap
    for im in imgs:
        canvas.paste(im, (x, bar_h))
        x += im.width + gap
    canvas.save(save_path)


class DedupSmokeTest(unittest.TestCase):
    """3 组已知重复样例 × 2 种检测方法的检出能力冒烟验证。"""

    @classmethod
    def setUpClass(cls):
        """一次性准备：重建输出目录、复制样例图、跑两种方法、打印对照表并生成拼图。

        两方法的完整结果存为类变量，供下方各 test_ 方法做断言。
        """
        # 1) 重建输出目录（清掉上次冒烟的产物，保证本次结果干净可复现）
        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)

        # 2) 把 7 张样例图只读复制进工作目录（原数据集零改动）
        copied: set[str] = set()
        for group in SAMPLE_GROUPS:
            for fname in group["files"]:
                if fname in copied:
                    continue  # 组间理论上不重复，此处防御性去重
                src = SRC_DIR / fname
                if not src.exists():
                    raise FileNotFoundError(f"样例图不存在，请核对路径: {src}")
                shutil.copy2(src, WORK_DIR / fname)
                copied.add(fname)
        print(f"\n[准备] 已复制 {len(copied)} 张样例图到 {WORK_DIR}")

        # 3) 跑 PHash：感知哈希方法，快但对镜像/旋转类变换不鲁棒
        print(f"[PHash] 汉明距离阈值 = {PHASH_MAX_DISTANCE}，计算中...")
        cls.phash_result = PHash().find_duplicates(
            image_dir=str(WORK_DIR), max_distance_threshold=PHASH_MAX_DISTANCE
        )

        # 4) 跑 CNN：深度嵌入方法，首次运行会联网下载 MobileNetV3-Small 权重。
        #    嵌入只编码一次，三档阈值复用同一份嵌入分别找重，避免重复推理
        print("[CNN] 生成嵌入中（首次运行需联网下载权重）...")
        cnn = CNN()
        cls.cnn_embeddings = cnn.encode_images(image_dir=str(WORK_DIR))
        cls.cnn_results: dict[float, set] = {}  # {阈值: 该档无向配对集合}
        for thr in CNN_SIMILARITY_CANDIDATES:
            dup = cnn.find_duplicates(
                encoding_map=cls.cnn_embeddings, min_similarity_threshold=thr
            )
            cls.cnn_results[thr] = result_to_pairs(dup)

        # 5) PHash 结果转无向配对集合，供对照表与断言共用
        cls.phash_pairs = result_to_pairs(cls.phash_result)

        print("=" * 72)
        print(" 检出对照表（对 = 组内两两配对；组1/组2 各 1 对，组3 有 3 对）")
        print("-" * 72)
        print(" [PHash] 汉明距离阈值 = 10")
        for group in SAMPLE_GROUPS:
            e_total, e_hit, e_missed = group_hit_stats(group, cls.phash_pairs)
            print(f"   {group['name']}: {hit_verdict(e_total, e_hit, e_missed)}")
        for thr in CNN_SIMILARITY_CANDIDATES:
            pairs = cls.cnn_results[thr]
            print(f" [CNN] 余弦相似度阈值 = {thr:.2f}")
            for group in SAMPLE_GROUPS:
                e_total, e_hit, e_missed = group_hit_stats(group, pairs)
                print(f"   {group['name']}: {hit_verdict(e_total, e_hit, e_missed)}")
            # 跨组误配检查：阈值过松时不同组的图可能被互相配对，是误杀风险信号
            cross = cross_group_pairs_of(pairs)
            cross_text = "无" if not cross else ";".join(
                f"{short_name(a)}<->{short_name(b)}(组{ga}-组{gb})" for a, b, ga, gb in cross
            )
            print(f"   跨组误配: {cross_text}")
        print("=" * 72)

        # 6) 生成每组拼图，供人工目检（PHash 结论 + CNN 三档摘要写在标题条上）
        for idx, group in enumerate(SAMPLE_GROUPS, start=1):
            e_total, e_hit, _ = group_hit_stats(group, cls.phash_pairs)
            vp = f"{e_hit}/{e_total} " + ("OK" if e_hit == e_total else "MISS")
            cnn_summary = " ".join(
                f"{thr:.2f}->{group_hit_stats(group, cls.cnn_results[thr])[1]}/{group_hit_stats(group, cls.cnn_results[thr])[0]}"
                for thr in CNN_SIMILARITY_CANDIDATES
            )
            save_path = OUT_DIR / f"group{idx}_{group['name'].split('-')[0]}.png"
            build_group_collage(group, save_path, vp, cnn_summary)
            print(f"[拼图] 已保存 {save_path}")

    def test_group2_phash_detects_identical(self):
        """组2（一模一样）：PHash 必须检出全部 1 对（基线能力）。"""
        e_total, e_hit, e_missed = group_hit_stats(SAMPLE_GROUPS[1], self.phash_pairs)
        self.assertEqual(
            e_hit, e_total,
            f"PHash 漏检组2（一模一样基线题）：{e_missed}，阈值 {PHASH_MAX_DISTANCE} 过严或实现异常",
        )

    def test_cnn_baseline_and_mirror_hit_at_every_threshold(self):
        """组1 镜像 + 组2 基线：CNN 在每一档阈值下都必须检出。

        放宽阈值只会让检出变松（召回只会升不会降），若在低阈值档反而
        漏检镜像/基线对，说明实现异常而非阈值问题。
        """
        for thr in CNN_SIMILARITY_CANDIDATES:
            for gi in (0, 1):  # 组1=镜像考题, 组2=基线考题
                group = SAMPLE_GROUPS[gi]
                e_total, e_hit, e_missed = group_hit_stats(group, self.cnn_results[thr])
                self.assertEqual(
                    e_hit, e_total,
                    f"CNN@{thr:.2f} 漏检 {group['name']}: {e_missed}（镜像/基线不应随阈值放宽而倒退）",
                )

    def test_cnn_some_threshold_covers_all_groups_without_cross_mismatch(self):
        """核心命题：至少存在一档候选阈值，CNN 3/3 组全检出且无跨组误配。

        通过 -> 正式去重方案可单用 CNN（选该档阈值）；
        失败 -> 正式方案转双方法并集策略（PHash 抓灰度、CNN 抓镜像）。
        """
        qualified = []
        for thr in CNN_SIMILARITY_CANDIDATES:
            pairs = self.cnn_results[thr]
            all_hit = all(
                group_hit_stats(g, pairs)[1] == group_hit_stats(g, pairs)[0]
                for g in SAMPLE_GROUPS
            )
            if all_hit and not cross_group_pairs_of(pairs):
                qualified.append(thr)
        self.assertTrue(
            qualified,
            "三档阈值无一能做到'3 组全检出且无跨组误配'（各档明细见对照表），"
            "若复现稳定则正式方案应转双方法并集策略",
        )
        print(f"\n[核心命题] 合格阈值档: {qualified} -> 正式去重可单用 CNN")

    def test_group3_phash_detects_grayscale(self):
        """组3（灰度）：PHash 必须检出全部 3 对（pHash 基于亮度，灰度不应影响）。"""
        e_total, e_hit, e_missed = group_hit_stats(SAMPLE_GROUPS[2], self.phash_pairs)
        self.assertEqual(
            e_hit, e_total,
            f"PHash 漏检组3（灰度变体）：{e_missed}，若复现稳定则需下调阈值或换方法",
        )

    def test_group1_phash_mirror_observation(self):
        """组1（镜像）：PHash 仅做观察记录，不做硬断言。

        pHash 对镜像不鲁棒属已知局限，漏检是本次要记录的实验数据，
        不构成测试失败；这里把事实写进测试报告供方案选型参考。
        """
        e_total, e_hit, e_missed = group_hit_stats(SAMPLE_GROUPS[0], self.phash_pairs)
        if e_hit == e_total:
            print(f"\n[观察] PHash 意外地检出了镜像组（{e_hit}/{e_total}），好于预期")
        else:
            print(f"\n[观察] PHash 漏检镜像组（{e_hit}/{e_total}），漏检对: {e_missed} —— 符合预期局限")


if __name__ == "__main__":
    unittest.main(verbosity=2)
