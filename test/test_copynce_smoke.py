"""
CopyNCE 两段式 - 107 张考卷最小实现测试（测试先行）

历史定位：考卷的 7 张样例图已随数据集清理被删（数据集经人工审核清掉
大量重复后规模大幅缩减），样例缺失时本测试自动跳过（unittest skip），
保留作为 CopyNCE 两段式链路的验证记录。

任务背景：
mobilenet 全局嵌入存在系统性偏差（同类不同实例的围网图挤在一起）：
6508 张全量跑出 551 组卷入 6133 张，且随机 100 张考卷内部被 0.85 阈值
误判出 26 对重复。经开放调研确定采用第三代现成方案 CopyNCE
（ICCV 2025，官方权重免训练）构建两段式链路：
  Descriptor 全局嵌入粗筛（top-K 召回） -> Matcher 逐对副本判别（局部验证）
本测试在 107 张考卷（3 组样例 + 种子 42 的 100 张随机图，与前几轮同一
份考卷）上完整跑通链路，用数据验证 Matcher 能否"灭 26 对误配、保住
3 组真检出"。全绿后才允许在下一轮对接 deduplicator 集成。

链路（算法全部使用官方现成实现，零自研）：
1. 复制 107 张考卷图到 test/out 工作目录（原数据集零改动）
2. Descriptor（官方 ViT-S 权重 70.5 uAP）：cls_token 归一化嵌入
   （官方评估口径：Resize 224 bicubic + ToTensor + Normalize ImageNet）
3. 粗筛：每图 top-K=10 最近邻（排除自对）形成候选对
   （top-K 策略保证真重复对大概率入候选，同时控制 Matcher 推理规模）
4. Matcher（官方 ViT-S 权重 83.5 uAP / 75.4 RP90）：逐对输入
   (query, reference)，eval 模式输出已过 sigmoid 的 [B,2] 概率，
   取第 1 列（copy 类概率）作为副本置信分
5. 统计与断言：
   - 硬断言：cuda 设备；3 组样例 5 对全部检出（入候选 + Matcher 分 >= 0.5）
   - 观察：100 张随机图内部误配候选对数、Matcher 判定后残余数
     （对照上一代 mobilenet 的 26 对）、真对与候选对的分数分布

依赖说明：
- CopyNCE 官方仓库位于 lib/CopyNCE，权重位于 data/model
- 代码适配进现有 .venv（Python 3.11 + torch 2.7.1+cu118，官方为
  3.8 + torch 2.1；运行时兼容问题以实测为准，暴露即汇报）
- 本测试不联网（权重已下载）；真实数据集零改动；输出目录每次重建
"""

from __future__ import annotations

import json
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

# 项目根目录（test/ 的上一级）与 CopyNCE 官方仓库位置
PROJECT_ROOT = Path(__file__).resolve().parents[1]
COPYNCE_ROOT = PROJECT_ROOT / "lib" / "CopyNCE"

# CopyNCE 以 core.* 绝对导入组织代码，注入仓库根目录后即可复用官方全部实现
if str(COPYNCE_ROOT) not in sys.path:
    sys.path.insert(0, str(COPYNCE_ROOT))

import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from torchvision import transforms  # noqa: E402
from torchvision.transforms import InterpolationMode  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from core.configs import __default_config_factory__  # noqa: E402
from core.models.build import build_paired_copy_detector, build_copy_descriptor  # noqa: E402
from core.utils.serialization import load_weights  # noqa: E402

# 样例图源目录（只读，绝不修改其中任何文件）
SRC_DIR = PROJECT_ROOT / "输出" / "围网破损V2" / "images" / "train"
# 考卷输出目录（固定放 test/out 下，每次运行清空重建）
WORK_DIR = PROJECT_ROOT / "test" / "out" / "copynce_smoke" / "work_images"
# 配对报告输出目录（拼图长图 + 清单 json，供需求方目检）
OUT_DIR = PROJECT_ROOT / "test" / "out" / "copynce_smoke"

# 官方权重路径（data/model）
DESCRIPTOR_WEIGHTS = PROJECT_ROOT / "data" / "model" / "descriptor_vits_224.pth.tar"
MATCHER_WEIGHTS = PROJECT_ROOT / "data" / "model" / "matcher_vits_224.pth.tar"

# 误配诊断抽样配置（与前几轮考卷完全一致，保证可比性）
RANDOM_SEED = 42
RANDOM_COUNT = 100
# 粗筛 top-K：每图召回最近 K 个邻居（排除自对）
TOP_K = 10
# Matcher 副本判定的初步分界（sigmoid 概率 0.5 = 二分类自然分界；
# 正式阈值待考卷分数分布数据出来后在下一轮对接中确定）
MATCHER_DECISION_TH = 0.5

# 3 组已知答案样例（与前几轮考卷同一份，关系由需求方人工确认）
SAMPLE_GROUPS = [
    {
        "name": "组1-镜像",
        "files": [
            "3_jpg.rf.b38a3633abc5f6f936bcc25b37197a73.jpg",
            "3_jpg.rf.31253b2a6d82d2d3dabe1762d90db956.jpg",
        ],
    },
    {
        "name": "组2-完全相同",
        "files": [
            "3HHgC_jpg.rf.d56aeca8e0a9bc0a1ede9e4651ef7f14.jpg",
            "3HHgC_jpg.rf.7bb3187e18043d85bd790f639e8868a7.jpg",
        ],
    },
    {
        "name": "组3-灰度",
        "files": [
            "images-4_jpeg_jpg.rf.12fc83cc28ad2868dc6b200481780a5f.jpg",
            "images-4_jpeg_jpg.rf.20482fe24452ad7c658b1db2903b6167.jpg",
            "images-4_jpeg_jpg.rf.f8064b9589671d55aacd12d0d93c0b01.jpg",
        ],
    },
]

# 允许处理的图片扩展名
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# 官方评估口径的预处理（CopyDatasetMatchingEval / CopyDatasetDescriptorEval 同款，
# 评估时无任何增强）：Resize 224 双三次 -> ToTensor -> ImageNet 归一化
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def load_official_weights(model, weights_path: Path):
    """加载官方 checkpoint 到模型（兼容 torch 2.6+ 的 weights_only 默认值变化）。

    官方 Checkpointer 依赖分布式 rank，本测试直接复用官方 load_weights
    （去 module. 前缀 + strict=False，加载缺失/多余的 key 会打印出来）。
    """
    try:
        checkpoint = torch.load(weights_path, map_location="cpu")
    except Exception:
        # torch 2.6+ 默认 weights_only=True；官方权重为可信来源，回退完整加载
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    # 官方 checkpoint 顶层为 {'model': 权重字典, 'epoch': int}，
    # 与官方 Checkpointer.load 的调用姿势一致，传 key="model" 取出权重本体
    load_weights(model, checkpoint, key="model")


def build_model_by_arch(arch: str, weights_path: Path):
    """按官方配置构建模型并加载官方权重。

    cfg 直接由官方默认配置工厂合并而来（matching -> Matcher，
    descriptor -> Descriptor），与官方 eval 入口的构建口径一致。
    """
    cfg = OmegaConf.merge(__default_config_factory__[arch], OmegaConf.create({}))
    if arch == "matching":
        model = build_paired_copy_detector(cfg)
    else:
        model = build_copy_descriptor(cfg)
    load_official_weights(model, weights_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise AssertionError(
            f"检测到设备为 {device}，不是 cuda！禁止在 CPU 上跑 CopyNCE 链路"
        )
    model = model.to(device)
    model.eval()
    return model, cfg, device


@torch.no_grad()
def embed_with_descriptor(model, device, image_paths):
    """用官方 Descriptor 以评估口径批量嵌入图片，返回 L2 归一化特征矩阵。

    特征取 encoder 的 cls_token（官方 eval_des 的默认 key），
    与官方 des_postprocessor 同款做 L2 归一化。
    """
    feats = []
    batch_size = 64
    for start in range(0, len(image_paths), batch_size):
        batch = torch.stack(
            [EVAL_TRANSFORM(Image.open(p).convert("RGB")) for p in image_paths[start:start + batch_size]]
        ).to(device)
        output = model({"images": batch})
        cls_token = output["cls_token"]
        cls_token = torch.nn.functional.normalize(cls_token, dim=1, p=2)
        feats.append(cls_token.cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def score_pairs_with_matcher(model, device, pairs):
    """用官方 Matcher 逐批判别候选对，返回每对的副本概率。

    Matcher 前向输入 {"queries", "references"}，eval 模式下官方 head
    已对分类输出做 sigmoid；输出形状 [B,2] 时取第 1 列（copy 类概率），
    其他形状（如 [B,1]）则直接 squeeze 使用。
    """
    probs = []
    batch_size = 64
    for start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[start:start + batch_size]
        queries = torch.stack([EVAL_TRANSFORM(Image.open(a).convert("RGB")) for a, _ in batch_pairs]).to(device)
        references = torch.stack([EVAL_TRANSFORM(Image.open(b).convert("RGB")) for _, b in batch_pairs]).to(device)
        output = model({"queries": queries, "references": references})
        preds = output["preds"]
        if preds.dim() == 2 and preds.size(1) == 2:
            pair_prob = preds[:, 1]
        else:
            pair_prob = preds.reshape(preds.size(0), -1)[:, -1]
        probs.append(pair_prob.cpu())
    return torch.cat(probs, dim=0)


def quantiles_str(values, name: str) -> str:
    """把一组分数的 min/25%/中位/75%/max 汇总为可读字符串（诊断打印用）。"""
    if len(values) == 0:
        return f"{name}: 无样本"
    t = torch.tensor(values, dtype=torch.float32)
    q = torch.quantile(t, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    return (
        f"{name}: min={q[0]:.4f} 25%={q[1]:.4f} 中位={q[2]:.4f} "
        f"75%={q[3]:.4f} max={q[4]:.4f} (n={len(values)})"
    )


def load_cn_font(size: int):
    """加载 Windows 中文字体（微软雅黑/黑体）用于报告标注，全失败回退默认字体。"""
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


def short_display(fname: str) -> str:
    """文件名显示缩写：保留主体词前 12 字符与 rf 哈希前 10 位，便于图上对应。"""
    if ".rf." in fname:
        head, tail = fname.split(".rf.", 1)
        hash_part = tail.split(".")[0][:10]
        return f"{head[:12]}~{hash_part}"
    return fname[:24]


def build_pairs_report(rows, all_paths, save_path: Path):
    """把配对清单拼成可视化报告长图：每行一对（左A右B）+ 归类标注条。

    rows: [(标签, 文件A名, 文件B名, Matcher概率)]，按传入顺序排列；
    缩略图统一高度 180px 等比缩放，样例真对绿标、随机残余对黄标。
    """
    thumb_h = 180   # 缩略图统一高度（像素）
    bar_h = 26      # 每行标注条高度（像素）
    gap = 6         # 元素间距（像素）
    margin = 8      # 页边距（像素）
    header_h = 56   # 报告表头高度（像素）

    font = load_cn_font(14)
    title_font = load_cn_font(18)

    rendered_rows = []
    max_row_w = 0
    for tag, a, b, prob in rows:
        thumbs = []
        for fname in (a, b):
            img = Image.open(all_paths[fname]).convert("RGB")
            w = int(img.width * thumb_h / img.height)
            thumbs.append(img.resize((w, thumb_h)))
        rendered_rows.append((tag, a, b, prob, thumbs))
        row_w = margin + sum(t.width for t in thumbs) + gap + margin
        max_row_w = max(max_row_w, row_w)

    total_h = header_h + sum(bar_h + thumb_h + gap for _ in rendered_rows) + margin
    canvas = Image.new("RGB", (max_row_w, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 14),
        f"CopyNCE 配对报告  Matcher>={MATCHER_DECISION_TH}  共 {len(rows)} 对"
        f"（绿=样例真对 黄=随机图判定为重复的配对）",
        fill="black", font=title_font,
    )

    y = header_h
    for tag, a, b, prob, thumbs in rendered_rows:
        color = (0, 150, 0) if tag.startswith("样例") else (200, 140, 0)
        draw.text(
            (margin, y + 4),
            f"[{tag}] prob={prob:.4f}  {short_display(a)} <-> {short_display(b)}",
            fill=color, font=font,
        )
        y += bar_h
        x = margin
        for t in thumbs:
            canvas.paste(t, (x, y))
            x += t.width + gap
        y += thumb_h + gap

    canvas.save(save_path)


class CopyNCEExamTest(unittest.TestCase):
    """CopyNCE 两段式链路 107 张考卷验证。"""

    @classmethod
    def setUpClass(cls):
        """完整链路一次性跑通：复制考卷 -> Descriptor 嵌入 -> top-K 粗筛 -> Matcher 判别 -> 统计。

        样例图已随数据集清理被删时，本测试优雅跳过（保留链路验证记录，
        不作为失败报告）。
        """
        # 0) 历史定位检测：考卷样例缺失则跳过（不重建输出目录、不白跑链路）
        missing_samples = [
            fname
            for group in SAMPLE_GROUPS
            for fname in group["files"]
            if not (SRC_DIR / fname).exists()
        ]
        if missing_samples:
            total = sum(len(g["files"]) for g in SAMPLE_GROUPS)
            raise unittest.SkipTest(
                f"考卷样例图缺失 {len(missing_samples)}/{total} 张"
                f"（如 {missing_samples[0]}），已随数据集清理被删；"
                f"本测试保留为 CopyNCE 两段式链路的验证记录"
            )

        # 1) 重建工作目录并复制 107 张考卷图（7 张样例 + 种子 42 的 100 张随机图）
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        for group in SAMPLE_GROUPS:
            for fname in group["files"]:
                src = SRC_DIR / fname
                if not src.exists():
                    raise FileNotFoundError(f"样例图不存在，请核对路径: {src}")
                shutil.copy2(src, WORK_DIR / fname)
        all_names = {
            f.name for f in SRC_DIR.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        }
        sample_names = {fname for g in SAMPLE_GROUPS for fname in g["files"]}
        candidates = sorted(all_names - sample_names)
        if len(candidates) < RANDOM_COUNT:
            raise RuntimeError(f"可抽样图片不足 {RANDOM_COUNT} 张（实际 {len(candidates)}）")
        cls.random_names = sorted(random.Random(RANDOM_SEED).sample(candidates, RANDOM_COUNT))
        for fname in cls.random_names:
            shutil.copy2(SRC_DIR / fname, WORK_DIR / fname)
        all_files = sorted(f.name for f in WORK_DIR.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        cls.all_paths = {f: WORK_DIR / f for f in all_files}
        print(f"\n[准备] 考卷共 {len(all_files)} 张（7 样例 + {len(cls.random_names)} 随机）")

        # 2) 构建两个官方模型（内部含 cuda 硬断言）
        print("[模型] 构建 Descriptor（官方权重 70.5 uAP）...")
        cls.descriptor, cls.des_cfg, cls.device = build_model_by_arch("descriptor", DESCRIPTOR_WEIGHTS)
        print("[模型] 构建 Matcher（官方权重 83.5 uAP / 75.4 RP90）...")
        cls.matcher, cls.mat_cfg, _ = build_model_by_arch("matching", MATCHER_WEIGHTS)

        # 3) Descriptor 嵌入全部考卷图
        print(f"[嵌入] Descriptor 编码 {len(all_files)} 张...")
        cls.feats = embed_with_descriptor(cls.descriptor, cls.device, [cls.all_paths[f] for f in all_files])
        cls.feat_index = {f: i for i, f in enumerate(all_files)}

        # 4) top-K 粗筛：每图取最近 K 个邻居（排除自对），成无向候选对集合
        sim = cls.feats @ cls.feats.t()
        sim.fill_diagonal_(-1.0)  # 排除自对
        cand_pairs = set()
        for i in range(len(all_files)):
            topk = torch.topk(sim[i], k=TOP_K).indices.tolist()
            for j in topk:
                cand_pairs.add(tuple(sorted((all_files[i], all_files[j]))))
        cls.cand_pairs = sorted(cand_pairs)
        print(f"[粗筛] top-{TOP_K} 召回候选对: {len(cls.cand_pairs)} 对")

        # 5) Matcher 逐对判别
        print(f"[验证] Matcher 判别 {len(cls.cand_pairs)} 对...")
        cls.pair_probs = score_pairs_with_matcher(
            cls.matcher, cls.device,
            [(str(cls.all_paths[a]), str(cls.all_paths[b])) for a, b in cls.cand_pairs],
        )

        # 6) 统计：样例真对 vs 随机图内部候选（对照上一代 mobilenet 的 26 对误配）
        random_set = set(cls.random_names)
        cls.sample_group_stats = {}
        true_pair_probs = []
        for group in SAMPLE_GROUPS:
            files = group["files"]
            pairs = [tuple(sorted((files[i], files[j])))
                     for i in range(len(files)) for j in range(i + 1, len(files))]
            hit_info = []
            for pair in pairs:
                if pair in set(cls.cand_pairs):
                    idx = cls.cand_pairs.index(pair)
                    prob = float(cls.pair_probs[idx])
                    true_pair_probs.append(prob)
                    hit_info.append((pair, prob))
                else:
                    hit_info.append((pair, None))
            cls.sample_group_stats[group["name"]] = hit_info

        cls.random_intra = [
            (cls.cand_pairs[i], float(cls.pair_probs[i]))
            for i, (a, b) in enumerate(cls.cand_pairs)
            if a in random_set and b in random_set
        ]
        random_residual = [p for _, p in cls.random_intra if p >= MATCHER_DECISION_TH]

        # 7) 诊断报告打印
        print("=" * 64)
        print(" CopyNCE 两段式考卷报告")
        print("-" * 64)
        for name, hit_info in cls.sample_group_stats.items():
            detail = ", ".join(
                f"{a.split('.rf.')[1][:8]}<->{b.split('.rf.')[1][:8]}={('%.4f' % p) if p is not None else '未入候选'}"
                for (a, b), p in hit_info
            )
            print(f" {name}: {detail}")
        print("-" * 64)
        print(quantiles_str(true_pair_probs, "样例真对 Matcher 概率"))
        print(quantiles_str([p for _, p in cls.random_intra], "随机图内部候选 Matcher 概率"))
        print(f" 随机图内部候选对: {len(cls.random_intra)} 对；"
              f"Matcher>={MATCHER_DECISION_TH} 判定为重复的残余: {len(random_residual)} 对"
              f"（上一代 mobilenet 全嵌套路误配 26 对）")
        print("=" * 64)

        # 8) 配对可视化：判定为重复的配对拼图报告 + 清单落盘（供需求方目检）
        #    样例真对在前（绿标），随机图残余对按概率降序在后（黄标）
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        for name, hit_info in cls.sample_group_stats.items():
            for (a, b), p in hit_info:
                rows.append((f"样例真对-{name}", a, b, float(p) if p is not None else -1.0))
        for pair, prob in sorted(cls.random_intra, key=lambda x: -x[1]):
            if prob >= MATCHER_DECISION_TH:
                rows.append(("随机图残余对", pair[0], pair[1], prob))
        report_path = OUT_DIR / "pairs_report.png"
        build_pairs_report(rows, cls.all_paths, report_path)
        json_path = OUT_DIR / "pairs.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "matcher_decision_threshold": MATCHER_DECISION_TH,
                    "top_k": TOP_K,
                    "rows": [
                        {"tag": tag, "a": a, "b": b, "prob": prob}
                        for tag, a, b, prob in rows
                    ],
                },
                f, ensure_ascii=False, indent=2,
            )
        print(f"[配对报告] 共 {len(rows)} 对已保存: {report_path}")
        print(f"[配对清单] {json_path}")
        for tag, a, b, prob in rows:
            print(f"   [{tag}] prob={prob:.4f}  {a} <-> {b}")

    def test_gpu_device_is_cuda(self):
        """设备硬断言：Descriptor 与 Matcher 都必须运行在 cuda 上（不准 CPU）。"""
        self.assertEqual(self.device.type, "cuda", "禁止 CPU 跑 CopyNCE 链路！")
        self.assertEqual(next(self.matcher.parameters()).device.type, "cuda")

    def test_sample_groups_detected(self):
        """检出硬断言：3 组样例的全部真对都入候选且 Matcher 概率 >= 0.5。"""
        for name, hit_info in self.sample_group_stats.items():
            for pair, prob in hit_info:
                self.assertIsNotNone(
                    prob,
                    f"{name} 的真对 {pair} 未进入 top-{TOP_K} 候选（Descriptor 召回失败）",
                )
                self.assertGreaterEqual(
                    prob, MATCHER_DECISION_TH,
                    f"{name} 的真对 {pair} Matcher 概率 {prob:.4f} < {MATCHER_DECISION_TH}"
                    f"（局部验证误杀真副本）",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
