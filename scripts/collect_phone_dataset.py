"""
手机数据集（手机3）负样本与正样本采集驱动脚本

背景与动机：
手机3 数据集（E:\\item\\DataForge\\输出\\手机3，单类 cellphone，YOLO 格式）在
实际检测中出现顽固误检：把纸张、塑料板等任意长方形物体误识别为手机。根因是
该数据集 10013 张图全部为正样本（无一张空标签背景图），模型从未学过
"这些长方形的东西不是手机"。标准对策是补充背景负样本（含干扰物、不含目标类、
0 字节空标签），其次补充正样本规模。

本脚本只做"采集流程的编排驱动"，核心能力复用项目现有工具类与公开模型：
1. DatasetNetworkCollector（src/serve/dataset_network_collector.py）
   - PexelsDownloadBatch：Pexels API 按 "hand holding xxx" 手持词下载摄影图
     （负样本主力；Bing 搜索引擎爬取因 SEO 污染严重——小说封面/二次元图
     混入——已人工目检后否决废弃）
2. NegativeSampleBuilder（src/serve/NegativeSampleBuilder.py）
   - 从纯图片目录抽取负样本并入 YOLO 数据集（图片复制 + 0 字节空 txt +
     前缀防重名 + 8:2 划分 + 幂等）
3. CocoToYOLO / YOLOClassExtractor（src/serve/formatConversion、src/serve）
   - 正样本来源数据集的格式转换与"只保留手机类框"的类别过滤
4. ultralytics YOLO 预训练模型（yolov8n.pt，自动下载）
   - 清洗环节的自动质检：对每张候选负样本图推理，检出手机的图直接淘汰，
     用机器把关替代人工挑图（负样本绝不能混入真手机）

使用方式（子命令式，逐步执行，每一步均可独立重跑）：
    python scripts/collect_phone_dataset.py filter_coco      # COCO 严格筛 person 手持小物
    python scripts/collect_phone_dataset.py crawl_pexels     # Pexels 手持词爬取
    python scripts/collect_phone_dataset.py clean_negatives  # 清洗负样本池(转jpg/质检/去重)
    python scripts/collect_phone_dataset.py merge_negatives  # 抽负样本并入手机3
    python scripts/collect_phone_dataset.py merge_positives  # 正样本转换并入手机3
    python scripts/collect_phone_dataset.py audit            # 手机3 全库对账

重要约定：
1. 不修改任何工具类源码；不触碰手机3 的既有图片与标签、dataset.yaml 不变更
2. 负样本量 1500 ÷ 现有正样本 10013 ≈ 15%，落在 NegativeSampleBuilder 注释
   建议的 10%~30% 安全区内
3. 全部并入操作带前缀（neg_mix / pos_hf1 等），幂等可重跑
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

# 让中文输出在 Windows 控制台尽量不乱码（GBK 控制台下 print 中文会抛异常或乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 项目根目录（scripts/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 导入路径准备（两个都要加，缺一不可）：
# - SRC_ROOT：serve 工具包位于 src/serve，`from serve.xxx import ...` 需要它
# - PROJECT_ROOT：CocoToYOLO 内部写死 `from src.serve.formatConversion.BaseToYOLO
#   import BaseToYOLO`，按 src.serve 前缀导入，需要项目根在 sys.path
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from serve.dataset_network_collector import DatasetNetworkCollector
from serve.NegativeSampleBuilder import NegativeSampleBuilder
from serve.formatConversion.CocoToYOLO import CocoToYOLO
from serve.YOLOClassExtractor import YOLOClassExtractor

# ==================== 路径常量 ====================

# 手机3 目标数据集根目录（负样本与正样本的最终并入位置）
DATASET_ROOT = PROJECT_ROOT / "输出" / "手机3"
# 中间暂存根目录（下载原始图、清洗池、转换池都放这里，最终并入后可整体删除）
STAGING_ROOT = PROJECT_ROOT / "输出" / "手机3_补充采集"

# 本地 COCO 素材目录（完整包重新下载后的解压位置）
COCO_DL_DIR = STAGING_ROOT / "coco_dl"
COCO_EXTRACT_DIR = STAGING_ROOT / "coco_extracted"

# 负样本两个来源的原始目录（旧 Bing/桌面词 Pexels 池已废弃删除）
NEG_COCO_DIR = STAGING_ROOT / "neg_coco"      # COCO 严格重筛：person 手持小物
NEG_HAND_DIR = STAGING_ROOT / "neg_hand"      # Pexels 手持词下载池
# 负样本清洗池（格式统一转 jpg + 损坏过滤 + 自动质检淘汰含手机图 + 感知哈希去重）
NEG_CLEANED_DIR = STAGING_ROOT / "neg_cleaned"

# 正样本来源目录（HuggingFace 公开数据集，已下载到暂存区）
POS_SOURCES: List[Dict] = [
    {
        # MahekDharod/cellphone-detection-dataset（MIT 协议）
        # 解包后已是标准 YOLO 格式：images/ + labels/ + classes.txt（单类 cellphone）
        "tag": "pos_hf1",
        "dir": STAGING_ROOT / "hf_pos_extracted" / "annotated_data",
        # 手机类名的候选写法（用于在类别表里识别"手机"类，大小写不敏感）
        "phone_label_hints": ["cellphone", "cell phone", "mobile phone", "mobile", "smartphone", "phone"],
        # 最多并入张数（全部正样本来源合计目标约 500 张）
        "limit": 500,
    },
    {
        # harshdadiya-wappnet/phone_detection（Roboflow 导出 COCO 格式）
        # 特殊情况：该数据集的类别表存在两个"手机"拼写变体
        #   id 0 = "mobuile_phonw"（作者拼写错误）、id 1 = "mobile_phone"
        # 两个类都是手机，靠名字匹配会漏掉拼错的那个，因此显式按 id 指定
        "tag": "pos_hf2",
        "dir": STAGING_ROOT / "hf_pos_phone_detection",
        "phone_label_hints": ["cellphone", "cell phone", "mobile phone", "mobile", "smartphone", "phone"],
        # 显式手机类 id（优先于按名字匹配；两个 id 都映射为 YOLO 类 0）
        "phone_class_ids": [0, 1],
        "limit": 500,
    },
]
# 正样本格式转换的中间输出目录（保证并入前统一为"单类 cellphone 的 YOLO 格式"）
POS_CONVERTED_DIR = STAGING_ROOT / "pos_converted"

# ==================== 数量与划分常量 ====================

# 负样本目标入库总数（质量优先：宁少勿滥，约 1000 张干净的手持物图）
TARGET_NEGATIVE_COUNT = 1000
# 正样本目标入库总数（其次：补充规模）
TARGET_POSITIVE_COUNT = 500
# train:val 划分比例（与手机3 现状 81.5:18.5 接近的 8:2）
VAL_RATIO = 0.2
# 随机种子（固定后抽取结果可复现，重跑幂等）
SEED = 42
# 负样本统一前缀（NegativeSampleBuilder 防重名机制）
NEG_PREFIX = "neg_mix"

# ==================== 采集内容常量 ====================

# LibreYOLO 版 COCO val2017 自带的 YOLO 标签采用标准 0-based COCO 类顺序
# （已验证：id 67 框数与 cell phone 官方统计吻合）。存在该标签目录时
# 优先用它筛选，不再依赖较大的官方 annotations json 下载。
COCO_YOLO_CONFUSER_CLASS_IDS = {65, 73}  # 手持长方形小物：remote(65)、book(73)
# 0-based 顺序下的 cell phone 类 id
COCO_YOLO_PHONE_CLASS_ID = 67
# 0-based 顺序下的 person 类 id（手持场景要求图中有人）
COCO_YOLO_PERSON_CLASS_ID = 0
# 0-based 动物类 id 集合（需求方明确不要撸猫狗熊之类的图混进负样本）
COCO_YOLO_ANIMAL_CLASS_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
# 0-based 交通工具类 id 集合（需求方明确不要飞机/小汽车之类的图混进负样本）
COCO_YOLO_VEHICLE_CLASS_IDS = {1, 2, 3, 4, 5, 6, 7, 8}

# Pexels 手持词表（英文摄影图库精准词，"hand holding xxx" 方向直击需求方的
# 手持小物体负样本需求；真摄影图库无 SEO 污染，图质量可控）。
# 注意绝不能出现 "phone" 相关词——手持手机是正样本不是负样本。
PEXELS_KEYWORDS: List[str] = [
    "hand holding paper",
    "hand holding card",
    "hand holding document",
    "hand holding book",
    "hand holding remote control",
    "hand holding brochure",
    "hand holding menu",
    "hand holding folder",
    "hand holding envelope",
    "hand holding notebook",
]
# 每个 Pexels 手持关键词的下载量（10 词 x 100 = 1000 张池子）
PEXELS_PER_KEYWORD = 100


# ==================== 工具函数 ====================

def ensure_dir(path: Path) -> Path:
    """确保目录存在（不存在则创建），返回该目录路径"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_first(parent: Path, pattern: str) -> Optional[Path]:
    """在 parent 下按 glob 模式找第一个匹配文件，找不到返回 None"""
    matches = sorted(parent.glob(pattern))
    return matches[0] if matches else None


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """解压 zip 到指定目录（使用 python 内建 zipfile，避免 PowerShell 差异）"""
    import zipfile

    ensure_dir(dest_dir)
    print(f"解压 {zip_path.name} -> {dest_dir}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dest_dir)
    print("解压完成")


# ==================== 子命令：filter_coco ====================

def cmd_filter_coco(args) -> None:
    """从本地 COCO val2017 严格筛选"person 手持小物"负样本（不依赖官方 json）。

    筛选规则（针对需求方对旧版混杂图的反馈逐条收紧）：
    1. 图中必须同时含 person 与手持长方形小物（book/remote），
       且小物框中心落在某个 person 框内（"手持"的几何近似）
    2. 排除含 cell phone 实例的图（负样本绝不能混入真手机）
    3. 排除含任何动物实例的图（不要撸猫/狗熊）
    4. 排除含任何交通工具实例的图（不要飞机/小汽车）
    5. 只使用 LibreYOLO 自带的 YOLO 标签（类 id 已验证为标准 0-based 顺序）
    """
    # 自动定位解压后的图片目录与标签目录（LibreYOLO 包结构
    # coco-val2017/images/val2017 与 coco-val2017/labels/val2017）
    image_dir = find_first(COCO_EXTRACT_DIR, "**/images/val2017") or find_first(COCO_EXTRACT_DIR, "**/val2017")
    if image_dir is None:
        raise FileNotFoundError(f"在 {COCO_EXTRACT_DIR} 下找不到 val2017 图片目录，请先执行 prepare_coco")
    yolo_labels_dir = find_first(COCO_EXTRACT_DIR, "**/labels/val2017")
    if yolo_labels_dir is None:
        raise FileNotFoundError(f"在 {COCO_EXTRACT_DIR} 下找不到 YOLO 标签目录 labels/val2017")
    print(f"图片目录: {image_dir}")
    _filter_coco_by_yolo_labels(image_dir, yolo_labels_dir)


def _filter_coco_by_yolo_labels(image_dir: Path, labels_dir: Path) -> None:
    """基于 LibreYOLO 自带 YOLO 标签的"手持小物"严格筛选（详见 cmd_filter_coco 规则）。"""
    ensure_dir(NEG_COCO_DIR)
    chosen = scanned = 0
    for label_path in sorted(labels_dir.glob("*.txt")):
        scanned += 1
        # 解析 YOLO 标签：每行 "class_id cx cy w h"（cx cy w h 为归一化坐标）
        boxes = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                try:
                    class_id = int(float(parts[0]))
                    cx, cy, w, h = (float(v) for v in parts[1:5])
                except ValueError:
                    continue
                boxes.append((class_id, cx, cy, w, h))

        class_ids = {b[0] for b in boxes}
        # 排除项：手机 / 动物 / 交通工具（逐图硬排除，不满足立即跳过）
        if COCO_YOLO_PHONE_CLASS_ID in class_ids:
            continue
        if class_ids & COCO_YOLO_ANIMAL_CLASS_IDS:
            continue
        if class_ids & COCO_YOLO_VEHICLE_CLASS_IDS:
            continue

        # 命中条件：有人 + 有手持长方形小物 + 小物框中心落在某个 person 框内
        persons = [b for b in boxes if b[0] == COCO_YOLO_PERSON_CLASS_ID]
        small_items = [b for b in boxes if b[0] in COCO_YOLO_CONFUSER_CLASS_IDS]
        if not persons or not small_items:
            continue
        held = False
        for _, sx, sy, _, _ in small_items:
            for _, px, py, pw, ph in persons:
                if px - pw / 2 <= sx <= px + pw / 2 and py - ph / 2 <= sy <= py + ph / 2:
                    held = True
                    break
            if held:
                break
        if not held:
            continue

        # 标签主干名与图片主干名一致（COCO 命名 000000xxxxxx）
        image_path = find_first(image_dir, label_path.stem + ".*")
        if image_path is None:
            print(f"图片缺失，跳过: {label_path.stem}")
            continue
        destination = NEG_COCO_DIR / (label_path.stem + image_path.suffix.lower())
        if destination.exists():
            # 幂等：已复制过就跳过
            chosen += 1
            continue
        shutil.copy2(image_path, destination)
        chosen += 1
    print(f"严格手持筛选完成: 扫描 {scanned} 张标签，命中 {chosen} 张 person 手持小物图 -> {NEG_COCO_DIR}")


# ==================== 子命令：prepare_coco ====================

def cmd_prepare_coco(args) -> None:
    """校验并解压重新下载的完整 COCO val2017 包（图片 + 标注）。"""
    image_zip = find_first(COCO_DL_DIR, "val2017*.zip")
    annotation_zip = find_first(COCO_DL_DIR, "annotations*.zip")
    if image_zip is None or annotation_zip is None:
        raise FileNotFoundError(
            f"{COCO_DL_DIR} 下缺少 val2017.zip 或 annotations_trainval2017.zip，请先完成下载"
        )

    # 解压前用 zipfile 做完整性自检，避免再次踩"残缺包"的坑
    import zipfile

    for zip_path in (image_zip, annotation_zip):
        with zipfile.ZipFile(zip_path) as archive:
            bad_file = archive.testzip()
            if bad_file is not None:
                raise IOError(f"zip 包损坏（首个坏文件: {bad_file}）: {zip_path}")
        print(f"完整性校验通过: {zip_path.name}")

    extract_zip(image_zip, COCO_EXTRACT_DIR)
    extract_zip(annotation_zip, COCO_EXTRACT_DIR)


# ==================== 子命令：crawl_pexels ====================

def cmd_crawl_pexels(args) -> None:
    """用 DatasetNetworkCollector 从 Pexels 爬取"手持小物"负样本图。

    关键词全部为 "hand holding xxx" 手持方向（PEXELS_KEYWORDS），输出到
    NEG_HAND_DIR 池子。Pexels 是真摄影图库，无 SEO 污染，图质量可控。
    """
    ensure_dir(NEG_HAND_DIR)
    collector = DatasetNetworkCollector(output_dir=NEG_HAND_DIR, thread_count=5)

    for keyword in PEXELS_KEYWORDS:
        print("=" * 60)
        print(f"关键词: {keyword} | 目标 {PEXELS_PER_KEYWORD} 张")
        try:
            collector.PexelsDownloadBatch(query=keyword, count=PEXELS_PER_KEYWORD)
        except FileExistsError as error:
            print(f"编号冲突，停止爬取以保护已有文件: {error}")
            break
        except Exception as error:
            print(f"关键词 {keyword} 爬取异常，跳过: {error}")
            continue

    total = sum(1 for _ in NEG_HAND_DIR.glob("*"))
    print(f"Pexels 手持词爬取结束，neg_hand 目录共 {total} 张")


# ==================== 负样本清洗（clean_negatives 内部） ====================

def compute_average_hash(image, hash_size: int = 8) -> int:
    """计算图片的均值感知哈希（ahash），用于跨来源去重。

    步骤：缩放到 hash_size x hash_size 灰度图 -> 与全图均值比较 -> 位图整数。
    """
    import cv2
    import numpy as np

    small = cv2.resize(image, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    average = gray.mean()
    # 每个像素与均值比较，亮于均值为 1，组成 64 位整数
    bits = (gray > average).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """计算两个 64 位哈希的汉明距离（不同位数）"""
    return bin(hash_a ^ hash_b).count("1")


def load_phone_detector():
    """加载 COCO 预训练检测模型（yolov8n），用于自动质检淘汰含手机图。

    首次调用会自动下载约 6MB 的官方权重；下载失败时抛出异常，
    由调用方决定如何提示（此时需由用户提供本地权重路径）。
    """
    from ultralytics import YOLO

    return YOLO("yolov8n.pt")


def image_contains_phone(model, image_bgr, confidence: float = 0.25) -> bool:
    """用预训练模型判断一张图里是否出现了手机。

    COCO 80 类的 0-based 类 id：67 = cell phone。检出即淘汰——
    负样本绝不能含目标类，这是自动质检替代人工挑图的核心规则。
    """
    results = model.predict(image_bgr, verbose=False, conf=confidence)
    for box in results[0].boxes:
        if int(box.cls[0]) == COCO_YOLO_PHONE_CLASS_ID:
            return True
    return False


def cmd_clean_negatives(args) -> None:
    """清洗两个负样本来源目录，输出到统一清洗池 NEG_CLEANED_DIR。

    清洗规则：
    1. 只保留 jpg/jpeg/png（收集器可能产出 webp/gif/bmp，需统一）
    2. PIL 校验可打开；最小边 < 64px 的过小图丢弃（太糊的负样本无训练价值）
    3. 自动质检：预训练模型逐图推理，检出手机的图直接淘汰（核心把关）
    4. 全部转为 jpg（quality=95），统一扩展名方便 NegativeSampleBuilder 扫描
    5. 感知哈希去重：与池内已有图汉明距离 <= 3 视为近似重复，丢弃后到的
    6. 文件名统一 {来源标签}_{原文件名主干}.jpg，防不同来源重名
    """
    from PIL import Image

    ensure_dir(NEG_CLEANED_DIR)

    # 两个来源目录与它们的文件名标签（旧 Bing/桌面词池已废弃）
    source_map = {
        "hand": NEG_HAND_DIR,
        "coco": NEG_COCO_DIR,
    }

    # 自动质检模型全局加载一次（1000 张 CPU 推理约 1-2 分钟）
    print("加载自动质检模型（yolov8n 预训练）...")
    detector = load_phone_detector()

    # 池内已有文件的哈希集合（支持清洗命令自身幂等重跑）
    existing_hashes: List[int] = []
    for existing_file in NEG_CLEANED_DIR.glob("*.jpg"):
        try:
            with Image.open(existing_file) as image:
                existing_hashes.append(compute_average_hash(_to_bgr(image)))
        except Exception:
            continue
    print(f"清洗池已有 {len(existing_hashes)} 张，继续增量清洗")

    kept = skipped_bad = skipped_dup = skipped_phone = 0
    for tag, source_dir in source_map.items():
        if not source_dir.is_dir():
            print(f"来源目录不存在，跳过: {source_dir}")
            continue

        # 递归扫描来源目录下的全部图片
        images = [p for p in source_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")]
        print(f"来源 {tag}: 扫描到 {len(images)} 张")

        for source_path in images:
            try:
                # PIL 只做"可打开 + 尺寸"校验（损坏图与过小图在此淘汰）
                with Image.open(source_path) as image:
                    image.load()
                    width, height = image.size
                    if min(width, height) < 64:
                        skipped_bad += 1
                        continue
            except Exception:
                skipped_bad += 1
                continue

            try:
                # cv2 负责实际读取（质检、感知哈希与 jpg 落盘都用同一份数据）
                import cv2

                image_bgr = cv2.imread(str(source_path))
                if image_bgr is None:
                    skipped_bad += 1
                    continue
            except Exception:
                skipped_bad += 1
                continue

            # 自动质检：检出手机立即淘汰（人工逐图挑检的负担由此环节替代）
            try:
                if image_contains_phone(detector, image_bgr):
                    skipped_phone += 1
                    continue
            except Exception as error:
                # 质检环节出错宁可整批中止也不放过一张可疑图（保守策略）
                raise RuntimeError(f"自动质检失败于 {source_path}，请检查模型权重: {error}")

            # 感知哈希去重（与清洗池内全部已有图比较，近似重复即丢弃）
            digest = compute_average_hash(image_bgr)
            if any(hamming_distance(digest, other) <= 3 for other in existing_hashes):
                skipped_dup += 1
                continue

            destination = NEG_CLEANED_DIR / f"{tag}_{source_path.stem}.jpg"
            if destination.exists():
                # 幂等：同名已存在（前缀+原文件名相同），视为已清洗过
                existing_hashes.append(digest)
                kept += 1
                continue

            # 统一以 jpg quality=95 落盘（负样本不需要更高质量）
            import cv2

            cv2.imwrite(str(destination), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            existing_hashes.append(digest)
            kept += 1

    print("=" * 60)
    print(f"清洗完成: 新保留 {kept} / 损坏过小丢弃 {skipped_bad} / "
          f"质检检出手机淘汰 {skipped_phone} / 近似重复丢弃 {skipped_dup}")
    print(f"清洗池现有 {len(list(NEG_CLEANED_DIR.glob('*.jpg')))} 张 -> {NEG_CLEANED_DIR}")


def _to_bgr(pil_image):
    """PIL Image 转 OpenCV BGR 数组（供感知哈希统一使用 cv2 计算）"""
    import cv2
    import numpy as np

    rgb = pil_image.convert("RGB")
    array = np.array(rgb)
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


# ==================== 子命令：merge_negatives ====================

def cmd_merge_negatives(args) -> None:
    """从清洗池抽取负样本并入手机3（质量优先，不足目标数时全量并入并警告）。

    直接调用项目自带的 NegativeSampleBuilder：图片复制 + 0 字节空 txt +
    neg_mix 前缀 + 8:2 划分 + 幂等。
    """
    pool_size = len(list(NEG_CLEANED_DIR.glob("*.jpg")))
    if pool_size == 0:
        raise ValueError("清洗池为空，请先执行 filter_coco / crawl_pexels / clean_negatives")

    # 质量优先策略：池子不足目标数时不强凑，全量并入并给出占比提示
    if pool_size < TARGET_NEGATIVE_COUNT:
        print(f"警告: 清洗池 {pool_size} 张少于目标 {TARGET_NEGATIVE_COUNT} 张，将全量并入（宁少勿滥）")

    merge_total = min(TARGET_NEGATIVE_COUNT, pool_size)

    builder = NegativeSampleBuilder(
        source_dir=str(NEG_CLEANED_DIR),
        dataset_root=str(DATASET_ROOT),
        total=merge_total,
        prefix=NEG_PREFIX,
        val_ratio=VAL_RATIO,
        seed=SEED,
    )
    train_done, val_done, skipped = builder.build()
    print(f"负样本并入完成: train {train_done} / val {val_done} / 幂等跳过 {skipped}")


# ==================== 正样本转换与并入（merge_positives 内部） ====================

def detect_dataset_layout(source_dir: Path) -> str:
    """自动识别正样本源目录的数据格式。

    返回值：
    - "yolo": 标准 YOLO 结构（train/valid 或 images/labels）
    - "coco": COCO JSON 标注（存在 *_annotations.coco.json）
    - "unknown": 都不是
    """
    if find_first(source_dir, "**/*_annotations.coco.json") is not None:
        return "coco"
    # YOLO 结构判断：存在 classes.txt 或 data.yaml，且存在 labels 目录
    if (source_dir / "classes.txt").exists() or (source_dir / "data.yaml").exists():
        if (source_dir / "labels").is_dir() or (source_dir / "train").is_dir():
            return "yolo"
    if (source_dir / "images").is_dir() and (source_dir / "labels").is_dir():
        return "yolo"
    return "unknown"


def convert_coco_source(source_dir: Path, output_dir: Path, phone_label_hints: List[str],
                        phone_class_ids: Optional[List[int]] = None) -> Optional[Path]:
    """把 COCO 格式正样本源转换为"单类手机"的 YOLO 数据集。

    项目自带的 CocoToYOLO（BaseToYOLO）要求输入目录带 dataset.yaml 与
    train/val 目录；Roboflow 导出的 COCO 数据集缺 dataset.yaml，这里按
    其 _annotations.coco.json 的 categories 自动生成一个，再执行转换。

    Args:
        source_dir: COCO 格式源目录（train/valid/test 各自带 _annotations.coco.json）
        output_dir: 转换输出目录
        phone_label_hints: 手机类名的候选写法（按名字匹配用）
        phone_class_ids: 显式手机类 id 列表（优先于按名字匹配；用于处理
            类名拼写错误的特殊数据集，如 phone_detection 的 mobuile_phonw）

    Returns:
        转换输出目录；源里识别不到手机类时返回 None
    """
    annotation_json = find_first(source_dir, "**/*_annotations.coco.json")
    with open(annotation_json, "r", encoding="utf-8") as handle:
        coco = json.load(handle)

    # 在 categories 里确定要保留的手机类
    id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    if phone_class_ids:
        # 显式 id 模式：直接按 id 取类名，缺失的 id 报错提示
        missing_ids = [cid for cid in phone_class_ids if cid not in id_to_name]
        if missing_ids:
            raise ValueError(f"配置的 phone_class_ids {missing_ids} 不在数据集类别表中: {id_to_name}")
        keep_names = [id_to_name[cid] for cid in phone_class_ids]
    else:
        # 按名字匹配模式
        phone_name = _match_phone_label(list(id_to_name.values()), phone_label_hints)
        if phone_name is None:
            print(f"  COCO 源 {source_dir.name} 的类别 {list(id_to_name.values())} 中找不到手机类，跳过")
            return None
        keep_names = [phone_name]

    # Roboflow COCO 导出是 train/valid/test 三目录平铺在源根下；BaseToYOLO 按
    # input_path 找 train/val，因此把 annotation 所在目录（或源根）作为输入
    input_root = annotation_json.parent if (annotation_json.parent / "train").exists() else source_dir
    # 直接在输入根生成 BaseToYOLO 要求的 dataset.yaml（keep_labels 与 names 一致）
    ensure_dir(input_root)
    yaml_path = input_root / "dataset.yaml"
    yaml_path.write_text(
        f"train: train\nval: valid\nnc: {len(keep_names)}\nnames: {json.dumps(keep_names, ensure_ascii=False)}\n",
        encoding="utf-8",
    )

    ensure_dir(output_dir)
    converter = CocoToYOLO(input_path=str(input_root), output_path=str(output_dir), keep_labels=keep_names)
    converter.convert()

    # 保留的类不止一个但语义上全是"手机"（拼写变体等），把 YOLO 类 id 统一归并成 0
    if len(keep_names) > 1:
        _collapse_labels_to_single_class(output_dir)
    return output_dir


def _collapse_labels_to_single_class(yolo_dir: Path) -> None:
    """把 YOLO 数据集全部标签行的类 id 归并为 0。

    适用前提：转换时保留的全部类别在语义上都是同一个"手机"类
    （例如 mobuile_phonw / mobile_phone 两个拼写变体），归并后数据集
    成为严格的单类 cellphone 数据集。
    """
    collapsed_files = 0
    for label_path in yolo_dir.rglob("*.txt"):
        lines = label_path.read_text(encoding="utf-8").splitlines()
        new_lines = []
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            # 类 id 固定写 0，坐标部分原样保留
            parts[0] = "0"
            new_lines.append(" ".join(parts))
        label_path.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
        collapsed_files += 1
    print(f"  类别归并完成: {collapsed_files} 个标签文件统一为类 0")


def _match_phone_label(label_names: List[str], phone_label_hints: List[str]) -> Optional[str]:
    """在类别名列表里按候选关键词匹配手机类名（大小写与分隔符不敏感），找不到返回 None。

    normalize 规则：转小写、去掉空格/下划线/连字符，使 "Cell Phone"、
    "cell_phone"、"cellphone" 归一成同一个 key 参与比较。
    """
    def normalize(name: str) -> str:
        for separator in (" ", "_", "-"):
            name = name.replace(separator, "")
        return name.lower().strip()

    normalized = {normalize(name): name for name in label_names}
    for hint in phone_label_hints:
        if normalize(hint) in normalized:
            return normalized[normalize(hint)]
    return None


def convert_yolo_source(source_dir: Path, output_dir: Path, phone_label_hints: List[str]) -> Optional[Path]:
    """把 YOLO 格式正样本源规整为"单类 cellphone"数据集。

    - 单类（或 classes.txt 只有一个手机类名）直接原样返回源目录
    - 多类时用 YOLOClassExtractor 只保留手机类框并重映射为 0

    Returns:
        规整后的 YOLO 数据集目录；没有手机类时返回 None
    """
    # 确定 YOLO 源的 images/labels 根（可能是平铺结构或 train/valid 结构）
    if (source_dir / "images").is_dir():
        images_root = source_dir / "images"
        labels_root = source_dir / "labels"
    else:
        images_root = None
        labels_root = None
        for split in ("train", "valid", "val", "test"):
            if (source_dir / split / "images").is_dir():
                images_root = source_dir / split / "images"
                labels_root = source_dir / split / "labels"
                break
        if images_root is None:
            print(f"  YOLO 源 {source_dir.name} 找不到 images 目录，跳过")
            return None

    # 读取类别表（优先 classes.txt，其次 data.yaml 的 names）
    class_names: List[str] = []
    classes_txt = source_dir / "classes.txt"
    data_yaml = source_dir / "data.yaml"
    if classes_txt.exists():
        class_names = [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif data_yaml.exists():
        import yaml

        with open(data_yaml, "r", encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
        names_field = content.get("names") if isinstance(content, dict) else None
        if isinstance(names_field, list):
            class_names = [str(n) for n in names_field]
        elif isinstance(names_field, dict):
            # Roboflow 有时把 names 写成 {0: xxx} 字典形式
            class_names = [str(names_field[key]) for key in sorted(names_field)]

    if not class_names:
        # 没有类别表时无法确认是否单类，保守起见直接把所有标签当作手机类
        print(f"  YOLO 源 {source_dir.name} 无 classes.txt/data.yaml，按单类处理")
        return source_dir

    phone_name = _match_phone_label(class_names, phone_label_hints)
    if phone_name is None:
        print(f"  YOLO 源 {source_dir.name} 的类别 {class_names} 中找不到手机类，跳过")
        return None

    phone_id = class_names.index(phone_name)
    if len(class_names) == 1 and phone_id == 0:
        # 已经是单类手机数据集，无需转换
        return source_dir

    # 多类数据集：YOLOClassExtractor 只保留手机类框，重映射为 0
    extractor = YOLOClassExtractor(class_mapping={phone_id: 0})
    extractor.extract_dataset(source_dir=str(source_dir), output_dir=str(output_dir))
    return output_dir


def ingest_yolo_pairs(images_root: Path, labels_root: Path, dataset_root: Path,
                      prefix: str, limit: int, val_ratio: float, seed: int) -> tuple:
    """把一个"YOLO 图片+标签对"目录按前缀并入目标数据集（8:2 划分，上限 limit 张）。

    Returns:
        (train 入库数, val 入库数, 跳过数)
    """
    import random

    # 标签索引：递归建立 stem -> 标签路径映射（兼容两种目录结构：
    # labels 平铺 与 labels/train、labels/val 子目录，转换器输出后者）
    label_stem_map = {p.stem: p for p in labels_root.rglob("*.txt")}

    # 扫描全部图片，并要求存在对应标签文件（没有标签的图不入正样本）
    pairs = []
    for image_path in sorted(images_root.rglob("*")):
        if image_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        label_path = label_stem_map.get(image_path.stem)
        if label_path is not None:
            pairs.append((image_path, label_path))

    print(f"  发现图片标签对 {len(pairs)} 个")

    # 超过 limit 时按固定 seed 随机抽样，保证可复现
    if len(pairs) > limit:
        rng = random.Random(seed)
        pairs = rng.sample(pairs, limit)
        print(f"  超出上限，随机抽取 {limit} 个")

    # 8:2 划分
    val_count = round(len(pairs) * val_ratio)
    plan = [("train", pairs[: len(pairs) - val_count]), ("val", pairs[len(pairs) - val_count:])]

    train_done = val_done = skipped = 0
    for split, items in plan:
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        for source_image, source_label in items:
            new_image_name = f"{prefix}_{source_image.stem}{source_image.suffix.lower()}"
            destination_image = image_dir / new_image_name
            destination_label = label_dir / (Path(new_image_name).stem + ".txt")
            if destination_image.exists() or destination_label.exists():
                skipped += 1
                continue
            shutil.copy2(source_image, destination_image)
            shutil.copy2(source_label, destination_label)
            if split == "train":
                train_done += 1
            else:
                val_done += 1
    return train_done, val_done, skipped


def cmd_merge_positives(args) -> None:
    """把全部正样本源转换规整后并入手机3（合计上限 TARGET_POSITIVE_COUNT）。"""
    ensure_dir(POS_CONVERTED_DIR)

    total_train = total_val = total_skip = 0
    ingested = 0
    remaining_quota = TARGET_POSITIVE_COUNT

    for source_config in POS_SOURCES:
        source_dir = Path(source_config["dir"])
        if not source_dir.is_dir():
            print(f"正样本源不存在，跳过: {source_dir}")
            continue

        tag = source_config["tag"]
        print("=" * 60)
        print(f"正样本源 {tag}: {source_dir}")

        layout = detect_dataset_layout(source_dir)
        print(f"  识别格式: {layout}")

        # 转换/规整为单类 YOLO（显式 phone_class_ids 优先于按名字匹配）
        if layout == "coco":
            converted = convert_coco_source(
                source_dir, POS_CONVERTED_DIR / tag,
                source_config["phone_label_hints"],
                phone_class_ids=source_config.get("phone_class_ids"),
            )
        elif layout == "yolo":
            converted = convert_yolo_source(source_dir, POS_CONVERTED_DIR / tag, source_config["phone_label_hints"])
        else:
            print("  无法识别的格式，跳过")
            continue

        if converted is None:
            continue

        # 定位规整后数据集的图片与标签根目录
        if (converted / "images").is_dir():
            images_root = converted / "images"
            labels_root = converted / "labels"
        else:
            images_root = labels_root = None
            for split in ("train", "valid", "val", "test"):
                if (converted / split / "images").is_dir():
                    images_root = converted / split / "images"
                    labels_root = converted / split / "labels"
                    break
        if images_root is None:
            print("  转换输出中找不到 images 目录，跳过")
            continue

        # 并入（剩余配额控制总量约 500）
        train_done, val_done, skipped = ingest_yolo_pairs(
            images_root, labels_root, DATASET_ROOT,
            prefix=tag, limit=max(remaining_quota, 0), val_ratio=VAL_RATIO, seed=SEED,
        )
        total_train += train_done
        total_val += val_done
        total_skip += skipped
        ingested += train_done + val_done
        remaining_quota -= train_done + val_done
        print(f"  并入完成: train {train_done} / val {val_done} / 幂等跳过 {skipped}")

    print("=" * 60)
    print(f"正样本并入汇总: train {total_train} / val {total_val} / 幂等跳过 {total_skip} / 合计新增 {ingested}")


# ==================== 子命令：audit ====================

def cmd_audit(args) -> None:
    """手机3 全库对账：图片数=标签数、负样本（空标签）统计、yaml 完整性。"""
    from PIL import Image

    summary = {}
    for split in ("train", "val"):
        image_dir = DATASET_ROOT / "images" / split
        label_dir = DATASET_ROOT / "labels" / split
        images = [p for p in image_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        labels = list(label_dir.glob("*.txt"))

        # 标签文件名集合（主干），用于核对图片与标签一一对应
        label_stems = {p.stem for p in labels}
        missing_labels = [p.name for p in images if p.stem not in label_stems]
        empty_labels = sum(1 for p in labels if p.stat().st_size == 0)

        summary[split] = {
            "images": len(images),
            "labels": len(labels),
            "empty_labels(负样本)": empty_labels,
            "non_empty_labels(正样本)": len(labels) - empty_labels,
            "缺少标签的图片": len(missing_labels),
        }

    print("=" * 60)
    for split, info in summary.items():
        print(f"[{split}] {info}")
        if info["缺少标签的图片"] > 0:
            print(f"  前几张缺标签图片: {missing_labels[:5]}")

    # dataset.yaml 完整性：存在且仍是单类 cellphone
    yaml_path = DATASET_ROOT / "dataset.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert "cellphone" in yaml_text, "dataset.yaml 中缺少 cellphone 类别"
    print(f"dataset.yaml 校验通过（单类 cellphone）")
    print("=" * 60)
    total_images = sum(info["images"] for info in summary.values())
    total_neg = sum(info["empty_labels(负样本)"] for info in summary.values())
    print(f"全库图片总数: {total_images} | 负样本总数: {total_neg} | 负样本占比: {total_neg / max(total_images, 1) * 100:.1f}%")


# ==================== 命令行入口 ====================

def build_parser() -> argparse.ArgumentParser:
    """构建子命令解析器（每个子命令对应一个独立可重跑的流程步骤）"""
    parser = argparse.ArgumentParser(description="手机3 数据集负样本/正样本采集驱动脚本")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare_coco", help="校验并解压完整 COCO val2017 包")
    subparsers.add_parser("filter_coco", help="COCO 严格筛 person 手持小物负样本")
    subparsers.add_parser("crawl_pexels", help="Pexels 手持词爬取负样本")
    subparsers.add_parser("clean_negatives", help="清洗负样本池（转jpg/自动质检/去重）")
    subparsers.add_parser("merge_negatives", help="抽取负样本并入手机3（约1000张）")
    subparsers.add_parser("merge_positives", help="正样本转换并入手机3（约500张）")
    subparsers.add_parser("audit", help="手机3 全库对账")
    return parser


def main() -> None:
    """入口：解析子命令并分发到对应处理函数"""
    parser = build_parser()
    args = parser.parse_args()

    handlers = {
        "prepare_coco": cmd_prepare_coco,
        "filter_coco": cmd_filter_coco,
        "crawl_pexels": cmd_crawl_pexels,
        "clean_negatives": cmd_clean_negatives,
        "merge_negatives": cmd_merge_negatives,
        "merge_positives": cmd_merge_positives,
        "audit": cmd_audit,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
