"""
开关门分类数据集采集与合并脚本

背景与动机：
分类任务需要「开门 / 关门」两类图像（目录：E:\\item\\DataForge\\数据集\\开关门，
类别即文件夹名，ImageFolder 风格）。现有数据为图片站爬取的高清大图，
开门 992 张、关门 300 张，关门类明显不足。为此引入 DeepDoors 系列
公开数据集（RealSense D435 采集，480x640，RGB-D 配对）扩充规模：

1. DeepDoors v1（本地已有，官方名 Door Detection & Classification Dataset）
   源目录：E:\\item\\DataForge\\数据集\\Door Detection and Classification
           \\Door Classification\\OriginalSize\\RGB\\{train,val,test}\\{Open,Closed,Semi}
   共 1206 张 RGB（train 1086 / val 60 / test 60）。取 OriginalSize（全场景
   480x640 视角）而非 Cropped（296x630 门体特写）：一是与现有照片站全场景
   大图域更接近，二是两套是同一批图，同时合并会造成同图双份、train/val
   划分时数据泄漏。

2. DeepDoors2（v2，Google Drive 官方发布，论文 SN Applied Sciences 2021）
   总量 3000 张 RGB：1000 closed / 1000 open / 1000 semi-open，
   结构 RGB/{Test,Train,Val}/{Closed,Open,Semi-open}。
   原始发布地址（README 内）：
   https://drive.google.com/drive/folders/1SxVKeJ9RBcoJXHSHw-LWaLGG07BZT-b5
   仅取 RGB 子集，不取 Depth（现有数据为纯 RGB 分类，深度图用不上）。

类别映射规则（用户约定）：
    Open（开门）、Semi / Semi-open（半开） -> 开门
    Closed（关门）                         -> 关门

防冲突约定（关键）：
v1 与 v2 的图片均为 doorXXXXXX.png 连续编号，若不加来源前缀直接拷贝，
v1 与 v2 之间、以及与「开关门」目录中现有 992/300 张之间会互相覆盖。
因此统一重命名：<前缀>_<split小写>_<原文件名>，例如：
    dd1_train_door0000051.png   （来自 v1 train 划分）
    dd2_val_door0001234.png     （来自 v2 val 划分）
split 信息编入文件名，保证即便两代数据集内部编号重复也不会冲突。

使用方式（子命令式，逐步执行，每一步均可独立重跑）：
    python scripts/collect_door_dataset.py download   # gdown 下载 v2 到临时目录
    python scripts/collect_door_dataset.py merge      # 合并 v1 + v2 进「开关门」并完整校验
    python scripts/collect_door_dataset.py audit      # 只统计对账，不做任何写入

重要约定：
1. 源数据目录只读不写；仅在「开关门\\开门」「开关门\\关门」下新增图片文件
2. 幂等可重跑：目标文件已存在且大小一致 -> 跳过；大小不一致 -> 记为冲突并告警
3. 合并前用 Pillow 逐张 verify() 校验图片完整性，坏图跳过并列入报告
4. 理论满额参考值（v2 完整下载时）：开门 992+738+2000=3730，关门 300+468+1000=1768
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 让中文输出在 Windows 控制台尽量不乱码（GBK 控制台下 print 中文可能抛异常或乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 项目根目录（scripts/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------- 路径常量 ----------------

# v1 数据集的 RGB 原始尺寸子集（Door Classification 部分，检测子集不参与分类任务）
V1_RGB_DIR = PROJECT_ROOT / "数据集" / "Door Detection and Classification" / "Door Classification" / "OriginalSize" / "RGB"

# v2 的 gdown 下载临时目录（download 子命令的落地点，merge 子命令的读取源）
V2_TMP_DIR = PROJECT_ROOT / "数据集" / "_tmp_deepdoors2"

# 分类目标目录（类别即文件夹名）
TARGET_OPEN = PROJECT_ROOT / "数据集" / "开关门" / "开门"
TARGET_CLOSED = PROJECT_ROOT / "数据集" / "开关门" / "关门"

# v2 官方 Google Drive 文件夹（README 中的原始发布地址）
V2_GDRIVE_URL = "https://drive.google.com/drive/folders/1SxVKeJ9RBcoJXHSHw-LWaLGG07BZT-b5"

# 支持的图片扩展名（v1/v2 均为 png，但这里放宽以兼容可能的变化）
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

# 常见的划分目录名 -> 统一小写名（用于文件名前缀与查找匹配）
SPLIT_ALIASES = {"train": "train", "val": "val", "test": "test"}

# ---------------- 通用工具函数 ----------------


def iter_image_files(dir_path: Path) -> List[Path]:
    """
    列出目录下所有候选图片文件（按文件名排序，保证重跑时处理顺序稳定）。
    注意：v2 从 Google Drive 下载的文件普遍没有扩展名（如 Door2889），
    不能按扩展名过滤，只能先全部收集，由 _copy_files 内的 Pillow
    完整性校验把关——非图片文件会在校验时失败并被跳过、计入坏图报告。
    """
    if not dir_path.is_dir():
        return []
    return sorted(p for p in dir_path.iterdir() if p.is_file() and not p.name.startswith("."))


def verify_image(path: Path) -> Optional[str]:
    """
    用 Pillow 校验单张图片的完整性，成功返回图像格式名（如 "PNG"/"JPEG"），
    失败返回 None。
    Image.verify() 只解析文件结构与校验和，不完整解码，速度较快，
    能发现下载中断导致的截断文件与损坏文件。verify() 之后需要重新打开
    才能读取 format 属性，故打开两次。
    """
    try:
        from PIL import Image  # 延迟导入：audit/download 子命令不需要 Pillow

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.format
    except Exception:
        return None


def resolve_class_dir(split_dir: Path, class_key: str) -> Optional[Path]:
    """
    在划分目录（train/val/test）下定位类别子目录（大小写不敏感、支持变体）。
    class_key 取 "open" / "closed" / "semi"：
      - "semi" 匹配目录名含 semi 的任何变体（v1 叫 Semi，v2 叫 Semi-open）
      - "open"  精确匹配 open（注意不能误命中 semi-open，先排除含 semi 的目录）
      - "closed" 匹配目录名含 closed
    找不到返回 None，由调用方决定如何报告缺失。
    """
    if not split_dir.is_dir():
        return None
    for child in sorted(split_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name.lower()
        if class_key == "semi" and "semi" in name:
            return child
        if class_key == "open" and "open" in name and "semi" not in name:
            return child
        if class_key == "closed" and "closed" in name:
            return child
    return None


def resolve_split_dir(rgb_root: Path, split_name: str) -> Optional[Path]:
    """在 RGB 根目录下定位划分目录（train/val/test，大小写不敏感）。"""
    if not rgb_root.is_dir():
        return None
    for child in sorted(rgb_root.iterdir()):
        if child.is_dir() and child.name.lower() in SPLIT_ALIASES and SPLIT_ALIASES[child.name.lower()] == split_name:
            return child
    return None


def find_v2_rgb_root(tmp_dir: Path) -> Optional[Path]:
    """
    在 gdown 下载产物中定位 v2 的 RGB 根目录。
    官方结构为 <下载根>/DeepDoors2/Door Classification/RGB/...，但 gdown 生成
    的根目录名取决于 Drive 文件夹命名，且可能在下载中途中断，故不硬编码
    中间层，而是搜索名字恰为 "rgb"（不区分大小写）的目录。
    """
    if not tmp_dir.is_dir():
        return None
    candidates = [p for p in tmp_dir.rglob("*") if p.is_dir() and p.name.lower() == "rgb"]
    if not candidates:
        return None
    # 原则上只有一个 RGB 目录；万一多出（例如镜像了 Depth 同名结构），取最深的那个
    return max(candidates, key=lambda p: len(p.parts))


# ---------------- 子命令实现 ----------------


def cmd_download(_args: argparse.Namespace) -> int:
    """
    download 子命令：调用 gdown 把 v2 官方 Google Drive 文件夹整体下载到
    V2_TMP_DIR。--continue 支持断点续传，可反复重跑直至完整。
    注意：本子命令会下载 RGB + Depth + Detection 全部内容（约 3~4 GB），
    仅取 RGB 的筛选发生在 merge 阶段，此处不做过滤以保持下载逻辑最简单。
    """
    cmd = [
        sys.executable, "-m", "gdown",
        "--folder", V2_GDRIVE_URL,
        "-O", str(V2_TMP_DIR),
        "--continue",
    ]
    print(f"[download] 开始下载 v2 数据集到: {V2_TMP_DIR}")
    print(f"[download] 命令: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[download] gdown 退出码 {result.returncode}，下载可能不完整，可重跑本子命令续传")
        return result.returncode
    print(f"[download] 下载完成（或 gdown 认为已完整），可用 merge 子命令进行合并")
    return 0


def merge_one_split(
    rgb_root: Path,
    split_name: str,
    prefix: str,
    class_map: Dict[str, str],
    stats: Dict[str, Dict[str, int]],
    bad_images: List[str],
) -> Tuple[int, int]:
    """
    合并某一代数据集的一个来源（v1 或 v2）的全部 split。
    rgb_root:   该数据集的 RGB 根目录（其下应有 train/val/test 划分目录）
    prefix:     文件名前缀（"dd1" / "dd2"）
    class_map:  数据集侧类别目录关键词 -> 目标类别名（"开门"/"关门"）
    stats:      统计累加器，结构 stats[来源][类别] = 张数
    bad_images: 完整性校验失败文件路径的收集列表

    返回 (合并成功张数, 跳过张数)。缺失的类别目录或划分目录打印告警并计 0。
    """
    copied_total = 0
    skipped_total = 0

    for class_key, target_name in class_map.items():
        target_dir = TARGET_OPEN if target_name == "开门" else TARGET_CLOSED
        class_dir = resolve_class_dir(rgb_root, class_key)

        # 划分目录都不存在的极端情况（路径没找对）：整体告警，返回
        if not rgb_root.is_dir():
            print(f"[merge] 警告: RGB 根目录不存在: {rgb_root}")
            return (0, 0)

        if class_dir is None:
            print(f"[merge] 警告: {rgb_root} 下未找到类别目录 '{class_key}'（可能下载不完整）")
            continue

        # v1 的类别目录直接位于 RGB/<class>，划分在其上一级；
        # v2 的结构是 RGB/<split>/<class>。两种都兼容：
        # 若 class_dir 下没有图片而其子目录（train/val/test）下有，则逐 split 处理。
        image_files = iter_image_files(class_dir)
        if image_files:
            # 扁平结构：RGB/<class>/xxx.png（v1 属于此类：RGB/train/Open 等 split 在上两层，
            # 此分支主要用于防御结构变化）
            copied, skipped = _copy_files(image_files, prefix, "", target_dir, target_name, stats, bad_images)
            copied_total += copied
            skipped_total += skipped
        else:
            # v1 结构：RGB/<split>/<class> —— class_dir 的父目录即 split 目录
            split_dir = class_dir.parent
            split_label = SPLIT_ALIASES.get(split_dir.name.lower(), split_dir.name.lower())
            files = iter_image_files(class_dir)
            copied, skipped = _copy_files(files, prefix, split_label, target_dir, target_name, stats, bad_images)
            copied_total += copied
            skipped_total += skipped

    return (copied_total, skipped_total)


def _copy_files(
    files: List[Path],
    prefix: str,
    split_label: str,
    target_dir: Path,
    target_name: str,
    stats: Dict[str, Dict[str, int]],
    bad_images: List[str],
) -> Tuple[int, int]:
    """
    把一批图片复制到目标类别目录（带前缀重命名），幂等：
      - 目标已存在且大小一致 -> 跳过（支持重跑）
      - 目标已存在但大小不同 -> 记冲突告警，跳过（绝不覆盖）
      - 源图 verify() 失败 -> 跳过并记入坏图列表
    同时累加 stats[<prefix>][<target_name>] 计数。
    """
    copied = 0
    skipped = 0
    source_label = prefix + (f"_{split_label}" if split_label else "")
    target_dir.mkdir(parents=True, exist_ok=True)

    for src in files:
        # 完整性校验：坏图直接跳过，不让半截文件混进数据集；
        # 校验成功同时拿到真实图像格式（用于补全无扩展名文件）
        img_format = verify_image(src)
        if img_format is None:
            bad_images.append(str(src))
            skipped += 1
            continue

        # 统一重命名：<前缀>_<split>_<原文件名>；v2 源文件普遍无扩展名
        # （如 Door2889），按 Pillow 检出的真实格式补全为 .png 等
        base_name = f"{prefix}_{split_label}_{src.name}" if split_label else f"{prefix}_{src.name}"
        new_name = base_name if src.suffix else f"{base_name}.{img_format.lower()}"
        dst = target_dir / new_name

        if dst.exists():
            if dst.stat().st_size == src.stat().st_size:
                skipped += 1  # 幂等重跑：内容一致视为已完成
            else:
                print(f"[merge] 冲突告警: 目标已存在但大小不同，不覆盖 -> {dst}")
                skipped += 1
            continue

        shutil.copy2(src, dst)
        copied += 1
        stats.setdefault(source_label, {}).setdefault(target_name, 0)
        stats[source_label][target_name] += 1

    return (copied, skipped)


def cmd_merge(args: argparse.Namespace) -> int:
    """
    merge 子命令：依次合并 v1（本地）与 v2（临时目录）进「开关门」，
    最后对账打印两个目标文件夹的最终张数并与理论满额参考值对比。
    """
    stats: Dict[str, Dict[str, int]] = {}
    bad_images: List[str] = []

    # ---- 第一步：合并本地 v1 ----
    # v1 结构为 RGB/<train|val|test>/<Open|Closed|Semi>，与 v2 同构，统一走
    # split 迭代逻辑；类别映射：Open/Semi -> 开门，Closed -> 关门
    print("=" * 60)
    print("[merge] 第一步: 合并本地 DeepDoors v1 (OriginalSize/RGB)")
    if args.skip_v1:
        print("[merge] 按参数跳过 v1")
    elif not V1_RGB_DIR.is_dir():
        print(f"[merge] 警告: v1 目录不存在，跳过: {V1_RGB_DIR}")
    else:
        v1_class_map = {"open": "开门", "semi": "开门", "closed": "关门"}
        total_v1 = 0
        for split_name in ("train", "val", "test"):
            split_dir = resolve_split_dir(V1_RGB_DIR, split_name)
            if split_dir is None:
                print(f"[merge] 警告: v1 未找到划分目录 '{split_name}'")
                continue
            for class_key, target_name in v1_class_map.items():
                class_dir = resolve_class_dir(split_dir, class_key)
                if class_dir is None:
                    print(f"[merge] 警告: v1 {split_name} 下未找到类别 '{class_key}'")
                    continue
                files = iter_image_files(class_dir)
                copied, skipped = _copy_files(
                    files, "dd1", split_name, TARGET_OPEN if target_name == "开门" else TARGET_CLOSED,
                    target_name, stats, bad_images,
                )
                total_v1 += copied
                print(f"[merge]   v1/{split_name}/{class_key} -> {target_name}: 新增 {copied} 张，跳过 {skipped} 张")
        print(f"[merge] v1 合并完成，共新增 {total_v1} 张")

    # ---- 第二步：合并下载的 v2 ----
    print("=" * 60)
    print("[merge] 第二步: 合并 DeepDoors2 (v2) 临时目录")
    if args.skip_v2:
        print("[merge] 按参数跳过 v2")
    else:
        v2_rgb_root = find_v2_rgb_root(V2_TMP_DIR)
        if v2_rgb_root is None:
            print(f"[merge] 警告: 临时目录中未找到 RGB 子目录，请先运行 download 子命令: {V2_TMP_DIR}")
        else:
            print(f"[merge] 定位到 v2 RGB 根目录: {v2_rgb_root}")
            v2_class_map = {"open": "开门", "semi": "开门", "closed": "关门"}
            total_v2 = 0
            for split_name in ("train", "val", "test"):
                split_dir = resolve_split_dir(v2_rgb_root, split_name)
                if split_dir is None:
                    print(f"[merge] 警告: v2 未找到划分目录 '{split_name}'（下载可能不完整）")
                    continue
                for class_key, target_name in v2_class_map.items():
                    class_dir = resolve_class_dir(split_dir, class_key)
                    if class_dir is None:
                        print(f"[merge] 警告: v2 {split_name} 下未找到类别 '{class_key}'")
                        continue
                    files = iter_image_files(class_dir)
                    copied, skipped = _copy_files(
                        files, "dd2", split_name, TARGET_OPEN if target_name == "开门" else TARGET_CLOSED,
                        target_name, stats, bad_images,
                    )
                    total_v2 += copied
                    print(f"[merge]   v2/{split_name}/{class_key} -> {target_name}: 新增 {copied} 张，跳过 {skipped} 张")
            print(f"[merge] v2 合并完成，共新增 {total_v2} 张")

    # ---- 第三步：坏图报告 ----
    if bad_images:
        print("=" * 60)
        print(f"[merge] 共发现 {len(bad_images)} 张完整性校验失败的坏图（已跳过，未合并）:")
        for p in bad_images[:20]:
            print(f"        {p}")
        if len(bad_images) > 20:
            print(f"        ...（其余 {len(bad_images) - 20} 张略）")

    # ---- 第四步：对账 ----
    print("=" * 60)
    audit(show_expectation=True)
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    """
    split 子命令：把「开关门」下的「开门」「关门」两个类别池按 7:3
    随机划分成 train/val 结构（ImageFolder 风格）：
        开关门/train/{开门,关门}   70%
        开关门/val/{开门,关门}     30%
    划分细节：
      - 每类内部独立划分，保证 train 与 val 中两类比例一致
      - 固定随机种子（SEED=42）+ 文件名排序后打乱，重跑结果完全可复现
      - 采用移动（shutil.move）而非复制，划分后源类别文件夹清空并删除，
        避免同一张图同时存在于两套结构中造成数据泄漏
    防呆：若 train/ 下已有图片（疑似重复划分场景），默认拒绝执行，
    加 --force 才允许重划。
    """
    SEED = 42            # 固定随机种子：保证每次运行划分结果一致，实验可复现
    TRAIN_RATIO = 0.7    # 训练集占比 70%，验证集 30%（用户约定的三七分）

    out_root = TARGET_OPEN.parent            # 数据集\开关门
    train_root = out_root / "train"
    val_root = out_root / "val"

    # ---- 防呆检查：已有划分产物时拒绝重复划分 ----
    if not args.force:
        existing = 0
        for root in (train_root, val_root):
            if root.is_dir():
                existing += sum(1 for p in root.rglob("*") if p.is_file())
        if existing > 0:
            print(f"[split] 检测到 train/val 下已有 {existing} 张图片（疑似已划分过），拒绝执行")
            print("[split] 如确认要重新划分，请加 --force 参数")
            return 1

    # ---- 逐类划分并移动 ----
    class_dirs = {"开门": TARGET_OPEN, "关门": TARGET_CLOSED}
    plan_total = 0      # 计划移动总数（守恒校验用）
    moved_total = 0     # 实际移动总数
    for class_name, src in class_dirs.items():
        if not src.is_dir():
            print(f"[split] 警告: 源类别文件夹不存在，跳过: {src}")
            continue

        # 收集全部候选图片并按文件名排序（排序保证同一数据状态下结果稳定）
        files = sorted(p for p in src.iterdir() if p.is_file() and not p.name.startswith("."))

        # 固定种子独立打乱：每类用同一种子，重跑结果一致
        rng = random.Random(SEED)
        rng.shuffle(files)

        # 70% 向下取整进 train，其余进 val（用户约定三七分）
        n_train = int(len(files) * TRAIN_RATIO)
        train_files = files[:n_train]
        val_files = files[n_train:]
        print(f"[split] {class_name}: 共 {len(files)} 张 -> train {len(train_files)} / val {len(val_files)}")

        # 建目标目录（ImageFolder 风格：类别文件夹保持中文名与源一致）
        train_dst = train_root / class_name
        val_dst = val_root / class_name
        train_dst.mkdir(parents=True, exist_ok=True)
        val_dst.mkdir(parents=True, exist_ok=True)

        # 执行移动并计数
        moved = 0
        for f in train_files:
            shutil.move(str(f), str(train_dst / f.name))
            moved += 1
        for f in val_files:
            shutil.move(str(f), str(val_dst / f.name))
            moved += 1
        moved_total += moved
        plan_total += len(files)
        print(f"[split] {class_name} 移动完成: {moved} 张")

    # ---- 守恒对账：实际移动数必须与源文件总数一致 ----
    if moved_total != plan_total:
        print(f"[split] 严重告警: 移动数 {moved_total} 与源总数 {plan_total} 不一致，请人工检查！")
        return 1

    # ---- 删除清空后的源文件夹 ----
    for class_name, src in class_dirs.items():
        if src.is_dir() and not any(src.iterdir()):
            src.rmdir()  # 仅删除已确认为空的文件夹，绝不递归删除
            print(f"[split] 已删除空源文件夹: {src}")

    # ---- 最终对账 ----
    print("=" * 60)
    audit(show_expectation=False)
    return 0


def audit(show_expectation: bool = False) -> None:
    """
    对账：统计「开关门」数据集的当前张数，自动识别两种目录布局：
      - 划分后布局：开关门/{train,val}/{开门,关门}（split 子命令产出）
      - 合并后布局：开关门/{开门,关门}（merge 子命令产出）
    show_expectation=True 时额外打印理论满额参考值与缺口。
    """
    train_root = TARGET_OPEN.parent / "train"
    if train_root.is_dir():
        # 划分后布局：统计 train / val 各类别张数
        print("[audit] 当前「开关门」数据集统计（train/val 划分布局）:")
        total = 0
        for split_name in ("train", "val"):
            for class_name in ("开门", "关门"):
                d = train_root.parent / split_name / class_name
                n = len(iter_image_files(d))
                total += n
                print(f"    {split_name}\\{class_name}: {n} 张  ({d})")
        print(f"    合计: {total} 张")
        return

    print("[audit] 当前「开关门」数据集统计（合并布局）:")
    for name, d in (("开门", TARGET_OPEN), ("关门", TARGET_CLOSED)):
        files = iter_image_files(d)
        print(f"    {name}: {len(files)} 张  ({d})")

    # 理论满额参考值（v2 3000 张 + v1 1206 张全部成功合并时）
    if show_expectation:
        expect_open, expect_closed = 3730, 1768
        open_n = len(iter_image_files(TARGET_OPEN))
        closed_n = len(iter_image_files(TARGET_CLOSED))
        print(f"[audit] 理论满额参考（v1+v2 全量合并）: 开门 {expect_open}，关门 {expect_closed}")
        if open_n < expect_open:
            print(f"[audit] 开门缺口 {expect_open - open_n} 张（若未下载 v2 属预期内）")
        if closed_n < expect_closed:
            print(f"[audit] 关门缺口 {expect_closed - closed_n} 张（若未下载 v2 属预期内）")
        if open_n >= expect_open and closed_n >= expect_closed:
            print("[audit] 全部到账，对账通过")


def main() -> int:
    parser = argparse.ArgumentParser(description="开关门分类数据集采集与合并脚本（v1 本地 + v2 Google Drive）")
    sub = parser.add_subparsers(dest="command", required=True)

    # download：下载 v2
    p_dl = sub.add_parser("download", help="gdown 下载 DeepDoors2 (v2) 到临时目录")
    p_dl.set_defaults(func=cmd_download)

    # merge：合并 v1 + v2
    p_merge = sub.add_parser("merge", help="合并 v1 与 v2 进「开关门」目录")
    p_merge.add_argument("--skip-v1", action="store_true", help="跳过 v1（只合并 v2）")
    p_merge.add_argument("--skip-v2", action="store_true", help="跳过 v2（只合并 v1）")
    p_merge.set_defaults(func=cmd_merge)

    # split：三七划分 train/val
    p_split = sub.add_parser("split", help="把「开门」「关门」按 7:3 划分为 train/val 结构")
    p_split.add_argument("--force", action="store_true", help="train/val 已有数据时强制重划")
    p_split.set_defaults(func=cmd_split)

    # audit：只对账
    p_audit = sub.add_parser("audit", help="只统计「开关门」当前张数，不写入")
    p_audit.set_defaults(func=lambda _a: (audit(show_expectation=True), 0)[1])

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
