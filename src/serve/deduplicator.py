"""
图片数据集去重审核工具 - CNN 找重 + OpenCV 窗口人工审核
（交互风格与部分工具函数参照 src/serve/data_cleaner.py，但独立实现不与其 import 耦合）

任务背景：
训练集中存在大量"同一原图的不同变体"（镜像 / 灰度 / 缩放克隆），部分克隆
变体还漏了标注框（同图同位置，前一张标了框、后一张没标），属毒数据。
经系统性偏差在真实数据上暴露后（imagededup CNN 的全局嵌入把同类
围网图挤成一团，链式串出巨型组），开放调研后采用第三代现成方案
CopyNCE（ICCV 2025，官方权重免训练）构建两段式链路，并经
test/test_copynce_smoke.py 的 107 张考卷验证：
- 3 组样例 5 个真对全部检出（Matcher 概率 >= 0.9902）
- 随机 100 张里非副本概率 <= 0.0005，分数分离判然两途
- mobilenet 单段链路误配 26 对；两段式验证后的残余对大多为同源真克隆
本工具把两段式落地为统一模块：扫描 -> 找重 -> 分组 -> 人工审核 -> 删除。

流程：
1. 扫描数据集 images/{train,val} 全部图片（train/val 合并找重，
   跨子集的同源克隆重复也能揪出）
2. 阶段一：官方 Descriptor 全局嵌入 -> top-K 粗筛召回候选对
   阶段二：官方 Matcher 逐对局部验证（概率 >= 判定分界通过）
3. 配对聚成连通分量 = 重复组（组内按 key 排序，组间按最小 key 排序，结果确定）
4. OpenCV 窗口单张模式人工审核（叠加 YOLO 标注框，毒数据一目了然）：
   - a/A 组内下一张    s/S 组内上一张
   - d/D 保留当前这张（白名单式标记）
   - z/Z 上一组        x/X 下一组（离开当前组 = 当前组审核完毕生效）
   - q/Q 或 ESC 安全退出（已离开的组按标记执行删除，当前组与未审组完全不动）
   - 白名单式：组内默认待删，按过 d 的保留，未标记的全部删
5. 审核结束（自然翻完全部组或 q 安全退出）时执行删除：
   图片与对应 labels/{subset}/{stem}.txt 同步删除；无标注文件的图只打印
   提示不报错

类别名显示策略（降级容错）：
- 数据集根目录存在 dataset.yaml 且 names 有效：框旁显示中文类别名（PIL 绘制）
- 不存在 / 无效：框旁显示数字类别ID（cv2 英文绘制），模块照常工作
  （与清洗器的差异：清洗器把 yaml 缺失当致命错误终止；去重审核不依赖
  类别名，降级继续更符合本工具的用途）

运行方式（项目根目录下）：
    .venv\\Scripts\\python.exe src\\serve\\deduplicator.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

# ---------------------------------------------------------------------------
# 配置常量（参照 data_cleaner.py 的硬编码风格，改数据集就改这里）
# ---------------------------------------------------------------------------

# 项目根目录（src/serve/deduplicator.py 的上两级）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 默认数据集路径（YOLO 结构：images/{train,val} + labels/{train,val}）
DATASET_PATH = Path(r"E:\item\DataForge\输出\围网破损V2")

# CopyNCE 官方仓库（third_party 已改名 lib；core.* 以仓库根目录为导入根）
COPYNCE_ROOT = PROJECT_ROOT / "lib" / "CopyNCE"
# 官方权重（模型文件统一由 data/model 管理，已纳入版本控制）
DESCRIPTOR_WEIGHTS = PROJECT_ROOT / "data" / "model" / "descriptor_vits_224.pth.tar"
MATCHER_WEIGHTS = PROJECT_ROOT / "data" / "model" / "matcher_vits_224.pth.tar"
# 阶段一 top-K：每图召回最近 K 个邻居（test_copynce_smoke 考卷验证的召回策略）
TOP_K = 10
# 阶段二 Matcher 副本判定分界（sigmoid 概率；考卷实测真对 >= 0.9902、
# 非副本 <= 0.0005，0.5 为二分类自然分界；如需更保守可上调）
MATCHER_DECISION_TH = 0.5

# 官方评估口径预处理（与 CopyDatasetMatchingEval / CopyDatasetDescriptorEval
# 同款，评估时无任何增强）：Resize 224 双三次 -> ToTensor -> ImageNet 归一化
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

# 最大显示尺寸（参照清洗器）
MAX_DISPLAY_WIDTH = 1600
MAX_DISPLAY_HEIGHT = 900

# 类别名中文字体候选与字号（参照清洗器）
FONT_CANDIDATES = ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf")
FONT_SIZE = 20

# 数据集类别配置文件名（由 formatConversion 转换器生成，位于数据集根目录）
DATASET_YAML_NAME = "dataset.yaml"

# 允许处理的图片扩展名（与清洗器口径一致）
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# YOLO 子集名（与清洗器口径一致）
SUBSETS = ("train", "val")

# 审核窗口标题
WINDOW_NAME = "Deduplicator Review"


# ---------------------------------------------------------------------------
# 图片读取与显示（参照 data_cleaner.py 的同款实现，独立复制以保持工具独立）
# ---------------------------------------------------------------------------

def read_image(path):
    """兼容中文路径的图片读取（cv2.imread 不支持中文路径，改用内存解码）"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resize_for_display(image, max_width=MAX_DISPLAY_WIDTH, max_height=MAX_DISPLAY_HEIGHT):
    """按比例缩放图片以适应显示窗口，返回 (缩放后图, 缩放比例)"""
    h, w = image.shape[:2]

    # 图片小于最大尺寸时不缩放
    if w <= max_width and h <= max_height:
        return image, 1.0

    # 计算等比缩放比例
    scale = min(max_width / w, max_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def load_display_font():
    """加载用于绘制中文类别名的字体，按候选顺序尝试，全失败回退默认字体。

    正常 Windows 环境必有微软雅黑/黑体，回退分支仅为兜底（此时中文显示为方块）。
    """
    for font_path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font_path, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_labels_with_pil(image, labels):
    """用 Pillow 在图上绘制支持中文的类别名标签（绿底黑字）。

    cv2.putText 不支持中文，统一走 PIL 绘制：
    cv2(BGR numpy) -> PIL(RGB) -> 绘制 -> 转回 cv2(BGR numpy)

    Args:
        image: OpenCV BGR 图像
        labels: [(text, x1, y1), ...] 类别名与该框左上角坐标
    """
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = load_display_font()

    for text, x1, y1 in labels:
        # 标签绘制在框的左上方，先量文字尺寸画绿底块再画黑字
        text_y = max(20, y1 - 8)
        left, top, right, bottom = draw.textbbox((x1 + 4, text_y), text, font=font)
        draw.rectangle(
            [max(0, left - 4), max(0, top - 2), right + 2, bottom + 2],
            fill=(0, 255, 0),
        )
        draw.text((x1 + 4, text_y), text, font=font, fill=(0, 0, 0))

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 数据集与标注处理
# ---------------------------------------------------------------------------

def scan_all_images(dataset_path):
    """扫描 train/val 全部图片，返回 key 列表。

    key 格式为 "subset/文件名"（如 "train/xxx.jpg"），全局唯一且稳定可排序。
    """
    keys = []
    for subset in SUBSETS:
        image_dir = dataset_path / "images" / subset
        if not image_dir.exists():
            continue
        for file in image_dir.iterdir():
            if file.suffix.lower() in IMAGE_EXTENSIONS:
                keys.append(f"{subset}/{file.name}")
    keys.sort()
    return keys


def get_label_path(dataset_path, key):
    """由图片 key（"subset/文件名"）推算对应标注文件路径。

    规则与清洗器一致：labels/{subset}/{stem}.txt
    """
    subset, name = key.split("/", 1)
    stem = Path(name).stem
    return dataset_path / "labels" / subset / f"{stem}.txt"


def read_label_lines(label_path):
    """读取 YOLO 标注文件内容（多编码尝试，参照清洗器），无文件返回空列表"""
    if not label_path.exists():
        return []

    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with open(label_path, "r", encoding=encoding) as f:
                return [line.strip() for line in f if line.strip()]
        except UnicodeDecodeError:
            continue
    return []


def load_class_names_optional(dataset_path):
    """读取 dataset.yaml 的类别名列表；缺失/无效时返回 None（降级显示数字ID）。

    与清洗器的差异：清洗器把 yaml 缺失当致命错误终止程序；去重审核的核心
    是看图与框的有无，不依赖类别名，因此降级继续工作。
    """
    yaml_path = dataset_path / DATASET_YAML_NAME
    if not yaml_path.exists():
        return None

    # 延迟导入：只有数据集提供 yaml 时才需要 PyYAML
    try:
        import yaml

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, list):
            return names
        print(f"警告: {yaml_path} 缺少有效 names 列表，类别名降级为数字ID显示")
        return None
    except Exception as e:
        print(f"警告: dataset.yaml 读取失败（{e}），类别名降级为数字ID显示")
        return None


def draw_yolo_boxes(image, label_path, class_names):
    """在图上叠加 YOLO 标注框（参照清洗器 draw_yolo_labels，按去重场景特化）。

    与清洗器的差异（去重审核场景特化，注释说明理由）：
    - class_names 为 None（无 dataset.yaml）时框旁显示数字类别ID
    - 标注行解析失败 / 类别ID越界时打印警告并跳过该行，不终止程序：
      去重审核面对的可能正是含毒数据的脏数据集，个别坏行不应卡死审核流程
    - 无任何标注的图叠加红色 No label 字样（毒数据的直观标志）
    """
    display_img = image.copy()
    h, w = display_img.shape[:2]
    lines = read_label_lines(label_path)

    if not lines:
        cv2.putText(display_img, "No label", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return display_img

    pil_labels = []  # 中文类别名统一走 PIL 绘制

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            print(f"警告: {label_path.name} 标注行字段数异常，已跳过: {line[:50]}")
            continue

        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
        except ValueError:
            print(f"警告: {label_path.name} 标注行无法解析，已跳过: {line[:50]}")
            continue

        # class_names 为 None 时不校验上限（数字ID显示不依赖 names 长度）
        if cls_id < 0 or (class_names is not None and cls_id >= len(class_names)):
            print(f"警告: {label_path.name} 类别ID越界，已跳过: {cls_id}")
            continue

        # YOLO 归一化中心点坐标 -> 像素左上/右下角坐标
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if class_names is not None:
            pil_labels.append((class_names[cls_id], x1, y1))
        else:
            cv2.putText(display_img, str(cls_id), (max(0, x1), max(15, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    if pil_labels:
        display_img = draw_labels_with_pil(display_img, pil_labels)

    return display_img


# ---------------------------------------------------------------------------
# 找重与分组
# ---------------------------------------------------------------------------

def _load_official_weights(model, weights_path):
    """加载官方 checkpoint 到模型（兼容 torch 2.6+ 的 weights_only 默认值变化）。

    官方 checkpoint 顶层为 {'model': 权重字典, 'epoch': int}，传 key="model"
    取出权重本体，与官方 Checkpointer.load 的调用姿势一致
    （与 test/test_copynce_smoke.py 同源，考卷验证过的加载方式）。
    """
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"官方权重不存在，请检查 data/model: {weights_path}")
    try:
        checkpoint = torch.load(weights_path, map_location="cpu")
    except Exception:
        # torch 2.6+ 默认 weights_only=True；官方权重为可信来源，回退完整加载
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    load_weights(model, checkpoint, key="model")


def _read_pil(path):
    """cv2 解码中文路径后转 PIL RGB（复用 read_image 的兼容能力，
    供官方评估预处理（PIL 输入）使用）。"""
    img = read_image(path)
    if img is None:
        raise RuntimeError(f"图片解码失败: {path}")
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


@torch.no_grad()
def _embed_descriptor(descriptor, device, paths):
    """用官方 Descriptor 以评估口径批量嵌入图片，返回 L2 归一化特征矩阵。

    特征取 encoder 的 cls_token（官方 eval_des 的默认 key），
    与官方 des_postprocessor 同款做 L2 归一化。
    """
    feats = []
    batch_size = 64
    for start in range(0, len(paths), batch_size):
        batch = torch.stack(
            [EVAL_TRANSFORM(_read_pil(p)) for p in paths[start:start + batch_size]]
        ).to(device)
        output = descriptor({"images": batch})
        feats.append(F.normalize(output["cls_token"], dim=1, p=2).cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def _score_pairs_with_matcher(matcher, device, pairs):
    """用官方 Matcher 逐批判别候选对，返回每对的副本概率。

    Matcher 前向输入 {"queries", "references"}；eval 模式下官方 head 已对
    分类输出做 sigmoid；输出形状 [B,2] 时取第 1 列（copy 类概率），
    其他形状（如 [B,1]）则 squeeze 后取末列。
    """
    probs = []
    batch_size = 64
    for start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[start:start + batch_size]
        queries = torch.stack(
            [EVAL_TRANSFORM(_read_pil(Path(a))) for a, _ in batch_pairs]
        ).to(device)
        references = torch.stack(
            [EVAL_TRANSFORM(_read_pil(Path(b))) for _, b in batch_pairs]
        ).to(device)
        output = matcher({"queries": queries, "references": references})
        preds = output["preds"]
        if preds.dim() == 2 and preds.size(1) == 2:
            probs.append(preds[:, 1].cpu())
        else:
            probs.append(preds.reshape(preds.size(0), -1)[:, -1].cpu())
    return torch.cat(probs, dim=0)


def find_duplicate_pairs(dataset_path, keys):
    """两段式找重（算法全部为官方 CopyNCE 现成实现，零自研）：

    阶段一：Descriptor 全局嵌入（官方评估口径）-> top-K 粗筛召回候选对
    阶段二：Matcher 逐对局部验证（sigmoid 副本概率 >= MATCHER_DECISION_TH 通过）

    返回无向配对列表 [(keyA, keyB), ...]（仅含通过 Matcher 验证的对）。
    """
    # 延迟注入 CopyNCE 导入根并加载官方构建函数：
    # core.* 以仓库根目录为导入根；放函数内避免模块顶层依赖第三方仓库结构
    if str(COPYNCE_ROOT) not in sys.path:
        sys.path.insert(0, str(COPYNCE_ROOT))
    from omegaconf import OmegaConf

    from core.configs import __default_config_factory__
    from core.models.build import build_copy_descriptor, build_paired_copy_detector
    from core.utils.serialization import load_weights

    # key -> 磁盘完整路径映射（key 格式 "subset/文件名"）
    img_paths = {}
    for k in keys:
        subset, name = k.split("/", 1)
        img_paths[k] = dataset_path / "images" / subset / name

    # ---------- 阶段一：Descriptor 全局嵌入 + top-K 粗筛 ----------
    des_cfg = OmegaConf.merge(__default_config_factory__["descriptor"], OmegaConf.create({}))
    descriptor = build_copy_descriptor(des_cfg)
    _load_official_weights(descriptor, DESCRIPTOR_WEIGHTS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("警告: cuda 不可用，Descriptor 将回退 CPU（速度大幅下降，不建议）")
    descriptor = descriptor.to(device)
    descriptor.eval()

    ordered_keys = sorted(keys)
    print(f"[阶段一] Descriptor 编码 {len(ordered_keys)} 张图（GPU 优先）...")
    feats = _embed_descriptor(descriptor, device, [img_paths[k] for k in ordered_keys])

    # top-K 粗筛：每图取最近 K 个邻居（排除自对），聚合为无向候选对列表
    sim = feats @ feats.t()
    sim.fill_diagonal_(-1.0)
    cand_pairs = set()
    for i in range(len(ordered_keys)):
        topk = torch.topk(sim[i], k=min(TOP_K, len(ordered_keys) - 1)).indices.tolist()
        for j in topk:
            cand_pairs.add(tuple(sorted((ordered_keys[i], ordered_keys[j]))))
    cand_pairs = sorted(cand_pairs)
    print(f"[阶段一] top-{TOP_K} 召回候选对: {len(cand_pairs)} 对")

    # ---------- 阶段二：Matcher 逐对局部验证 ----------
    mat_cfg = OmegaConf.merge(__default_config_factory__["matching"], OmegaConf.create({}))
    matcher = build_paired_copy_detector(mat_cfg)
    _load_official_weights(matcher, MATCHER_WEIGHTS)
    matcher = matcher.to(device)
    matcher.eval()
    print(f"[阶段二] Matcher 验证 {len(cand_pairs)} 对...")
    probs = _score_pairs_with_matcher(
        matcher, device,
        [(str(img_paths[a]), str(img_paths[b])) for a, b in cand_pairs],
    )

    # 按判定分界过滤，返回通过验证的无向配对
    pairs = sorted(
        (a, b)
        for (a, b), p in zip(cand_pairs, probs.tolist())
        if p >= MATCHER_DECISION_TH
    )
    print(f"[阶段二] 概率 >= {MATCHER_DECISION_TH} 通过验证: {len(pairs)} 对")
    return pairs


def build_groups(pairs):
    """把配对列表聚成连通分量（重复组）。

    同一张图可能与多张图重复（链式），连通分量保证"和谁重复"的整组聚合。
    组内按 key 排序；组间按组内最小 key 排序，结果完全确定可复现。
    孤立图片（无任何重复）不产生组。
    """
    adjacency = {}
    for a, b in pairs:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    visited = set()
    groups = []
    for node in sorted(adjacency.keys()):
        if node in visited:
            continue
        # 深度优先收集当前节点的连通分量
        stack = [node]
        component = []
        visited.add(node)
        while stack:
            cur = stack.pop()
            component.append(cur)
            for nxt in adjacency[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        groups.append(sorted(component))

    groups.sort(key=lambda g: g[0])
    return groups


def compute_to_delete(groups, kept_marks, reviewed_group_indices):
    """白名单判定：已审核组内未标记保留的全部待删，返回待删 key 集合。

    - 组号在 reviewed_group_indices 中的组：未标记的 key 进入待删集合
    - 未审核的组：完全不进入待删集合（安全保护，整组不动）
    """
    to_delete = set()
    for gi, group in enumerate(groups):
        if gi not in reviewed_group_indices:
            continue
        kept = kept_marks.get(gi, set())
        for key in group:
            if key not in kept:
                to_delete.add(key)
    return to_delete


# ---------------------------------------------------------------------------
# 删除执行
# ---------------------------------------------------------------------------

def delete_image_and_label(dataset_path, key):
    """删除图片与对应标注文件（无标注文件只打印提示，不报错）。

    Args:
        dataset_path: 数据集根目录
        key: 图片键，格式 "subset/文件名"
    """
    subset, name = key.split("/", 1)
    image_path = dataset_path / "images" / subset / name
    label_path = get_label_path(dataset_path, key)

    if image_path.exists():
        image_path.unlink()
        print(f"  已删除图片: {subset}/{name}")

    if label_path.exists():
        label_path.unlink()
        print(f"  已删除标注: {label_path.name}")
    else:
        print(f"  注意: {subset}/{name} 未找到对应标注文件")


# ---------------------------------------------------------------------------
# 人工审核窗口（OpenCV 单张模式）
# ---------------------------------------------------------------------------

def review_window(dataset_path, groups, class_names):
    """OpenCV 单张模式人工审核，返回 (kept_marks, reviewed_group_indices)。

    键位：a 下一张 / s 上一张 / d 保留这张 / z 上一组 / x 下一组 / q 或 ESC 退出
    审核完成规则：
    - 按 x/z 离开某组时该组记为"已审核"，组内白名单即刻生效
    - 自然翻完所有组：全部组已审核
    - q 安全退出：已离开的组生效，当前浏览中的组与未到达组完全不动
      （审到一半想休息时，q 不会误删当前组）

    Returns:
        kept_marks: {组号: {已标记保留的 key 集合}}
        reviewed_group_indices: 已审核（已离开）的组号集合
    """
    total_groups = len(groups)
    group_idx = 0
    img_idx = 0
    kept_marks = {}          # {组号: {已标记保留的 key 集合}}
    reviewed_groups = set()  # 已离开（审核完毕）的组号

    while True:
        group = groups[group_idx]
        key = group[img_idx]
        subset, name = key.split("/", 1)
        image_path = dataset_path / "images" / subset / name

        img = read_image(image_path)
        if img is None:
            # 读图失败不退出流程，打印警告后仍等待按键（可用 a/x 跳过）
            print(f"警告: 无法读取图片 {image_path}，可用 a/x 跳过")
        else:
            # 叠加标注框（毒数据审核的关键：有框 vs 无框一目了然）
            label_path = get_label_path(dataset_path, key)
            display_img = draw_yolo_boxes(img, label_path, class_names)
            display_img, _ = resize_for_display(display_img)

            # 信息条（英文：cv2.putText 不支持中文）
            is_kept = key in kept_marks.get(group_idx, set())
            status = "KEPT" if is_kept else "TO-DELETE"
            status_color = (0, 255, 255) if is_kept else (0, 0, 255)  # 黄=保留 红=待删
            info_lines = (
                (f"Group {group_idx + 1}/{total_groups}  "
                 f"Image {img_idx + 1}/{len(group)}  [{status}]", status_color),
                (f"{subset}/{name}", (255, 255, 255)),
                (f"Dups in group: {len(group)}", (255, 255, 255)),
                ("a/s: next/prev img  d: keep  z/x: prev/next group  q: quit",
                 (180, 180, 180)),
            )
            for li, (text, color) in enumerate(info_lines):
                cv2.putText(display_img, text, (10, 30 + li * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow(WINDOW_NAME, display_img)

        cmd = cv2.waitKey(0) & 0xFF

        if cmd in (ord("a"), ord("A")):
            # 组内下一张：到组尾后停住不自动跳组（跳组交给 x，避免误离开）
            if img_idx < len(group) - 1:
                img_idx += 1

        elif cmd in (ord("s"), ord("S")):
            # 组内上一张：到组头后停住
            if img_idx > 0:
                img_idx -= 1

        elif cmd in (ord("d"), ord("D")):
            # 白名单式保留标记：按过 d 的保留，未标记的删除
            kept_marks.setdefault(group_idx, set()).add(key)
            print(f" -> 保留: {key}")

        elif cmd in (ord("z"), ord("Z")):
            # 上一组：离开当前组即当前组审核生效；可回到已审组修改标记
            if group_idx > 0:
                reviewed_groups.add(group_idx)
                group_idx -= 1
                img_idx = 0

        elif cmd in (ord("x"), ord("X")):
            # 下一组：离开当前组即当前组审核生效；翻完最后一组自然结束
            reviewed_groups.add(group_idx)
            if group_idx >= total_groups - 1:
                print(f"\n全部 {total_groups} 组审核完毕")
                break
            group_idx += 1
            img_idx = 0

        elif cmd in (ord("q"), ord("Q"), 27):  # 27 是 ESC 的键码
            # 安全退出：当前组不加已审标记（浏览中的组不执行删除）
            print(f"\n安全退出：已审核 {len(reviewed_groups)} 组生效，"
                  f"当前组与未审组不动")
            break

        # 其他按键无反应，继续等待

    cv2.destroyAllWindows()
    return kept_marks, reviewed_groups


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    dataset_path = DATASET_PATH

    if not dataset_path.exists():
        print(f"错误: 数据集路径不存在 - {dataset_path}")
        return

    # 类别名（可选）：有 dataset.yaml 显示中文名，没有则显示数字ID
    class_names = load_class_names_optional(dataset_path)
    if class_names is not None:
        print(f"已加载类别配置: {len(class_names)} 个类别")

    # 扫描全量图片
    print("正在扫描图片（train + val）...")
    keys = scan_all_images(dataset_path)
    if len(keys) < 2:
        print(f"仅找到 {len(keys)} 张图片，不足两张，无需去重")
        return
    print(f"共扫描到 {len(keys)} 张图片")

    # 两段式找重（Descriptor 粗筛 + Matcher 验证，GPU 优先）
    pairs = find_duplicate_pairs(dataset_path, keys)
    if not pairs:
        print("没有配对通过 Matcher 验证，无需审核")
        return

    # 聚组并打印摘要
    groups = build_groups(pairs)
    total_in_groups = sum(len(g) for g in groups)
    print(f"发现 {len(pairs)} 个重复对，聚成 {len(groups)} 组"
          f"（涉及 {total_in_groups} 张图）")
    print("\n操作说明：")
    print("  a/a - 组内下一张    s/s - 组内上一张")
    print("  d/d - 保留当前这张（白名单式，未标记的将删除）")
    print("  z/z - 上一组        x/x - 下一组（离开即当前组生效）")
    print("  q/q 或 ESC - 安全退出（已离开的组生效，未审组不动）")
    print("\n开始人工审核...\n")

    # 人工审核（阻塞式窗口交互）
    kept_marks, reviewed_groups = review_window(dataset_path, groups, class_names)

    # 白名单判定并执行删除
    to_delete = compute_to_delete(groups, kept_marks, reviewed_groups)
    if not to_delete:
        print("\n没有需要删除的图片")
        return

    print(f"\n开始执行删除：共 {len(to_delete)} 张"
          f"（白名单式：未标记保留的全部删除）")
    for key in sorted(to_delete):
        delete_image_and_label(dataset_path, key)

    skipped_count = len(groups) - len(reviewed_groups)
    print(f"\n完成！删除 {len(to_delete)} 张图片；"
          f"未审核跳过 {skipped_count} 组（未动）")


if __name__ == "__main__":
    main()
