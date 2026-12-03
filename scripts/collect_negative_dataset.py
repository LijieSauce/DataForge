"""
围网V2 负样本候选采集驱动脚本

背景与动机：
围网破损识别模型（输出\\围网 数据集）出现顽固误检，对策是补充背景负样本。
本脚本按已批准方案收集三类"负样本候选图"集中放入 输出\\围网V2 候选仓：
1. normal_fence  正常勾花围网（贴近部署场景：勾花网+立柱+户外杂草/路面）
2. wall          普通墙壁（无裂缝混凝土墙优先）
3. person        人（人+围网同框优先，普通含人场景补足）

候选仓是"纯图片仓"：只放图片、零标注、不做 train/val 划分——需求方人工
目检验证合理性后，再自行用 serve/NegativeSampleBuilder.py 按类分批并入
训练数据集（空 txt 语义由 NegativeSampleBuilder 统一写入），本脚本绝不
触碰现有数据集。

数据源结论（test/test_negative_dataset_smoke.py 三绿实测通过，探针记录见对话）：
1. Open Images 的 Fence/Wall 无框标注（非可框选类）且公开图床直链 403，
   故三类均不使用 Open Images（方案批准的备源链路）
2. Wikimedia Commons（免账号）：勾花网与墙壁分类可枚举，iiurlwidth 缩略图
   直链统一转 jpg 且可控大小，为围网纹理与墙壁的主源
3. Roboflow Universe（API Key 走环境变量 ROBOFLOW_API_KEY，绝不落盘）：
   - anand-tzlex/robo-fence v2（651 张，CC BY 4.0，类 person）：
     围网场景人物图，作"人+围网同框"主源
   - polesdataset/cityscapes-external-v1（2651 张，fence 类）：
     城市街道围栏，作正常围网补充源
   - 导出接口形态：格式放 URL 路径段（.../{版本}/{格式}?api_key=...），
     顶层直接返回 export.link
4. ADE20K 官方直链（ADEChallengeData2016.zip 约 922MB，MIT CSAIL）：
   标注中 fence=id 32 / wall=id 0，可按像素筛"含该类"的整图，作两类的
   兜底补充源
5. COCO 2017 val2017（官方源）：instances_val2017.json 筛 person 图，
   图床 images.cocodataset.org 单张直下，作"人"的补充源

使用方式（子命令式，逐步执行，每一步均可独立重跑）：
    python scripts/collect_negative_dataset.py prepare_ade20k             # 下载并解压 ADE20K
    python scripts/collect_negative_dataset.py prepare_coco               # 下载并解压 COCO 标注包
    python scripts/collect_negative_dataset.py collect --category normal_fence   # 勾花围网候选
    python scripts/collect_negative_dataset.py collect --category wall           # 墙壁候选
    python scripts/collect_negative_dataset.py collect --category person         # 人候选
    python scripts/collect_negative_dataset.py audit                      # 三仓对账 + 写 sources_对账.txt

重要约定：
1. Roboflow Key 只从环境变量 ROBOFLOW_API_KEY 读取，绝不硬编码、绝不落盘
2. 幂等可重跑：入库前检查目标文件是否已存在，存在即跳过
3. 大文件（ADE20K/COCO 标注包/Roboflow 导出包）一律流式下载到
   _staging 各自独立子目录（下载产物与脚本目录隔离），解压仅取图片，
   不执行下载内容中的任何代码
4. 不触碰 输出\\围网 与 数据集\\aqw_yolo 的任何既有文件
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

# 让中文输出在 Windows 控制台尽量不乱码（GBK 控制台下 print 中文会抛异常或乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ==================== 路径常量 ====================

# 项目根目录（scripts/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 候选仓根目录（与现有 输出/围网 平级的全新目录）
OUTPUT_ROOT = PROJECT_ROOT / "输出" / "围网V2"
# 大文件暂存区（ADE20K / COCO 标注包 / Roboflow 导出包各自的独立子目录）
STAGING_ROOT = OUTPUT_ROOT / "_staging"

# 三类候选仓目录（纯图片、零标注、不划分 train/val）
CATEGORY_DIRS: dict = {
    "normal_fence": OUTPUT_ROOT / "normal_fence",
    "wall": OUTPUT_ROOT / "wall",
    "person": OUTPUT_ROOT / "person",
}
# 三类目标张数（需求方口径"三到四百"，取上限 400，不足时如实对账报告）
DEFAULT_TARGETS: dict = {
    "normal_fence": 400,
    "wall": 400,
    "person": 400,
}
# 需求方口径为"三到四百"：达到 300 下限即算达标，允许为省时提前收工
# （例如跳过 922MB 的 ADE20K 大包下载），差额由 audit 对账如实报告
MIN_ACCEPTABLE_COUNT = 300

# ADE20K 暂存目录（zip 与解压内容放同一独立子目录）
ADE20K_DIR = STAGING_ROOT / "ade20k"
# ADE20K 官方直链（约 922MB）
ADE20K_ZIP_URL = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"
# ADE20K 标注里的目标类索引（scene_parse_150 类表：0=wall，32=fence；255=void 不算）
ADE20K_CLASS_INDICES: dict = {
    "normal_fence": (32,),
    "wall": (0,),
}

# COCO 暂存目录
COCO_DIR = STAGING_ROOT / "coco"
# COCO 标注包（只下 val2017 标注：体量小且 person 图约 2800 张，够补充配额）
COCO_ANNOTATIONS_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
# COCO val2017 图床单张直链
COCO_VAL_IMAGE_BASE = "http://images.cocodataset.org/val2017/"

# Wikimedia Commons API（免账号）
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
# 缩略图宽度（1200px 足够 YOLO 训练，且 Commons 自动统一转 jpg 控住单图大小）
WIKIMEDIA_THUMB_WIDTH = 1200
# 各类候选的 Commons 分类链（按优先级依次尝试，前面的分类枚举完不够再取下一个）
WIKIMEDIA_CATEGORIES: dict = {
    "normal_fence": ("Category:Chain-link fences", "Category:Chain-link fencing"),
    "wall": ("Category:Concrete walls", "Category:Walls"),
}
# 分类直收文件太少时的兜底检索词（Commons 全站文件命名空间搜索；
# 实测 Category:Walls 这类大分类的内容大多在子分类里，直收文件很少）
WIKIMEDIA_SEARCH_QUERIES: dict = {
    "normal_fence": ("chain-link fence", "chainlink fence", "wire mesh fence"),
    "wall": ("concrete wall", "brick wall", "cement wall"),
}
# 分类子类递归深度（枚举一级子分类后再逐个子分类收直收文件）
WIKIMEDIA_SUBCATEGORY_DEPTH = 1
# Commons 图片过滤：原图宽度下限。低于该宽度的原图会落到
# thumbnail_unscaled 直链（正是触发 429 限流的来源），且小图无训练价值
WIKIMEDIA_MIN_WIDTH = 1024
# 每次下载后的礼让间隔（秒），避免触发 Wikimedia 限流（429 官方建议）
WIKIMEDIA_DOWNLOAD_INTERVAL = 0.3
# Commons 并发下载线程数（单线程实测约 7 秒/张，4 路并发压缩补采时长；
# 每线程保留礼让间隔，整体请求率仍属温和，不易触发 429）
WIKIMEDIA_WORKERS = 4

# Roboflow API（Key 从环境变量读取）与候选项目配置
ROBOFLOW_API_BASE = "https://api.roboflow.com"
# 各类候选的 Roboflow 项目链：(workspace/project, 允许的导出格式优先序,
# 类名过滤（只收标签含该类的图），文件名标签)
ROBOFLOW_PROJECTS: dict = {
    "person": [
        # 围网场景人物图（CC BY 4.0），单类 person，全图可用：同框优先主源
        ("anand-tzlex/robo-fence", ("yolov8", "coco"), None, "robo_fenceperson"),
    ],
    "normal_fence": [
        # 城市街道围栏（fence 类，Cityscapes 派生）：只收含 fence 标注的图
        ("polesdataset/cityscapes-external-v1", ("yolov8", "yolov5pytorch", "coco"), "fence", "robo_cityfence"),
    ],
    "wall": [],
}
# Roboflow 导出包暂存目录
ROBOFLOW_STAGING_DIR = STAGING_ROOT / "roboflow"

# 单次 HTTP 超时（秒）；代理网络下首连较慢，放宽处理
HTTP_TIMEOUT = 60
# 单请求重试次数（下载类失败重试，间隔递增）
HTTP_RETRIES = 3
# 入库图片扩展名（与项目清洗器家族口径一致）
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
# 进度打印间隔（每入库多少张打印一次）
PROGRESS_EVERY = 50


# ==================== HTTP 工具函数 ====================

def http_get(url: str, timeout: int = HTTP_TIMEOUT, headers: dict = None) -> bytes:
    """GET 一个 URL 并返回原始字节（带重试）。

    使用 urllib 默认 opener（自动读取 http_proxy/https_proxy 环境变量走代理）。
    请求头带常见 UA，避免个别站点对无 UA 请求的 403 拦截。
    """
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 DataForgeNegativeCollect/1.0", **(headers or {})}
    )
    last_error = None
    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as error:
            last_error = error
            if attempt < HTTP_RETRIES:
                # 429 限流按 Wikimedia 官方建议拉长退避（20s）；其余错误递增退避（2s / 4s）
                wait_seconds = 20 if getattr(error, "code", None) == 429 else 2 * attempt
                time.sleep(wait_seconds)
    raise RuntimeError(f"GET 失败（重试 {HTTP_RETRIES} 次）: {url}: {last_error}")


def http_get_json(url: str, timeout: int = HTTP_TIMEOUT) -> dict:
    """GET 一个 URL 并把响应解析为 JSON（编码按 UTF-8 宽容处理）"""
    return json.loads(http_get(url, timeout=timeout).decode("utf-8", errors="replace"))


def http_download_to_file(url: str, destination: Path, timeout: int = 600) -> None:
    """流式下载大文件到本地（逐块写盘，不把整个文件读进内存）"""
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 DataForgeNegativeCollect/1.0"}
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, \
                    open(destination, "wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            return
        except Exception as error:
            last_error = error
            if attempt < HTTP_RETRIES:
                time.sleep(2 * attempt)
    raise RuntimeError(f"下载失败（重试 {HTTP_RETRIES} 次）: {url}: {last_error}")


def looks_like_image(data: bytes) -> bool:
    """按文件魔数粗校验字节流是否为 jpg/png 图片（不完整解析，防损坏图混入）"""
    return data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"


def ensure_dir(path: Path) -> Path:
    """确保目录存在（不存在则创建），返回该目录路径"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def count_images(directory: Path) -> int:
    """统计目录下的图片文件数量（按常见图片扩展名过滤）"""
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def sanitize_stem(stem: str) -> str:
    """消毒文件名主干：替换 Windows 非法字符、截断超长名。

    Commons 等来源的原始文件名可能包含 < > : " / \\ | ? * 等字符或超长，
    直接落盘会在 Windows 上抛 OSError，统一替换为下划线并限长。
    """
    sanitized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
    return sanitized[:120] if len(sanitized) > 120 else sanitized


def save_image_bytes(category_key: str, tag: str, stem: str, data: bytes) -> bool:
    """把一张图片字节流入库到候选仓（带魔数校验与幂等跳过）。

    文件名统一 {tag}_{消毒后的原文件名主干}.jpg，防不同来源重名；
    已存在同名文件视为入库过，返回 False 供调用方对账。

    Returns:
        True=本次新入库，False=校验失败或同名已存在被跳过
    """
    if not looks_like_image(data):
        return False
    destination = CATEGORY_DIRS[category_key] / f"{tag}_{sanitize_stem(stem)}.jpg"
    if destination.exists():
        return False
    destination.write_bytes(data)
    return True


def remaining_quota(category_key: str, target: int) -> int:
    """计算某类候选仓还差的张数（目标数 - 现有张数，不低于 0）"""
    return max(0, target - count_images(CATEGORY_DIRS[category_key]))


# ==================== 来源一：Wikimedia Commons ====================

def commons_iter_file_pages(base_params: dict):
    """通用 Commons 文件查询迭代器：自动合并全部 continue 参数翻页。

    逐个产出 (文件标题, imageinfo 首元素)。iiurlwidth 会让 imageinfo 携带
    统一 jpg 的缩略图直链（thumburl）。关键实现点：Commons 的翻页令牌有
    多个（cmcontinue / iicontinue 等），continue 返回的参数必须全部带回，
    缺一个都会导致重复页或提前截断——第一版实现只带了 cmcontinue，
    实测每页在 50 个左右提前断流，正是本次补丁的根因之一。
    """
    params = dict(base_params)
    params.update({
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": str(WIKIMEDIA_THUMB_WIDTH),
    })
    while True:
        data = http_get_json(f"{WIKIMEDIA_API}?{urllib.parse.urlencode(params)}")
        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            imageinfos = page.get("imageinfo") or []
            if imageinfos:
                yield page.get("title", ""), imageinfos[0]
        # 翻页：没有 continue 参数说明枚举完毕
        continue_params = data.get("continue") or {}
        if not continue_params:
            return
        params.update({key: str(value) for key, value in continue_params.items()})


def commons_category_file_params(category: str) -> dict:
    """构造"枚举分类直收文件"的查询参数（gcmlimit=50 按页翻）"""
    return {
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "file",
        "gcmlimit": "50",
    }


def commons_search_file_params(query_text: str) -> dict:
    """构造"全站文件命名空间搜索"的查询参数（分类直收文件不足时的兜底池）"""
    return {
        "generator": "search",
        "gsrsearch": query_text,
        "gsrnamespace": "6",
        "gsrlimit": "50",
    }


def commons_subcategories(category: str) -> list:
    """枚举一个分类下的一级子分类标题列表（供递归一层扩大池子）"""
    params = {
        "action": "query",
        "format": "json",
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "subcat",
        "gcmlimit": "500",
    }
    subcategories = []
    while True:
        data = http_get_json(f"{WIKIMEDIA_API}?{urllib.parse.urlencode(params)}")
        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            subcategories.append(page.get("title", ""))
        continue_params = data.get("continue") or {}
        if not continue_params:
            return subcategories
        params.update({key: str(value) for key, value in continue_params.items()})


def collect_from_commons(category_key: str, tag: str, quota: int) -> int:
    """从 Commons 采集缩略图入库，返回本次新入库张数。

    池子顺序（实测大分类直收文件少，逐级扩大）：
    1. 根分类直收文件
    2. 一级子分类的直收文件（WIKIMEDIA_SUBCATEGORY_DEPTH 控制）
    3. 全站文件搜索兜底（WIKIMEDIA_SEARCH_QUERIES）
    每张下载间礼让休眠防限流；原图宽度低于 WIKIMEDIA_MIN_WIDTH 的跳过
    （thumbnail_unscaled 直链会触发 429 限流，且小图无训练价值）。
    """
    if quota <= 0:
        return 0
    ensure_dir(CATEGORY_DIRS[category_key])

    # 组装池子列表：[(池子说明, 查询参数), ...]
    pools = []
    for category in WIKIMEDIA_CATEGORIES[category_key]:
        pools.append((f"分类直收 {category}", commons_category_file_params(category)))
        for _depth in range(WIKIMEDIA_SUBCATEGORY_DEPTH):
            for subcategory in commons_subcategories(category):
                pools.append((f"子分类 {subcategory}", commons_category_file_params(subcategory)))
    for query_text in WIKIMEDIA_SEARCH_QUERIES[category_key]:
        pools.append((f"搜索 {query_text}", commons_search_file_params(query_text)))

    # 跨池子按标题去重（同一文件可能同时出现在分类与搜索结果里）
    seen_titles = set()
    added = 0
    thumb_prefix = f"{WIKIMEDIA_THUMB_WIDTH}px-"
    # 池子仍按优先级顺序枚举；每个池子先把候选清单枚举完（纯 API 调用很快），
    # 再用线程池并发下载——单线程实测约 7 秒/张，补采 350 张要 40 分钟，
    # 并发 WIKIMEDIA_WORKERS 路把耗时压到十分钟量级
    for pool_name, base_params in pools:
        if added >= quota:
            break
        remaining = quota - added
        print(f"[Commons] 池子: {pool_name}（还需 {remaining} 张，并发 {WIKIMEDIA_WORKERS} 路）")
        candidates = []
        for title, info in commons_iter_file_pages(base_params):
            if len(candidates) >= remaining:
                break
            if title in seen_titles:
                continue
            seen_titles.add(title)
            width = info.get("width", 0) or 0
            thumb_url = info.get("thumburl") or ""
            if width < WIKIMEDIA_MIN_WIDTH or not thumb_url:
                continue
            candidates.append((title, thumb_url))

        downloaded = failed = 0
        counter_lock = threading.Lock()

        def _download_one(item) -> None:
            """下载一张候选图入库（线程池工作单元，计数用锁保护）"""
            nonlocal downloaded, failed, added
            title, thumb_url = item
            try:
                image_bytes = http_get(thumb_url)
            except Exception as error:
                with counter_lock:
                    failed += 1
                print(f"[Commons] 下载失败跳过: {title}: {error}")
                return
            # 礼让休眠：每张下载后留间隔，降低触发 429 限流的概率
            time.sleep(WIKIMEDIA_DOWNLOAD_INTERVAL)
            # thumburl 尾部可能带 ?utm_source=... 查询串，Windows 文件名不允许
            # 问号，落盘前剥掉；缩略图统一带 {宽度}px- 前缀，顺手去掉更可读
            clean_name = Path(urllib.parse.urlsplit(thumb_url).path).name
            stem = sanitize_stem(Path(clean_name).stem)
            if stem.startswith(thumb_prefix):
                stem = stem[len(thumb_prefix):]
            if save_image_bytes(category_key, tag, stem, image_bytes):
                with counter_lock:
                    added += 1
                    downloaded += 1
                    if downloaded % PROGRESS_EVERY == 0:
                        print(f"[Commons] 已入库 {downloaded} 张（累计 {added}/{quota}）")

        with concurrent.futures.ThreadPoolExecutor(max_workers=WIKIMEDIA_WORKERS) as executor:
            list(executor.map(_download_one, candidates))
        print(f"[Commons] 池子结束: 本次新增 {downloaded}，失败 {failed}")
    return added


# ==================== 来源二：Roboflow ====================

def get_roboflow_key() -> str:
    """从环境变量读取 Roboflow API Key（绝不落盘），缺失则给出明确指引"""
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "环境变量 ROBOFLOW_API_KEY 未设置：请在运行前执行 "
            "$env:ROBOFLOW_API_KEY='<你的Key>' 后再运行本命令"
        )
    return key


def roboflow_latest_version(project: str, api_key: str) -> str:
    """查询项目的最新版本号（取版本 id 的末段数字，id 形如 ws/proj/2）"""
    project_info = http_get_json(f"{ROBOFLOW_API_BASE}/{project}?api_key={api_key}")
    versions = project_info.get("versions") or []
    if not versions:
        raise RuntimeError(f"Roboflow 项目 {project} 没有任何可用版本")
    raw_id = versions[0]["id"] if isinstance(versions[0], dict) else str(versions[0])
    return str(raw_id).rstrip("/").split("/")[-1]


def roboflow_download_export(project: str, formats: tuple, api_key: str) -> Path:
    """下载项目最新版本的导出包到暂存区，返回 zip 本地路径。

    接口形态（探针实测）：格式放 URL 路径段，顶层直接返回 export.link；
    已预生成的格式立即可下，未生成的会触发异步生成，故保留轮询兜底。
    """
    version_number = roboflow_latest_version(project, api_key)
    format_url = (
        f"{ROBOFLOW_API_BASE}/{project}/{version_number}"
        f"/{{fmt}}?api_key={api_key}"
    )
    download_link = None
    chosen_format = None
    # 已生成格式立即取用；都没有则轮询等生成（最多 20 x 15 秒）
    for _poll in range(20):
        for fmt in formats:
            info = http_get_json(format_url.format(fmt=fmt))
            export = info.get("export") or {}
            if export.get("link"):
                download_link = export["link"]
                chosen_format = fmt
                break
        if download_link:
            break
        print(f"[Roboflow] {project} 导出生成中（轮询第 {_poll + 1} 轮）...")
        time.sleep(15)
    if not download_link:
        raise RuntimeError(f"Roboflow 项目 {project} 导出包 5 分钟内未生成完毕")

    zip_path = ROBOFLOW_STAGING_DIR / f"{project.replace('/', '_')}_{chosen_format}.zip"
    if not zip_path.exists():
        print(f"[Roboflow] 下载导出包（格式 {chosen_format}）-> {zip_path.name}")
        http_download_to_file(download_link, zip_path)
    print(f"[Roboflow] 导出包就绪: {zip_path}（{zip_path.stat().st_size / 1024 / 1024:.1f} MB）")
    return zip_path


def roboflow_class_ids(zip_path: Path, class_name_filter: str) -> list:
    """在导出包内解析 data.yaml，返回类名过滤对应的类 id 列表。

    无过滤需求时返回空列表。data.yaml 缺失或类名匹配不到时返回 None
    交由调用方报错（宁可失败也不把非目标类的图当目标类入库）。
    """
    if not class_name_filter:
        return []
    with zipfile.ZipFile(zip_path) as archive:
        yaml_members = [m for m in archive.namelist() if Path(m).name == "data.yaml"]
        if not yaml_members:
            return None
        import yaml

        content = yaml.safe_load(archive.read(yaml_members[0]).decode("utf-8"))
    names_field = content.get("names") if isinstance(content, dict) else None
    if isinstance(names_field, dict):
        # Roboflow 有时把 names 写成 {0: xxx} 字典形式
        names = [str(names_field[key]) for key in sorted(names_field)]
    elif isinstance(names_field, list):
        names = [str(n) for n in names_field]
    else:
        return None
    needle = class_name_filter.lower()
    matched = [index for index, name in enumerate(names) if needle in name.lower()]
    return matched


def collect_from_roboflow(project: str, formats: tuple, category_key: str,
                          tag: str, quota: int, class_name_filter: str = None) -> int:
    """从一个 Roboflow 项目导出包中提取图片入库，返回本次新入库张数。

    - class_name_filter 为 None：全部图片入库（单类项目）
    - 有过滤时：只收标签文件中含目标类 id 的图片（多类项目按类筛图）
    zip 只当容器随机读取，不整体解压落地；下载产物只进 _staging。
    """
    if quota <= 0:
        return 0
    ensure_dir(CATEGORY_DIRS[category_key])
    ensure_dir(ROBOFLOW_STAGING_DIR)
    api_key = get_roboflow_key()
    zip_path = roboflow_download_export(project, formats, api_key)

    # 解析类过滤目标 id（无过滤时空列表；解析失败返回 None 直接报错）
    target_ids = roboflow_class_ids(zip_path, class_name_filter)
    if target_ids is None:
        raise RuntimeError(f"项目 {project} 的 data.yaml 缺失或无法解析，无法按类筛图")
    if class_name_filter and not target_ids:
        print(f"[Roboflow] 项目 {project} 类别表中没有 '{class_name_filter}'，跳过该项目")
        return 0
    target_id_set = set(target_ids)

    added = 0
    with zipfile.ZipFile(zip_path) as archive:
        # 第一遍：建立图片成员清单（跳过目录与 macOS 打包垃圾）
        image_members = [
            m for m in archive.namelist()
            if not m.endswith("/") and "__MACOSX" not in m
            and Path(m).suffix.lower() in IMAGE_EXTENSIONS
        ]
        # 有类过滤时只扫标签文件（小文本），确定含目标类 id 的图片主干名
        allowed_stems = None
        if class_name_filter:
            allowed_stems = set()
            for member in archive.namelist():
                if not member.endswith("/") and Path(member).suffix.lower() == ".txt":
                    for line in archive.read(member).decode("utf-8", errors="replace").splitlines():
                        parts = line.split()
                        if parts and int(float(parts[0])) in target_id_set:
                            allowed_stems.add(Path(member).stem)
                            break
            print(f"[Roboflow] 含 '{class_name_filter}' 标注的图片: {len(allowed_stems)} 张")

        for member in image_members:
            if added >= quota:
                break
            stem = Path(member).stem
            if allowed_stems is not None and stem not in allowed_stems:
                continue
            image_bytes = archive.read(member)
            if save_image_bytes(category_key, tag, stem, image_bytes):
                added += 1
                if added % PROGRESS_EVERY == 0:
                    print(f"[Roboflow] {project} 已入库 {added}/{quota}")
    print(f"[Roboflow] 项目 {project} 结束: 本次新增 {added}")
    return added


# ==================== 来源三：ADE20K ====================

def _expected_remote_size(url: str) -> int:
    """探测远端文件总字节数（Range 首包的 Content-Range 斜杠后的 total）"""
    request = urllib.request.Request(
        url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0 DataForgeNegativeCollect/1.0"}
    )
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
        content_range = response.headers.get("Content-Range", "")
    # 形如 "bytes 0-0/967382037"
    total_text = content_range.rsplit("/", 1)[-1] if "/" in content_range else ""
    return int(total_text) if total_text.isdigit() else 0


def _download_with_resume(url: str, destination: Path, max_rounds: int = 30) -> None:
    """断点续传下载：代理中途截断大传输时从已下字节续传，直到完整。

    实测本机代理会在大文件传输中途截断（922MB 只落盘 108MB 且无异常，
    zip 打不开），普通整包下载对这种链路不可靠，故按 Range 续传兜底；
    拿不到远端总大小时退化为普通整包下载。
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = _expected_remote_size(url)
    if total <= 0:
        http_download_to_file(url, destination)
        return
    for _round in range(max_rounds):
        current = destination.stat().st_size if destination.exists() else 0
        if current >= total:
            break
        request = urllib.request.Request(
            url,
            headers={"Range": f"bytes={current}-", "User-Agent": "Mozilla/5.0 DataForgeNegativeCollect/1.0"},
        )
        with urllib.request.urlopen(request, timeout=600) as response, \
                open(destination, "ab") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        print(f"续传进度: {destination.stat().st_size / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB")
    final_size = destination.stat().st_size if destination.exists() else 0
    if final_size != total:
        raise IOError(f"下载不完整: {destination}（{final_size}/{total} 字节），请重跑 prepare_ade20k")


def _ade20k_zip_is_valid(zip_path: Path) -> bool:
    """校验 ADE20K zip 完整性（能打开且无坏成员）"""
    try:
        with zipfile.ZipFile(zip_path) as archive:
            return archive.testzip() is None
    except Exception:
        return False


def prepare_ade20k() -> Path:
    """下载并解压 ADE20K 官方 zip 到暂存区，返回解压根目录（幂等，支持续传）"""
    zip_path = ADE20K_DIR / "ADEChallengeData2016.zip"
    extract_root = ADE20K_DIR
    # 幂等：解压标记目录存在则跳过（图片目录作为完整性依据）
    if (extract_root / "ADEChallengeData2016" / "images").is_dir():
        print(f"ADE20K 已就绪: {extract_root}")
        return extract_root
    if not zip_path.exists():
        ensure_dir(ADE20K_DIR)
        print(f"下载 ADE20K（约 922MB，支持断点续传）-> {zip_path}")
        _download_with_resume(ADE20K_ZIP_URL, zip_path)
        print(f"下载完成: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")
    # 完整性自检；发现上次代理截断的损坏产物则删除重下（续传从零开始）
    if not _ade20k_zip_is_valid(zip_path):
        print(f"zip 损坏/不完整，删除后重新下载: {zip_path}")
        zip_path.unlink()
        _download_with_resume(ADE20K_ZIP_URL, zip_path)
        if not _ade20k_zip_is_valid(zip_path):
            raise IOError(f"ADE20K zip 重下后仍损坏: {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        print("完整性校验通过，开始解压（内容较大，需数分钟）...")
        # 安全解压：只解压图片/标注类成员，跳过任何可执行/脚本类成员
        for member in archive.namelist():
            if member.endswith("/") or "__MACOSX" in member:
                continue
            if Path(member).suffix.lower() not in (".jpg", ".png", ".txt", ".object", ".mat"):
                continue
            archive.extract(member, extract_root)
    print(f"解压完成: {extract_root}")
    return extract_root


def collect_from_ade20k(category_key: str, tag: str, quota: int, seed: int = 42) -> int:
    """从 ADE20K 筛"标注含目标类像素"的整图入库，返回本次新入库张数。

    筛选逻辑：annotations 下每张调色板 png 的像素值即类索引，检查目标类
    索引是否出现；出现则把同名 jpg 图片复制入库。固定 seed 打乱扫描顺序，
    保证多类混合场景下的抽取结果可复现。
    """
    if quota <= 0:
        return 0
    ensure_dir(CATEGORY_DIRS[category_key])
    root = prepare_ade20k()
    annotations_root = root / "ADEChallengeData2016" / "annotations"
    images_root = root / "ADEChallengeData2016" / "images"
    if not annotations_root.is_dir():
        raise FileNotFoundError(f"ADE20K 标注目录缺失: {annotations_root}")

    from PIL import Image
    import numpy as np

    # 收集全部标注文件并按固定 seed 打乱（每张标注对应一张同名图片）
    annotation_files = sorted(annotations_root.rglob("*.png"))
    rng = random.Random(seed)
    rng.shuffle(annotation_files)
    print(f"[ADE20K] 标注总数 {len(annotation_files)}，目标类索引 {ADE20K_CLASS_INDICES[category_key]}")

    target_indices = set(ADE20K_CLASS_INDICES[category_key])
    added = scanned = 0
    for annotation_path in annotation_files:
        if added >= quota:
            break
        scanned += 1
        try:
            # 调色板 png 直接读出类索引矩阵（255=void 不参与判断）
            with Image.open(annotation_path) as mask:
                indices = set(np.unique(np.array(mask)).tolist())
        except Exception:
            continue
        if not (indices & target_indices):
            continue
        # 同名图片在 images 下（annotations 与 images 子目录一一对应）
        image_path = images_root / annotation_path.relative_to(annotations_root).with_suffix(".jpg")
        if not image_path.exists():
            continue
        destination = CATEGORY_DIRS[category_key] / f"{tag}_{image_path.stem}.jpg"
        if destination.exists():
            # 幂等：同名已存在视为入库过
            added += 1
            continue
        shutil.copy2(image_path, destination)
        added += 1
        if added % PROGRESS_EVERY == 0:
            print(f"[ADE20K] 已入库 {added}/{quota}（扫描 {scanned} 张标注）")
    print(f"[ADE20K] 结束: 本次新增 {added}（扫描 {scanned} 张标注）")
    return added


# ==================== 来源四：COCO person ====================

def prepare_coco() -> Path:
    """下载并解压 COCO 标注包到暂存区，返回解压根目录（幂等）"""
    zip_path = COCO_DIR / "annotations_trainval2017.zip"
    if (COCO_DIR / "annotations" / "instances_val2017.json").exists():
        print(f"COCO 标注已就绪: {COCO_DIR}")
        return COCO_DIR
    if not zip_path.exists():
        ensure_dir(COCO_DIR)
        print(f"下载 COCO 标注包（约 241MB）-> {zip_path}")
        http_download_to_file(COCO_ANNOTATIONS_ZIP_URL, zip_path)
        print(f"下载完成: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")
    with zipfile.ZipFile(zip_path) as archive:
        bad_file = archive.testzip()
        if bad_file is not None:
            raise IOError(f"COCO zip 包损坏（首个坏文件: {bad_file}）: {zip_path}")
        # 只解压 val2017 实例标注（本任务用不到其余标注，控制暂存体积）
        for member in archive.namelist():
            if "instances_val2017" in member and not member.endswith("/"):
                archive.extract(member, COCO_DIR)
    print(f"解压完成: {COCO_DIR}")
    return COCO_DIR


def collect_coco_person(tag: str, quota: int, seed: int = 42) -> int:
    """从 COCO val2017 筛 person 图并从官方图床逐张下载入库。

    说明：COCO 80 类里没有 fence 类，无法在标注层面筛"人+围网同框"，
    因此本源只保证"图里有人"（同框需求靠 Roboflow robo-fence 主源满足，
    本源为数量补充；场景是否合适由需求方人工目检把关）。
    """
    if quota <= 0:
        return 0
    ensure_dir(CATEGORY_DIRS["person"])
    root = prepare_coco()
    annotation_json = root / "annotations" / "instances_val2017.json"
    with open(annotation_json, "r", encoding="utf-8") as handle:
        coco = json.load(handle)

    # COCO 0-based 类 id：person = 0（与项目手机采集脚本的同款约定一致）
    PERSON_CLASS_ID = 0
    image_id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}
    person_image_ids = {
        ann["image_id"] for ann in coco["annotations"] if ann["category_id"] == PERSON_CLASS_ID
    }
    person_ids = sorted(person_image_ids)
    rng = random.Random(seed)
    rng.shuffle(person_ids)
    print(f"[COCO] val2017 含 person 的图片共 {len(person_ids)} 张，目标 {quota} 张")

    added = failed = 0
    for image_id in person_ids:
        if added >= quota:
            break
        file_name = image_id_to_file[image_id]
        destination = CATEGORY_DIRS["person"] / f"{tag}_{Path(file_name).stem}.jpg"
        if destination.exists():
            # 幂等：同名已存在视为入库过
            added += 1
            continue
        try:
            image_bytes = http_get(COCO_VAL_IMAGE_BASE + file_name, timeout=120)
        except Exception as error:
            failed += 1
            print(f"[COCO] 下载失败跳过: {file_name}: {error}")
            continue
        if save_image_bytes("person", tag, Path(file_name).stem, image_bytes):
            added += 1
            if added % PROGRESS_EVERY == 0:
                print(f"[COCO] 已入库 {added}/{quota}")
    print(f"[COCO] 结束: 本次新增 {added}，下载失败 {failed}")
    return added


# ==================== 子命令：collect ====================

def cmd_collect(args) -> None:
    """按类别串起候选源链采集到目标张数（每源贡献完即止，不够用下一源补）。

    源优先级（按 smoke 探针结论定）：
    - normal_fence: Commons 勾花网分类 -> Roboflow 城市围栏 -> ADE20K fence
    - wall:         Commons 混凝土墙/墙分类 -> ADE20K wall
    - person:       Roboflow 围网场景人（同框优先） -> COCO person（数量补足）
    """
    category_key = args.category
    target = args.target if args.target is not None else DEFAULT_TARGETS[category_key]
    existing = count_images(CATEGORY_DIRS[category_key])
    print("=" * 60)
    print(f"采集目标: {category_key} 总量 {target} 张（现有 {existing} 张，还差 {max(0, target - existing)} 张）")

    if category_key == "normal_fence":
        quota = remaining_quota(category_key, target)
        added = collect_from_commons(category_key, "commons_chainlink", quota)
        print(f"--> Commons 贡献 {added} 张，当前 {count_images(CATEGORY_DIRS[category_key])}/{target}")
        quota = remaining_quota(category_key, target)
        added = collect_from_roboflow(
            "polesdataset/cityscapes-external-v1", ("yolov8", "yolov5pytorch", "coco"),
            category_key, "robo_cityfence", quota, class_name_filter="fence",
        )
        print(f"--> Roboflow 贡献 {added} 张，当前 {count_images(CATEGORY_DIRS[category_key])}/{target}")
        quota = remaining_quota(category_key, target)
        # ADE20K 需要先下 922MB 官方大包：已满足 300 下限则跳过，为需求方省约 20 分钟
        if quota > 0 and count_images(CATEGORY_DIRS[category_key]) >= MIN_ACCEPTABLE_COUNT:
            print(f"--> 已达 {MIN_ACCEPTABLE_COUNT} 张下限，跳过 ADE20K 大包下载（差额 {quota} 张如实计入对账）")
        else:
            added = collect_from_ade20k(category_key, "ade_fence", quota)
            print(f"--> ADE20K 贡献 {added} 张，当前 {count_images(CATEGORY_DIRS[category_key])}/{target}")
    elif category_key == "wall":
        quota = remaining_quota(category_key, target)
        added = collect_from_commons(category_key, "commons_wall", quota)
        print(f"--> Commons 贡献 {added} 张，当前 {count_images(CATEGORY_DIRS[category_key])}/{target}")
        quota = remaining_quota(category_key, target)
        # ADE20K 需要先下 922MB 官方大包：已满足 300 下限则跳过，为需求方省约 20 分钟
        if quota > 0 and count_images(CATEGORY_DIRS[category_key]) >= MIN_ACCEPTABLE_COUNT:
            print(f"--> 已达 {MIN_ACCEPTABLE_COUNT} 张下限，跳过 ADE20K 大包下载（差额 {quota} 张如实计入对账）")
        else:
            added = collect_from_ade20k(category_key, "ade_wall", quota)
            print(f"--> ADE20K 贡献 {added} 张，当前 {count_images(CATEGORY_DIRS[category_key])}/{target}")
    elif category_key == "person":
        quota = remaining_quota(category_key, target)
        added = collect_from_roboflow(
            "anand-tzlex/robo-fence", ("yolov8", "coco"),
            category_key, "robo_fenceperson", quota, class_name_filter=None,
        )
        print(f"--> Roboflow 围网场景人贡献 {added} 张，当前 {count_images(CATEGORY_DIRS[category_key])}/{target}")
        quota = remaining_quota(category_key, target)
        added = collect_coco_person("coco_person", quota)
        print(f"--> COCO person 贡献 {added} 张，当前 {count_images(CATEGORY_DIRS[category_key])}/{target}")

    final_count = count_images(CATEGORY_DIRS[category_key])
    print("=" * 60)
    if final_count >= 300:
        print(f"采集完成: {category_key} 现有 {final_count} 张（目标 {target}，最低要求 300 达标）")
    else:
        print(f"警告: {category_key} 仅 {final_count} 张，低于最低要求 300 张，请在 audit 对账后决定补源策略")


# ==================== 子命令：audit ====================

# 各来源的许可证与用途说明（写入 sources_对账.txt，供需求方留档检验）
SOURCE_NOTES = {
    "commons_chainlink": "Wikimedia Commons Category:Chain-link fences（免账号；Commons 全站为自由许可，具体文件许可可按文件名在 commons.wikimedia.org 检索）",
    "robo_cityfence": "Roboflow Universe polesdataset/cityscapes-external-v1（Cityscapes 派生，限非商业科研用途；只收含 fence 标注的图）",
    "ade_fence": "ADE20K / MIT CSAIL ADEChallengeData2016（限科研用途；标注含 fence 像素的整图）",
    "commons_wall": "Wikimedia Commons Category:Concrete walls / Category:Walls（免账号自由许可，具体文件按文件名检索）",
    "ade_wall": "ADE20K / MIT CSAIL ADEChallengeData2016（限科研用途；标注含 wall 像素的整图）",
    "robo_fenceperson": "Roboflow Universe anand-tzlex/robo-fence v2（CC BY 4.0；围网场景人物图，人+围网同框主源）",
    "coco_person": "COCO 2017 val2017（Flickr 使用条款，科研用途；仅保证图内含 person，场景需人工目检）",
}


def cmd_audit(args) -> None:
    """三仓对账：统计各目录总数与来源构成，写 sources_对账.txt 留档"""
    report_lines = []
    report_lines.append(f"围网V2 负样本候选仓对账（生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}）")
    report_lines.append("=" * 60)
    print("=" * 60)
    all_ok = True
    for category_key, category_dir in CATEGORY_DIRS.items():
        total = count_images(category_dir)
        status = "达标（>=300）" if total >= 300 else "不足 300，需补源"
        if total < 300:
            all_ok = False
        print(f"[{category_key}] 共 {total} 张 -> {category_dir}（{status}）")
        report_lines.append(f"[{category_key}] 共 {total} 张（{status}）")
        # 按文件名前缀统计来源构成（tag 可能含下划线，按 SOURCE_NOTES 的
        # 最长前缀匹配归组，如 commons_chainlink_xxx -> commons_chainlink）
        per_tag: dict = {}
        if category_dir.is_dir():
            for path in category_dir.iterdir():
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                tag = next(
                    (key for key in sorted(SOURCE_NOTES, key=len, reverse=True)
                     if path.stem.startswith(key + "_")),
                    path.stem.split("_", 1)[0],
                )
                per_tag[tag] = per_tag.get(tag, 0) + 1
        for tag, count in sorted(per_tag.items()):
            note = SOURCE_NOTES.get(tag, "未知来源")
            print(f"    {tag}: {count} 张 | {note}")
            report_lines.append(f"    {tag}: {count} 张 | {note}")

    report_lines.append("=" * 60)
    report_lines.append("并入提示（需求方手动操作）:")
    report_lines.append("1. 目检剔除不合理候选（如: 勾花网分类里混入的远景杂图、Commons 分类里围网不显眼的图）")
    report_lines.append("2. 按 serve/NegativeSampleBuilder.py 分批并入: 每类一个 source_dir + 独立 prefix，")
    report_lines.append("   负样本总量不超过正样本总量的 10%~30%（NegativeSampleBuilder 注释守则）")
    report_lines.append("3. _staging 目录为下载暂存区（ADE20K/COCO/Roboflow 导出包），确认无误后可整体删除")
    manifest_path = OUTPUT_ROOT / "sources_对账.txt"
    ensure_dir(OUTPUT_ROOT)
    manifest_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("=" * 60)
    print(f"对账清单已写入: {manifest_path}")
    print("全部三类达标" if all_ok else "存在不足 300 的类别，请按上方提示补源")


# ==================== 命令行入口 ====================

def build_parser() -> argparse.ArgumentParser:
    """构建子命令解析器（每个子命令对应一个独立可重跑的流程步骤）"""
    parser = argparse.ArgumentParser(description="围网V2 负样本候选采集驱动脚本")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare_ade20k", help="下载并解压 ADE20K 官方包（约 922MB）")
    subparsers.add_parser("prepare_coco", help="下载并解压 COCO val2017 标注包（约 241MB）")

    collect_parser = subparsers.add_parser("collect", help="按类别采集候选图到围网V2 候选仓")
    collect_parser.add_argument(
        "--category", required=True, choices=("normal_fence", "wall", "person"),
        help="候选类别: normal_fence=勾花围网 / wall=墙壁 / person=人",
    )
    collect_parser.add_argument(
        "--target", type=int, default=None,
        help="该类目标总张数（默认 400，最低要求 300）",
    )

    subparsers.add_parser("audit", help="三仓对账并写 sources_对账.txt")
    return parser


def main() -> None:
    """入口：解析子命令并分发到对应处理函数"""
    parser = build_parser()
    args = parser.parse_args()

    handlers = {
        "prepare_ade20k": lambda a: prepare_ade20k(),
        "prepare_coco": lambda a: prepare_coco(),
        "collect": cmd_collect,
        "audit": cmd_audit,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
