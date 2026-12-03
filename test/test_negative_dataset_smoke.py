"""
围网V2 负样本候选采集 - 数据源最小实现冒烟测试（测试先行·探针修正版）

任务背景：
围网破损识别模型出现顽固误检，需要收集三类负样本候选图（正常勾花围网 /
普通墙壁 / 人），集中放入 输出\\围网V2 候选仓，由需求方人工目检后再手动
并入训练集。本测试是正式采集脚本（scripts/collect_negative_dataset.py）
动工前的可行性验证。

数据源结论（两轮只读探针实测，探针过程见对话记录）：
1. Open Images 有 Fence/Wall/Person 的全量类名（Fence=/m/0blz9 等），但
   Fence 与 Wall 在框标注里为 0 框（非可框选类），且公开图床直链 403，
   因此 Fence/Wall 弃用 Open Images，Person 改走 Roboflow + COCO
2. Wikimedia Commons 可用：Category:Chain-link fences 分类有真图，
   iiurlwidth 缩略图直链下载成功（自动统一 jpg、控住大小）；墙壁同理
3. Roboflow API Key 有效（workspace 2669807837-qq-com）；导出包为异步
   生成，需触发后轮询取 link；围网场景项目 anand-tzlex/robo-fence
   （651 张，CC BY 4.0，类 person）作"人+围网同框"主源
4. ADE20K 官方直链可达（ADEChallengeData2016.zip，约 922MB），
   fence(id 32)/wall(id 0) 两类可从标注筛图，作围网与墙壁的补充源
5. COCO 官方源（annotations zip + train2017 图床）做 206 可达性验证

冒烟断言与三类样图证据的对应关系：
- 人+围网同框样图：Roboflow robo-fence 导出包解出的图片
- 勾花围网样图：Commons Chain-link fences 分类缩略图
- 墙壁样图：Commons Concrete walls 分类缩略图

测试输出固定保存在 test/out/fence_negative_smoke 下，结束后不删除，
供人工目检内容质量后再放量（与 test_phone_dataset_smoke 的约定一致）。

注意：本测试真实联网；除 test/out 下的下载缓存外不创建、不修改任何文件，
不触碰 输出\\围网V2（候选仓由正式采集脚本创建）。
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import time
import unittest
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

# 让中文输出在 Windows 控制台尽量不乱码（GBK 控制台下 print 中文会抛异常或乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 项目根目录（test/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 冒烟下载输出目录（固定放 test/out 下，测试后保留供人工目检）
SMOKE_OUTPUT_DIR = PROJECT_ROOT / "test" / "out" / "fence_negative_smoke"
# 允许入库的图片扩展名（与项目清洗器家族口径一致）
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Roboflow API 与冒烟用的围网场景项目（CC BY 4.0，可再分发）
ROBOFLOW_API_BASE = "https://api.roboflow.com"
ROBOFLOW_SMOKE_PROJECT = "anand-tzlex/robo-fence"
# 导出格式尝试顺序（Roboflow 导出包内图片与格式无关，取先生成的那个）
ROBOFLOW_FORMATS = ("yolov8", "coco")
# 导出生成轮询：最多 20 次 x 15 秒 = 5 分钟（首触发生成较慢，探针实测需异步等待）
ROBOFLOW_POLL_ROUNDS = 20
ROBOFLOW_POLL_INTERVAL = 15

# Wikimedia Commons API（免账号）与三类负样本的候选分类（按顺序尝试）
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
WIKIMEDIA_FENCE_CATEGORIES = (
    "Category:Chain-link fences",
    "Category:Chain-link fencing",
)
WIKIMEDIA_WALL_CATEGORIES = (
    "Category:Concrete walls",
    "Category:Walls",
)
# 缩略图宽度（1200px 足够 YOLO 训练使用，且自动统一转 jpg、控住单图大小）
WIKIMEDIA_THUMB_WIDTH = 1200

# COCO 与 ADE20K 官方源可达性验证地址
COCO_ANNOTATIONS_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_TRAIN_IMAGE_URLS = (
    # 两个极小编号的历史图片，至少一个应存在（避免个别图缺失导致误报）
    "http://images.cocodataset.org/train2017/000000000009.jpg",
    "http://images.cocodataset.org/train2017/000000000025.jpg",
)
ADE20K_ZIP_URL = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"

# 单次 HTTP 超时（秒）；代理网络下首连可能较慢，放宽到 60 秒
HTTP_TIMEOUT = 60


# ==================== HTTP 工具函数 ====================

def http_get(url: str, timeout: int = HTTP_TIMEOUT, headers: dict = None) -> bytes:
    """GET 一个 URL 并返回原始字节。

    使用 urllib 默认 opener（自动读取 http_proxy/https_proxy 环境变量走代理）。
    请求头带常见 UA，避免个别站点对无 UA 请求的 403 拦截。
    """
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 DataForgeNegativeSmoke/1.0", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def http_get_json(url: str, timeout: int = HTTP_TIMEOUT) -> dict:
    """GET 一个 URL 并把响应解析为 JSON（编码按 UTF-8 宽容处理）"""
    return json.loads(http_get(url, timeout=timeout).decode("utf-8", errors="replace"))


def http_reachable(url: str, want_status: tuple = (200, 206)) -> bool:
    """用 Range 小请求探测 URL 可达性（只拉 128 字节，不下载全量）"""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-127", "User-Agent": "Mozilla/5.0 DataForgeNegativeSmoke/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
            return response.status in want_status
    except Exception:
        # 部分服务器不支持 Range 返回 200 全量也会在这里读超量字节，统一按可达处理
        return False


def looks_like_image(data: bytes) -> bool:
    """按文件魔数粗校验字节流是否为 jpg/png 图片（不完整解析，防损坏图混入）"""
    return data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"


# ==================== 冒烟测试主体 ====================

class TestNegativeSourceSmoke(unittest.TestCase):
    """三类负样本候选源的真实联网冒烟测试（分步串行，方法名数字控制顺序）"""

    @classmethod
    def setUpClass(cls):
        """整类测试共用一次准备：重建输出目录、读取 Roboflow Key"""
        # 无条件删除旧输出目录，避免上次运行残留文件影响本次判断
        if SMOKE_OUTPUT_DIR.exists():
            shutil.rmtree(SMOKE_OUTPUT_DIR)
        SMOKE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        # Roboflow Key 只从环境变量读取（绝不写入任何文件）
        cls.roboflow_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()

    # ---------- 第 1 步：Roboflow（人+围网同框主源） ----------

    def test_1_roboflow_key_and_export(self):
        """步骤1：Key 有效 -> 围网场景项目元数据可查 -> 导出包生成并可解图"""
        self.assertTrue(self.roboflow_key, "环境变量 ROBOFLOW_API_KEY 未设置，无法验证 Roboflow 源")

        # 1a. Key 有效性：根接口返回 workspace 信息
        root_info = http_get_json(f"{ROBOFLOW_API_BASE}/?api_key={self.roboflow_key}")
        workspace = root_info.get("workspaceName") or root_info.get("workspace")
        print(f"[Roboflow] Key 有效，workspace: {workspace}")
        self.assertTrue(workspace, "Roboflow 根接口未返回 workspace，Key 可能无效")

        # 1b. 项目元数据：确认围网场景项目存在并取最新版本号（取版本 id 的末段数字）
        project_info = http_get_json(
            f"{ROBOFLOW_API_BASE}/{ROBOFLOW_SMOKE_PROJECT}?api_key={self.roboflow_key}"
        )
        versions = project_info.get("versions") or []
        self.assertTrue(versions, f"项目 {ROBOFLOW_SMOKE_PROJECT} 没有任何可用版本")
        raw_id = versions[0]["id"] if isinstance(versions[0], dict) else str(versions[0])
        # 版本 id 形如 "anand-tzlex/robo-fence/2"，URL 只需要末段版本数字
        version_number = str(raw_id).rstrip("/").split("/")[-1]
        license_info = project_info.get("license", "未知")
        print(f"[Roboflow] 项目 {ROBOFLOW_SMOKE_PROJECT} 版本: {version_number}（许可: {license_info}）")

        # 1c. 导出包：格式放在 URL 路径段（探针实测的正确形态，顶层直接返回
        # export.link）；已预生成的格式立即可下，未生成的会触发异步生成，
        # 故保留轮询兜底
        format_url = (
            f"{ROBOFLOW_API_BASE}/{ROBOFLOW_SMOKE_PROJECT}/{version_number}"
            f"/{{fmt}}?api_key={self.roboflow_key}"
        )
        download_link = None
        for _poll in range(ROBOFLOW_POLL_ROUNDS):
            for fmt in ROBOFLOW_FORMATS:
                info = http_get_json(format_url.format(fmt=fmt))
                export = info.get("export") or {}
                if export.get("link"):
                    download_link = export["link"]
                    print(f"[Roboflow] 导出包就绪（格式 {fmt}，轮询第 {_poll + 1} 轮）")
                    break
            if download_link:
                break
            time.sleep(ROBOFLOW_POLL_INTERVAL)
        self.assertTrue(download_link, "Roboflow 导出包 5 分钟内未生成完毕，需人工检查该项目")

        # 1d. 下载导出 zip 并解出 1 张图片（zip 只当容器读，不 extractall 落地）
        archive_bytes = http_get(download_link, timeout=600)
        print(f"[Roboflow] 导出包大小: {len(archive_bytes) / 1024 / 1024:.1f} MB")
        extracted_name = None
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            for member in archive.namelist():
                # 跳过目录与 macOS 打包垃圾，取第一个图片成员
                if member.endswith("/") or "__MACOSX" in member:
                    continue
                if Path(member).suffix.lower() in IMAGE_EXTENSIONS:
                    image_bytes = archive.read(member)
                    self.assertTrue(looks_like_image(image_bytes), f"解出的成员不是图片: {member}")
                    destination = SMOKE_OUTPUT_DIR / f"roboflow_person_fence_{Path(member).name}"
                    destination.write_bytes(image_bytes)
                    extracted_name = destination.name
                    break
        self.assertTrue(extracted_name, "导出包内没有找到任何图片成员")
        print(f"[Roboflow] 已解出样图（人+围网场景候选）: {extracted_name}")

    # ---------- 第 2 步：Wikimedia Commons（勾花网 + 墙壁） ----------

    def _download_commons_thumb(self, categories: tuple, save_stem: str) -> str:
        """从 Commons 候选分类逐个尝试，下载一张缩略图到冒烟目录，返回文件名或空串"""
        for category in categories:
            # generator=categorymembers 枚举分类文件；iiurlwidth 让 Commons 返回
            # 统一 jpg 的缩略图直链（thumburl），自动规避原图超大/格式杂的问题
            api_url = (
                f"{WIKIMEDIA_API}?action=query&format=json&generator=categorymembers"
                f"&gcmtitle={urllib.parse.quote(category)}&gcmtype=file&gcmlimit=10"
                f"&prop=imageinfo&iiprop=url|mime|size&iiurlwidth={WIKIMEDIA_THUMB_WIDTH}"
            )
            try:
                data = http_get_json(api_url)
            except Exception as error:
                print(f"[Commons] {category} 查询失败: {error}")
                continue
            pages = (data.get("query") or {}).get("pages") or {}
            if not pages:
                print(f"[Commons] {category} 为空分类，尝试下一个候选名")
                continue
            for page in pages.values():
                imageinfos = page.get("imageinfo") or []
                if not imageinfos:
                    continue
                thumb_url = imageinfos[0].get("thumburl") or ""
                if not thumb_url:
                    continue
                try:
                    image_bytes = http_get(thumb_url)
                except Exception as error:
                    print(f"[Commons] 缩略图下载失败 {thumb_url[:80]}: {error}")
                    continue
                if not looks_like_image(image_bytes):
                    continue
                # thumburl 尾部可能带 ?utm_source=... 查询串，Windows 文件名
                # 不允许问号，落盘前必须剥掉（只保留路径部分）
                clean_name = Path(urllib.parse.urlsplit(thumb_url).path).name
                destination = SMOKE_OUTPUT_DIR / f"{save_stem}_{clean_name}"
                destination.write_bytes(image_bytes)
                print(f"[Commons] 命中分类 {category}: {destination.name}")
                return destination.name
        return ""

    def test_2_commons_fence_and_wall(self):
        """步骤2：Commons 勾花网分类与墙壁分类各下载 1 张缩略图样图"""
        fence_name = self._download_commons_thumb(WIKIMEDIA_FENCE_CATEGORIES, "commons_fence")
        self.assertTrue(fence_name, "Commons 勾花网分类一张图都没能下载")
        wall_name = self._download_commons_thumb(WIKIMEDIA_WALL_CATEGORIES, "commons_wall")
        self.assertTrue(wall_name, "Commons 墙壁分类一张图都没能下载")

    # ---------- 第 3 步：COCO 与 ADE20K 可达性 ----------

    def test_3_coco_and_ade20k_reachability(self):
        """步骤3：COCO 标注包/图床与 ADE20K 官方 zip 的 Range 探测（只探 128 字节）"""
        self.assertTrue(
            http_reachable(COCO_ANNOTATIONS_ZIP_URL),
            "COCO 标注包不可达，person 补充源需要人工检查",
        )
        print("[COCO] 标注包可达（annotations_trainval2017.zip）")

        coco_image_ok = False
        for image_url in COCO_TRAIN_IMAGE_URLS:
            if http_reachable(image_url):
                coco_image_ok = True
                print(f"[COCO] train2017 图床可达: {image_url}")
                break
        self.assertTrue(coco_image_ok, "COCO train2017 图床不可达")

        self.assertTrue(http_reachable(ADE20K_ZIP_URL), "ADE20K 官方 zip 不可达")
        print("[ADE20K] 官方 zip 可达（约 922MB，正式采集时后台下载）")


if __name__ == "__main__":
    # 直接运行时等价于逐个执行用例（unittest 风格保持项目一致）
    unittest.main(verbosity=2)
