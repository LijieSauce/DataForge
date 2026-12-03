"""
Ultralytics 平台 NDJSON 导出格式转换器 - NdjsonToYOLO
将 Ultralytics 平台（platform.ultralytics.com）Export 导出的 NDJSON 数据集
转换为项目统一的 YOLO 格式

背景与动机：
1. 家族现有的 CocoToYOLO/VocToYOLO/RoboflowToYOLO/YoloToYOLO/LabelMeToYOLO 都以
   "已落盘的数据集目录"为输入（目录内同时含图片与标注文件），而 Ultralytics 平台的
   Export 按钮导出的是单个 NDJSON 文件（每行一个 JSON 对象）：
   - 第 1 行：数据集元数据（type=dataset，含 task/name/class_names/version 等）
   - 后续每行：一张图片的记录（type=image，含 file/url/width/height/split/
     annotations.boxes）
2. 图片本体不包含在 NDJSON 中，只存在于每行记录的签名下载 URL 里（链接有时效性），
   因此本转换器在转换过程中需要联网下载全部图片，这是它与其他家族成员的根本差异
3. annotations.boxes 中每个框的格式为 [class_index, cx, cy, w, h]，坐标已是 YOLO
   归一化格式；本转换器只做"原始索引 -> 元数据类名 -> keep_labels 顺序新索引"的
   类别 ID 重映射，不干涉任何坐标数值（数值原样保留，与 RoboflowToYOLO 一致）

功能与约定：
1. 输入：单个 .ndjson 文件（UTF-8，每行一个 JSON 对象）
2. 图片下载：urllib.request 标准库实现（不给项目新增依赖），多线程并发下载；
   单张失败自动重试，重试耗尽仍失败则记入失败清单，转换结束后汇总打印，不中断
   整体；遇到 HTTP 400/403 时提示疑似签名 URL 已过期
3. split：按 NDJSON 原样映射（本数据集为 train/val）；若出现其他 split 值，
   按原样补建对应目录保留原始划分（YOLO 训练只读 train/val，多余目录无害）
4. 类别：沿用家族 keep_labels 机制——元数据 class_names 里不在 keep_labels 中的
   类别，其框被丢弃；框被全部过滤的图片仍保留图片并写入空 txt（负样本，与家族
   "无标注图片不跳过"的行为一致）
5. 输出：images/<split>、labels/<split> + dataset.yaml，与家族其他转换器的
   输出结构完全一致，可直接交给清洗器/训练流程使用
6. 重复防御：同一 (split, 文件名) 出现多条记录时只处理第一条，其余警告跳过

作者：可爱的猫娘AI (๑•̀ㅂ•́)و✧
"""

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from src.serve.formatConversion.BaseToYOLO import BaseToYOLO


# ==================== 下载相关常量 ====================

# 单张图片的最大尝试次数（首次请求与重试均计算在内）
DOWNLOAD_RETRIES = 3
# 单次请求的网络超时时间（秒）
DOWNLOAD_TIMEOUT = 30
# 并发下载的线程数（图片下载为 IO 密集型任务，多线程可显著缩短总耗时）
DOWNLOAD_WORKERS = 8
# 每轮重试前的等待时间（秒），避免连续请求给服务器造成压力
RETRY_WAIT_SECONDS = 1.0


class NdjsonToYOLO(BaseToYOLO):
    """Ultralytics 平台 NDJSON 导出格式转项目统一 YOLO 格式的转换器

    与家族其他转换器的关系：
    - 继承 BaseToYOLO 的输出目录创建（_create_output_structure）、标签映射
      机制（label_map）与 yaml 写出骨架
    - 针对 Ultralytics NDJSON 源格式的客观差异做子类重写（不动基类一行代码）：
      1. 输入是单个 .ndjson 文件而不是目录（基类校验要求"目录 + dataset.yaml +
         train/val 子目录"，不适用，需重写 _validate_input）
      2. 输入没有 dataset.yaml（yaml 改由元数据行直接构建，需重写
         _update_dataset_yaml）
      3. 图片本体不在输入中，转换流程多出"联网下载"环节（家族其他成员均为
         纯本地文件复制，无此环节）
    """

    def __init__(self, input_path: str, output_path: str, keep_labels: List[str]):
        """构造参数与家族保持统一。

        Args:
            input_path: 输入 NDJSON 文件路径（单个文件，不是目录）
            output_path: 输出数据集路径
            keep_labels: 要保留的标签列表（大小写敏感），顺序决定新类别 ID
        """
        # 直接走基类初始化：基类依次设置 input_path/output_path/keep_labels、
        # 构建 label_map，并在最后触发本类重写的 _validate_input 完成输入校验
        super().__init__(input_path, output_path, keep_labels)

    # ==================== 子类重写：输入校验 ====================

    def _validate_input(self):
        """验证 Ultralytics NDJSON 导出文件。

        与基类 _validate_input 的差异（NDJSON 源格式的客观差异）：
        - 基类要求"输入目录 + dataset.yaml + train/val 子目录"，而 NDJSON 是
          单文件且无目录结构，故整体重写
        - 校验内容改为：文件存在、首行是合法 JSON 元数据行（type=dataset）、
          任务类型为 detect（检测）
        - 元数据行解析结果缓存在 self.dataset_meta，供后续构建 yaml 与类别
          映射使用，避免二次读盘
        """
        # 输入必须是一个真实存在的文件（单文件输入，不是目录）
        if not self.input_path.is_file():
            raise FileNotFoundError(f"输入应为 NDJSON 文件，但未找到: {self.input_path}")

        # 读取并校验元数据行（NDJSON 首行）
        meta = self._read_dataset_meta()
        if meta.get("type") != "dataset":
            raise ValueError(
                f"NDJSON 首行应为数据集元数据（type=dataset），实际为: {meta.get('type')}"
            )
        if meta.get("task") != "detect":
            raise ValueError(
                f"仅支持检测任务（task=detect），实际为: {meta.get('task')}"
            )

        # 缓存元数据，convert 阶段构建 dataset.yaml 与类别映射时直接取用
        self.dataset_meta = meta

    def _read_dataset_meta(self) -> Dict:
        """读取 NDJSON 首行（数据集元数据行）并返回解析结果。

        Returns:
            元数据字典，形如 {"type": "dataset", "task": "detect",
            "class_names": {"0": "Broken Net"}, ...}

        Raises:
            ValueError: 文件为空或首行不是合法 JSON
        """
        with open(self.input_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
        if not first_line:
            raise ValueError(f"NDJSON 文件为空: {self.input_path}")
        try:
            return json.loads(first_line)
        except json.JSONDecodeError as e:
            raise ValueError(f"NDJSON 首行不是合法 JSON: {e}")

    # ==================== NDJSON 解析 ====================

    def _parse_records(self) -> List[Dict]:
        """逐行解析 NDJSON，返回全部图片记录。

        - 元数据行（type=dataset）在输入校验阶段已处理，此处跳过
        - 空行跳过；坏 JSON 行打印警告后跳过，不让单行数据问题中断整体
        - 未知 type 的行保守跳过（平台后续版本可能扩展行类型）

        Returns:
            图片记录列表，每条含 file/url/width/height/split/annotations 字段
        """
        records = []
        with open(self.input_path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    # 空行：正常跳过
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    # 坏行：警告后跳过，保持整体转换不被单行数据问题打断
                    print(f"[跳过坏行] 第 {line_no} 行不是合法 JSON: {e}")
                    continue
                if obj.get("type") == "image":
                    records.append(obj)
                # type=dataset（元数据行）与未知 type 一律跳过
        return records

    # ==================== 类别映射 ====================

    def _build_class_remap(self) -> Dict[int, int]:
        """构建类别 ID 重映射表：NDJSON 原始类别索引 -> 新类别索引。

        映射链与 RoboflowToYOLO 的"原类别ID -> 类别名 -> 新类别ID"保持一致：
        1. 原始索引 -> 元数据 class_names 里的类名（如 0 -> "Broken Net"）
        2. 类名 -> keep_labels 顺序决定的新索引（self.label_map）

        不在 keep_labels 中的类名不进入映射表，对应的框在写标签阶段被丢弃
        （家族惯例：keep_labels 之外的标签丢弃）。

        Returns:
            重映射表 {原始类别索引: 新类别索引}
        """
        class_names = self.dataset_meta.get("class_names", {})
        remap = {}
        for raw_idx_str, name in class_names.items():
            if name in self.label_map:
                remap[int(raw_idx_str)] = self.label_map[name]
        return remap

    # ==================== 图片下载 ====================

    def _download_image(self, url: str, save_path: Path) -> bool:
        """下载单张图片到本地，失败自动重试。

        Args:
            url: 图片的签名下载 URL（有时效性）
            save_path: 图片保存路径

        Returns:
            True 表示下载成功；False 表示重试耗尽仍失败（调用方记入失败清单）
        """
        last_error = "未知错误"
        for attempt in range(1, DOWNLOAD_RETRIES + 1):
            try:
                # 带常规浏览器 User-Agent 请求，避免 CDN 拒绝无 UA 的请求
                request = urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0"}
                )
                with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                    image_bytes = response.read()
                # 下载完整后再写盘，避免半截文件污染输出目录
                with open(save_path, 'wb') as f:
                    f.write(image_bytes)
                return True
            except urllib.error.HTTPError as e:
                last_error = f"HTTP {e.code}"
                if e.code in (400, 403):
                    # 400/403 基本意味着签名 URL 过期或无效，重试无意义，提前终止
                    last_error = f"HTTP {e.code}（疑似签名 URL 已过期或无效）"
                    break
            except Exception as e:
                # 网络超时、连接中断等一般性异常：记录后进入下一轮重试
                last_error = f"{type(e).__name__}: {e}"
            # 重试前稍作等待
            time.sleep(RETRY_WAIT_SECONDS)
        print(f"[下载失败] {save_path.name} -> {last_error}")
        return False

    # ==================== 子类重写：yaml 构建 ====================

    def _update_dataset_yaml(self):
        """生成 dataset.yaml（重写基类版本）。

        与基类 _update_dataset_yaml 的差异：基类从"输入数据集的 dataset.yaml"
        读取后更新，而 NDJSON 输入没有可读的 yaml，改为直接构建全部字段。
        """
        data = {
            # path：数据集根目录，YOLO 训练时 train/val 相对路径的解析基准
            'path': str(self.output_path),
            'train': 'images/train',
            'val': 'images/val',
            'nc': len(self.keep_labels),
            'names': list(self.keep_labels),
        }
        yaml_path = self.output_path / "dataset.yaml"
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False)

    # ==================== 转换主流程 ====================

    def convert(self):
        """执行转换主流程：解析 -> 建目录 -> 并发下载 -> 写标签 -> 写 yaml -> 对账汇总。"""

        # ---------- 第 1 步：解析 NDJSON 全部图片记录 ----------
        records = self._parse_records()
        if not records:
            raise ValueError("NDJSON 中没有图片记录，转换中止")

        # 类别重映射表（写标签阶段使用）
        class_remap = self._build_class_remap()

        # ---------- 第 2 步：创建输出目录结构 ----------
        # 先走基类统一结构：images/train、images/val、labels/train、labels/val
        self._create_output_structure()
        # NDJSON 若出现 train/val 之外的 split 值，按原样补建目录保留原始划分
        extra_splits = {r.get("split") for r in records if r.get("split")} - {"train", "val"}
        for split in extra_splits:
            (self.output_path / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_path / "labels" / split).mkdir(parents=True, exist_ok=True)
        if extra_splits:
            print(f"[提示] 检测到 train/val 之外的 split，已按原样建目录: {sorted(extra_splits)}")

        # ---------- 第 3 步：组装下载任务 ----------
        # 下载任务三元组：(记录, 签名URL, 保存路径)；缺关键字段的记录直接进失败清单
        failed: List[Tuple[str, str]] = []        # [(文件名, 失败原因), ...]
        ok_records: List[Tuple[Dict, Path]] = []  # [(图片记录, 保存路径), ...]
        seen_keys = set()  # (split, 文件名) 去重集合，防止同名记录互相覆盖
        tasks: List[Tuple[Dict, str, Path]] = []
        for record in records:
            split = record.get("split") or ""
            file_name = record.get("file") or ""
            url = record.get("url") or ""
            if not (split and file_name and url):
                failed.append((file_name or "<文件名缺失>", "记录缺少 split/file/url 关键字段"))
                continue
            key = (split, file_name)
            if key in seen_keys:
                print(f"[跳过重复] {split}/{file_name} 已出现过，后到的记录被忽略")
                continue
            seen_keys.add(key)
            save_path = self.output_path / "images" / split / file_name
            tasks.append((record, url, save_path))

        # ---------- 第 4 步：线程池并发下载 ----------
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            # future -> (记录, 保存路径) 的映射，完成后按结果分堆
            future_map = {
                pool.submit(self._download_image, url, save_path): (record, save_path)
                for record, url, save_path in tasks
            }
            total = len(future_map)
            done_count = 0
            for future in as_completed(future_map):
                record, save_path = future_map[future]
                done_count += 1
                if done_count % 50 == 0 or done_count == total:
                    # 进度打印（下载量大时让调用方能看到推进情况）
                    print(f"下载进度: {done_count}/{total}")
                if future.result():
                    ok_records.append((record, save_path))
                else:
                    failed.append((record.get("file") or "<文件名缺失>", "下载失败（重试耗尽）"))

        # ---------- 第 5 步：写出 YOLO 标签 ----------
        # 坐标数值原样保留（boxes 本就是归一化 YOLO 格式），只重映射类别 ID
        raw_box_total = 0      # 记录里的框总数（丢弃前）
        written_box_total = 0  # 实际写出的框总数（丢弃后）
        for record, _save_path in ok_records:
            split = record["split"]
            label_path = (
                self.output_path / "labels" / split / (Path(record["file"]).stem + ".txt")
            )
            lines = []
            boxes = record.get("annotations", {}).get("boxes", [])
            raw_box_total += len(boxes)
            for box in boxes:
                if len(box) < 5:
                    # 结构异常的框：跳过，差值会在最终对账中体现
                    continue
                raw_cls, cx, cy, w, h = box[0], box[1], box[2], box[3], box[4]
                new_cls = class_remap.get(int(raw_cls))
                if new_cls is None:
                    # 类别不在 keep_labels 中：丢弃该框（家族惯例）
                    continue
                # 坐标数值原样写出，仅类别 ID 换为新映射值
                lines.append(f"{new_cls} {cx} {cy} {w} {h}")
            written_box_total += len(lines)
            # 无论有无框都写出 txt：有框为正常标签，无框为空 txt（负样本，家族惯例）
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))

        # ---------- 第 6 步：生成 dataset.yaml ----------
        self._update_dataset_yaml()

        # ---------- 第 7 步：结果对账汇总 ----------
        print("=" * 60)
        print(f"NDJSON 图片记录总数 : {len(records)}")
        print(f"下载成功（已写标签）: {len(ok_records)}")
        print(f"下载失败            : {len(failed)}")
        print(f"记录框总数（丢弃前）: {raw_box_total}")
        print(f"实际写出框总数      : {written_box_total}")
        if raw_box_total != written_box_total:
            print("[注意] 有框被丢弃（类别不在 keep_labels 中或框结构异常），请核对上方差值")
        if failed:
            print("失败清单:")
            for name, reason in failed:
                print(f"  - {name}: {reason}")
        print("=" * 60)


if __name__ == "__main__":
    # 使用示例：Ultralytics 平台 NDJSON 导出格式转换（安全网破损数据集）
    converter = NdjsonToYOLO(
        input_path=r"E:\item\DataForge\数据集\aqw.ndjson",
        output_path=r"E:\item\DataForge\数据集\aqw_yolo",
        keep_labels=['Broken Net'],
    )
    converter.convert()
