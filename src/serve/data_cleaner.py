"""
数据清洗工具 - 用于手动筛选数据集图片
操作说明：
- 按 A/a：保留当前图片和标注
- 按 D/d：删除当前图片和标注
- 按 S/s：移动到待重标注目录
- 按 Q/q 或 ESC：退出程序

类别名显示：
- 启动时读取数据集根目录的 dataset.yaml 的 names 字段
- 画框时显示类别名（支持中文，用 Pillow 绘制）
- 找不到 yaml / names 缺失 / 类别ID超界 时报错并终止程序
"""

import os
import shutil
import sys

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path


REANNOTATION_IMAGE_DIR = r"输出/围网_res"

# 最大显示尺寸（可根据屏幕调整）
MAX_DISPLAY_WIDTH = 1600
MAX_DISPLAY_HEIGHT = 900

# 数据集类别配置文件名（由 formatConversion 转换器生成，位于数据集根目录）
DATASET_YAML_NAME = "dataset.yaml"

# 绘制类别名用的中文字体候选（Windows 常见中文字体，按顺序尝试）
FONT_CANDIDATES = ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf")
FONT_SIZE = 20


def load_class_names(dataset_path):
    """读取数据集根目录的 dataset.yaml，返回类别名列表（下标即类别ID）。

    任何失败都视为致命错误（按约定报错并终止程序）：
    - yaml 文件不存在
    - names 字段缺失或不是列表
    """
    yaml_path = dataset_path / DATASET_YAML_NAME
    if not yaml_path.exists():
        print(f"错误: 找不到类别配置文件 {yaml_path}，无法显示类别名")
        sys.exit(1)

    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    names = data.get('names') if isinstance(data, dict) else None
    if not isinstance(names, list):
        print(f"错误: {yaml_path} 中缺少有效的 names 列表字段")
        sys.exit(1)

    return names


def load_display_font():
    """加载用于绘制类别名的中文字体，按候选顺序尝试。

    全部候选都失败时退回 PIL 默认字体（此时中文可能显示为方块，
    但正常 Windows 环境必然有微软雅黑/黑体，此分支仅作兜底）。
    """
    for font_path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font_path, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_labels_with_pil(image, labels):
    """用 Pillow 在图片上绘制支持中文的类别名标签（绿底黑字）。

    cv2.putText 不支持中文，因此统一转 PIL 绘制：
    cv2(BGR numpy) -> PIL(RGB) -> 绘制 -> 转回 cv2(BGR numpy)

    Args:
        image: OpenCV BGR 图像
        labels: [(text, x1, y1), ...] 类别名与该框左上角坐标
    """
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = load_display_font()

    for text, x1, y1 in labels:
        # 标签绘制在框的左上方（与原 cv2 版的位置逻辑一致）
        text_y = max(20, y1 - 8)
        # 用 textbbox 量出文字尺寸，先画绿色底块再画黑色文字
        left, top, right, bottom = draw.textbbox((x1 + 4, text_y), text, font=font)
        draw.rectangle(
            [max(0, left - 4), max(0, top - 2), right + 2, bottom + 2],
            fill=(0, 255, 0),
        )
        draw.text((x1 + 4, text_y), text, font=font, fill=(0, 0, 0))

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def read_image(path):
    """兼容中文路径的图片读取"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resize_for_display(image, max_width=MAX_DISPLAY_WIDTH, max_height=MAX_DISPLAY_HEIGHT):
    """按比例缩放图片以适应显示窗口"""
    h, w = image.shape[:2]
    
    # 如果图片小于最大尺寸，不缩放
    if w <= max_width and h <= max_height:
        return image, 1.0
    
    # 计算缩放比例，保持宽高比
    scale_w = max_width / w
    scale_h = max_height / h
    scale = min(scale_w, scale_h)
    
    # 计算新尺寸
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # 缩放图片
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def get_all_images(dataset_path):
    """获取数据集中所有图片路径"""
    images = []
    image_extensions = ['.jpg', '.jpeg', '.png']

    # 遍历 train 和 val 目录
    for subset in ['train', 'val']:
        image_dir = dataset_path / 'images' / subset
        if image_dir.exists():
            for file in image_dir.iterdir():
                if file.suffix.lower() in image_extensions:
                    images.append({
                        'image_path': file,
                        'subset': subset,
                        'name': file.name
                    })

    # 按文件名排序
    images.sort(key=lambda x: x['name'])
    return images


def get_label_path(image_info, dataset_path):
    """获取对应的标注文件路径"""
    image_path = image_info['image_path']
    subset = image_info['subset']

    # 将图片扩展名替换为.txt，并修改路径到labels目录
    label_name = image_path.stem + '.txt'
    label_path = dataset_path / 'labels' / subset / label_name

    return label_path


def read_label_lines(label_path):
    """读取 YOLO 标注文件内容"""
    if not label_path.exists():
        return []

    for encoding in ('utf-8-sig', 'utf-8', 'gbk'):
        try:
            with open(label_path, 'r', encoding=encoding) as f:
                return [line.strip() for line in f if line.strip()]
        except UnicodeDecodeError:
            continue
    return []


def draw_yolo_labels(image, label_path, class_names):
    """在图片上绘制 YOLO 标注框和类别名（支持中文）。

    Args:
        image: OpenCV BGR 图像
        label_path: YOLO 标注文件路径
        class_names: 类别名列表（下标即类别ID，来自 dataset.yaml）
    """
    display_img = image.copy()
    h, w = display_img.shape[:2]
    lines = read_label_lines(label_path)

    if not lines:
        cv2.putText(display_img, 'No label', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return display_img

    # 先用 cv2 画所有矩形框，同时收集类别名，最后统一用 PIL 绘制中文文字
    labels_to_draw = []

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue

        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
        except ValueError:
            # 类别ID无法解析 -> 按约定报错并终止程序
            print(f"错误: {label_path.name} 的类别ID无法解析: {parts[0]}")
            sys.exit(1)

        # 类别ID超出 names 范围 -> 按约定报错并终止程序
        if cls_id < 0 or cls_id >= len(class_names):
            print(f"错误: {label_path.name} 的类别ID {cls_id} "
                  f"超出names范围(0-{len(class_names) - 1})")
            sys.exit(1)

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

        color = (0, 255, 0)
        cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)

        # 标签显示类别名（替代原来的 cls:序号），交给 PIL 绘制以支持中文
        labels_to_draw.append((class_names[cls_id], x1, y1))

    if labels_to_draw:
        display_img = draw_labels_with_pil(display_img, labels_to_draw)

    return display_img


def delete_files(image_info, dataset_path):
    """删除图片和对应的标注文件"""
    image_path = image_info['image_path']
    label_path = get_label_path(image_info, dataset_path)

    # 删除图片
    if image_path.exists():
        image_path.unlink()
        print(f"  已删除图片: {image_path.name}")

    # 删除标注文件（如果存在）
    if label_path.exists():
        label_path.unlink()
        print(f"  已删除标注: {label_path.name}")
    else:
        print(f"  注意: 未找到对应的标注文件")


def build_unique_target_path(target_dir, file_name):
    """生成不覆盖已有文件的目标路径"""
    target_path = target_dir / file_name
    if not target_path.exists():
        return target_path

    stem = target_path.stem
    suffix = target_path.suffix
    counter = 1
    while True:
        candidate = target_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def move_image_for_reannotation(image_info):
    """移动图片到待重标注目录，仅处理图片文件"""
    image_path = image_info['image_path']

    if not REANNOTATION_IMAGE_DIR.strip():
        print("  注意: 待重标注输出目录为空，请先在脚本顶部填写 REANNOTATION_IMAGE_DIR")
        return False

    target_dir = Path(REANNOTATION_IMAGE_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = build_unique_target_path(target_dir, image_path.name)

    shutil.move(str(image_path), str(target_path))
    print(f"  已移动图片到待重标注目录: {target_path}")
    return True


def main():
    # 数据集路径
    dataset_path = Path(r'E:\item\DataForge\输出\围网_暂存')

    if not dataset_path.exists():
        print(f"错误: 数据集路径不存在 - {dataset_path}")
        return

    # 读取类别名配置（找不到 yaml / names 缺失时会直接报错终止）
    class_names = load_class_names(dataset_path)
    print(f"已加载类别配置: {len(class_names)} 个类别")

    # 获取所有图片
    print("正在扫描图片...")
    images = get_all_images(dataset_path)
    total = len(images)

    if total == 0:
        print("未找到任何图片！")
        return

    print(f"找到 {total} 张图片")
    print(f"显示窗口最大尺寸: {MAX_DISPLAY_WIDTH}x{MAX_DISPLAY_HEIGHT}")
    print("\n操作说明：")
    print("  A/a - 保留当前图片")
    print("  D/d - 删除当前图片和标注")
    print("  S/s - 移动当前图片到待重标注目录")
    print("  Q/q 或 ESC - 退出程序")
    print("\n开始清洗...\n")

    # 遍历所有图片
    current_index = 0
    deleted_count = 0
    kept_count = 0
    relabel_count = 0

    while current_index < total:
        image_info = images[current_index]
        image_path = image_info['image_path']
        subset = image_info['subset']

        # 读取图片（兼容中文路径）
        img = read_image(image_path)

        if img is None:
            print(f"警告: 无法读取图片 {image_path}")
            current_index += 1
            continue

        # 显示进度和文件名
        orig_h, orig_w = img.shape[:2]
        progress = f"第 {current_index + 1}/{total} 张 - {subset}/{image_info['name']} ({orig_w}x{orig_h})"
        print(f"\r{progress}", end='', flush=True)

        # 在图片上叠加标注（框上显示类别名）
        label_path = get_label_path(image_info, dataset_path)
        display_img = draw_yolo_labels(img, label_path, class_names)
        
        # 缩放图片以适应显示
        display_img, scale = resize_for_display(display_img)
        
        # 添加进度信息
        info_text = f"{current_index + 1}/{total} - {subset}/{image_info['name']}"
        if scale < 1.0:
            info_text += f" (缩放: {scale:.2f}x)"
        cv2.putText(display_img, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示图片
        cv2.imshow('Data Cleaner', display_img)

        # 等待按键
        while True:
            key = cv2.waitKey(0) & 0xFF

            # 保留 (A/a)
            if key in [ord('a'), ord('A')]:
                kept_count += 1
                print(f" -> 保留")
                break

            # 删除 (D/d)
            elif key in [ord('d'), ord('D')]:
                print(f" -> 删除")
                delete_files(image_info, dataset_path)
                deleted_count += 1
                break

            # 待重标注 (S/s)
            elif key in [ord('s'), ord('S')]:
                print(f" -> 移动到待重标注目录")
                if move_image_for_reannotation(image_info):
                    relabel_count += 1
                    break

            # 退出 (Q/q/ESC)
            elif key in [ord('q'), ord('Q'), 27]:  # 27 是 ESC 的键码
                print(f"\n\n退出程序")
                print(f"统计: 保留 {kept_count} 张, 删除 {deleted_count} 张, 待重标注 {relabel_count} 张")
                cv2.destroyAllWindows()
                return

            # 其他按键无反应，继续等待

        current_index += 1

    # 全部处理完成
    cv2.destroyAllWindows()
    print(f"\n\n清洗完成！")
    print(f"统计: 保留 {kept_count} 张, 删除 {deleted_count} 张, 待重标注 {relabel_count} 张")


if __name__ == '__main__':
    main()