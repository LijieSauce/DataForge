"""YOLO 类别提取控制器 - 纯接线员，连接对话框信号与业务层。

职责（退化成"接线员"，不碰任何控件）：
    1. 监听对话框的 start_requested 信号，拿到现成的源目录/输出目录/映射表；
    2. 校验参数合法性（路径非空、ID 是整数、新 ID 从 0 连续），
       不合法时调对话框的 show_warning 槽提示，不进入业务层；
    3. 用 BaseWorker 把 extract_dataset 丢到后台线程执行；
    4. 把 worker 的信号接到对话框的公开槽（进度/结果/错误/运行态）。

约定：
    - 不支持中途取消，运行期间由对话框 set_running 禁用开始/关闭按钮，
      避免对话框被销毁后台线程还在向已销毁控件发信号导致崩溃。
    - 控制器不读取、不操作任何控件，只负责"把信号接到槽上"。
"""

from src.serve.YOLOClassExtractor import YOLOClassExtractor

from .base_worker import BaseWorker


class YOLOClassExtractController:
    """把 YOLOClassExtractDialog 的信号和 YOLOClassExtractor 接起来。"""

    def __init__(self, dialog):
        """绑定对话框信号到统一处理入口。

        参数:
            dialog: YOLOClassExtractDialog 实例（纯 UI）。
        """
        self._dialog = dialog
        self._worker = None  # 持有引用防止线程被 GC
        # 只认信号，不碰控件：对话框点开始时会把参数推过来
        self._dialog.start_requested.connect(self._on_start)

    # ==================== 槽函数 ====================

    def _on_start(self, source_dir: str, output_dir: str, raw_mapping: dict) -> None:
        """收到对话框推来的参数：校验 -> 起 worker。"""
        # 路径校验
        if not source_dir:
            self._dialog.show_warning("请先选择源数据集目录。")
            return
        if not output_dir:
            self._dialog.show_warning("请先选择输出目录。")
            return

        # 校验并转换映射表（文本 -> 整数）
        class_mapping = self._build_mapping(raw_mapping)
        if class_mapping is None:
            return  # 校验过程已提示

        # 构造提取器（构造函数会校验映射连续性，可能抛 ValueError）
        try:
            extractor = YOLOClassExtractor(class_mapping=class_mapping)
        except ValueError as exc:
            self._dialog.show_warning(f"类别映射不合法：\n{exc}")
            return

        # 起后台线程执行，并把 worker 信号接到对话框公开槽
        self._worker = BaseWorker(extractor.extract_dataset, source_dir, output_dir)
        self._worker.progress.connect(self._dialog.update_progress)
        self._worker.finished_ok.connect(self._dialog.show_result)
        self._worker.failed.connect(self._dialog.show_error)
        # 运行态由线程起止驱动：开始禁用按钮，结束恢复
        self._worker.started.connect(lambda: self._dialog.set_running(True))
        self._worker.finished.connect(lambda: self._dialog.set_running(False))
        self._worker.start()

    # ==================== 辅助方法 ====================

    def _build_mapping(self, raw_mapping: dict):
        """把对话框推来的文本映射 {old_text: new_text} 校验并转成 {int: int}。

        非法时调 show_warning 提示并返回 None。
        """
        if not raw_mapping:
            self._dialog.show_warning("类别映射表是空的，请至少填一行。")
            return None

        mapping = {}
        for old_text, new_text in raw_mapping.items():
            # 单格空但另一格有值，视为没填全
            if not old_text or not new_text:
                self._dialog.show_warning("有一行的类别 ID 没填全，请检查映射表。")
                return None

            try:
                old_id = int(old_text)
                new_id = int(new_text)
            except ValueError:
                self._dialog.show_warning("类别 ID 必须是整数，请检查映射表。")
                return None

            if old_id in mapping:
                self._dialog.show_warning(f"原类别 ID {old_id} 重复了，请检查映射表。")
                return None

            mapping[old_id] = new_id

        return mapping
