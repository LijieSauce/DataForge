"""通用后台线程 worker - BaseWorker。

用途：
    把任意阻塞型业务函数丢到 QThread 后台跑，避免界面假死。
    业务函数若想上报进度，只需接受一个 progress_callback 关键字参数，
    worker 会自动把发射 progress 信号的回调注入进去。

信号：
    progress(int, int) : (current, total) 进度，跨线程安全地刷新进度条。
    finished_ok(object): 业务函数正常返回时携带其返回值。
    failed(str)        : 业务函数抛异常时携带格式化后的错误文本。

设计要点：
    Qt 的信号槽在跨线程连接时默认走 QueuedConnection，
    因此在 worker 线程里 emit、在主线程槽里刷新 UI 是线程安全的。
"""

import traceback

from PyQt5.QtCore import QThread, pyqtSignal


class BaseWorker(QThread):
    """在后台线程执行单个业务函数的通用 worker。

    使用示例：
        worker = BaseWorker(extractor.extract_dataset, source_dir, output_dir)
        worker.progress.connect(dialog.update_progress)
        worker.finished_ok.connect(on_done)
        worker.failed.connect(on_error)
        worker.start()
    """

    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, task_fn, *args, **kwargs):
        """保存待执行的业务函数及其参数，暂不启动线程。

        参数:
            task_fn : 业务函数本体（如 extractor.extract_dataset）。
            *args   : 透传给 task_fn 的位置参数。
            **kwargs: 透传给 task_fn 的关键字参数。
        """
        super().__init__()
        self._task_fn = task_fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        """线程入口：执行业务函数，按结果发射对应信号。"""
        try:
            # 自动注入进度回调：业务函数声明了 progress_callback 才会用到。
            self._kwargs.setdefault("progress_callback", self._emit_progress)
            result = self._task_fn(*self._args, **self._kwargs)
            self.finished_ok.emit(result)
        except Exception as exc:  # noqa: BLE001 - 兜底所有业务异常，统一回传 UI
            # 保留完整堆栈方便排查，同时把简短信息抛给界面弹窗。
            detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.failed.emit(detail)

    def _emit_progress(self, current: int, total: int) -> None:
        """供业务函数回调的进度上报入口，转成 progress 信号。"""
        self.progress.emit(int(current), int(total))
