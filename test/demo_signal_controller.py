"""信号槽控制器架构演示 - 让你一眼看懂"拉 vs 推"的区别。

这个文件不依赖项目任何现有代码，纯演示架构思想。直接运行即可：
    python test/demo_signal_controller.py

看点：
    ★ 同一个控制器实例（只 new 一次），接住了两个不同弹窗推来的数据，
      还分别调用了不同的"服务方法"。
    ★ 对比旧写法（控制器伸手抠控件 -> 一个弹窗配一个控制器），
      新写法一个控制器吃所有弹窗。
"""

import sys
from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QFormLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# 假"服务端"：替代真正的 DataAugmentationToolkit，只打印不干活
# ============================================================
class FakeToolkit:
    """假装是业务层。每个方法只打印参数，证明"被正确调用了"。"""

    def __init__(self, **config):
        # 构造参数（class_mapping/random_seed 等）由弹窗临时提供，所以 per-run 新建
        print(f"   [服务端] 新建 FakeToolkit，配置={config}")

    def copy_image_with_hbb(self, json_path, output_dir):
        print(f"   [服务端] 调用 copy_image_with_hbb(json={json_path}, out={output_dir})")
        return {"method": "copy_image_with_hbb", "ok": True}

    def extract_and_composite(self, json_path, wall_image_path, output_dir):
        print(f"   [服务端] 调用 extract_and_composite(json={json_path}, "
              f"wall={wall_image_path}, out={output_dir})")
        return {"method": "extract_and_composite", "ok": True}


# ============================================================
# 两个迷你假对话框：各自采集、各自打包，通过信号"推"出去
# ============================================================
class FakeHbbDialog(QWidget):
    """假装是"HBB 单个"弹窗。"""

    # 契约：点开始时，推出一坨标准 dict，控制器只认这个，不认控件
    start_requested = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("假弹窗 A：HBB 单个")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.json_edit = QLineEdit("a.json")
        self.output_edit = QLineEdit("out_a/")
        form.addRow("JSON", self.json_edit)
        form.addRow("输出", self.output_edit)
        layout.addLayout(form)
        btn = QPushButton("开始执行")
        btn.clicked.connect(self._on_start)
        layout.addWidget(btn)

    def _on_start(self):
        # 弹窗读自己的控件天经地义（控件长在它身上），打包后推出去
        self.start_requested.emit({
            "method": "copy_image_with_hbb",
            "config": {"class_mapping": {"圆形": 0}},
            "args": {
                "json_path": self.json_edit.text(),
                "output_dir": self.output_edit.text(),
            },
        })


class FakeCompositeDialog(QWidget):
    """假装是"提取合成 单个"弹窗，参数比 A 多一个 wall。"""

    start_requested = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("假弹窗 B：提取合成 单个")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.json_edit = QLineEdit("b.json")
        self.wall_edit = QLineEdit("wall.jpg")
        self.output_edit = QLineEdit("out_b/")
        form.addRow("JSON", self.json_edit)
        form.addRow("墙壁图", self.wall_edit)
        form.addRow("输出", self.output_edit)
        layout.addLayout(form)
        btn = QPushButton("开始执行")
        btn.clicked.connect(self._on_start)
        layout.addWidget(btn)

    def _on_start(self):
        self.start_requested.emit({
            "method": "extract_and_composite",
            "config": {"class_mapping": {"圆形": 0}, "random_seed": 7},
            "args": {
                "json_path": self.json_edit.text(),
                "wall_image_path": self.wall_edit.text(),
                "output_dir": self.output_edit.text(),
            },
        })


# ============================================================
# 泛型控制器：只 new 一次，bind 上任意多个弹窗
# ============================================================
class DemoController(QObject):
    """核心主角：它不认识任何控件，只认 start_requested 推来的 dict。

    因为它不依赖具体弹窗长啥样，所以一个实例就能服务所有弹窗。
    """

    def bind(self, dialog) -> None:
        """把任意弹窗的 start_requested 信号接到统一处理入口。"""
        dialog.start_requested.connect(self._run)

    def _run(self, payload: dict) -> None:
        """统一入口：根据 payload 决定建啥实例、调哪个方法。"""
        print(f"\n[控制器] 收到推送 -> method={payload['method']}")
        # 配置由弹窗临时给，所以 per-run 新建实例（这是必须的，不是浪费）
        toolkit = FakeToolkit(**payload["config"])
        # 动态取出要调用的方法（getattr 把"方法名字符串"变成可调用对象）
        fn = getattr(toolkit, payload["method"])
        # 真实项目里这里会包成 BaseWorker 丢后台线程；demo 直接同步调用
        result = fn(**payload["args"])
        print(f"[控制器] 执行完毕 -> {result}")


# ============================================================
# 演示：一个控制器，吃两个不同弹窗
# ============================================================
def main():
    app = QApplication(sys.argv)

    # ★ 关键：控制器只 new 这一个！
    controller = DemoController()

    dialog_a = FakeHbbDialog()
    dialog_b = FakeCompositeDialog()

    # 两个不同弹窗，全 bind 到同一个控制器
    controller.bind(dialog_a)
    controller.bind(dialog_b)

    print("=" * 50)
    print("演示说明：")
    print("  - 控制器只 new 了 1 个（DemoController）")
    print("  - 它 bind 了 2 个完全不同的弹窗")
    print("  - 点任意弹窗的'开始执行'，看控制器如何分别处理")
    print("  - 对比旧写法：2 个弹窗本来要写 2 个控制器类")
    print("=" * 50)

    dialog_a.show()
    dialog_b.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

