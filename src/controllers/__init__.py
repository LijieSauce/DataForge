"""控制器层 - 负责把纯 UI 对话框和纯业务 serve 层接起来。

分层约定：
- views (UI)   : 只搭界面、采集参数，不导入 serve。
- serve (业务) : 只做数据处理，不依赖 Qt。
- controllers  : 居中牵线，读取 UI 参数 -> 驱动 serve -> 回填 UI。
"""
