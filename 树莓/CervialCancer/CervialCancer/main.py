import os
import time
from pathlib import Path

from kivy.config import Config

# 工程根目录：无论从哪里启动，相对路径（kv/model/results）都能找到
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

# 默认窗口模式，方便在电脑上演示；树莓派接屏幕时可设 COLPO_FULLSCREEN=1
FULLSCREEN = os.environ.get("COLPO_FULLSCREEN", "0") == "1"

if FULLSCREEN:
    Config.set("graphics", "fullscreen", "1")
else:
    Config.set("graphics", "fullscreen", "0")
    Config.set("graphics", "width", "1024")
    Config.set("graphics", "height", "600")
    Config.set("graphics", "resizable", "1")

Config.set("kivy", "keyboard_mode", "systemanddock")
# 让 Esc 只负责退出全屏，不直接关闭程序
Config.set("kivy", "exit_on_escape", "0")

from kivy.core.window import Window
from kivy.metrics import dp
from kivy.clock import Clock

Window.show_cursor = True


# ===== 窗口尺寸自适应 =====
# system_size 是逻辑尺寸（dp），Window.size 是物理像素
SCREEN_W, SCREEN_H = Window.system_size


def windowed_size():
    """按当前桌面大小算一个合适的窗口尺寸。"""
    screen_w, screen_h = Window.system_size
    width = min(1200, max(900, int(screen_w) - 40))
    height = min(760, max(560, int(screen_h) - 60))
    return dp(width), dp(height)


WINDOWED_SIZE = windowed_size()
# 桌面太矮时直接全屏，避免底部按钮被裁掉
AUTO_FULLSCREEN = (not FULLSCREEN) and (SCREEN_H < 700)


def _restore_windowed(*_args):
    Window.fullscreen = False

    def apply_size(dt):
        Window.size = windowed_size()

    # 等窗口管理器真正退出全屏后再设置尺寸
    Clock.schedule_once(apply_size, 0.3)


def set_fullscreen(enabled):
    """切换全屏；退出全屏时恢复成适配当前屏幕的窗口大小。"""
    if enabled:
        Window.fullscreen = True
    else:
        _restore_windowed()


if FULLSCREEN or AUTO_FULLSCREEN:
    Window.fullscreen = True
else:
    Window.size = WINDOWED_SIZE

print(
    f"[INFO] 桌面逻辑尺寸 {SCREEN_W}x{SCREEN_H}，"
    f"启动模式：{'全屏' if (FULLSCREEN or AUTO_FULLSCREEN) else '窗口'}"
)


_last_esc_time = 0.0


def _on_keyboard(window, key, scancode, codepoint, modifiers):
    global _last_esc_time

    if key == 292:  # F11：全屏 / 窗口切换
        set_fullscreen(not bool(window.fullscreen))
        return True

    if key == 27:  # Esc：单击退出全屏，双击直接退出程序
        now = time.monotonic()
        if now - _last_esc_time < 0.8:
            from kivy.app import App

            App.get_running_app().stop()
            return True

        _last_esc_time = now
        if window.fullscreen:
            set_fullscreen(False)
        return True

    return False


Window.bind(on_keyboard=_on_keyboard)

from kivy.app import App
from kivy.lang import Builder
from kivy.uix.screenmanager import ScreenManager, FadeTransition
from kivy.core.text import LabelBase


# ===== 中文字体（跨平台自动查找） =====
def resolve_cn_font():
    candidates = [
        BASE_DIR / "fonts" / "wqy-zenhei.ttc",
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    for path in candidates:
        if Path(path).exists():
            return str(path)
    raise RuntimeError(
        "找不到中文字体：请把 wqy-zenhei.ttc 放到工程的 fonts/ 目录下"
    )


LabelBase.register(name="CN", fn_regular=resolve_cn_font())


# ===== 先导入自定义组件，再加载 kv =====
from widgets.select_row import SelectRow  # noqa: E402,F401
from widgets.window_controls import WindowControls  # noqa: E402,F401

Builder.load_file("kv/widgets.kv")
Builder.load_file("kv/form.kv")
Builder.load_file("kv/camera.kv")
Builder.load_file("kv/result.kv")


def resolve_model_paths():
    """LiteRT 在 Windows 下无法打开含中文的路径，必要时复制到临时目录。"""
    model_path = BASE_DIR / "model.tflite"
    config_path = BASE_DIR / "model_config.json"

    if str(model_path).isascii() and str(config_path).isascii():
        return model_path, config_path

    import shutil
    import tempfile

    tmp_dir = Path(tempfile.gettempdir()) / "colpo_litert"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_model = tmp_dir / "model.tflite"
    tmp_config = tmp_dir / "model_config.json"
    shutil.copyfile(model_path, tmp_model)
    shutil.copyfile(config_path, tmp_config)
    print("[INFO] 工程路径含中文，已复制模型到临时目录加载")
    return tmp_model, tmp_config


def build_model():
    """加载旧版（5.1MB / 224px）模型；失败时界面仍可显示，拍照后给出提示。"""
    from predict import ColpoVisionPredictor

    try:
        model_path, config_path = resolve_model_paths()
        predictor = ColpoVisionPredictor(
            str(model_path),
            config_path=str(config_path),
            runtime="litert",
        )
        predictor.predictor.load()  # 启动时就加载，尽早发现环境问题
        print("[INFO] 模型加载完成（LiteRT）")
        return predictor
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 模型加载失败：{exc}")
        print("[WARN] 界面会正常显示，但拍照后无法给出推理结果。")
        return None


class MyScreenManager(ScreenManager):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data = {}  # 全局数据容器


class MyApp(App):
    title = "宫颈癌 AI 辅助分析（演示）"

    def build(self):
        sm = MyScreenManager(transition=FadeTransition())

        sm.model = build_model()  # 可能为 None（无模型/环境不全时）

        sm.add_widget(FormScreen(name="form"))
        sm.add_widget(CameraScreen(name="camera"))
        sm.add_widget(ResultScreen(name="result"))
        return sm


from screens.form_screen import FormScreen  # noqa: E402
from screens.camera_screen import CameraScreen  # noqa: E402
from screens.result_screen import ResultScreen  # noqa: E402


if __name__ == "__main__":
    MyApp().run()