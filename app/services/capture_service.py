"""Window and screen capture (SOLID: Single Responsibility).

- Screen/window: GDI + mss (Windows). IWindowCapture.
- Захват окна в фоне/под другими окнами: сначала PrintWindow (из буфера процесса), затем BitBlt,
  Redraw+PrintWindow; для свёрнутого — временно Restore → PrintWindow → Minimize. Fallback — регион экрана.
  Варианты и быстродействие: см. docs/CAPTURE_BACKGROUND_WINDOWS.md.
- Camera/video: OpenCV VideoCapture. Единый интерфейс read() → (ret, frame) для конвейера захват → очередь → инференс → превью.
"""
import ctypes
import logging
from typing import Any, Optional, Union

log = logging.getLogger(__name__)

import numpy as np

from app.interfaces import IWindowCapture

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

# PrintWindow: full content (UWP/DirectX)
PW_RENDERFULLCONTENT = 0x2
RDW_INVALIDATE = 0x0001
RDW_UPDATENOW = 0x0100
RDW_ERASENOW = 0x0200
# ShowWindow
SW_RESTORE = 9
SW_MINIMIZE = 6

# Только захват из буфера процесса (GDI) — без экрана, наложение других окон не мешает. Окно может быть неактивным/свёрнутым.
_PRINT_PW = "print_pw"
_PRINT_0 = "print_0"
_BITBLT = "bitblt"
_REDRAW_PRINT = "redraw_print"
_RESTORE_PRINT = "restore_print"  # для свёрнутого окна: временно восстановить → PrintWindow → свернуть
_WINDOW_METHOD_ORDER = (_PRINT_PW, _PRINT_0, _BITBLT, _REDRAW_PRINT)


class WindowCaptureService(IWindowCapture):
    """Captures window or primary monitor on Windows. GDI-first for stability."""

    def __init__(self) -> None:
        self._win32: Optional[object] = None
        self._mss: Any = None
        self._mss_failed: bool = False  # skip mss after first failure (avoid repeated hang)
        self._window_method_cache: dict[int, str] = {}
        self._init_win32()

    def _init_win32(self) -> None:
        try:
            import win32gui
            import win32ui
            import win32con
            import win32api
            self._win32 = type("Win32", (), {"gui": win32gui, "ui": win32ui, "con": win32con, "api": win32api})()
            # Чтобы GetWindowRect и экран (mss/GDI) были в одних координатах при масштабировании DPI
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
        except ImportError:
            self._win32 = None

    def _ensure_mss(self) -> bool:
        """Lazy-init mss (never in __init__ to avoid hang on startup). Returns True if usable."""
        if self._mss_failed or self._mss is not None:
            return self._mss is not None
        try:
            import mss
            self._mss = mss.mss()
            return True
        except Exception:
            self._mss_failed = True
            return False

    def list_windows(self) -> list[tuple[int, str]]:
        if self._win32 is None:
            return []
        out: list[tuple[int, str]] = []
        wg = self._win32.gui

        def enum_cb(hwnd: int, _: object) -> bool:
            if wg.IsWindowVisible(hwnd):
                title = wg.GetWindowText(hwnd)
                if title and title.strip():
                    out.append((hwnd, title.strip()))
            return True

        wg.EnumWindows(enum_cb, None)
        return out

    def _is_image_empty(self, arr: Optional[np.ndarray], threshold: float = 3.0) -> bool:
        if arr is None or arr.size == 0:
            return True
        return float(arr.mean()) < threshold

    def _capture_bitblt(self, hwnd: int, w: int, h: int) -> Optional[np.ndarray]:
        try:
            wg = self._win32.gui
            ui = self._win32.ui
            con = self._win32.con
            hwnd_dc = wg.GetWindowDC(hwnd)
            mfc_dc = ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bitmap = ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bitmap)
            save_dc.BitBlt((0, 0), (w, h), mfc_dc, (0, 0), con.SRCCOPY)
            bmpstr = bitmap.GetBitmapBits(True)
            wg.ReleaseDC(hwnd, hwnd_dc)
            mfc_dc.DeleteDC()
            save_dc.DeleteDC()
            ui.DeleteObject(bitmap.GetHandle())
            arr = np.frombuffer(bmpstr, dtype=np.uint8)
            arr = arr.reshape((h, w, 4))
            return arr[:, :, [2, 1, 0]].copy()
        except Exception:
            return None

    def _capture_printwindow(self, hwnd: int, w: int, h: int, flags: int = 0x2) -> Optional[np.ndarray]:
        try:
            import ctypes
            wg = self._win32.gui
            ui = self._win32.ui
            user32 = ctypes.windll.user32
            hwnd_dc = wg.GetWindowDC(hwnd)
            mfc_dc = ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bitmap = ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bitmap)
            result = user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), flags)
            wg.ReleaseDC(hwnd, hwnd_dc)
            mfc_dc.DeleteDC()
            save_dc.DeleteDC()
            if not result:
                ui.DeleteObject(bitmap.GetHandle())
                return None
            bmpstr = bitmap.GetBitmapBits(True)
            ui.DeleteObject(bitmap.GetHandle())
            arr = np.frombuffer(bmpstr, dtype=np.uint8)
            arr = arr.reshape((h, w, 4))
            return arr[:, :, [2, 1, 0]].copy()
        except Exception:
            return None

    def _capture_screen_region(self, left: int, top: int, width: int, height: int) -> Optional[np.ndarray]:
        """Capture screen region via mss (lazy). On failure disables mss for next calls."""
        if not self._ensure_mss() or self._mss is None:
            return None
        try:
            mon = self._mss.monitors[0]
            m_left = mon["left"]
            m_top = mon["top"]
            m_right = m_left + mon["width"]
            m_bottom = m_top + mon["height"]
            x1 = max(left, m_left)
            y1 = max(top, m_top)
            x2 = min(left + width, m_right)
            y2 = min(top + height, m_bottom)
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w <= 0 or h <= 0:
                return None
            region = {"left": x1, "top": y1, "width": w, "height": h}
            shot = self._mss.grab(region)
            arr = np.array(shot)
            return arr[:, :, :3].copy()
        except Exception:
            self._mss_failed = True
            return None

    def _capture_redraw_then_printwindow(self, hwnd: int, w: int, h: int) -> Optional[np.ndarray]:
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.RedrawWindow(hwnd, None, None, RDW_INVALIDATE | RDW_UPDATENOW | RDW_ERASENOW)
            frame = self._capture_printwindow(hwnd, w, h, 0)
            if frame is not None and not self._is_image_empty(frame):
                return frame
            return self._capture_printwindow(hwnd, w, h, PW_RENDERFULLCONTENT)
        except Exception:
            return None

    def _capture_restore_then_printwindow(self, hwnd: int, w: int, h: int) -> Optional[np.ndarray]:
        """Для свёрнутого окна: временно восстановить, PrintWindow (из буфера процесса), снова свернуть."""
        import ctypes
        import time
        user32 = ctypes.windll.user32
        try:
            if not user32.IsIconic(hwnd):
                return None
            user32.ShowWindow(hwnd, SW_RESTORE)
            time.sleep(0.05)
            frame = self._capture_printwindow(hwnd, w, h, PW_RENDERFULLCONTENT)
            if frame is None or self._is_image_empty(frame):
                frame = self._capture_printwindow(hwnd, w, h, 0)
            user32.ShowWindow(hwnd, SW_MINIMIZE)
            return frame
        except Exception:
            try:
                user32.ShowWindow(hwnd, SW_MINIMIZE)
            except Exception:
                pass
            return None

    def _capture_client_area_screen(self, hwnd: int) -> Optional[np.ndarray]:
        try:
            import ctypes
            wg = self._win32.gui
            user32 = ctypes.windll.user32

            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            rect = wg.GetClientRect(hwnd)
            left, top, right, bottom = rect
            cw = right - left
            ch = bottom - top
            if cw <= 0 or ch <= 0:
                return None
            pt = POINT()
            pt.x = 0
            pt.y = 0
            user32.ClientToScreen(hwnd, ctypes.byref(pt))
            return self._capture_screen_region(pt.x, pt.y, cw, ch)
        except Exception:
            return None

    def _try_capture_by_method(
        self, hwnd: int, method: str, left: int, top: int, w: int, h: int
    ) -> Optional[np.ndarray]:
        if method == _PRINT_PW:
            return self._capture_printwindow(hwnd, w, h, PW_RENDERFULLCONTENT)
        if method == _PRINT_0:
            return self._capture_printwindow(hwnd, w, h, 0)
        if method == _BITBLT:
            return self._capture_bitblt(hwnd, w, h)
        if method == _REDRAW_PRINT:
            return self._capture_redraw_then_printwindow(hwnd, w, h)
        if method == _RESTORE_PRINT:
            return self._capture_restore_then_printwindow(hwnd, w, h)
        return None

    def _get_virtual_screen_bounds(self) -> Optional[tuple[int, int, int, int]]:
        """(left, top, width, height) виртуального экрана в пикселях. None если win32 недоступен."""
        if self._win32 is None:
            return None
        try:
            wg = self._win32.gui
            left = wg.GetSystemMetrics(76)   # SM_XVIRTUALSCREEN
            top = wg.GetSystemMetrics(77)    # SM_YVIRTUALSCREEN
            width = wg.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
            height = wg.GetSystemMetrics(79)  # SM_CYVIRTUALSCREEN
            if width <= 0 or height <= 0:
                return None
            return (left, top, width, height)
        except Exception:
            return None

    def _get_screen_bounds_any(self) -> tuple[int, int, int, int]:
        """Всегда возвращает (left, top, width, height) для обрезки: виртуальный экран или основной монитор."""
        bounds = self._get_virtual_screen_bounds()
        if bounds:
            return bounds
        if self._win32 is not None:
            try:
                wg = self._win32.gui
                w = wg.GetSystemMetrics(0)   # SM_CXSCREEN
                h = wg.GetSystemMetrics(1)   # SM_CYSCREEN
                if w > 0 and h > 0:
                    return (0, 0, w, h)
            except Exception:
                pass
        return (0, 0, 1920, 1080)

    def capture_window(self, hwnd: int, allow_screen_fallback: bool = True) -> Optional[np.ndarray]:
        """Захват окна без наложения других окон: сначала PrintWindow (буфер окна), затем область экрана (mss/GDI)."""
        if self._win32 is None:
            log.debug("capture_window: win32 недоступен")
            return None
        try:
            hwnd = int(hwnd) if hwnd is not None else 0
        except (TypeError, ValueError):
            log.debug("capture_window: неверный hwnd %r", hwnd)
            return None
        if hwnd <= 0:
            log.debug("capture_window: hwnd <= 0")
            return None
        wg = self._win32.gui
        try:
            if not wg.IsWindow(hwnd):
                log.debug("capture_window: IsWindow(0x%x) False", hwnd)
                return None
            left, top, right, bottom = wg.GetWindowRect(hwnd)
            w = right - left
            h = bottom - top
            if w <= 0 or h <= 0:
                try:
                    placement = wg.GetWindowPlacement(hwnd)
                    if placement and len(placement) >= 5:
                        rn = placement[4]
                        left, top, right, bottom = rn[0], rn[1], rn[2], rn[3]
                        w = right - left
                        h = bottom - top
                except Exception:
                    pass
                if w <= 0 or h <= 0:
                    log.debug("capture_window: нулевой размер окна rect=(%s,%s,%s,%s)", left, top, right, bottom)
                    return None
            # Для окна, которое уже раз признали «только fallback», не тратим кадр на 5+ попыток буфера — сразу fallback (FPS).
            if self._window_method_cache.get(hwnd) != "fallback_only":
                for method in (_PRINT_PW, _PRINT_0, _BITBLT, _REDRAW_PRINT, _RESTORE_PRINT):
                    frame = self._try_capture_by_method(hwnd, method, left, top, w, h)
                    if frame is not None and not self._is_image_empty(frame):
                        return frame
                client_frame = self._capture_client_area_screen(hwnd)
                if client_frame is not None and not self._is_image_empty(client_frame):
                    return client_frame
                self._window_method_cache[hwnd] = "fallback_only"
            # Когда методы буфера не дали кадр — всегда пробуем fallback по области экрана, иначе захват окна
            # не работает для многих приложений (UWP/GPU). Галочка «Фоновый захват» по-прежнему влияет
            # на авто-сообщение в UI при первом старте.
            # Fallback: всегда обрезаем к границам экрана, чтобы не передавать отрицательные координаты в GDI/mss
            vs_left, vs_top, vs_w, vs_h = self._get_screen_bounds_any()
            x1 = max(left, vs_left)
            y1 = max(top, vs_top)
            x2 = min(left + w, vs_left + vs_w)
            y2 = min(top + h, vs_top + vs_h)
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            left, top = x1, y1
            if w <= 0 or h <= 0:
                log.debug("capture_window: окно вне экрана после обрезки (rect было %s,%s %sx%s)", left, top, w, h)
                return None
            frame = self._capture_screen_region(left, top, w, h)
            if frame is not None and not self._is_image_empty(frame):
                return frame
            # Если область = весь экран — даём mss второй шанс (часто быстрее GDI) и используем capture_primary_monitor
            if (left, top, w, h) == (vs_left, vs_top, vs_w, vs_h):
                if self._mss_failed:
                    try:
                        import mss
                        mss_one = mss.mss()
                        mon = mss_one.monitors[0]
                        shot = mss_one.grab(mon)
                        arr = np.array(shot)
                        frame = arr[:, :, :3].copy()
                        if frame is not None and not self._is_image_empty(frame):
                            self._mss = mss_one
                            self._mss_failed = False
                            return frame
                    except Exception:
                        pass
                frame = self.capture_primary_monitor()
                if frame is not None and not self._is_image_empty(frame):
                    return frame
            frame = self._capture_rect_gdi(left, top, w, h)
            if frame is None:
                log.debug("capture_window: _capture_rect_gdi вернул None для (%s,%s %sx%s)", left, top, w, h)
            return frame
        except Exception as e:
            log.debug("capture_window: исключение %s", e, exc_info=True)
            return None

    def _capture_rect_gdi(self, left: int, top: int, width: int, height: int) -> Optional[np.ndarray]:
        """Захват прямоугольной области экрана через GDI (для fallback при захвате окна)."""
        if width <= 0 or height <= 0:
            return None
        # Сначала пробуем pywin32
        if self._win32 is not None:
            try:
                wg = self._win32.gui
                ui = self._win32.ui
                con = self._win32.con
                hdc = wg.GetDC(0)
                if hdc:
                    mfc_dc = ui.CreateDCFromHandle(hdc)
                    save_dc = mfc_dc.CreateCompatibleDC()
                    bitmap = ui.CreateBitmap()
                    bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
                    save_dc.SelectObject(bitmap)
                    save_dc.BitBlt((0, 0), (width, height), mfc_dc, (left, top), con.SRCCOPY)
                    wg.ReleaseDC(0, hdc)
                    bmpstr = bitmap.GetBitmapBits(True)
                    mfc_dc.DeleteDC()
                    save_dc.DeleteDC()
                    ui.DeleteObject(bitmap.GetHandle())
                    arr = np.frombuffer(bmpstr, dtype=np.uint8)
                    arr = arr.reshape((height, width, 4))
                    return arr[:, :, [2, 1, 0]].copy()
            except Exception:
                pass
        # Fallback: ctypes (user32/gdi32). При большой области — захват в уменьшенном размере для FPS.
        _MAX_CAPTURE_PIXELS = 1280 * 720
        w_cap, h_cap = width, height
        if width * height > _MAX_CAPTURE_PIXELS:
            r = (_MAX_CAPTURE_PIXELS / (width * height)) ** 0.5
            w_cap = max(64, int(width * r))
            h_cap = max(64, int(height * r))
        try:
            user32 = ctypes.windll.user32
            gdi32 = ctypes.windll.gdi32
            SRCCOPY = 0x00CC0020
            HALFTONE = 4
            hdc_screen = user32.GetDC(0)
            if not hdc_screen:
                return None
            hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
            if not hdc_mem:
                user32.ReleaseDC(0, hdc_screen)
                return None
            hbm = gdi32.CreateCompatibleBitmap(hdc_screen, w_cap, h_cap)
            if not hbm:
                gdi32.DeleteDC(hdc_mem)
                user32.ReleaseDC(0, hdc_screen)
                return None
            gdi32.SelectObject(hdc_mem, hbm)
            if (w_cap, h_cap) == (width, height):
                gdi32.BitBlt(hdc_mem, 0, 0, width, height, hdc_screen, left, top, SRCCOPY)
            else:
                gdi32.SetStretchBltMode(hdc_mem, HALFTONE)
                gdi32.StretchBlt(hdc_mem, 0, 0, w_cap, h_cap, hdc_screen, left, top, width, height, SRCCOPY)
            user32.ReleaseDC(0, hdc_screen)
            # GetDIBits: BITMAPINFOHEADER (40 bytes)
            class BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", ctypes.c_uint32),
                    ("biWidth", ctypes.c_int32),
                    ("biHeight", ctypes.c_int32),
                    ("biPlanes", ctypes.c_uint16),
                    ("biBitCount", ctypes.c_uint16),
                    ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32),
                    ("biXPelsPerMeter", ctypes.c_int32),
                    ("biYPelsPerMeter", ctypes.c_int32),
                    ("biClrUsed", ctypes.c_uint32),
                    ("biClrImportant", ctypes.c_uint32),
                ]
            bmi = BITMAPINFOHEADER(
                biSize=40,
                biWidth=w_cap,
                biHeight=-h_cap,
                biPlanes=1,
                biBitCount=32,
                biCompression=0,
                biSizeImage=0,
                biXPelsPerMeter=0,
                biYPelsPerMeter=0,
                biClrUsed=0,
                biClrImportant=0,
            )
            buf_size = w_cap * h_cap * 4
            buf = (ctypes.c_ubyte * buf_size)()
            lines = gdi32.GetDIBits(hdc_mem, hbm, 0, h_cap, buf, ctypes.byref(bmi), 0)
            gdi32.DeleteObject(hbm)
            gdi32.DeleteDC(hdc_mem)
            if lines != h_cap:
                return None
            arr = np.ctypeslib.as_array(buf).copy()
            arr = arr.reshape((h_cap, w_cap, 4))
            return arr[:, :, [2, 1, 0]].copy()
        except Exception:
            return None

    def _capture_primary_gdi(self) -> Optional[np.ndarray]:
        """Full screen via GDI (fallback when mss hangs/crashes)."""
        if self._win32 is None:
            return None
        try:
            wg = self._win32.gui
            left = wg.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
            top = wg.GetSystemMetrics(77)   # SM_YVIRTUALSCREEN
            w = wg.GetSystemMetrics(78)    # SM_CXVIRTUALSCREEN
            h = wg.GetSystemMetrics(79)    # SM_CYVIRTUALSCREEN
            if w <= 0 or h <= 0:
                return None
            return self._capture_rect_gdi(left, top, w, h)
        except Exception:
            return None

    def capture_primary_monitor(self) -> Optional[np.ndarray]:
        """Primary monitor: try mss (lazy), then GDI fallback if mss fails/hangs."""
        if self._ensure_mss() and self._mss is not None:
            try:
                mon = self._mss.monitors[0]
                shot = self._mss.grab(mon)
                arr = np.array(shot)
                return arr[:, :, :3].copy()
            except Exception:
                self._mss_failed = True
        return self._capture_primary_gdi()


# --- OpenCV capture (камера / видеофайл), как в статье Киберфорум ---


class OpenCVFrameSource:
    """Источник кадров через OpenCV VideoCapture: камера (0) или видеофайл (путь).
    Интерфейс как у cv2.VideoCapture: read() → (ret, frame), release(), is_opened().
    """

    def __init__(self, source: Union[int, str]) -> None:
        self._cap: Any = None
        if cv2 is not None:
            self._cap = cv2.VideoCapture(source)

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """Следующий кадр. (True, BGR) или (False, None)."""
        if self._cap is None:
            return False, None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
