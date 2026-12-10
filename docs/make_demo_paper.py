"""Records docs/FASTER_Fusion_demo_v2.mp4: the app driven through its main workflow
on the data of the FASTER-AIR paper, frame by frame, with an animated cursor and
captions, plus how the SWE lesion volume of the paper is measured (Type III).
Order: calibration, B-mode, colour flow, SWE, lesion volume.

    .venv/bin/python docs/make_demo_paper.py [path/to/Data]

Data used (the same sets as the paper figures):
    calibration  2_SWE_Stepped/2026-09-23_SWE/Calibration, tabs as in SWE_Calibration_-2+.mat
    SWE          2_SWE_Stepped/2026-09-23_SWE/Phantom                  (Fig. 8, FASTER-AIR Type III)
    lesion vol.  the same SWE set, in the app's Lesion volume tab (SWE_Processing's method, Fig. 8/9)
    colour flow  3_ColorFlow_Stepped/2026-11-02_ColorFlow_HighFlowRate/420mlPermin_v1
                 with CF_Calibration_-2+.mat, lateral line 146, Largest blob, SIVV at 70.18 mm  (Fig. 7)
    B-mode       1_BMode_Cine/2026-11-09_0.25Hz/Phantom_8Vpp_Dark_good/04070552 (hypoechoic), block 2,
                 lateral line 146, mirror 20.5 mm, opacity 7.5, linearity 0.85
                 with Calibration_Vascular_8Vpp/TabRow_Calibration_v2_-2+.mat

Every frame is the real window: Qt draws the widgets, VTK the 3-D view, and the
two are composited, then a cursor, click ripples and captions are painted on top.
Nothing in the Data folder is written - the calibration saved in the demo goes to
a temporary folder.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

FPS = 30

OUT_W, OUT_H = 1920, 1080
WIN_W, WIN_H = 1440, 810                      # 16:9, fits a laptop screen
NAVY = QtGui.QColor(26, 36, 56)
BLUE = QtGui.QColor(41, 107, 204)
MAGENTA = QtGui.QColor(255, 64, 255)


def ease(t):
    return t * t * (3 - 2 * t)


class Recorder:
    def __init__(self, app, win, path):
        import imageio.v2 as iio
        self.app, self.win = app, win
        self.writer = iio.get_writer(path, fps=FPS, codec="libx264", quality=8,
                                     macro_block_size=8, pixelformat="yuv420p")   # 1080 is a multiple of 8
        self.base = None
        self.cursor = QtCore.QPointF(WIN_W * 0.6, WIN_H * 0.5)
        self.ripples = []                     # [point, age in frames]
        self.caption = ("", "")
        self.frames = 0

    # ---------------------------------------------------------------- capture
    def snap(self):
        """The window as it is now, the 3-D view pasted in from VTK."""
        for _ in range(3):
            self.app.processEvents()
        w = self.win
        img = w.grab().toImage().convertToFormat(QtGui.QImage.Format_RGB32)
        page = w.pages.get(w.key)
        view = getattr(page, "view", None)
        if view is not None and view.active:
            view.plotter.ren_win.Render()
            shot = np.ascontiguousarray(view.plotter.screenshot(return_img=True))
            h, wd = shot.shape[:2]
            q = QtGui.QImage(shot.data, wd, h, 3 * wd, QtGui.QImage.Format_RGB888).copy()
            inter = view.plotter.interactor
            p = QtGui.QPainter(img)
            dpr = img.devicePixelRatio()
            tl = inter.mapTo(w, QtCore.QPoint(0, 0))
            p.drawImage(QtCore.QRectF(tl.x(), tl.y(), inter.width(), inter.height()), q)
            p.end()
        self.base = img

    # ---------------------------------------------------------------- drawing
    def _cursor_path(self, pt, s=1.25):
        pts = [(0, 0), (0, 17), (4.2, 13), (7.2, 19.6), (9.6, 18.6), (6.6, 12), (12, 12)]
        return QtGui.QPolygonF([QtCore.QPointF(pt.x() + x * s, pt.y() + y * s) for x, y in pts])

    def _compose(self):
        img = self.base.copy()
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        for pt, age in self.ripples:
            t = age / 14.0
            r = 8 + 26 * t
            c = QtGui.QColor(BLUE); c.setAlphaF(max(0.0, 0.55 * (1 - t)))
            p.setPen(QtGui.QPen(c, 3))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawEllipse(pt, r, r)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 1.2))
        p.setBrush(QtGui.QColor(255, 255, 255))
        p.drawPolygon(self._cursor_path(self.cursor))
        title, sub = self.caption
        if title:
            f = QtGui.QFont(self.app.font()); f.setPointSizeF(17); f.setBold(True)
            f2 = QtGui.QFont(self.app.font()); f2.setPointSizeF(12.5)
            fm, fm2 = QtGui.QFontMetrics(f), QtGui.QFontMetrics(f2)
            wbox = max(fm.horizontalAdvance(title), fm2.horizontalAdvance(sub)) + 44
            hbox = fm.height() + (fm2.height() + 6 if sub else 0) + 26
            x0, y0 = 150, WIN_H - hbox - 70
            bg = QtGui.QColor(NAVY); bg.setAlphaF(0.92)
            p.setPen(QtCore.Qt.NoPen); p.setBrush(bg)
            p.drawRoundedRect(QtCore.QRectF(x0, y0, wbox, hbox), 12, 12)
            p.setBrush(MAGENTA)
            p.drawRoundedRect(QtCore.QRectF(x0, y0, 7, hbox), 3, 3)
            p.setPen(QtGui.QColor(255, 255, 255)); p.setFont(f)
            p.drawText(QtCore.QPointF(x0 + 24, y0 + 12 + fm.ascent()), title)
            if sub:
                p.setPen(QtGui.QColor(200, 212, 235)); p.setFont(f2)
                p.drawText(QtCore.QPointF(x0 + 24, y0 + 18 + fm.height() + fm2.ascent()), sub)
        p.end()
        return img

    def _write(self, img):
        img = img.scaled(OUT_W, OUT_H, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
        img = img.convertToFormat(QtGui.QImage.Format_RGB888)
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
        self.writer.append_data(a[:, :img.width() * 3].reshape(img.height(), img.width(), 3).copy())
        self.frames += 1

    def emit(self, n=1, regrab=False):
        for _ in range(n):
            if regrab:
                self.snap()
            self._write(self._compose())
            self.ripples = [[pt, a + 1] for pt, a in self.ripples if a < 14]

    # ---------------------------------------------------------------- actions
    def hold(self, secs, regrab=False):
        self.emit(max(1, int(round(secs * FPS))), regrab)

    def say(self, title, sub=""):
        self.caption = (title, sub)

    def move(self, target, secs=0.6):
        a = QtCore.QPointF(self.cursor)
        b = QtCore.QPointF(target)
        n = max(2, int(secs * FPS))
        for i in range(1, n + 1):
            t = ease(i / n)
            self.cursor = a + (b - a) * t
            self.emit(1)

    def click(self, target, action=None, secs=0.55, after=0.5):
        self.move(target, secs)
        self.ripples.append([QtCore.QPointF(target), 0])
        self.emit(4)
        if action is not None:
            action()
        self.snap()
        self.hold(after)

    def close(self):
        self.writer.close()


# -------------------------------------------------------------------- helpers
def centre(win, widget):
    return QtCore.QPointF(widget.mapTo(win, widget.rect().center()))


def data_pt(win, ax, x, y):
    sp = ax.getViewBox().mapViewToScene(QtCore.QPointF(x, y))
    vp = ax.mapFromScene(sp)
    return QtCore.QPointF(ax.mapTo(win, vp))


def slider_pt(win, sl, v):
    lo, hi = sl.minimum(), sl.maximum()
    x = 10 + (sl.width() - 20) * (v - lo) / max(1, hi - lo)
    return QtCore.QPointF(sl.mapTo(win, QtCore.QPoint(int(x), sl.height() // 2)))


def card(rec, lines, secs, icon):
    """A full-frame title card."""
    img = QtGui.QImage(WIN_W * 2, WIN_H * 2, QtGui.QImage.Format_RGB32)
    img.setDevicePixelRatio(2)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    g = QtGui.QLinearGradient(0, 0, 0, WIN_H)
    g.setColorAt(0, QtGui.QColor(30, 42, 66)); g.setColorAt(1, QtGui.QColor(14, 20, 34))
    p.fillRect(QtCore.QRectF(0, 0, WIN_W, WIN_H), g)
    if icon is not None and not icon.isNull():
        p.drawImage(QtCore.QRectF(WIN_W / 2 - 80, 120, 160, 160), icon)
    y = 330
    for text, size, bold, col in lines:
        f = QtGui.QFont(QtWidgets.QApplication.font()); f.setPointSizeF(size); f.setBold(bold)
        p.setFont(f); p.setPen(col)
        fm = QtGui.QFontMetrics(f)
        p.drawText(QtCore.QPointF((WIN_W - fm.horizontalAdvance(text)) / 2, y + fm.ascent()), text)
        y += fm.height() + 14
    p.end()
    saved = rec.base, rec.caption, rec.cursor
    rec.base, rec.caption, rec.cursor = img, ("", ""), QtCore.QPointF(-100, -100)
    rec.hold(secs)
    rec.base, rec.caption, rec.cursor = saved


def tidy_paths(page, data_root):
    """Show paths from the Data folder on, not the home folder they live in."""
    for name in ("lb_cal", "lb_set", "lb_file"):
        lb = getattr(page, name, None)
        if lb is not None and hasattr(lb, "text"):
            t = lb.text()
            if data_root and t.startswith(os.path.dirname(data_root)):
                lb.setText(os.path.relpath(t, os.path.dirname(data_root)))


# -------------------------------------------------------------------- the demo
def frames_part(rec, folder, pattern, per_frame=1):
    """Show pre-rendered frames (the MATLAB lesion-volume figures) as the window."""
    import glob
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    rec.snap()                                  # match the window grab: pixel ratio and dpi, so captions measure right
    ref = rec.base
    dpr = ref.devicePixelRatio()
    saved = rec.base, rec.cursor
    rec.cursor = QtCore.QPointF(-100, -100)
    for f in files:
        img = QtGui.QImage(f).scaled(round(WIN_W * dpr), round(WIN_H * dpr), QtCore.Qt.IgnoreAspectRatio,
                                     QtCore.Qt.SmoothTransformation).convertToFormat(ref.format())
        img.setDevicePixelRatio(dpr)
        img.setDotsPerMeterX(ref.dotsPerMeterX()); img.setDotsPerMeterY(ref.dotsPerMeterY())
        rec.base = img
        rec.emit(per_frame)
    rec.base, rec.cursor = saved
    return len(files)


def main():
    args = sys.argv[1:]
    data = args[0] if args else os.path.abspath(os.path.join(HERE, "..", "..", "Data"))
    out = os.path.join(HERE, "FASTER_Fusion_demo_v2.mp4")
    app = QtWidgets.QApplication(sys.argv[:1])
    f = app.font(); f.setPointSizeF(f.pointSizeF() - 1); app.setFont(f)
    from faster_fusion.ui.main_window import MainWindow
    from faster_fusion import __version__
    from scipy.io import loadmat
    win = MainWindow("cal_stepped")
    win.resize(WIN_W, WIN_H)
    win.move(20, 30)
    win.show()
    win.statusBar().showMessage("Data folder: Data/")
    icon = QtGui.QImage(os.path.join(HERE, "..", "faster_fusion", "resources", "icon.png"))
    rec = Recorder(app, win, out)
    W = lambda: QtGui.QColor(255, 255, 255)
    S = lambda: QtGui.QColor(190, 205, 235)

    SW = os.path.join(data, "2_SWE_Stepped", "2026-09-23_SWE")
    CFD = os.path.join(data, "3_ColorFlow_Stepped")
    BM = os.path.join(data, "1_BMode_Cine", "2026-11-09_0.25Hz")

    def run():
        try:
            # ---------------- title
            card(rec, [("FASTER Fusion", 46, True, W()),
                       ("3-D ultrasound from a mirror sweep:", 20, False, S()),
                       ("calibration · B-mode · colour flow with SIVV flow rate · shear-wave elastography and lesion volume", 17, False, S()),
                       ("phantom data of the FASTER-AIR paper", 14, False, S()),
                       (f"v{__version__}", 13, False, QtGui.QColor(140, 160, 200))], 2.4, icon)
            rec.snap()
            rec.say("FASTER Fusion", "one window, a mode for each job - chosen on the rail at the left")
            rec.hold(1.0)
            rec.move(centre(win, win.bt_cal), 0.8)
            rec.hold(0.8)

            # ---------------- 1 calibration (the SWE session's own index-tab captures)
            c = win.page("cal_stepped")
            r = loadmat(os.path.join(SW, "SWE_Calibration_-2+.mat"), squeeze_me=True)
            rec.say("1  Calibrate the sweep", "a stepped set: one DICOM per reflector position")
            rec.click(centre(win, c.bt_browse), lambda: (c.set_data(os.path.join(SW, "Calibration")),
                                                         tidy_paths(c, data)))
            rec.click(centre(win, c.bt_load), lambda: (c.load(), tidy_paths(c, data)), after=0.8)
            c.set_lat(int(r["lat_idx"]))
            c.sp_snap.set(int(r["searchWin"][0])); c.sp_snapz.set(int(r["searchWin"][1]))
            rec.snap()
            rec.say("Click each index tab on the position map",
                    "a click says which tab - where it is gets measured: the middle of its bright dash")
            clicks = sorted(zip(r["cols"].tolist(), r["rows"].tolist()), key=lambda p: p[0])   # the tabs saved in the calibration
            for x, y in clicks:
                rec.click(data_pt(win, c.ax_cross, x, y), lambda x=x, y=y: c.add_tab(x, y), secs=0.32, after=0.18)
            rec.hold(0.8)
            rec.say("Number the 0° and −5° tabs", "the angle of every position comes out, interpolated between tabs")
            rec.click(centre(win, c.sp_zero), lambda: c.set_tabs(int(r["zeroRung"]), int(r["negRung"])), after=1.6)
            tmp = tempfile.mkdtemp()
            def save():
                c.save_to(os.path.join(tmp, "SWE_Calibration_-2+.mat"))
                win.statusBar().showMessage("Wrote SWE_Calibration_-2+.mat into the session folder")
            rec.say("Save the calibration", "next to the scans it belongs to; MATLAB reads the same file")
            rec.click(centre(win, c.bt_save), save, after=1.4)

            # ---------------- 2 B-mode
            rec.say("2  B-Mode", "a continuous Siemens cine of the CIRS phantom, swept at 0.25 Hz - hypoechoic targets")
            rec.click(centre(win, win.bt_b), lambda: win.set_mode("bmode"), after=0.5)
            b = win.page("bmode")
            rec.click(centre(win, b.bt_cal), lambda: (b.set_cal(os.path.join(BM, "Calibration_Vascular_8Vpp", "TabRow_Calibration_v2_-2+.mat")),
                                                     tidy_paths(b, data)), after=0.3)
            rec.click(centre(win, b.bt_scan), lambda: (b.set_scan(os.path.join(BM, "Phantom_8Vpp_Dark_good", "04070552")),
                                                      tidy_paths(b, data)), after=0.3)
            rec.click(centre(win, b.bt_load), lambda: (b.load(), tidy_paths(b, data)), after=0.8)
            rec.say("Mirror depth", "the reflector at 20.5 mm below the probe face")
            rec.click(centre(win, b.sp_mirror), lambda: (b.sp_mirror.setValue(20.5), tidy_paths(b, data)), after=0.8)
            rec.say("Click a sweep block", "the cine is cut into single sweeps at the mirror's turnarounds")
            bx = float(b.blocks[1].mean())
            rec.click(data_pt(win, b.ax_map, bx, b.Mdet.shape[0] * 0.5), lambda: b.pick_block(2), after=1.0)
            rec.say("Pick the lateral line", "line 146: the 2-D frame through the three hypoechoic targets")
            rec.click(centre(win, b.sp_lat), lambda: (b.sp_lat.setValue(146), b.sp_lat.valueEdited.emit(146)), after=1.6)
            rec.click(centre(win, b.bt_go), lambda: b.display3d(), after=0.6)
            rec.say("Opacity 7.5, Linearity 0.85", "so the dark targets stand out in the projection")
            rec.click(centre(win, b.sp_gamma), lambda: (b.sp_gamma.setValue(7.5), b.sp_gamma.valueEdited.emit(7.5)), after=0.5)
            rec.click(centre(win, b.sp_knee), lambda: (b.sp_knee.setValue(0.85), b.sp_knee.valueEdited.emit(0.85)), after=0.8)
            rec.say("The three hypoechoic targets in 3-D", "maximum-intensity projection: dark targets read best face-on")
            sl = b.sl_rot
            rec.move(slider_pt(win, sl, 0), 0.4)
            for a in range(0, 181, 4):                                   # turn to face the targets
                sl.setValue(a); rec.cursor = slider_pt(win, sl, a); rec.snap(); rec.emit(1)
            cam = b.view.plotter.camera
            for i in range(15):                                          # and move in a little
                cam.zoom(1.3 ** (1 / 15)); rec.snap(); rec.emit(1)
            rec.hold(1.2)
            rec.move(centre(win, b.view.plotter.interactor), 0.5)       # turned from the view, not the slider
            path = list(range(180, 201)) + list(range(200, 159, -1)) + list(range(160, 181))
            for a in path + path:
                sl.setValue(a); rec.snap(); rec.emit(1)
            rec.hold(1.6)

            # ---------------- 3 colour flow
            rec.say("3  Color Flow", "3-D colour flow and the volumetric flow rate - flow phantom at 420 mL/min")
            rec.click(centre(win, win.bt_cf), lambda: win.set_mode("colorflow"), after=0.6)
            p = win.page("colorflow")
            rec.say("Load the calibration and the colour-flow set",
                    "the velocities are read back out of the colour of every pixel")
            rec.click(centre(win, p.bt_cal), lambda: (p.set_cal(os.path.join(CFD, "CF_Calibration_-2+.mat")),
                                                     tidy_paths(p, data)), after=0.3)
            rec.click(centre(win, p.bt_set), lambda: (p.set_data(os.path.join(CFD, "2026-11-02_ColorFlow_HighFlowRate", "420mlPermin_v1")),
                                                     tidy_paths(p, data)), after=0.3)
            rec.click(centre(win, p.bt_load), lambda: (p.load(), tidy_paths(p, data)), after=1.0)
            rec.say("Pick the lateral line through the vessel", "the 2-D elevational frame through the tube")
            rec.click(centre(win, p.sp_lat), lambda: p.set_lat(146), after=1.2)
            rec.say("display3D", "the whole field: B-mode, colour flow, and the SIVV surface in magenta")
            rec.click(centre(win, p.bt_go), lambda: p.display3d(), after=1.0)
            sl = p.sl_rot
            rec.move(slider_pt(win, sl, 0), 0.5)
            for a in range(0, 41, 2):
                sl.setValue(a); rec.cursor = slider_pt(win, sl, a); rec.snap(); rec.emit(1)
            rec.hold(0.6)
            rec.say("Largest blob", "keep the vessel: the flow above it is reverberation")
            rec.click(centre(win, p.cb_largest), lambda: p.cb_largest.setChecked(True), after=1.4)
            rec.say("Turn the volume", "the vessel, and the constant-range surface the flow rate is measured on")
            rec.move(slider_pt(win, sl, 40), 0.4)
            for a in range(40, 40 + 361, 3):
                sl.setValue(a % 360)
                rec.cursor = slider_pt(win, sl, a % 360)
                rec.snap(); rec.emit(1)
            rec.hold(0.6)
            rec.say("SIVV: flow rate through a constant-range surface",
                    "normal to the beam everywhere, so the Doppler velocity is v·n - Q in mL/min")
            rec.move(centre(win, p.lb_q), 0.7)
            rec.hold(1.6)
            rec.say("Q at every depth through the colour box", "click the curve to move the surface")
            for z in (67.0, 72.5, 70.18):
                rec.click(data_pt(win, p.ax_q, z, 20), lambda z=z: p.set_sivv(z, None), secs=0.6, after=1.1)

            # ---------------- 4 SWE, Type III inclusion
            rec.say("4  SWE", "shear-wave elastography of the CIRS 049 phantom - the Type III inclusion")
            rec.click(centre(win, win.bt_swe), lambda: win.set_mode("swe"), after=0.5)
            s = win.page("swe")
            rec.click(centre(win, s.bt_cal), lambda: (s.set_cal(os.path.join(SW, "SWE_Calibration_-2+.mat")),
                                                     tidy_paths(s, data)), after=0.3)
            rec.click(centre(win, s.bt_set), lambda: (s.set_data(os.path.join(SW, "Phantom")),
                                                     tidy_paths(s, data)), after=0.3)
            rec.click(centre(win, s.bt_load), lambda: (s.load(), tidy_paths(s, data)), after=1.0)
            rec.say("Mirror depth and Style: Volume", "the mirror at 20.5 mm; composite volume rendering")
            rec.click(centre(win, s.sp_mirror), lambda: s.sp_mirror.setValue(20.5), after=0.4)
            rec.click(centre(win, s.dd_style), lambda: s.dd_style.setCurrentText("Volume"), after=0.4)
            rec.say("display3D", "the whole velocity map over the B-mode")
            rec.click(centre(win, s.bt_go), lambda: s.display3d(), after=0.6)
            sl = s.sl_rot
            rec.move(slider_pt(win, sl, 0), 0.4)
            for a in range(0, 112, 3):
                sl.setValue(a); rec.cursor = slider_pt(win, sl, a); rec.snap(); rec.emit(1)
            sl.setValue(111); rec.snap(); rec.hold(0.8)
            rec.say("Keep up to 5 m/s", "faster than any tissue here: reverberation, taken out with a 1 mm margin")
            rec.click(centre(win, s.sp_khi), lambda: (s.sp_khi.setValue(5.0), s.sp_khi.valueEdited.emit(5.0),
                                                      s.display3d(keep_view=True)), after=1.0)
            rec.say("Range: paint only the inclusion's values", "2.75 to 5 m/s - the inclusion is stiffer than the 2.3 m/s around it")
            rec.click(centre(win, s.sp_lo), lambda: s.sp_lo.setValue(2.75), after=0.4)
            rec.click(centre(win, s.sp_hi), lambda: s.sp_hi.setValue(5.0), after=1.0)
            rec.say("Largest blob", "keep the biggest connected region: the stiff ball")
            rec.click(centre(win, s.cb_largest), lambda: s.cb_largest.setChecked(True), after=1.0)
            rec.say("Opacity", "lift the low end of the window so the ball reads solid; B-mode at full opacity")
            rec.click(centre(win, s.sp_gamma), lambda: s.sp_gamma.setValue(4.0), after=0.4)
            rec.click(centre(win, s.sp_bopa), lambda: s.sp_bopa.setValue(1.0), after=1.0)
            rec.say("Turn the volume", "the stiff Type III ball inside the phantom - Save .mat exports it for analysis")
            rec.move(slider_pt(win, sl, 111), 0.4)
            for a in range(111, 111 + 361, 3):
                sl.setValue(a % 360); rec.cursor = slider_pt(win, sl, a % 360); rec.snap(); rec.emit(1)
            rec.hold(0.8)

            # ---------------- 5 lesion volume, measured in the app (SWE_Processing's method)
            card(rec, [("5  SWE lesion volume", 40, True, W()),
                       ("the inclusion's volume and speed, measured as in the paper", 19, False, S()),
                       ("FASTER-AIR, CIRS 049 Type III - in the Lesion volume tab of the SWE page", 16, False, S())], 2.4, None)
            rec.snap()
            rec.say("Lesion volume tab", "the lesion search of SWE_Processing, the method the paper's volumes were measured with")
            tb = s.tabs.tabBar()
            rec.click(QtCore.QPointF(tb.mapTo(win, tb.tabRect(1).center())), lambda: s.tabs.setCurrentIndex(1),
                      after=1.2)
            rec.say("Lesion is auto, Edge 60%, Trim 6 mm", "the paper's settings: it works out by itself whether the lesion is stiffer or softer")
            rec.move(centre(win, s.dd_lpol), 0.5); rec.hold(0.6)
            rec.move(centre(win, s.sp_ledge), 0.4); rec.hold(0.5)
            rec.move(centre(win, s.sp_ltrim), 0.4); rec.hold(0.7)
            rec.say("Find lesion", "on the raw speeds at 0.25 mm voxels - Keep and Range do not change it")
            rec.click(centre(win, s.bt_lesion), lambda: s.run_lesion(), after=1.0)
            rec.say("1  Remove reverberation",
                    "a voxel over 5 m/s seeds a patch, followed out to its own edge and dropped")
            rec.move(centre(win, s.w_lstats), 0.6); rec.hold(2.6)
            rec.say("2  Find the lesion: blurred-sphere fit",
                    "a sphere in a sloping background, blurred, fitted to the speeds: its centre, size, stiffer or softer")
            rec.hold(3.2)
            rec.say("3  Draw the boundary, trim protrusions",
                    "the joined voxels 60% of the way from the local background to the lesion (gold outline)")
            rec.move(centre(win, s.ax_les), 0.6); rec.hold(3.2)
            rec.say("4  Count the voxels",
                    f"volume = {s.lesion['L'].sws['voxels']:,} voxels x voxel volume;  speed = median over the 1 mm core")
            rec.move(centre(win, s.lb_lvol), 0.6); rec.hold(3.2)
            rec.say("The lesion in 3-D", "the gold surface on the B-mode - Show in 3-D brings the speed volume back")
            cam = s.view.plotter.camera
            rec.move(centre(win, s.view.plotter.interactor), 0.5)
            for i in range(18):                                        # move in on it
                cam.zoom(1.7 ** (1 / 18)); s.view.plotter.render(); rec.snap(); rec.emit(1)
            rec.hold(0.5)
            sl = s.sl_rot
            a0 = sl.value()
            rec.move(slider_pt(win, sl, a0), 0.5)
            for a in range(a0, a0 + 361, 3):
                sl.setValue(a % 360); rec.cursor = slider_pt(win, sl, a % 360); rec.snap(); rec.emit(1)
            rec.hold(0.6)
            L = s.lesion["L"]
            rec.say(f"{L.volume_mm3:.1f} mm³,  {L.sws['value']:.2f} ± {L.sws['std']:.2f} m/s",
                    "the same as the paper's SWE_Processing, to the voxel")
            rec.move(centre(win, s.lb_lsws), 0.6)
            rec.hold(3.0)

        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            rec.close()
            print(f"wrote {out}: {rec.frames} frames, {rec.frames / FPS:.1f} s")
            app.quit()

    QtCore.QTimer.singleShot(600, run)
    app.exec()


if __name__ == "__main__":
    main()
