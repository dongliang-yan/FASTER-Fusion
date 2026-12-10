"""Regenerates the screenshots and GIFs in docs/img from the real app and the Data folder,
on the data of the FASTER-AIR paper with the settings of the demo video.

    .venv/Scripts/python docs/make_media.py ../Data

Needs a desktop session (it grabs the real window, OpenGL included).
"""
import glob
import os
import sys
import time
import traceback

import numpy as np
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "img")
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "Data")


def pump(app, s=0.4):
    t = time.time()
    while time.time() - t < s:
        app.processEvents()
        time.sleep(0.02)


def grab(app, win):
    pump(app, 0.3)
    scr = win.screen()
    return scr.grabWindow(win.winId()).toImage()


def to_pil(qimg):
    qimg = qimg.convertToFormat(QtGui.QImage.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, np.uint8, h * qimg.bytesPerLine()).reshape(h, qimg.bytesPerLine())[:, :w * 3]
    return Image.fromarray(arr.reshape(h, w, 3).copy())


def save_png(img, name):
    img.save(os.path.join(OUT, name), optimize=True)
    print("wrote", name)


def save_gif(frames, name, width, fps=12):
    fr = []
    for f in frames:
        h = round(f.height * width / f.width)
        fr.append(f.resize((width, h), Image.LANCZOS).quantize(128, dither=Image.Dither.NONE))
    fr[0].save(os.path.join(OUT, name), save_all=True, append_images=fr[1:],
               duration=int(1000 / fps), loop=0, optimize=True, disposal=2)
    print("wrote", name, round(os.path.getsize(os.path.join(OUT, name)) / 1e6, 2), "MB")


def turn_frames(app, view, n=48):
    a0 = view.angle
    out = []
    for i in range(n):
        view.set_angle(a0 + 360.0 * i / n)
        view.plotter.ren_win.Render()
        out.append(Image.fromarray(view.plotter.screenshot(return_img=True)))
        app.processEvents()
    view.set_angle(a0)
    return out


def step(name, fn):
    try:
        fn()
    except Exception:
        print("FAILED", name)
        traceback.print_exc()


def rock_frames(app, view, centre, amp=25, n=60):
    """The view rocked +-amp degrees round one angle: dark (hypoechoic) targets stay in sight in a MIP."""
    out = []
    for i in range(n):
        view.set_angle(centre + amp * np.sin(2 * np.pi * i / n))
        view.plotter.ren_win.Render()
        out.append(Image.fromarray(view.plotter.screenshot(return_img=True)))
        app.processEvents()
    view.set_angle(centre)
    return out


def run(win, app):
    win.resize(1500, 930)
    win.move(20, 20)
    pump(app, 1.0)

    # the data of the FASTER-AIR paper, with the settings of the demo video (make_demo_paper.py)
    swe = os.path.join(DATA, "2_SWE_Stepped", "2026-09-23_SWE")                     # CIRS 049 Type III
    cfd = os.path.join(DATA, "3_ColorFlow_Stepped")
    cf = os.path.join(cfd, "2026-11-02_ColorFlow_HighFlowRate", "420mlPermin_v1")   # flow phantom, 420 mL/min
    bm = os.path.join(DATA, "1_BMode_Cine", "2026-11-09_0.25Hz")                     # hypoechoic targets

    def cal_stepped():
        from scipy.io import loadmat
        win.set_mode("cal_stepped")
        p = win.page("cal_stepped")
        p.set_data(os.path.join(swe, "Calibration"))
        p.load()
        r = loadmat(os.path.join(swe, "SWE_Calibration_-2+.mat"), squeeze_me=True)
        p.set_lat(int(r["lat_idx"]))
        p.sp_snap.set(int(r["searchWin"][0])); p.sp_snapz.set(int(r["searchWin"][1]))
        for x, y in sorted(zip(r["cols"].tolist(), r["rows"].tolist())):   # the tabs saved in the calibration
            p.add_tab(x, y)
        p.set_tabs(int(r["zeroRung"]), int(r["negRung"]))
        save_png(to_pil(grab(app, win)), "calibration.png")
    step("calibration", cal_stepped)

    def swe_page():
        win.set_mode("swe")
        p = win.page("swe")
        p.set_cal(os.path.join(swe, "SWE_Calibration_-2+.mat"))
        p.set_data(os.path.join(swe, "Phantom"))
        p.load()
        p.sp_mirror.setValue(20.5)
        p.sp_khi.setValue(5.0); p.sp_khi.valueEdited.emit(5.0)          # drop reverberation (> 5 m/s)
        n = p.N
        # scanning through the captured positions
        frames = []
        for k in list(range(max(1, n // 5), n - n // 5, max(1, n // 24))):
            p.set_position(k)
            frames.append(to_pil(grab(app, win)))
        save_gif(frames, "swe_positions.gif", 900, fps=8)
        p.set_position(int(n * 0.76))
        p.dd_style.setCurrentText("Volume")
        p.display3d()
        p.sp_lo.setValue(2.75); p.sp_hi.setValue(5.0)
        p.cb_largest.setChecked(True)
        p.sp_gamma.setValue(4.0); p.sp_bopa.setValue(1.0)
        p.sl_rot.setValue(111)
        pump(app, 1.0)
        save_png(to_pil(grab(app, win)), "swe.png")
        save_gif(turn_frames(app, p.view), "swe_3d_turn.gif", 520, fps=15)
    step("swe", swe_page)

    def cf_page():
        win.set_mode("colorflow")
        p = win.page("colorflow")
        p.set_cal(os.path.join(cfd, "CF_Calibration_-2+.mat"))
        p.set_data(cf)
        p.load()
        p.set_lat(146)
        p.display3d()
        p.cb_largest.setChecked(True)                                    # the vessel; above it is reverberation
        p.set_sivv(70.18, None)
        p.sl_rot.setValue(40)
        pump(app, 1.0)
        print("SIVV:", p.lb_q.text())
        save_png(to_pil(grab(app, win)), "colorflow.png")
        save_gif(turn_frames(app, p.view), "colorflow_3d_turn.gif", 520, fps=15)
    step("colorflow", cf_page)

    def bmode_page():
        win.set_mode("bmode")
        p = win.page("bmode")
        p.set_cal(os.path.join(bm, "Calibration_Vascular_8Vpp", "TabRow_Calibration_v2_-2+.mat"))
        p.set_scan(os.path.join(bm, "Phantom_8Vpp_Dark_good", "04070552"))
        p.load()
        p.sp_mirror.setValue(20.5)
        p.pick_block(2)
        p.sp_lat.setValue(146); p.sp_lat.valueEdited.emit(146)
        p.display3d()
        p.sp_gamma.setValue(7.5); p.sp_gamma.valueEdited.emit(7.5)       # opacity
        p.sp_knee.setValue(0.85); p.sp_knee.valueEdited.emit(0.85)       # linearity
        p.sl_rot.setValue(180)                                           # facing the targets
        p.view.plotter.camera.zoom(1.3)
        pump(app, 1.0)
        save_png(to_pil(grab(app, win)), "bmode.png")
        p.view.plotter.camera.zoom(1 / 1.3)                              # whole cone in the GIF
        save_gif(rock_frames(app, p.view, 180, amp=20), "bmode_3d_turn.gif", 520, fps=15)
    step("bmode", bmode_page)
    app.quit()


def main():
    os.environ.setdefault("QT_API", "pyside6")
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts, True)
    app = QtWidgets.QApplication(sys.argv[:1])
    f = app.font(); f.setPointSizeF(max(8.0, f.pointSizeF() - 0.5)); app.setFont(f)
    sys.path.insert(0, os.path.join(HERE, ".."))
    from faster_fusion.ui.main_window import MainWindow
    win = MainWindow("swe")
    win.show()
    QtCore.QTimer.singleShot(500, lambda: run(win, app))
    app.exec()


if __name__ == "__main__":
    main()
