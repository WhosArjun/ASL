import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageTk
import threading
import time
import math
import os
from classifier import classify_asl
 
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarksConnections
HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
 
 
def draw_landmarks_on_frame(frame, hand_landmarks_list):
    h, w, _ = frame.shape
    for hand_landmarks in hand_landmarks_list:
        for conn in HAND_CONNECTIONS:
            start = hand_landmarks[conn.start]
            end   = hand_landmarks[conn.end]
            cv2.line(frame,
                     (int(start.x * w), int(start.y * h)),
                     (int(end.x * w),   int(end.y * h)),
                     (0, 220, 100), 2)
        for lm in hand_landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (57, 255, 20), -1)
 
 
class LandmarkWrapper:
    """Wraps new-API NormalizedLandmark so classifier code still works."""
    def __init__(self, lm):
        self.x = lm.x
        self.y = lm.y
        self.z = lm.z
 
 
class HandSignApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ASL Hand Signal Detector")
        self.root.configure(bg="#0d0d0f")
        self.root.geometry("1100x680")
        self.root.resizable(False, False)
 
        self.text_output       = ""
        self.last_letter       = ""
        self.letter_hold_start = 0
        self.hold_threshold    = 1.2
        self.running           = True
        self.cap               = None
        self._latest_landmarks = None
        self._lock             = threading.Lock()
 
        self._build_ui()
        self._start_camera()
 
    def _build_ui(self):
        try:
            title_font  = tkfont.Font(family="Courier New", size=13, weight="bold")
            letter_font = tkfont.Font(family="Courier New", size=80, weight="bold")
            label_font  = tkfont.Font(family="Courier New", size=9)
            text_font   = tkfont.Font(family="Courier New", size=16)
            small_font  = tkfont.Font(family="Courier New", size=8)
        except:
            title_font = letter_font = label_font = text_font = small_font = None
 
        cam_frame = tk.Frame(self.root, bg="#0d0d0f", padx=12, pady=12)
        cam_frame.pack(side=tk.LEFT, fill=tk.BOTH)
 
        tk.Label(cam_frame, text="[ CAMERA FEED ]", bg="#0d0d0f", fg="#39ff14",
                 font=title_font).pack(anchor="w", pady=(0, 6))
 
        self.cam_label = tk.Label(cam_frame, bg="#111115", relief="flat", bd=0,
                                  highlightthickness=2, highlightbackground="#39ff14")
        self.cam_label.pack()
 
        self.status_var = tk.StringVar(value="● INITIALIZING...")
        tk.Label(cam_frame, textvariable=self.status_var,
                 bg="#0d0d0f", fg="#888", font=small_font).pack(anchor="w", pady=(6, 0))
 
        sidebar = tk.Frame(self.root, bg="#0d0d0f", width=360, padx=18, pady=12)
        sidebar.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        sidebar.pack_propagate(False)
 
        tk.Label(sidebar, text="DETECTED", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w")
 
        letter_frame = tk.Frame(sidebar, bg="#111115", highlightthickness=2,
                                highlightbackground="#1a1a2e", height=160)
        letter_frame.pack(fill=tk.X, pady=(4, 12))
        letter_frame.pack_propagate(False)
 
        self.letter_var = tk.StringVar(value="—")
        self.letter_lbl = tk.Label(letter_frame, textvariable=self.letter_var,
                                   bg="#111115", fg="#39ff14", font=letter_font)
        self.letter_lbl.place(relx=0.5, rely=0.5, anchor="center")
 
        tk.Label(sidebar, text="HOLD TO CONFIRM", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w")
 
        prog_bg = tk.Frame(sidebar, bg="#1a1a1a", height=8)
        prog_bg.pack(fill=tk.X, pady=(2, 14))
        prog_bg.pack_propagate(False)
 
        self.prog_bar = tk.Frame(prog_bg, bg="#39ff14", height=8, width=0)
        self.prog_bar.place(x=0, y=0, relheight=1)
 
        tk.Label(sidebar, text="TEXT OUTPUT", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w")
 
        text_frame = tk.Frame(sidebar, bg="#111115", highlightthickness=2,
                              highlightbackground="#1a1a2e")
        text_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 12))
 
        self.text_display = tk.Text(text_frame, bg="#111115", fg="#e8e8e8",
                                    font=text_font, bd=0, wrap=tk.WORD,
                                    insertbackground="#39ff14",
                                    selectbackground="#39ff14",
                                    selectforeground="#000",
                                    padx=12, pady=12, cursor="arrow")
        self.text_display.pack(fill=tk.BOTH, expand=True)
        self.text_display.config(state=tk.DISABLED)
 
        btn_frame = tk.Frame(sidebar, bg="#0d0d0f")
        btn_frame.pack(fill=tk.X, pady=(0, 4))
 
        btn_style = dict(bg="#1a1a2e", fg="#39ff14", font=label_font,
                         relief="flat", bd=0, padx=14, pady=6,
                         cursor="hand2", activebackground="#39ff14",
                         activeforeground="#000")
 
        tk.Button(btn_frame, text="⌫  BACKSPACE",
                  command=self._backspace, **btn_style).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(btn_frame, text="SPACE",
                  command=self._add_space, **btn_style).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(btn_frame, text="CLEAR",
                  command=self._clear_text, **btn_style).pack(side=tk.LEFT)
 
        tk.Label(sidebar, text="ASL REFERENCE", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w", pady=(8, 4))
 
        alpha_frame = tk.Frame(sidebar, bg="#0d0d0f")
        alpha_frame.pack(fill=tk.X)
 
        self.alpha_labels = {}
        for i, ch in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            lbl = tk.Label(alpha_frame, text=ch, width=2,
                           bg="#111115", fg="#555",
                           font=small_font, relief="flat", bd=0, padx=2, pady=3)
            lbl.grid(row=i // 13, column=i % 13, padx=1, pady=1)
            self.alpha_labels[ch] = lbl
 
    def _start_camera(self):
        if not os.path.exists(MODEL_PATH):
            self.status_var.set("✗ MISSING hand_landmarker.task")
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_var.set("✗ NO CAMERA FOUND")
            return
        self.status_var.set("● LIVE")
        threading.Thread(target=self._camera_loop, daemon=True).start()
 
    def _camera_loop(self):
        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        opts = vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5
        )
        with vision.HandLandmarker.create_from_options(opts) as detector:
            while self.running and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break
 
                frame = cv2.flip(frame, 1)
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms  = int(time.time() * 1000)
                result = detector.detect_for_video(mp_img, ts_ms)
 
                letter = None
                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_landmarks_on_frame(frame, result.hand_landmarks)
                    wrapped = [LandmarkWrapper(lm) for lm in landmarks]
                    letter  = classify_asl(wrapped)
 
                self._update_letter(letter)
 
                if letter:
                    cv2.putText(frame, letter, (20, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (57, 255, 20), 3)
 
                img   = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img   = img.resize((640, 480))
                imgtk = ImageTk.PhotoImage(image=img)
                self.cam_label.after(0, self._update_cam, imgtk)
                time.sleep(0.03)
 
    def _update_cam(self, imgtk):
        self.cam_label.configure(image=imgtk)
        self.cam_label.imgtk = imgtk
 
    def _update_letter(self, letter):
        now = time.time()
        if letter and letter == self.last_letter:
            elapsed  = now - self.letter_hold_start
            progress = min(elapsed / self.hold_threshold, 1.0)
            self._set_progress(progress)
            if elapsed >= self.hold_threshold:
                self._add_letter(letter)
                self.letter_hold_start = now + 0.8
        else:
            self.last_letter       = letter or ""
            self.letter_hold_start = now
            self._set_progress(0)
        display = letter if letter else "—"
        if display != self.letter_var.get():
            self.root.after(0, self._set_letter_display, display, letter)
 
    def _set_letter_display(self, display, letter):
        self.letter_var.set(display)
        self.letter_lbl.configure(fg="#39ff14" if letter else "#333")
        for ch, lbl in self.alpha_labels.items():
            lbl.configure(bg="#39ff14" if ch == letter else "#111115",
                          fg="#000"    if ch == letter else "#555")
 
    def _set_progress(self, ratio):
        self.root.after(0, self._draw_progress, ratio)
 
    def _draw_progress(self, ratio):
        try:
            w = int(324 * ratio)
            self.prog_bar.place(x=0, y=0, relheight=1, width=max(w, 0))
            self.prog_bar.configure(bg="#39ff14" if ratio < 1.0 else "#ffffff")
        except tk.TclError:
            pass
 
    def _add_letter(self, letter):
        self.root.after(0, self._append_text, letter)
 
    def _append_text(self, ch):
        self.text_display.config(state=tk.NORMAL)
        self.text_display.insert(tk.END, ch)
        self.text_display.see(tk.END)
        self.text_display.config(state=tk.DISABLED)
        self.text_output += ch
 
    def _backspace(self):
        if self.text_output:
            self.text_output = self.text_output[:-1]
            self.text_display.config(state=tk.NORMAL)
            self.text_display.delete("end-2c", tk.END)
            self.text_display.config(state=tk.DISABLED)
 
    def _add_space(self):
        self._append_text(" ")
 
    def _clear_text(self):
        self.text_output = ""
        self.text_display.config(state=tk.NORMAL)
        self.text_display.delete("1.0", tk.END)
        self.text_display.config(state=tk.DISABLED)
 
    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()
 