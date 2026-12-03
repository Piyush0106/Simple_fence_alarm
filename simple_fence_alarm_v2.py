"""
FULL FENCE ALARM APP (Tkinter) — with snapshot saving, improved UI,
and persistent camera/zone settings (saved to a text file).
Install:
    pip install ultralytics opencv-python numpy pillow
"""

import cv2
import os
import sys
import json
import time
import subprocess
import threading
import queue
import numpy as np
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO

DISPLAY_SIZE = (640, 480)
CHECK_INTERVAL = 1.0
ALARM_COOLDOWN = 15
SNAPSHOT_DIR = "snapshots"
THUMB_SIZE = (320, 240)
CONFIG_FILE = "camera_config.txt"   # stores camera list + zones as JSON

os.makedirs(SNAPSHOT_DIR, exist_ok=True)
model = YOLO("yolov8n.pt")

# ----------------------- Colors -----------------------
BG = "#1e1f26"
PANEL = "#262832"
ACCENT = "#3ba7ff"
DANGER = "#ff4c4c"
OK_GREEN = "#3ecf6a"
TEXT = "#e8e8ec"
MUTED = "#8a8d99"


class Camera:
    def __init__(self, name, source, zone=None):
        self.name = name
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.zone = zone if zone else []   # list of (x, y) points
        self.latest_frame = None
        self.last_alarm_time = 0


class FenceAlarmApp:
    def __init__(self, root):
        self.root = root
        root.title("Fence Intrusion Alarm System")
        root.configure(bg=BG)
        root.geometry("1180x680")
        root.protocol("WM_DELETE_WINDOW", self.on_close)  # save settings on close

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self._apply_styles()

        self.cameras = {}
        self.selected_camera = None
        self.monitoring = False
        self.editing_zone = False
        self.alert_queue = queue.Queue()
        self.alerts = {}
        self.video_photo = None
        self.thumb_photo = None

        self.build_ui()
        self.load_config()          # restore saved cameras/zones on startup
        self.poll_alerts()
        self.preview_loop()
        self.update_clock()

    # ---------------- Styling ----------------

    def _apply_styles(self):
        s = self.style
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("TLabelframe", background=PANEL, foreground=TEXT, bordercolor="#3a3d4a")
        s.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT, font=("Segoe UI", 10, "bold"))
        s.configure("TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 9))
        s.configure("Header.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 14, "bold"))
        s.configure("Status.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        s.configure("TButton", font=("Segoe UI", 9), padding=6)
        s.configure("Accent.TButton", background=ACCENT, foreground="white")
        s.configure("Danger.TButton", background=DANGER, foreground="white")
        s.configure("Treeview", background="#20222b", fieldbackground="#20222b",
                     foreground=TEXT, rowheight=24, borderwidth=0)
        s.configure("Treeview.Heading", background=PANEL, foreground=ACCENT, font=("Segoe UI", 9, "bold"))
        s.map("Treeview", background=[("selected", ACCENT)])

    # ---------------- UI ----------------

    def build_ui(self):
        top = ttk.Frame(self.root, style="TFrame")
        top.pack(fill="x", padx=12, pady=(10, 4))
        ttk.Label(top, text="🛡  Fence Intrusion Alarm", style="Header.TLabel").pack(side="left")
        self.clock_label = ttk.Label(top, text="", style="Status.TLabel")
        self.clock_label.pack(side="right")

        body = ttk.Frame(self.root, style="TFrame")
        body.pack(fill="both", expand=True, padx=12, pady=6)

        # ---------- LEFT: controls ----------
        left = ttk.Frame(body, style="TFrame")
        left.pack(side="left", fill="y", padx=(0, 10))

        cam_frame = ttk.Labelframe(left, text="Cameras", padding=8)
        cam_frame.pack(fill="x", pady=(0, 8))
        self.cam_listbox = tk.Listbox(cam_frame, width=26, height=8, bg="#20222b", fg=TEXT,
                                       selectbackground=ACCENT, borderwidth=0, highlightthickness=0)
        self.cam_listbox.pack(fill="x")
        self.cam_listbox.bind("<<ListboxSelect>>", self.on_camera_select)
        btn_row = ttk.Frame(cam_frame, style="Panel.TFrame")
        btn_row.pack(fill="x", pady=(6, 0))
        ttk.Button(btn_row, text="Add", command=self.add_camera_dialog).pack(side="left", expand=True, fill="x")
        ttk.Button(btn_row, text="Remove", command=self.remove_camera).pack(side="left", expand=True, fill="x")

        zone_frame = ttk.Labelframe(left, text="Fence Zone", padding=8)
        zone_frame.pack(fill="x", pady=(0, 8))
        ttk.Button(zone_frame, text="Define Zone (click feed)", command=self.start_zone_edit).pack(fill="x", pady=2)
        ttk.Button(zone_frame, text="Finish Zone", command=self.finish_zone_edit).pack(fill="x", pady=2)
        ttk.Button(zone_frame, text="Clear Zone", command=self.clear_zone).pack(fill="x", pady=2)

        mon_frame = ttk.Labelframe(left, text="Monitoring", padding=8)
        mon_frame.pack(fill="x", pady=(0, 8))
        self.status_label = ttk.Label(mon_frame, text="● Idle", foreground=MUTED,
                                       background=PANEL, font=("Segoe UI", 10, "bold"))
        self.status_label.pack(pady=(0, 6))
        self.start_btn = ttk.Button(mon_frame, text="Start Monitoring", style="Accent.TButton",
                                     command=self.start_monitoring)
        self.start_btn.pack(fill="x", pady=2)
        self.stop_btn = ttk.Button(mon_frame, text="Stop Monitoring", style="Danger.TButton",
                                    command=self.stop_monitoring, state="disabled")
        self.stop_btn.pack(fill="x", pady=2)

        save_frame = ttk.Labelframe(left, text="Settings", padding=8)
        save_frame.pack(fill="x")
        ttk.Button(save_frame, text="Save Settings Now", command=self.save_config).pack(fill="x", pady=2)

        # ---------- CENTER: live feed ----------
        center = ttk.Labelframe(body, text="Live Feed", padding=8)
        center.pack(side="left", fill="both", expand=False, padx=(0, 10))
        self.feed_name_label = ttk.Label(center, text="No camera selected", font=("Segoe UI", 10, "bold"))
        self.feed_name_label.pack(anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(center, width=DISPLAY_SIZE[0], height=DISPLAY_SIZE[1],
                                 bg="black", highlightthickness=1, highlightbackground="#3a3d4a")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # ---------- RIGHT: alerts + snapshot ----------
        right = ttk.Frame(body, style="TFrame")
        right.pack(side="left", fill="both", expand=True)

        log_frame = ttk.Labelframe(right, text="Alarm Log", padding=8)
        log_frame.pack(fill="both", expand=True, pady=(0, 8))
        columns = ("time", "camera")
        self.log_tree = ttk.Treeview(log_frame, columns=columns, show="headings", height=10)
        self.log_tree.heading("time", text="Time")
        self.log_tree.heading("camera", text="Camera")
        self.log_tree.column("time", width=110)
        self.log_tree.column("camera", width=110)
        self.log_tree.pack(fill="both", expand=True)
        self.log_tree.bind("<<TreeviewSelect>>", self.on_log_select)

        snap_frame = ttk.Labelframe(right, text="Snapshot Preview", padding=8)
        snap_frame.pack(fill="x")
        self.snap_canvas = tk.Canvas(snap_frame, width=THUMB_SIZE[0], height=THUMB_SIZE[1],
                                      bg="#111", highlightthickness=1, highlightbackground="#3a3d4a")
        self.snap_canvas.pack()
        ttk.Button(snap_frame, text="Open Full Image", command=self.open_selected_snapshot).pack(fill="x", pady=(6, 0))

        # ---------- Bottom status bar ----------
        bottom = ttk.Frame(self.root, style="TFrame")
        bottom.pack(fill="x", padx=12, pady=(4, 10))
        self.status_bar = ttk.Label(bottom, text="Ready.", style="Status.TLabel")
        self.status_bar.pack(side="left")

    def update_clock(self):
        self.clock_label.config(text=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.root.after(1000, self.update_clock)

    # ---------------- Persistence (save/load camera settings) ----------------

    def save_config(self):
        """Writes all cameras' name, source, and zone to a text file (JSON format)."""
        data = []
        for name, cam in self.cameras.items():
            data.append({
                "name": name,
                "source": cam.source,
                "zone": cam.zone,
            })
        try:
            with open(CONFIG_FILE, "w") as f:
                json.dump(data, f, indent=2)
            self.status_bar.config(text=f"Settings saved to {CONFIG_FILE}.")
        except Exception as e:
            messagebox.showerror("Save failed", f"Could not save settings: {e}")

    def load_config(self):
        """Reads camera settings from the text file, if it exists, and recreates cameras."""
        if not os.path.exists(CONFIG_FILE):
            return
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
        except Exception as e:
            messagebox.showwarning("Load failed", f"Could not read {CONFIG_FILE}: {e}")
            return

        for entry in data:
            name = entry.get("name")
            source = entry.get("source")
            zone = entry.get("zone", [])
            if not name or source is None:
                continue

            cam = Camera(name, source, zone=[tuple(p) for p in zone])
            if not cam.cap.isOpened():
                print(f"Warning: could not reopen camera '{name}' (source: {source})")
            self.cameras[name] = cam
            self.cam_listbox.insert("end", name)

        if data:
            self.status_bar.config(text=f"Restored {len(data)} camera(s) from {CONFIG_FILE}.")

    def on_close(self):
        """Called when the window is closed — persists settings before exiting."""
        self.monitoring = False
        self.save_config()
        for cam in self.cameras.values():
            if cam.cap:
                cam.cap.release()
        self.root.destroy()

    # ---------------- Camera management ----------------

    def add_camera_dialog(self):
        name = simpledialog.askstring("Camera Name", "Enter a unique camera name:")
        if not name:
            return
        if name in self.cameras:
            messagebox.showerror("Error", "A camera with that name already exists.")
            return
        source = simpledialog.askstring("Camera Source", "0 for webcam, or an RTSP URL:")
        if source is None:
            return
        try:
            source_val = int(source)
        except ValueError:
            source_val = source

        cam = Camera(name, source_val)
        if not cam.cap.isOpened():
            messagebox.showerror("Error", f"Could not open source: {source}")
            return

        self.cameras[name] = cam
        self.cam_listbox.insert("end", name)
        self.status_bar.config(text=f"Camera '{name}' added. {len(self.cameras)} camera(s) total.")
        self.save_config()   # persist immediately so a crash doesn't lose it

    def remove_camera(self):
        sel = self.cam_listbox.curselection()
        if not sel:
            return
        name = self.cam_listbox.get(sel[0])
        cam = self.cameras.pop(name, None)
        if cam and cam.cap:
            cam.cap.release()
        self.cam_listbox.delete(sel[0])
        if self.selected_camera == name:
            self.selected_camera = None
            self.feed_name_label.config(text="No camera selected")
        self.save_config()

    def on_camera_select(self, event):
        sel = self.cam_listbox.curselection()
        if sel:
            self.selected_camera = self.cam_listbox.get(sel[0])
            self.feed_name_label.config(text=self.selected_camera)

    # ---------------- Zone drawing ----------------

    def start_zone_edit(self):
        if not self.selected_camera:
            messagebox.showinfo("Select a camera", "Select a camera first.")
            return
        self.editing_zone = True
        self.cameras[self.selected_camera].zone = []
        self.status_bar.config(text="Click points around the protected area, then press 'Finish Zone'.")

    def finish_zone_edit(self):
        self.editing_zone = False
        self.status_bar.config(text="Zone saved.")
        self.save_config()   # persist the new zone immediately

    def clear_zone(self):
        if self.selected_camera:
            self.cameras[self.selected_camera].zone = []
            self.save_config()

    def on_canvas_click(self, event):
        if not self.editing_zone or not self.selected_camera:
            return
        self.cameras[self.selected_camera].zone.append((event.x, event.y))

    # ---------------- Preview ----------------

    def preview_loop(self):
        cam = self.cameras.get(self.selected_camera) if self.selected_camera else None
        if cam:
            if not self.monitoring:
                ret, frame = cam.cap.read()
                if ret:
                    cam.latest_frame = cv2.resize(frame, DISPLAY_SIZE)
            if cam.latest_frame is not None:
                self.render_frame(cam.latest_frame, cam.zone)
        self.root.after(150, self.preview_loop)

    def render_frame(self, frame, zone):
        display = frame.copy()
        for p in zone:
            cv2.circle(display, p, 4, (0, 0, 255), -1)
        if len(zone) > 1:
            pts = np.array(zone, dtype="int32")
            cv2.polylines(display, [pts], True, (0, 255, 255), 2)

        img = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        self.video_photo = ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, anchor="nw", image=self.video_photo)

    # ---------------- Monitoring / detection ----------------

    def start_monitoring(self):
        if not self.cameras:
            messagebox.showinfo("No cameras", "Add at least one camera first.")
            return
        self.monitoring = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_label.config(text="● Monitoring Active", foreground=OK_GREEN)
        threading.Thread(target=self.monitor_loop, daemon=True).start()

    def stop_monitoring(self):
        self.monitoring = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_label.config(text="● Idle", foreground=MUTED)

    def monitor_loop(self):
        while self.monitoring:
            start = time.time()
            for name, cam in list(self.cameras.items()):
                ret, frame = cam.cap.read()
                if not ret:
                    continue
                frame = cv2.resize(frame, DISPLAY_SIZE)
                cam.latest_frame = frame

                if len(cam.zone) >= 3:
                    results = model(frame, classes=[0], verbose=False)
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cx, cy = (x1 + x2) // 2, y2
                        if self.point_in_zone(cx, cy, cam.zone):
                            self.trigger_alarm(name, frame, (x1, y1, x2, y2), cam.zone)
                            break

            elapsed = time.time() - start
            time.sleep(max(0, CHECK_INTERVAL - elapsed))

    def point_in_zone(self, cx, cy, zone):
        pts = np.array(zone, dtype="int32")
        return cv2.pointPolygonTest(pts, (cx, cy), False) >= 0

    def trigger_alarm(self, cam_name, frame, box, zone):
        now = time.time()
        cam = self.cameras[cam_name]
        if now - cam.last_alarm_time < ALARM_COOLDOWN:
            return
        cam.last_alarm_time = now

        annotated = frame.copy()
        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        pts = np.array(zone, dtype="int32")
        cv2.polylines(annotated, [pts], True, (0, 255, 255), 2)

        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{cam_name}_{timestamp_str}.jpg"
        path = os.path.join(SNAPSHOT_DIR, filename)
        cv2.imwrite(path, annotated)

        alert = {
            "time": time.strftime("%H:%M:%S"),
            "camera": cam_name,
            "path": path,
        }
        self.alert_queue.put(alert)

        try:
            import winsound
            threading.Thread(target=lambda: winsound.Beep(1000, 800), daemon=True).start()
        except ImportError:
            print("\a")

    def poll_alerts(self):
        while not self.alert_queue.empty():
            alert = self.alert_queue.get()
            iid = self.log_tree.insert("", 0, values=(alert["time"], alert["camera"]))
            self.alerts[iid] = alert
            self.status_bar.config(text=f"🚨 Intrusion at {alert['camera']} — {alert['time']}  (saved: {alert['path']})")
        self.root.after(300, self.poll_alerts)

    # ---------------- Snapshot preview ----------------

    def on_log_select(self, event):
        sel = self.log_tree.selection()
        if not sel:
            return
        alert = self.alerts.get(sel[0])
        if not alert or not os.path.exists(alert["path"]):
            return
        img = Image.open(alert["path"])
        img.thumbnail(THUMB_SIZE)
        self.thumb_photo = ImageTk.PhotoImage(img)
        self.snap_canvas.delete("all")
        self.snap_canvas.create_image(THUMB_SIZE[0] // 2, THUMB_SIZE[1] // 2, image=self.thumb_photo)

    def open_selected_snapshot(self):
        sel = self.log_tree.selection()
        if not sel:
            messagebox.showinfo("No selection", "Select an alert from the log first.")
            return
        alert = self.alerts.get(sel[0])
        if not alert or not os.path.exists(alert["path"]):
            messagebox.showerror("Not found", "Snapshot file no longer exists.")
            return
        path = alert["path"]
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.call(["open", path])
        else:
            subprocess.call(["xdg-open", path])


if __name__ == "__main__":
    root = tk.Tk()
    app = FenceAlarmApp(root)
    root.mainloop()