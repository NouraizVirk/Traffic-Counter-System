import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import threading
from traffic_analyzer import TrafficAnalyzer

class TrafficGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Traffic Management System - GUI")
        self.root.geometry("1100x700")
        self.root.configure(bg="#f0f0f0")
        
        # System State
        self.analyzer = None
        self.is_running = False
        
        # Styles
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background="#f0f0f0")
        style.configure("TLabel", background="#f0f0f0", font=("Helvetica", 10))
        style.configure("Header.TLabel", font=("Helvetica", 14, "bold"))
        style.configure("TButton", font=("Helvetica", 10))

        # Main Layout
        self.main_container = ttk.Frame(root, padding="10")
        self.main_container.pack(fill=tk.BOTH, expand=True)

        self.left_panel = ttk.Frame(self.main_container, width=300)
        self.left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        self.right_panel = ttk.Frame(self.main_container)
        self.right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_config_panel()
        self._build_video_panel()

    def _build_config_panel(self):
        # Configuration Group
        config_group = ttk.LabelFrame(self.left_panel, text=" Configuration ", padding="10")
        config_group.pack(fill=tk.X, pady=(0, 15))

        # Video Source
        ttk.Label(config_group, text="Video Source:").pack(anchor=tk.W, pady=(0, 5))
        source_frame = ttk.Frame(config_group)
        source_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.source_var = tk.StringVar(value="0") # Default to webcam 0
        self.source_entry = ttk.Entry(source_frame, textvariable=self.source_var)
        self.source_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        browse_btn = ttk.Button(source_frame, text="Browse", width=8, command=self._browse_file)
        browse_btn.pack(side=tk.LEFT)

        # Detection Line Height
        ttk.Label(config_group, text="Detection Line Y (0.1 to 0.9):").pack(anchor=tk.W, pady=(0, 5))
        self.line_var = tk.DoubleVar(value=0.55)
        
        line_frame = ttk.Frame(config_group)
        line_frame.pack(fill=tk.X, pady=(0, 15))
        
        line_slider = ttk.Scale(line_frame, from_=0.1, to=0.9, variable=self.line_var, orient=tk.HORIZONTAL)
        line_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.line_val_label = ttk.Label(line_frame, text="0.55", width=4)
        self.line_val_label.pack(side=tk.LEFT, padx=(5, 0))
        self.line_var.trace_add("write", lambda *args: self.line_val_label.config(text=f"{self.line_var.get():.2f}"))

        # YOLO Confidence
        ttk.Label(config_group, text="Confidence Threshold:").pack(anchor=tk.W, pady=(0, 5))
        self.conf_var = tk.DoubleVar(value=0.40)
        
        conf_frame = ttk.Frame(config_group)
        conf_frame.pack(fill=tk.X, pady=(0, 20))
        
        conf_slider = ttk.Scale(conf_frame, from_=0.1, to=0.9, variable=self.conf_var, orient=tk.HORIZONTAL)
        conf_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.conf_val_label = ttk.Label(conf_frame, text="0.40", width=4)
        self.conf_val_label.pack(side=tk.LEFT, padx=(5, 0))
        self.conf_var.trace_add("write", lambda *args: self.conf_val_label.config(text=f"{self.conf_var.get():.2f}"))

        # Traffic Light Confidence
        ttk.Label(config_group, text="TL Confidence Threshold:").pack(anchor=tk.W, pady=(0, 5))
        self.tl_conf_var = tk.DoubleVar(value=0.25)
        
        tl_conf_frame = ttk.Frame(config_group)
        tl_conf_frame.pack(fill=tk.X, pady=(0, 20))
        
        tl_conf_slider = ttk.Scale(tl_conf_frame, from_=0.1, to=0.9, variable=self.tl_conf_var, orient=tk.HORIZONTAL)
        tl_conf_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.tl_conf_val_label = ttk.Label(tl_conf_frame, text="0.25", width=4)
        self.tl_conf_val_label.pack(side=tk.LEFT, padx=(5, 0))
        self.tl_conf_var.trace_add("write", lambda *args: self.tl_conf_val_label.config(text=f"{self.tl_conf_var.get():.2f}"))

        # Actions
        actions_group = ttk.Frame(self.left_panel)
        actions_group.pack(fill=tk.X)

        self.start_btn = ttk.Button(actions_group, text="Start System", command=self._start_system)
        self.start_btn.pack(fill=tk.X, pady=(0, 5), ipady=5)

        self.stop_btn = ttk.Button(actions_group, text="Stop", command=self._stop_system, state=tk.DISABLED)
        self.stop_btn.pack(fill=tk.X, ipady=5)
        
        # Info Box
        info_frame = ttk.Frame(self.left_panel)
        info_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        ttk.Label(info_frame, text="Tips:\n\n• For webcam, use '0'.\n• For files, use 'Browse'.\n• Adjust the Detection Line to\n  ignore far away objects.", justify=tk.LEFT, foreground="gray").pack(anchor=tk.NW)

    def _build_video_panel(self):
        # Video Canvas
        self.video_canvas = tk.Canvas(self.right_panel, bg="black", highlightthickness=0)
        self.video_canvas.pack(fill=tk.BOTH, expand=True)
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)

    def _on_canvas_resize(self, event):
        self.canvas_w = event.width
        self.canvas_h = event.height

    def _browse_file(self):
        filepath = filedialog.askopenfilename(
            title="Select Traffic Video",
            filetypes=[("Video Files", "*.mp4 *.avi *.mkv *.mov")]
        )
        if filepath:
            self.source_var.set(filepath)

    def _start_system(self):
        if self.is_running:
            return

        source_val = self.source_var.get()
        # Convert "0" to integer 0 for webcam
        if source_val.isdigit():
            source_val = int(source_val)
        
        try:
            self.analyzer = TrafficAnalyzer(
                source=source_val,
                counting_line_y=self.line_var.get(),
                conf_threshold=self.conf_var.get()
                # using default ROI and TL Bbox for GUI simplicity
            )
        except Exception as e:
            messagebox.showerror("Error", f"Failed to initialize analyzer:\n{e}")
            return

        self.is_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        
        # Start the video loop
        self._update_frame()

    def _stop_system(self):
        self.is_running = False
        if self.analyzer:
            self.analyzer.release()
            self.analyzer = None
            
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.video_canvas.delete("all")

    def _update_frame(self):
        if not self.is_running or not self.analyzer:
            return

        # Let the analyzer process one frame
        ret, frame = self.analyzer.process_next_frame()
        
        if not ret or frame is None:
            self._stop_system()
            messagebox.showinfo("Info", "Video stream ended.")
            return

        # Update dynamic settings
        self.analyzer.line_y = int(self.analyzer.frame_h * self.line_var.get())
        self.analyzer.line_pt1 = (0, self.analyzer.line_y)
        self.analyzer.line_pt2 = (self.analyzer.frame_w, self.analyzer.line_y)
        self.analyzer.conf = self.conf_var.get()
        self.analyzer.tl_conf = self.tl_conf_var.get()

        # Convert OpenCV BGR to PIL RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas while maintaining aspect ratio
        fh, fw = frame_rgb.shape[:2]
        cw, ch = getattr(self, 'canvas_w', 800), getattr(self, 'canvas_h', 600)
        
        scale = min(cw/fw, ch/fh)
        new_w, new_h = int(fw * scale), int(fh * scale)
        
        if new_w > 0 and new_h > 0:
            frame_resized = cv2.resize(frame_rgb, (new_w, new_h))
            img = Image.fromarray(frame_resized)
            self.photo = ImageTk.PhotoImage(image=img)
            
            # Center it
            x_offset = (cw - new_w) // 2
            y_offset = (ch - new_h) // 2
            
            self.video_canvas.delete("all")
            self.video_canvas.create_image(x_offset, y_offset, image=self.photo, anchor=tk.NW)

        # Schedule the next frame update
        self.root.after(10, self._update_frame)

if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficGUI(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app._stop_system(), root.destroy()))
    root.mainloop()
