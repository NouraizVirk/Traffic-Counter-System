"""
traffic_analyzer.py
--------------------
Core TrafficAnalyzer class for the Smart Traffic Management System.
Handles: ROI masking, YOLO detection/tracking, vehicle counting,
         traffic-light state detection, and HUD rendering.
"""

import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

# ── YOLO class IDs for the COCO dataset ──────────────────────────────────────
VEHICLE_CLASSES = {
    2:  "Car",
    3:  "Motorcycle",
    5:  "Bus",
    7:  "Truck",
}

# ── HSV colour ranges for traffic-light detection ────────────────────────────
# Red wraps around 0°, so we need two ranges.
# High Value (V) required to pick up the bright light, ignoring painted metal
HSV_RED_LO1  = np.array([0,   100, 180],  dtype=np.uint8)
HSV_RED_HI1  = np.array([10,  255, 255], dtype=np.uint8)
HSV_RED_LO2  = np.array([170, 100, 180],  dtype=np.uint8)
HSV_RED_HI2  = np.array([180, 255, 255], dtype=np.uint8)

HSV_YEL_LO   = np.array([18,  100, 180], dtype=np.uint8)
HSV_YEL_HI   = np.array([35,  255, 255], dtype=np.uint8)

HSV_GRN_LO   = np.array([40,  100, 180],  dtype=np.uint8)
HSV_GRN_HI   = np.array([90,  255, 255], dtype=np.uint8)

# ── HUD colours (BGR) ────────────────────────────────────────────────────────
HUD_BG       = (10,  10,  10)
HUD_ACCENT   = (0,   200, 255)  # cyan
CLR_RED      = (0,   0,   220)
CLR_YELLOW   = (0,   215, 255)
CLR_GREEN    = (0,   200, 60)
CLR_WHITE    = (240, 240, 240)
CLR_DARK     = (30,  30,  30)

# Counting-line flash duration (frames)
FLASH_FRAMES = 12


class TrafficAnalyzer:
    """
    Encapsulates the full Smart Traffic Management pipeline.

    Parameters
    ----------
    source          : int | str  – camera index or video file path
    model_path      : str        – path / name of the YOLO model weights
    counting_line_y : float      – fraction of frame height for counting line
                                   (0.0 = top, 1.0 = bottom)
    roi_polygon     : list[tuple]| None – list of (x, y) vertices for road ROI
                                          in pixel coords; None = full frame
    tl_bbox         : tuple | None      – (x1, y1, x2, y2) for traffic-light crop
    conf_threshold  : float      – YOLO confidence threshold
    iou_threshold   : float      – YOLO NMS IOU threshold
    """

    def __init__(
        self,
        source: int | str = 0,
        model_path: str = "yolov8n.pt",
        counting_line_y: float = 0.55,
        roi_polygon: list | None = None,
        tl_bbox: tuple | None = None,
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
    ):
        # ── Video capture ────────────────────────────────────────────────────
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps     = max(1.0, self.cap.get(cv2.CAP_PROP_FPS))
        # Base scale factor relative to a 1280px wide frame
        self.scale   = max(1.0, self.frame_w / 1280.0)

        # ── YOLO model ───────────────────────────────────────────────────────
        self.model = YOLO(model_path)
        self.conf  = conf_threshold
        self.iou   = iou_threshold
        self.tl_conf = 0.25  # default traffic light confidence

        # ── ROI polygon mask ─────────────────────────────────────────────────
        self.roi_polygon = roi_polygon
        self._roi_mask   = self._build_roi_mask(roi_polygon)

        # ── Counting line ────────────────────────────────────────────────────
        self.line_y    = int(self.frame_h * counting_line_y)
        self.line_pt1  = (0,             self.line_y)
        self.line_pt2  = (self.frame_w,  self.line_y)

        # ── Traffic light region ─────────────────────────────────────────────
        # Default: small top-right region (overridden by caller if supplied)
        if tl_bbox is None:
            margin = 20
            tl_bbox = (
                self.frame_w - 160 - margin,
                margin,
                self.frame_w - margin,
                160 + margin,
            )
        self.tl_bbox = tl_bbox   # (x1, y1, x2, y2)

        # ── State ────────────────────────────────────────────────────────────
        self.total_count:  int             = 0
        self.class_counts: dict[str, int]  = defaultdict(int)
        self.tracked_ids:  set[int]        = set()          # already-counted IDs
        self.prev_centers: dict[int, int]  = {}             # id → last y centre
        self.signal_state: str             = "UNKNOWN"
        self._line_flash:  int             = 0              # frames remaining

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _build_roi_mask(self, polygon: list | None) -> np.ndarray | None:
        """Pre-compute a binary mask for the road ROI."""
        if polygon is None:
            return None
        mask = np.zeros((self.frame_h, self.frame_w), dtype=np.uint8)
        pts  = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    @staticmethod
    def _apply_roi(frame: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Zero-out everything outside the ROI."""
        if mask is None:
            return frame
        return cv2.bitwise_and(frame, frame, mask=mask)

    # ─────────────────────────────────────────────────────────────────────────
    # Traffic-light detection
    # ─────────────────────────────────────────────────────────────────────────

    def detect_signal(self, frame: np.ndarray, box: tuple) -> str:
        """
        Crop the traffic-light region, convert to HSV, apply colour masks,
        and return 'RED', 'YELLOW', 'GREEN', or 'UNKNOWN'.
        """
        x1, y1, x2, y2 = box
        # Guard against out-of-bounds crop
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.frame_w, x2), min(self.frame_h, y2)
        if x2 <= x1 or y2 <= y1:
            return "UNKNOWN"

        crop = frame[y1:y2, x1:x2]
        hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # Red (two ranges due to hue wrap-around)
        red_mask  = cv2.inRange(hsv, HSV_RED_LO1, HSV_RED_HI1) | \
                    cv2.inRange(hsv, HSV_RED_LO2, HSV_RED_HI2)
        yel_mask  = cv2.inRange(hsv, HSV_YEL_LO,  HSV_YEL_HI)
        grn_mask  = cv2.inRange(hsv, HSV_GRN_LO,  HSV_GRN_HI)

        counts = {
            "RED":    int(cv2.countNonZero(red_mask)),
            "YELLOW": int(cv2.countNonZero(yel_mask)),
            "GREEN":  int(cv2.countNonZero(grn_mask)),
        }

        best      = max(counts, key=counts.get)
        # Scale threshold roughly based on resolution
        threshold = max(5, int(15 * self.scale))
        return best if counts[best] >= threshold else "UNKNOWN"

    # ─────────────────────────────────────────────────────────────────────────
    # Vehicle counting (centroid crossing logic)
    # ─────────────────────────────────────────────────────────────────────────

    def _check_crossing(
        self,
        track_id:   int,
        cy:         int,
        class_name: str,
    ) -> bool:
        """
        Return True (and update state) if this vehicle was just detected
        for the first time (immediate counting).
        """
        if track_id in self.tracked_ids:
            return False   # already counted

        # Immediate count upon first detection (no line crossing needed)
        self.tracked_ids.add(track_id)
        self.total_count += 1
        self.class_counts[class_name] += 1
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # Drawing helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _draw_detection_line(self, frame: np.ndarray) -> None:
        colour = (60, 60, 220)  # default blue-red

        thick = max(2, int(2 * self.scale))
        font_thick = max(1, int(1 * self.scale))
        cv2.line(frame, self.line_pt1, self.line_pt2, colour, thick, cv2.LINE_AA)
        cv2.putText(
            frame, "DETECTION LINE (Ignore Above)",
            (10, self.line_y - int(8 * self.scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * self.scale, colour, font_thick, cv2.LINE_AA,
        )

    def _draw_roi_overlay(self, frame: np.ndarray) -> None:
        if self.roi_polygon is None:
            return
        pts = np.array(self.roi_polygon, dtype=np.int32)
        overlay = frame.copy()
        cv2.polylines(overlay, [pts], True, (0, 255, 200), max(2, int(2 * self.scale)), cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    def _draw_dynamic_tl_box(self, frame: np.ndarray, box: tuple, state: str) -> None:
        x1, y1, x2, y2 = box
        colour = {
            "RED":    CLR_RED,
            "YELLOW": CLR_YELLOW,
            "GREEN":  CLR_GREEN,
        }.get(state, (150, 150, 150))
        thick = max(2, int(2 * self.scale))
        font_thick = max(1, int(1 * self.scale))
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thick, cv2.LINE_AA)
        cv2.putText(
            frame, f"TL: {state}",
            (x1, y1 - int(6 * self.scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42 * self.scale, colour, font_thick, cv2.LINE_AA,
        )

    def _draw_vehicle(
        self,
        frame:      np.ndarray,
        box:        tuple,
        track_id:   int,
        class_name: str,
        conf:       float,
    ) -> None:
        x1, y1, x2, y2 = box
        label  = f"#{track_id} {class_name} {conf:.0%}"
        colour = (0, 200, 255)   # cyan bounding box

        thick = max(2, int(2 * self.scale))
        font_thick = max(1, int(1 * self.scale))
        font_scale = 0.48 * self.scale

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thick, cv2.LINE_AA)

        # Label background pill
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        cv2.rectangle(frame, (x1, y1 - th - int(8*self.scale)), (x1 + tw + int(6*self.scale), y1), colour, -1)
        cv2.putText(
            frame, label,
            (x1 + int(3*self.scale), y1 - int(4*self.scale)),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (10, 10, 10), font_thick, cv2.LINE_AA,
        )

        # Centre dot
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), max(2, int(4 * self.scale)), (255, 255, 0), -1, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray, fps_display: float) -> None:
        """Render the translucent heads-up display panel."""
        panel_w = int(260 * self.scale)
        panel_h = int(180 * self.scale)
        pad = int(14 * self.scale)
        font_thick = max(1, int(1 * self.scale))

        # Translucent background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (pad, pad),
            (pad + panel_w, pad + panel_h),
            (15, 15, 15),
            -1,
        )
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        # Border accent
        cv2.rectangle(
            frame,
            (pad, pad),
            (pad + panel_w, pad + panel_h),
            HUD_ACCENT, font_thick, cv2.LINE_AA,
        )

        # ── Signal state ──────────────────────────────────────────────────
        sig_colour = {
            "RED":    CLR_RED,
            "YELLOW": CLR_YELLOW,
            "GREEN":  CLR_GREEN,
        }.get(self.signal_state, (160, 160, 160))
        
        display_text = f"SIGNAL: {self.signal_state}" if self.signal_state != "No signal detected" else "SIGNAL: No signal detected"

        cv2.putText(
            frame, display_text,
            (pad + int(10*self.scale), pad + int(28*self.scale)),
            cv2.FONT_HERSHEY_DUPLEX, 0.60 * self.scale, sig_colour, font_thick, cv2.LINE_AA,
        )

        # Divider
        cv2.line(
            frame,
            (pad + int(8*self.scale),  pad + int(38*self.scale)),
            (pad + panel_w - int(8*self.scale), pad + int(38*self.scale)),
            HUD_ACCENT, font_thick,
        )

        # ── Vehicle counts ────────────────────────────────────────────────
        cv2.putText(
            frame, f"TOTAL  : {self.total_count}",
            (pad + int(10*self.scale), pad + int(60*self.scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55 * self.scale, CLR_WHITE, font_thick, cv2.LINE_AA,
        )

        row = pad + int(85*self.scale)
        for cls_name in ["Car", "Truck", "Bus", "Motorcycle"]:
            count = self.class_counts.get(cls_name, 0)
            cv2.putText(
                frame, f"  {cls_name:<12}: {count}",
                (pad + int(10*self.scale), row),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45 * self.scale, (200, 200, 200), font_thick, cv2.LINE_AA,
            )
            row += int(20*self.scale)

        # ── FPS ───────────────────────────────────────────────────────────
        cv2.putText(
            frame, f"FPS: {fps_display:.1f}",
            (pad + int(10*self.scale), pad + panel_h - int(10*self.scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * self.scale, HUD_ACCENT, font_thick, cv2.LINE_AA,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Main processing loop
    # ─────────────────────────────────────────────────────────────────────────

    def process_next_frame(self) -> tuple[bool, np.ndarray | None]:
        """Process a single frame from the video source."""
        tick = cv2.getTickCount
        t0 = tick()
        
        ret, frame = self.cap.read()
        if not ret:
            return False, None

        # ── YOLO tracking (Full frame so it sees traffic lights) ──────
        results = self.model.track(
            frame,
            persist=True,
            conf=self.conf,
            iou=self.iou,
            classes=list(VEHICLE_CLASSES.keys()) + [9], # 9 is Traffic Light
            verbose=False,
        )

        tl_boxes = []
        best_signal = "UNKNOWN"

        # ── Parse detections ──────────────────────────────────────────
        if results and results[0].boxes is not None:
            boxes_data = results[0].boxes
            for i in range(len(boxes_data)):
                box_xyxy  = boxes_data.xyxy[i].cpu().numpy().astype(int)
                cls_id    = int(boxes_data.cls[i].item())
                conf_val  = float(boxes_data.conf[i].item())
                track_id  = int(boxes_data.id[i].item()) \
                            if boxes_data.id is not None else -1

                x1, y1, x2, y2 = box_xyxy

                # Traffic Light Detection
                if cls_id == 9:
                    if conf_val >= getattr(self, 'tl_conf', 0.25):
                        tl_boxes.append((x1, y1, x2, y2))
                    continue

                # Vehicle Detection - Apply ROI filter manually here
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # Ignore vehicles above the detection line
                if cy < self.line_y:
                    continue
                    
                if self._roi_mask is not None and cy < self.frame_h and cx < self.frame_w:
                    if self._roi_mask[cy, cx] == 0:
                        continue

                cls_name = VEHICLE_CLASSES.get(cls_id, "Vehicle")

                # Counting logic
                if track_id >= 0:
                    self._check_crossing(track_id, cy, cls_name)

                # Draw vehicle
                self._draw_vehicle(
                    frame,
                    (x1, y1, x2, y2),
                    track_id,
                    cls_name,
                    conf_val,
                )

        # ── Traffic-light logic ───────────────────────────────────────
        best_tl_area = 0
        for box in tl_boxes:
            state = self.detect_signal(frame, box)
            self._draw_dynamic_tl_box(frame, box, state)
            
            # Prefer non-unknown signals and larger boxes
            area = (box[2]-box[0])*(box[3]-box[1])
            if state != "UNKNOWN" and area > best_tl_area:
                best_tl_area = area
                best_signal = state

        if len(tl_boxes) == 0:
            self.signal_state = "No signal detected"
        elif best_signal != "UNKNOWN":
            self.signal_state = best_signal
        # If len(tl_boxes) > 0 but best_signal == UNKNOWN, keep previous valid state

        # ── Visual overlays ───────────────────────────────────────────
        self._draw_roi_overlay(frame)
        self._draw_detection_line(frame)

        # ── FPS calculation ───────────────────────────────────────────
        elapsed_s  = (tick() - t0) / cv2.getTickFrequency()
        fps_display = 1.0 / max(elapsed_s, 1e-6)

        self._draw_hud(frame, fps_display)
        return True, frame

    def run(self) -> None:
        """Start the main processing loop. Press 'q' or ESC to quit."""
        print("[INFO] Starting Smart Traffic Analyzer — press Q or ESC to quit.")
        
        while True:
            ret, frame = self.process_next_frame()
            if not ret or frame is None:
                print("[INFO] Stream ended or frame read failed.")
                break

            # ── Show frame ────────────────────────────────────────────────
            cv2.imshow("Smart Traffic Management System", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):   # Q or ESC
                break

        self.release()

    def release(self) -> None:
        """Release all resources."""
        self.cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Resources released.")
