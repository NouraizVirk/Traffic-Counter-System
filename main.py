"""
main.py
-------
Entry point for the Smart Traffic Management System.

Edit the CONFIG section below to match your video source, road ROI polygon,
and traffic-light bounding box before running.
"""

from traffic_analyzer import TrafficAnalyzer


# ═══════════════════════════════════════════════════════════════════════════
#  C O N F I G   —  Edit these values to match your scene
# ═══════════════════════════════════════════════════════════════════════════

# Video source: 0 = default webcam, or a file path e.g. "traffic.mp4"
VIDEO_SOURCE = "traffic.mp4"

# YOLO model weights (downloaded automatically on first run if not present)
MODEL_PATH = "yolov8n.pt"

# Fraction of frame height at which the counting line sits (0.0–1.0)
# 0.55 places it just below mid-frame — adjust to sit across all lanes.
COUNTING_LINE_Y = 0.55

# Road ROI polygon — list of (x, y) pixel vertices drawn clockwise.
# Set to None to use the full frame (no masking).
# Example for a typical dashcam / overhead traffic view at 1280×720:
ROI_POLYGON = [
    (100,  720),   # bottom-left
    (400,  380),   # mid-left
    (880,  380),   # mid-right
    (1280, 720),   # bottom-right
]

# Traffic-light crop region — (x1, y1, x2, y2) in pixels.
# Set to None to use the default top-right corner estimate.
# Adjust to frame the traffic-light signal in your footage.
TL_BBOX = None   # e.g. (1050, 30, 1230, 220)

# YOLO confidence & NMS thresholds
CONF_THRESHOLD = 0.40
IOU_THRESHOLD  = 0.45

# ═══════════════════════════════════════════════════════════════════════════


def main() -> None:
    analyzer = TrafficAnalyzer(
        source          = VIDEO_SOURCE,
        model_path      = MODEL_PATH,
        counting_line_y = COUNTING_LINE_Y,
        roi_polygon     = ROI_POLYGON,
        tl_bbox         = TL_BBOX,
        conf_threshold  = CONF_THRESHOLD,
        iou_threshold   = IOU_THRESHOLD,
    )
    analyzer.run()


if __name__ == "__main__":
    main()
