from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2
from ultralytics import YOLO
from synopsis import EventCollector, build_synopsis, write_event_report, create_dashboard, create_event_thumbnails

def source_value(value):
    return int(value) if value.isdigit() else value

def main():
    ap = argparse.ArgumentParser(description="CCTV AI video synopsis and event review")
    ap.add_argument("--source", required=True, help="Video path, stream URL, or camera index")
    ap.add_argument("--config", default="config/settings.json")
    ap.add_argument("--model", default=None)
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model or cfg.get("model", "yolo11n.pt")
    model = YOLO(model_path)
    cap = cv2.VideoCapture(source_value(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 120:
        fps = float(cfg.get("fps_fallback", 25))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    temp_path = out_dir / "_annotated_full.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(temp_path), fourcc, fps, (width, height))
    collector = EventCollector(
        fps=fps,
        min_event_seconds=float(cfg.get("min_event_seconds", 0.6)),
        merge_gap_seconds=float(cfg.get("merge_gap_seconds", 1.5)),
        classes=cfg.get("classes", [0]),
    )

    frame_idx = 0
    print(f"[INFO] Processing {args.source} at {fps:.1f} FPS using {model_path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml",
                conf=float(cfg.get("confidence", 0.35)),
                classes=cfg.get("classes", [0]), verbose=False
            )[0]
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    xyxy = tuple(int(v) for v in box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu())
                    cls_id = int(box.cls[0].cpu())
                    track_id = int(box.id[0].cpu()) if box.id is not None else None
                    detections.append({
                        "bbox": xyxy, "confidence": conf,
                        "class_id": cls_id, "track_id": track_id
                    })
            collector.update(frame_idx, detections)
            annotated = collector.annotate(frame, detections, frame_idx)
            writer.write(annotated)
            if not args.no_display:
                cv2.imshow("CCTV Video Synopsis - Analysis", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Stopped by user.")
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    events = collector.finalize()
    create_event_thumbnails(str(temp_path), events, out_dir)
    report_path = out_dir / "events.json"
    write_event_report(events, report_path, fps)
    synopsis_path = out_dir / "video_synopsis.mp4"
    build_synopsis(str(temp_path), events, str(synopsis_path), fps,
                   sample_fps=float(cfg.get("synopsis_fps", 8)),
                   playback_speed=float(cfg.get("playback_speed", 2.0)),
                   max_width=int(cfg.get("synopsis_width", 1280)))
    create_dashboard(events, out_dir, fps, synopsis_path.name)
    print(f"[DONE] Events: {len(events)}")
    print(f"[DONE] Synopsis: {synopsis_path}")
    print(f"[DONE] Review dashboard: {out_dir / 'index.html'}")

if __name__ == "__main__":
    main()
