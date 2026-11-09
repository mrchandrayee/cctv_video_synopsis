from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import defaultdict
import json, cv2
import numpy as np

@dataclass
class Event:
    event_id: int
    start_frame: int
    end_frame: int
    track_ids: list[int]
    detections: int
    thumbnail: str = ""

    @property
    def duration_frames(self):
        return self.end_frame - self.start_frame + 1

class EventCollector:
    """Collect track activity into time intervals, then merge nearby intervals."""
    def __init__(self, fps=25, min_event_seconds=0.6, merge_gap_seconds=1.5, classes=None):
        self.fps = max(1.0, float(fps))
        self.min_frames = max(1, int(min_event_seconds * self.fps))
        self.merge_gap = max(0, int(merge_gap_seconds * self.fps))
        self.classes = set(classes or [0])
        self.track_frames = defaultdict(list)
        self.frame_counts = defaultdict(int)
        self.last_detections = []

    def update(self, frame_idx, detections):
        self.last_detections = detections
        seen = set()
        for det in detections:
            tid = det.get("track_id")
            if tid is None:
                # Stable fallback is not possible without a tracker ID; ignore for event grouping.
                continue
            seen.add(int(tid))
            self.track_frames[int(tid)].append(frame_idx)
        for tid in seen:
            self.frame_counts[frame_idx] += 1

    def annotate(self, frame, detections, frame_idx):
        out = frame.copy()
        for det in detections:
            x1,y1,x2,y2 = det["bbox"]
            tid = det.get("track_id")
            color = (50, 220, 90)
            cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
            label = f"ID {tid if tid is not None else '?'}  {det['confidence']:.2f}"
            cv2.putText(out,label,(x1,max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)
        cv2.rectangle(out,(0,0),(out.shape[1],38),(18,24,34),-1)
        cv2.putText(out,f"VIDEO SYNOPSIS | frame {frame_idx} | active detections {len(detections)}",
                    (12,25),cv2.FONT_HERSHEY_SIMPLEX,0.58,(255,255,255),1,cv2.LINE_AA)
        return out

    def finalize(self):
        raw = []
        for tid, frames in self.track_frames.items():
            frames = sorted(set(frames))
            if not frames: continue
            start = prev = frames[0]
            for f in frames[1:]:
                if f - prev > self.merge_gap + 1:
                    if prev - start + 1 >= self.min_frames:
                        raw.append((start, prev, {tid}, len(frames)))
                    start = f
                prev = f
            if prev - start + 1 >= self.min_frames:
                raw.append((start, prev, {tid}, len(frames)))
        raw.sort(key=lambda x:x[0])
        merged=[]
        for start,end,ids,count in raw:
            if merged and start <= merged[-1][1] + self.merge_gap:
                old=merged[-1]
                merged[-1]=(old[0],max(old[1],end),old[2]|ids,old[3]+count)
            else:
                merged.append((start,end,set(ids),count))
        return [Event(i+1,s,e,sorted(ids),count) for i,(s,e,ids,count) in enumerate(merged)]

def create_event_thumbnails(video_path, events, output_dir):
    cap = cv2.VideoCapture(video_path)
    thumb_dir = Path(output_dir) / "thumbnails"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    for ev in events:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, ev.start_frame - 1))
        ok, frame = cap.read()
        if ok:
            thumb = cv2.resize(frame, (320, 180))
            name = f"event_{ev.event_id:03d}.jpg"
            cv2.imwrite(str(thumb_dir / name), thumb)
            ev.thumbnail = f"thumbnails/{name}"
    cap.release()

def write_event_report(events, path, fps):
    payload=[]
    for ev in events:
        item=asdict(ev)
        item["start_seconds"]=round(ev.start_frame/fps,2)
        item["end_seconds"]=round(ev.end_frame/fps,2)
        item["duration_seconds"]=round(ev.duration_frames/fps,2)
        payload.append(item)
    Path(path).write_text(json.dumps({"fps":fps,"event_count":len(events),"events":payload},indent=2),encoding="utf-8")

def build_synopsis(input_video, events, output_video, source_fps, sample_fps=8, playback_speed=2.0, max_width=1280):
    """Create condensed playback by joining only event-bearing time windows."""
    cap=cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError("Could not reopen annotated video to build synopsis.")
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale=min(1.0,max_width/max(1,width))
    out_w=max(2,int(width*scale)//2*2); out_h=max(2,int(height*scale)//2*2)
    out_fps=max(1.0,float(sample_fps))
    writer=cv2.VideoWriter(output_video,cv2.VideoWriter_fourcc(*"mp4v"),out_fps,(out_w,out_h))
    step=max(1,int(round(source_fps/(out_fps*max(0.1,playback_speed)))))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not events:
        # No tracked event intervals: produce a short diagnostic clip from the beginning.
        intervals=[(0,min(total-1,int(source_fps*5)))]
    else:
        intervals=[(max(0,e.start_frame-1),min(total-1,e.end_frame-1)) for e in events]
    try:
        for start,end in intervals:
            cap.set(cv2.CAP_PROP_POS_FRAMES,start)
            frame_no=start
            while frame_no<=end:
                ok,frame=cap.read()
                if not ok: break
                if (frame_no-start)%step==0:
                    if (frame.shape[1],frame.shape[0])!=(out_w,out_h):
                        frame=cv2.resize(frame,(out_w,out_h))
                    writer.write(frame)
                frame_no+=1
    finally:
        cap.release(); writer.release()

def create_dashboard(events, output_dir, fps, synopsis_name):
    out=Path(output_dir)
    cards=[]
    for ev in events:
        start=ev.start_frame/fps; end=ev.end_frame/fps
        cards.append(f"""
        <article class="event">
          <div class="tag">EVENT {ev.event_id:03d}</div>
          {f'<img src="{ev.thumbnail}" alt="Event {ev.event_id}" style="width:100%;border-radius:8px;margin-top:10px">' if ev.thumbnail else ''}
          <h3>{start:0.1f}s – {end:0.1f}s</h3>
          <p>Duration: {ev.duration_frames/fps:.1f}s · Track IDs: {', '.join(map(str,ev.track_ids)) or 'N/A'}</p>
        </article>""")
    body="".join(cards) if cards else "<p>No track events met the configured minimum duration.</p>"
    html=f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>CCTV Video Synopsis</title><style>
    body{{font:16px system-ui;background:#0c1420;color:#e9f0f8;margin:0;padding:28px}}
    main{{max-width:1000px;margin:auto}}h1{{margin-bottom:4px}}p{{color:#aebdce}}
    video{{width:100%;max-height:65vh;background:#000;border-radius:12px;margin:20px 0}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}}
    .event{{background:#172536;border:1px solid #30445a;border-radius:10px;padding:16px}}
    .tag{{color:#70d8bc;font-weight:700;font-size:12px;letter-spacing:1px}}
    </style></head><body><main><h1>Watch Hours in Seconds</h1>
    <p>AI CCTV event synopsis and review</p><video controls src="{synopsis_name}"></video>
    <h2>Detected event timeline</h2><div class="grid">{body}</div></main></body></html>"""
    (out/"index.html").write_text(html,encoding="utf-8")
