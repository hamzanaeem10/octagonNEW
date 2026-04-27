import os
import re
from pathlib import Path
from collections import defaultdict

def _parse_frame_index(name: str) -> int:
    match = re.search(r"_mp4-(\d+)_jpg", name)
    return int(match.group(1)) if match else -1

def _parse_clip_id(name: str) -> str:
    match = re.search(r"^(.*)_mp4-\d+_jpg", name)
    if match:
        return match.group(1)
    return name.split(".rf.")[0]

dataset_root = "mma-fighter-pose-estimation-dataset/mma-fighter-pose-estimation-dataset"
splits = ["train", "valid"]

for split in splits:
    labels_dir = Path(dataset_root) / split / "labels"
    if not labels_dir.exists():
        print(f"Skipping {split}: directory {labels_dir} not found.")
        continue
    
    label_files = sorted(list(labels_dir.glob("*.txt")))
    print(f"\n--- {split.upper()} ---")
    print(f"Total label files: {len(label_files)}")
    print(f"First 20 labels: {[f.name for f in label_files[:20]]}")
    
    clips = defaultdict(list)
    for f in label_files:
        clip_id = _parse_clip_id(f.name)
        frame_idx = _parse_frame_index(f.name)
        clips[clip_id].append(frame_idx)
    
    # Sort frames for each clip (though logic says they should be handled as is)
    for clip_id in clips:
        clips[clip_id].sort()
    
    sorted_clips = sorted(clips.items(), key=lambda x: len(x[1]), reverse=True)
    print(f"Top 20 clip_id frame counts:")
    for clip_id, frames in sorted_clips[:20]:
        print(f"  {clip_id}: {len(frames)} frames")
    
    clips_ge_24 = sum(1 for frames in clips.values() if len(frames) >= 24)
    print(f"Count of clips with >= 24 frames: {clips_ge_24}")

