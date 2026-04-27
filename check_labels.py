import os
from collections import Counter

dataset_path = r"mma-fighter-pose-estimation-dataset/mma-fighter-pose-estimation-dataset/train/labels"

if not os.path.exists(dataset_path):
    print(f"Error: Path {dataset_path} does not exist.")
    exit(1)

files = sorted([f for f in os.listdir(dataset_path) if f.endswith(".txt")])

print("--- First 10 filenames ---")
for f in files[:10]:
    print(f)

print("\n--- First 10 files: first non-empty line and parsed class ID ---")
for f in files[:10]:
    file_path = os.path.join(dataset_path, f)
    with open(file_path, "r") as info:
        for line in info:
            line = line.strip()
            if line:
                class_id = line.split()[0]
                print(f"{f}: Line='{line}', ClassID={class_id}")
                break

print("\n--- Unique class IDs in first 500 files ---")
class_counts = Counter()
for f in files[:500]:
    file_path = os.path.join(dataset_path, f)
    with open(file_path, "r") as info:
        for line in info:
            line = line.strip()
            if line:
                class_id = line.split()[0]
                class_counts[class_id] += 1

for cid, count in sorted(class_counts.items()):
    print(f"Class ID {cid}: {count} occurrences")
