import numpy as np
import os
import sys

sys.path.append('Punch_DL')
from feature_engineering import extract_feature_sequence
from pose_extractor import extract_pose_from_video

indices = {'elbow_angle': 0, 'wrist_face_dist': 4, 'feet_distance': 5, 'hip_rot_delta': 7}

data_dir = 'Punch_DL/data/keypoints'
train_features = []
if os.path.exists(data_dir):
    for f in os.listdir(data_dir):
        if f.endswith('.npy') and 'test' not in f:
            kpts = np.load(os.path.join(data_dir, f))
            # Reshape (N, 1, 1, 17, 3) -> (N, 17, 3)
            if kpts.ndim == 5:
                kpts = kpts.squeeze((1, 2))
            elif kpts.ndim == 4:
                kpts = kpts.squeeze(1)
            
            try:
                feats = extract_feature_sequence(kpts)
                train_features.append(feats)
            except Exception as e:
                print(f'Error processing {f}: {e}')

if train_features:
    all_train = np.concatenate(train_features, axis=0)
    print('--- Train Dataset Stats ---')
    for name, idx in indices.items():
        col = all_train[:, idx]
        p = np.percentile(col, [0, 25, 50, 75, 95, 100])
        print(f'{name}: min={p[0]:.2f}, p25={p[1]:.2f}, p50={p[2]:.2f}, p75={p[3]:.2f}, p95={p[4]:.2f}, max={p[5]:.2f}')

video_path = 'Octagon/frontend/public/test-boxing.mp4'
if os.path.exists(video_path):
    print('\n--- Inference Video Stats (test-boxing.mp4) ---')
    # pose_extractor should return (N, 17, 3)
    pose_seq = extract_pose_from_video(video_path=video_path, normalize=True)
    if pose_seq.ndim == 5:
        pose_seq = pose_seq.squeeze((1, 2))
    elif pose_seq.ndim == 4:
        pose_seq = pose_seq.squeeze(1)
        
    feat_seq = extract_feature_sequence(pose_seq)
    for name, idx in indices.items():
        mean_val = np.mean(feat_seq[:, idx])
        print(f'{name} mean: {mean_val:.2f}')
