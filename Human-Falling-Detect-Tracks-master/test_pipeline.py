import os
import sys
import numpy as np
import torch

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 1. Test TinyYOLOv3_onecls
print("\n[1/4] Testing TinyYOLOv3_onecls...")
from DetectorLoader import TinyYOLOv3_onecls
detect_model = TinyYOLOv3_onecls(416, device=device)
dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
detected = detect_model.detect(dummy_image, need_resize=True)
print("TinyYOLOv3 initialized and ran dummy detect successfully. Result:", detected)

# 2. Test SPPE_FastPose
print("\n[2/4] Testing SPPE_FastPose (resnet50)...")
from PoseEstimateLoader import SPPE_FastPose
pose_model = SPPE_FastPose('resnet50', 256, 192, device=device)
dummy_bboxs = torch.tensor([[50, 50, 200, 300]], dtype=torch.float32)
dummy_scores = torch.tensor([0.95], dtype=torch.float32)
poses = pose_model.predict(dummy_image, dummy_bboxs, dummy_scores)
print(f"SPPE_FastPose ran successfully. Number of poses detected: {len(poses)}")
if len(poses) > 0:
    print(f"Keypoints shape: {poses[0]['keypoints'].shape}")

# 3. Test Tracker
print("\n[3/4] Testing Tracker...")
from Track.Tracker import Detection, Tracker
def kpt2bbox(kpt, ex=20):
    return np.array((kpt[:, 0].min() - ex, kpt[:, 1].min() - ex,
                     kpt[:, 0].max() + ex, kpt[:, 1].max() + ex))

tracker = Tracker(max_age=30, n_init=3)
if len(poses) > 0:
    ps = poses[0]
    detections = [Detection(kpt2bbox(ps['keypoints'].numpy()),
                            np.concatenate((ps['keypoints'].numpy(), ps['kp_score'].numpy()), axis=1),
                            ps['kp_score'].mean().numpy())]
else:
    dummy_kpts = np.zeros((13, 2), dtype=np.float32)
    dummy_scrs = np.ones((13, 1), dtype=np.float32)
    detections = [Detection(np.array([50, 50, 200, 300]), np.concatenate((dummy_kpts, dummy_scrs), axis=1), 0.95)]

tracker.predict()
tracker.update(detections)
print(f"Tracker updated successfully. Active tracks: {len(tracker.tracks)}")

# 4. Test TSSTG
print("\n[4/4] Testing TSSTG Action Recognition...")
from ActionsEstLoader import TSSTG
action_model = TSSTG(device=device)
dummy_seq = np.random.rand(30, 13, 3).astype(np.float32) * 100 + 10
action_preds = action_model.predict(dummy_seq, (480, 640))
print(f"TSSTG prediction successful! Prediction shape: {action_preds.shape}")
for name, score in zip(action_model.class_names, action_preds[0]):
    print(f"  {name}: {score:.4f}")

print("\n>>> ALL PIPELINE COMPONENTS VERIFIED SUCCESSFULLY! <<<")
