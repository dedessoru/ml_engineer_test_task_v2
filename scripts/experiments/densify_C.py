"""NEGATIVE RESULT — Homography-based label propagation for clip C.

Approach: propagate 1 fps hand labels to 5 fps by computing a homography between
consecutive frames (ORB keypoints + RANSAC) and transforming bounding box corners.

Result: approximately 60% of propagated boxes were visually unconfirmed. The clip
contains a camera cut that invalidates the homography assumption — boxes drift onto
empty road sections between frames. The 5 fps labels were discarded.

Clip C is used at 1 fps for training.

The dense labels (data/dense/C/) are excluded from training by the
forbidden_clip_patterns guard in vehdet/config.py.
"""

# --- reference implementation (not run in final pipeline) ---
# import cv2, numpy as np
# from pathlib import Path
# ROOT = Path(__file__).resolve().parents[2]
#
# def propagate_labels(frame_a, frame_b, boxes_a):
#     gray_a = cv2.cvtColor(cv2.imread(str(frame_a)), cv2.COLOR_BGR2GRAY)
#     gray_b = cv2.cvtColor(cv2.imread(str(frame_b)), cv2.COLOR_BGR2GRAY)
#     orb = cv2.ORB_create(2000)
#     kp_a, desc_a = orb.detectAndCompute(gray_a, None)
#     kp_b, desc_b = orb.detectAndCompute(gray_b, None)
#     bf = cv2.BFMatcher(cv2.NORM_HAMMING)
#     matches = bf.knnMatch(desc_a, desc_b, k=2)
#     good = [m for m, n in matches if m.distance < 0.75 * n.distance]
#     if len(good) < 10:
#         return []  # camera cut or insufficient overlap
#     src = np.float32([kp_a[m.queryIdx].pt for m in good])
#     dst = np.float32([kp_b[m.trainIdx].pt for m in good])
#     H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
#     if H is None:
#         return []
#     return [transform_box(H, b) for b in boxes_a]
#
# if __name__ == "__main__":
#     print("This script is a negative-result reference. See docs/labelling.md.")
