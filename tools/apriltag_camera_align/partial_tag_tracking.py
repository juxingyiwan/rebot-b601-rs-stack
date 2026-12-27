"""Brief optical-flow continuation of previously decoded tags, with quality gates."""
import cv2
import numpy as np


class PartialTagTracking:
    def __init__(self, max_age=2.):
        self.max_age = max_age
        self.reset()

    def reset(self):
        self.gray = None
        self.items = []

    @staticmethod
    def near(a, b):
        edge = np.linalg.norm(b-np.roll(b, -1, axis=0), axis=1).mean()
        return np.linalg.norm(a.mean(axis=0)-b.mean(axis=0)) < max(10, edge*.6)

    def update(self, frame, detected, now):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        items = []
        for points in detected:
            mask = np.zeros_like(gray)
            cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 255)
            features = cv2.goodFeaturesToTrack(gray, maxCorners=60, qualityLevel=.02, minDistance=3, mask=mask, blockSize=3)
            items.append(dict(points=points.copy(), features=features, decoded_at=now, estimated=False))
        if self.gray is not None and self.gray.shape == gray.shape:
            for old in self.items:
                if now-old['decoded_at'] > self.max_age or any(self.near(old['points'], p) for p in detected):
                    continue
                features = old['features']
                if features is None or len(features) < 6:
                    continue
                moved, status, err = cv2.calcOpticalFlowPyrLK(self.gray, gray, features, None, winSize=(21,21), maxLevel=3)
                if moved is None:
                    continue
                back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, moved, None, winSize=(21,21), maxLevel=3)
                if back is None:
                    continue
                good = (status.ravel()==1)&(reverse_status.ravel()==1)&(err.ravel()<30)&(np.linalg.norm(back-features, axis=2).ravel()<1.5)
                src, dst = features[good].reshape(-1,2), moved[good].reshape(-1,2)
                if len(src) < 6:
                    continue
                area = abs(cv2.contourArea(old['points'].astype(np.float32)))
                if cv2.contourArea(cv2.convexHull(src)) < max(9, area*.08):
                    continue
                h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 1.5)
                if h is None or inliers is None or inliers.sum()<6 or inliers.mean()<.7:
                    continue
                points = cv2.perspectiveTransform(old['points'].astype(np.float32).reshape(1,4,2), h).reshape(4,2).astype(float)
                new_area = abs(cv2.contourArea(points.astype(np.float32)))
                if not np.isfinite(points).all() or not cv2.isContourConvex(points.astype(np.float32)) or not .5*area < new_area < 2*area:
                    continue
                if np.linalg.norm(points-old['points'], axis=1).max()>100 or any(self.near(points, p) for p in detected):
                    continue
                items.append(dict(points=points, features=dst[inliers.ravel()==1].reshape(-1,1,2), decoded_at=old['decoded_at'], estimated=True))
        self.gray = gray.copy()
        self.items = items
        return [item['points'] for item in items], [item['estimated'] for item in items]
