import cv2, numpy as np
print("cv2", cv2.__version__)
rng = np.random.default_rng(0)
da = rng.random((50, 128)).astype(np.float32)
db = rng.random((30, 128)).astype(np.float32)
for label, f in [
    ("BFMatcher_create(norm, da)", lambda: cv2.BFMatcher_create(cv2.NORM_L2, da)),
    ("BFMatcher_create(norm, trainDescriptors=da)", lambda: cv2.BFMatcher_create(cv2.NORM_L2, trainDescriptors=da)),
    ("BFMatcher(normType=norm, trainDescriptors=da)", lambda: cv2.BFMatcher(normType=cv2.NORM_L2, trainDescriptors=da)),
]:
    try:
        bf = f()
        r = bf.knnMatch(db, k=2)
        print("OK  ", label, "res:", len(r), "d0.trainIdx range:", max(m.trainIdx for x in r for m in x) < 50,
              "max queryIdx:", max(m.queryIdx for x in r for m in x) < 30)
    except Exception as e:
        print("FAIL", label, type(e).__name__, str(e)[:90])
