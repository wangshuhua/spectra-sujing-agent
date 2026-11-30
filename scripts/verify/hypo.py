import sys, copy, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, "/loftr_src")
from loftr.loftr import LoFTR
from loftr.utils.cvpr_ds_config import default_cfg

dev = "cuda"

def load_gray(p, long_side=640):
    a = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    h, w = a.shape
    s = long_side / max(h, w)
    return cv2.resize(a, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

a = load_gray("/root/assets/phototourism_sample_images/london_bridge_49190386_5209386933.jpg")
b = load_gray("/root/assets/phototourism_sample_images/london_bridge_19481797_2295892421.jpg")
H = max(a.shape[0], b.shape[0]); W = max(a.shape[1], b.shape[1])
Hp, Wp = (H + 7) // 8 * 8, (W + 7) // 8 * 8
pa = np.zeros((Hp, Wp), np.uint8); pa[:a.shape[0], :a.shape[1]] = a
pb = np.zeros((Hp, Wp), np.uint8); pb[:b.shape[0], :b.shape[1]] = b
t0 = torch.from_numpy(np.ascontiguousarray(pa)).float()[None, None].to(dev)
t1 = torch.from_numpy(np.ascontiguousarray(pb)).float()[None, None].to(dev)

def run(tag, ckpt, temp_bug_fix=None, tf32=True, lowmat=False, scale=1.0):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = lowmat
    cfg = copy.deepcopy(default_cfg)
    if temp_bug_fix is not None:
        cfg["coarse"] = dict(cfg["coarse"]); cfg["coarse"]["temp_bug_fix"] = temp_bug_fix
    m = LoFTR(cfg)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    miss, unexp = m.load_state_dict(sd, strict=False)
    m.eval().to(dev)
    d = {"image0": t0, "image1": t1}
    with torch.no_grad():
        out = m(d)
    print("%-40s missing=%d unexpected=%d coarse=%-5d fine=%-5d  scale=%s" % (
        tag, len(miss), len(unexp), len(d["mkpts0_c"]), len(d["mkpts0_f"]), scale))
    return d

print("=== H1: precision flags (outdoor ckpt) ===")
run("outdoor tf32=on fp16red=on", "/wt/loftr_outdoor.ckpt", tf32=True, lowmat=True)
run("outdoor tf32=OFF fp16red=OFF", "/wt/loftr_outdoor.ckpt", tf32=False, lowmat=False)
print("=== H2: pos-enc variant (outdoor ckpt) ===")
run("outdoor temp_bug_fix=True", "/wt/loftr_outdoor.ckpt", temp_bug_fix=True)
run("outdoor temp_bug_fix=False", "/wt/loftr_outdoor.ckpt", temp_bug_fix=False)
print("=== H3: indoor ckpt (ds_new, trained w/ new code) ===")
run("indoor default-cfg", "/wt/loftr_indoor.ckpt")
run("indoor temp_bug_fix=True", "/wt/loftr_indoor.ckpt", temp_bug_fix=True)
