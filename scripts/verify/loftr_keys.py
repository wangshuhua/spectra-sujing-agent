import torch, collections
for name in ("loftr_outdoor", "loftr_indoor"):
    p = "/wt/%s.ckpt" % name
    ck = torch.load(p, map_location="cpu", weights_only=False)
    print("=====", name, "top keys:", list(ck.keys())[:10])
    sd = ck["state_dict"] if "state_dict" in ck else ck
    prefixes = collections.Counter(k.split(".")[0] for k in sd)
    print("prefix counts:", dict(prefixes))
    print("num params:", len(sd))
    sample = [k for k in list(sd.keys())[:6]]
    print("sample keys:", sample)
    if "cfg" in ck:
        print("CFG PRESENT")
    else:
        print("cfg MISSING in ckpt")
