import glob
import io
import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.inference_utils import (
    MODEL_KEYS,
    SAMPLE_DIRS,
    generate_visualizations,
    get_slider_config,
    load_calibrated_thresholds,
    load_category_models,
    run_single_inference,
    safe_load_pil_image,
)


def main():
    thresholds = load_calibrated_thresholds()
    assert set(["bottle", "tile", "screw"]).issubset(thresholds.keys()), "Missing categories in thresholds.json"

    for cat in ["bottle", "tile", "screw"]:
        models, notices = load_category_models(cat, device_str="cpu")
        assert len(notices) == 0, f"Notices on {cat}: {notices}"
        assert len(models) == 4, f"Expected 4 models on {cat}, got {list(models.keys())}"

        sample_files = sorted(glob.glob(os.path.join(SAMPLE_DIRS[cat], "*", "*.png")))
        assert len(sample_files) >= 10, f"Too few samples for {cat}: {len(sample_files)}"
        pil_img, _, _, _ = safe_load_pil_image(sample_files[0])

        for mname, model in models.items():
            mkey = MODEL_KEYS[mname]
            tau = float(thresholds[cat][mkey])
            smin, smax, sstep = get_slider_config(mkey, tau)
            assert smin < smax and sstep > 0

            res = run_single_inference(model, mkey, pil_img, device_str="cpu")
            assert np.isfinite(res["score"]), f"Non-finite score for {cat}/{mkey}"
            assert res["latency_ms"] < 1500.0, f"Latency exceeded 1500 ms for {cat}/{mkey}: {res['latency_ms']:.1f}"

            if mkey == "ocsvm":
                assert res["anomaly_map"] is None
            else:
                assert res["anomaly_map"].shape == (224, 224)
                hm, ann = generate_visualizations(pil_img, res["anomaly_map"], tau)
                assert hm.shape == (224, 224, 3) and ann.shape == (224, 224, 3)

        print(f"[PASS] Category '{cat}': all 4 models loaded, inferred (<1500 ms), and visualized cleanly.")

    # Edge cases: grayscale image, RGBA image, tiny 16x16 image, corrupt bytes
    models_b, _ = load_category_models("bottle", device_str="cpu")
    pc = models_b["PatchCore (Proposed)"]

    for mode, arr in [
        ("L", np.full((128, 128), 120, dtype=np.uint8)),
        ("RGBA", np.full((128, 128, 4), 180, dtype=np.uint8)),
        ("RGB_tiny", np.full((16, 16, 3), 200, dtype=np.uint8)),
    ]:
        buf = io.BytesIO()
        pil_in = Image.fromarray(arr)
        pil_in.save(buf, format="PNG")
        buf.seek(0)
        pil_out, _, _, warn = safe_load_pil_image(buf)
        assert pil_out.mode == "RGB"
        assert warn != ""
        res = run_single_inference(pc, "patchcore", pil_out, device_str="cpu")
        assert np.isfinite(res["score"])

    corrupt_caught = False
    try:
        safe_load_pil_image(io.BytesIO(b"not_an_image_12345"))
    except ValueError:
        corrupt_caught = True
    assert corrupt_caught, "Corrupt image bytes did not raise ValueError"
    print("[PASS] Edge cases: L/RGBA conversion, <32px warning, and corrupt bytes rejection.")


if __name__ == "__main__":
    main()
