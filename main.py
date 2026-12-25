"""
main(): full training and full inference of MoRSE on DjadoFlood-30m (real data only).

  1. choice of the number J of basis curves on the validation fold;
  2. training of the ensemble (one member per seed, automatic resume from checkpoints);
  3. boosted expert and choice of the blend weight w on the validation fold;
  4. inference: curves and bands of every reach, depth scores on the held-out zone B, return-period atlases with their bands,
     dominant source of uncertainty, built-up exposure, figures, CSV tables and GeoTIFF maps (OUT_DIR/inference).
"""
import json
import os

import torch

from Config import Config
from Datasets import StageDataset
from Inferencer import Inferencer
from Trainer import Trainer, build_blend, cfg, select_rank


def main():
    c = Config; os.makedirs(c.OUT_DIR, exist_ok=True); torch.set_num_threads(c.NUM_THREADS)
    sel_dir = os.path.join(c.OUT_DIR, "selection"); os.makedirs(sel_dir, exist_ok=True)
    print(f"device {c.DEVICE}", flush=True)
    data = StageDataset(c)
    print("== number of basis curves (validation fold)", flush=True)
    sel_name, sel_kw = select_rank(c, data, sel_dir)
    cm = cfg(c, **sel_kw); data.c = cm
    print(f"== ensemble ({sel_name}, {len(c.SEEDS)} members)", flush=True)
    trainers = [Trainer(cm, data, "main", s) for s in c.SEEDS]
    members = [t.fit() for t in trainers]
    print("== boosted expert and blend weight (validation fold)", flush=True)
    blend = build_blend(cm, data, members, sel_dir)
    print(f"  blend weight w = {blend.w}", flush=True)
    json.dump(dict(reaches={k: int(len(v)) for k, v in data.reaches.items()}, pixels={k: int(len(v)) for k, v in data.dom.items()},
                   grid=f"{data.K_in} in-range levels {data.levels[0]:.3f}-{data.levels[data.K_in - 1]:.3f} mm/d, {data.K - data.K_in} extrapolation "
                        f"levels to {data.levels[-1]:.3f} mm/d", selected=sel_name, selected_overrides=sel_kw, blend_weight=blend.w),
              open(os.path.join(c.OUT_DIR, "run_meta.json"), "w"), indent=1)
    print("== inference", flush=True)
    Inferencer(cm, data, [blend], trainers).run()
    print("done", flush=True)


if __name__ == "__main__":
    main()
