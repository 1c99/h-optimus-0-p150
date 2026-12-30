# Licences

| item | source | licence | in git |
|---|---|---|---|
| This repository's code | written here; parts copied from the [rad-dino-p150](https://github.com/1c99/rad-dino-p150) port (attributed per file) | Apache-2.0 | yes |
| RAD-DINO TTNN code (copied) | `rad-dino-p150` `code/tt_rad_dino/tt/{model,profiles,device,stage_check}.py`, `gates.py` | Apache-2.0 | adapted copies |
| tt-metal patterns | tt-metal v0.81.0-rc1 `models/experimental/depth_anything_v2/tt/model_def.py` | Apache-2.0 | no (pattern only) |
| H-optimus-0 weights | `bioptimus/H-optimus-0` @ `b145cc1e6c6b30d3251aa8b1f844e6974188a743`, gated | Apache-2.0, plus gate terms: not reviewed by FDA / EMA / MHRA, as-is, user responsible for regulatory compliance (quoted in `NOTICE`) | no |
| H-optimus-0 model card and upstream README | `bioptimus/H-optimus-0` on Hugging Face, `bioptimus/releases` on GitHub | Apache-2.0 | no |
| Stand-in weights | `timm/vit_giant_patch14_reg4_dinov2.lvd142m` @ `6994d74074a8f74e220de3f403dc49dd5d8ae704` (Meta DINOv2) | Apache-2.0 | no |
| timm | 1.0.15 | Apache-2.0 | no (dependency) |
| Whole-slide image | openslide-testdata `Aperio/CMU-1.svs`, sha256 `00a3d544...eb30` (equals the openslide index) | CC0-1.0 | no (`data/wsi/`) |
| Sample tiles | `code/tt_hoptimus/samples/cmu1_t{0,1,2}.png`, cut from CMU-1.svs | CC0-1.0 | yes (about 110 kB each) |
| Tile dataset | NCT-CRC-HE CRC-VAL-HE-7K (Kather, Halama, Marx 2018, Zenodo 10.5281/zenodo.1214456), HF mirror `1aurent/NCT-CRC-HE` @ `97765ecb14bf11ce7bb8779a1097d187844a67cb` | CC-BY-4.0; cite Kather et al. 2018 | no (`data/nct/`) |
| Phase 3 slide encoder | `prov-gigapath/prov-gigapath` @ `64f9e26c15019f2d4f6d9113c6822f88bb16b01b` (`slide_encoder.pth`), gated | Apache-2.0 | not downloaded |
