# media/: sources and licences

No media ship with this package. `code/scripts/make_demo.py` renders the three shipped sample tiles
(`code/tt_hoptimus/samples/cmu1_t{0,1,2}.png`, cut from openslide-testdata CMU-1.svs, CC0-1.0) with the cosine
similarity of their CLS embeddings, and rewrites this file when it does. No render has been kept: every device number
so far uses stand-in weights, and a picture of stand-in embeddings would say nothing about H-optimus-0.

Research use only. These images are not for diagnosis.
