# data/

The dataset is not stored in git. Download Google Speech Commands v2 (2.4 GB, CC BY 4.0) with:

```bash
python src/main.py download
```

It extracts to `data/speech_commands_v0.02/`. The source archive is
https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz
(paper: https://arxiv.org/abs/1804.03209). See [`docs/data.md`](../docs/data.md) for how it is cleaned and split.
