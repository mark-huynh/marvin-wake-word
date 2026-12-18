# checkpoints/

Trained model weights go here. They are not stored in git.

- `python src/main.py train` writes `checkpoints/wakeword_cnn.pt`.
- Download the final no-SpecAugment checkpoint from [Google Drive](https://drive.google.com/file/d/1pMHcDEzxh_IlMjaR3di1ASwNi0EtDQV-/view?usp=sharing) and save it as `wakeword_cnn_no_specaugment.pt` in this directory.
- `python demo/demo.py` uses `wakeword_cnn_no_specaugment.pt` by default. You can override it with `--checkpoint PATH`.
