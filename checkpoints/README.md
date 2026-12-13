# checkpoints/

Trained model weights go here. They are not stored in git.

- `python src/main.py train` writes `checkpoints/wakeword_cnn.pt`.
- `python demo/demo.py` downloads the pretrained model here automatically if it is missing
  (from `PRETRAINED_URL` in `src/config.py`). The download link is also in the main README.
