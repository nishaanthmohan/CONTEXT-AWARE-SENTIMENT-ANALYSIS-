# Dataset Folder

Large dataset CSVs (`Twitter_Data.csv` and generated `processed/train.csv`, `val.csv`, `test.csv`) are intentionally excluded in `.gitignore` so the Git repository stays fast and lightweight.

To run training or evaluation locally:
1. Place the 3-class Twitter Sentiment CSV (`clean_text`, `category` with `-1`, `0`, `1`) at `dataset/Twitter_Data.csv`.
2. Run preprocessing to generate stratified splits:
   ```bash
   python -m src.preprocess
   ```
