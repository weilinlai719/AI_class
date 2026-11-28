import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from ultralytics import YOLO

# ---------- 路徑設定 ----------
# 這個檔案放在 AI_class/fruits/ 底下，結構如下：
#   AI_class/
#   ├── runs/fruits/trainX/weights/best.pt   ← 訓練後的模型
#   └── fruits/
#       ├── predict_distinct.py              ← 這個檔案
#       └── distinct/                        ← 要辨識的圖片
FRUITS_DIR = Path(__file__).resolve().parent
AI_CLASS_DIR = FRUITS_DIR.parent
DISTINCT_DIR = FRUITS_DIR / "distinct"

# 依序尋找 best.pt 的資料夾（找到第一個有模型的就用）
RUNS_CANDIDATES = [
    AI_CLASS_DIR / "runs" / "fruits",
    FRUITS_DIR / "runs",
]

# 想指定特定模型時，填路徑（例如 r"C:\js\AI_class\runs\fruits\train2\weights\best.pt"）
MANUAL_MODEL_PATH = None

IMG_EXTS = (".jpg", ".jpeg", ".png")
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def find_latest_best():
    """在 runs 資料夾裡找最新一次訓練的 best.pt"""
    for base in RUNS_CANDIDATES:
        if not base.exists():
            continue
        # 搜尋底下所有 weights/best.pt，依修改時間挑最新的
        found = sorted(base.rglob("weights/best.pt"), key=os.path.getmtime)
        if found:
            return found[-1]
    return None


def main():
    model_path = Path(MANUAL_MODEL_PATH) if MANUAL_MODEL_PATH else find_latest_best()
    if not model_path or not model_path.exists():
        searched = "\n  ".join(str(p) for p in RUNS_CANDIDATES)
        raise FileNotFoundError(
            f"找不到 best.pt，已搜尋：\n  {searched}\n"
            "請先訓練，或在 MANUAL_MODEL_PATH 填入模型路徑。"
        )

    if not DISTINCT_DIR.exists():
        raise FileNotFoundError(f"找不到資料夾：{DISTINCT_DIR}")

    image_paths = sorted(
        str(p) for p in DISTINCT_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS
    )
    if not image_paths:
        print(f"{DISTINCT_DIR} 裡找不到任何 jpg/jpeg/png 圖片")
        return

    model = YOLO(str(model_path))
    print(f"載入模型：{model_path}")
    print(f"使用裝置：{torch.cuda.get_device_name(0) if DEVICE == 0 else 'CPU'}")

    num_images = len(image_paths)
    print(f"共找到 {num_images} 張圖片")
    results = list(model.predict(source=image_paths, stream=True, verbose=False, device=DEVICE))

    # 1. 文字輸出
    for path, r in zip(image_paths, results):
        probs = r.probs
        print("\n" + "=" * 40)
        print(f"檔案：{Path(path).name}")
        print("=" * 40)
        print(f"{'Rank':<6} {'Class':<20} {'Conf':>8}")
        for rank, (idx, conf) in enumerate(zip(probs.top5, probs.top5conf.tolist()), 1):
            print(f"#{rank:<5} {r.names[idx]:<20} {conf:>7.2%}")

    # 2. 圖片 Grid 網格輸出
    ncols = 3
    nrows = (num_images + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False)
    axes = axes.flatten()

    for i, (path, r) in enumerate(zip(image_paths, results)):
        probs = r.probs
        ax = axes[i]
        ax.imshow(Image.open(path).convert("RGB"))
        ax.axis("off")
        ax.set_title(f"{r.names[probs.top1]} ({probs.top1conf.item():.2%})",
                     fontsize=11, fontweight="bold")

    for j in range(num_images, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
