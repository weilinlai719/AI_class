import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from ultralytics import YOLO

# ---------- 路徑設定 ----------
# 用 VS Code 開啟「包含 hw2 的資料夾」；若直接開在 hw2 裡面也可以
_here = Path(__file__).resolve().parent
BASE_DIR = _here / "hw2" if (_here / "hw2").is_dir() else _here

DATA_DIR = BASE_DIR / "flowers"              # 需含 train/ val/ 子資料夾
TEST_DIR = BASE_DIR / "test"                 # 要預測的圖片
RUNS_DIR = BASE_DIR / "runs" / "classify"    # 訓練結果輸出位置

# 有 GPU 就用第 0 張，否則用 CPU
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def get_latest_model_path(base=RUNS_DIR):
    """自動找最新一次訓練的 best.pt"""
    if not base.exists():
        return None
    runs = sorted(base.iterdir(), key=os.path.getmtime)
    for run in reversed(runs):
        candidate = run / "weights" / "best.pt"
        if candidate.exists():
            return candidate
    return None


def main():
    print(f"工作目錄：{BASE_DIR}")
    print(f"使用裝置：{torch.cuda.get_device_name(0) if DEVICE == 0 else 'CPU'}")

    model_path = get_latest_model_path()

    if model_path and model_path.exists():
        ans = input(f"偵測到模型：{model_path}，是否重新訓練？(y/n): ")
        retrain = ans.strip().lower() == "y"
    else:
        print("尚未訓練模型，開始訓練...")
        retrain = True

    if retrain:
        model = YOLO("yolov8n-cls.pt")
        model.train(
            data=str(DATA_DIR),
            epochs=20,
            imgsz=224,
            batch=32,
            patience=5,              # Early stopping
            device=DEVICE,
            project=str(RUNS_DIR),   # 固定輸出到 hw2/runs/classify
        )
        model_path = get_latest_model_path()

    # 載入最佳模型
    model = YOLO(str(model_path))
    print(f"載入模型：{model_path}")

    # 驗證模型整體表現
    metrics = model.val(data=str(DATA_DIR), device=DEVICE)
    print(f"Top-1 Accuracy: {metrics.top1:.2%}")
    print(f"Top-5 Accuracy: {metrics.top5:.2%}")

    # 掃描 test 資料夾中的 jpg/jpeg/png
    image_paths = sorted(
        p for p in glob.glob(str(TEST_DIR / "*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    if not image_paths:
        print(f"{TEST_DIR} 找不到任何圖片")
        return

    num_images = len(image_paths)
    print(f"共找到 {num_images} 張圖片")
    results = list(model.predict(source=image_paths, stream=True, verbose=False, device=DEVICE))

    # 1. 文字輸出
    for path, r in zip(image_paths, results):
        probs = r.probs
        print("\n" + "=" * 40)
        print(f"檔案：{path}")
        print("=" * 40)
        print(f"{'Rank':<6} {'Class':<20} {'Conf':>8}")
        for rank, (idx, conf) in enumerate(zip(probs.top5, probs.top5conf.tolist()), 1):
            print(f"#{rank:<5} {r.names[idx]:<20} {conf:>7.2%}")

    # 2. 圖片 Grid 網格輸出
    ncols = 2
    nrows = (num_images + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False)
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


if __name__ == "__main__":  # Windows 上訓練必須有這行，否則 DataLoader 會報錯
    main()
