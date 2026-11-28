# 水果新鮮度影像辨識（YOLOv8 影像分類）

> AI_class 期末專題 —— 使用 YOLOv8 分類模型，判斷蘋果、香蕉、橘子是**新鮮**還是**腐壞**。

作者：[Weilin Lai](https://github.com/weilinlai719)
課程：人工智慧的運用與實作 / 邱柏翰 老師 / 2026 fall
<!-- TODO：填入課程名稱 / 授課老師 / 學期 -->

---

## 目錄

- [專題簡介](#專題簡介)
- [資料集](#資料集)
- [方法](#方法)
- [專案結構](#專案結構)
- [環境建置](#環境建置)
- [使用方式](#使用方式)
- [實驗結果](#實驗結果)
- [未來改進](#未來改進)
- [致謝與參考資料](#致謝與參考資料)

---

## 專題簡介

水果在儲存與販售過程中，需要人工判斷新鮮程度，不但耗時，也容易因人而異。本專題訓練一個影像分類模型，輸入一張水果照片，輸出它屬於哪一種水果、狀態是新鮮還是腐壞。

**專題目標**

- 以 YOLOv8 分類模型（`yolov8n-cls`）訓練水果新鮮度辨識模型
- 在本機使用 NVIDIA GPU 完成訓練與驗證
- 提供只需要載入訓練好的模型，就能辨識新圖片的預測程式

<!-- TODO：補上你的動機，例如為什麼選這個題目、想解決什麼實際問題 -->

---

## 資料集

資料集由老師提供，共 **6 個類別**：

| 類別資料夾 | 說明 |
| --- | --- |
| `freshapples` | 新鮮蘋果 |
| `freshbanana` | 新鮮香蕉 |
| `freshoranges` | 新鮮橘子 |
| `rottenapples` | 腐壞蘋果 |
| `rottenbanana` | 腐壞香蕉 |
| `rottenoranges` | 腐壞橘子 |

資料夾結構（YOLO 分類格式）：

```
fruits/
├── train/類別名稱/圖片     # 訓練集
├── val/類別名稱/圖片       # 驗證集（老師提供的 valid，改名為 val）
└── distinct/               # 額外用來辨識的測試圖片
```

- 訓練集圖片數：<!-- TODO -->
- 驗證集圖片數：<!-- TODO -->
- 資料來源：<!-- TODO：填入老師提供的來源或原始資料集連結 -->

> 資料集檔案較大，不一定包含在此 repo 中。若 clone 後沒有 `fruits/train` 等資料夾，請另外取得並放到上述位置。


---

## 方法

使用 [Ultralytics](https://docs.ultralytics.com/) 的 YOLOv8 影像分類模型，以預訓練權重 `yolov8n-cls.pt` 進行微調（fine-tuning）。

| 參數 | 設定 |
| --- | --- |
| 模型 | `yolov8n-cls` |
| 影像大小（imgsz） | 224 |
| 批次大小（batch） | 32 |
| 訓練回合（epochs） | 20 |
| 提前停止（patience） | 5 |
| 訓練裝置 | NVIDIA RTX 4050 Laptop GPU |

流程：

1. 讀取 `fruits/train` 與 `fruits/val`，自動以資料夾名稱作為類別。
2. 載入預訓練權重，在水果資料集上微調。
3. 以驗證集計算 Top-1 / Top-5 準確率，並保存最佳權重 `best.pt`。
4. 用 `best.pt` 辨識 `fruits/distinct` 內的新圖片，輸出類別與信心度。

---

## 專案結構

```
AI_class/
├── README.md
├── start.md                    # 環境建置教學
├── yolo_fruits.py              # 訓練 + 驗證 + 預測
├── images/                     # 文件用圖片
├── runs/fruits/                # 訓練輸出（含 weights/best.pt）
└── fruits/
    ├── train/
    ├── val/
    ├── distinct/
    └── predict_distinct.py     # 只載入 best.pt，辨識 distinct 內的圖片
```

---

## 環境建置

完整的逐步教學請見 [start.md](start.md)，內容包含：

- 安裝 Python、VS Code、Git
- 從 GitHub clone 本專案
- 建立虛擬環境
- 確認 NVIDIA 驅動，安裝 CUDA 版 PyTorch
- 安裝 `ultralytics`、`matplotlib`、`pillow`

快速版（已安裝好 Python 與 Git）：

```bash
git clone https://github.com/weilinlai719/AI_class.git
cd AI_class
python -m venv .venv
.venv\Scripts\activate

# 先安裝 CUDA 版 PyTorch（指令請依 pytorch.org 官網為準）
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install ultralytics matplotlib pillow
```

驗證 GPU 是否可用：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 使用方式

### 1. 訓練與驗證

```bash
python yolo_fruits.py
```

- 第一次執行會自動下載 `yolov8n-cls.pt`。
- 若偵測到先前訓練過的模型，會詢問是否重新訓練（輸入 `y` 或 `n`）。
- 訓練結果與最佳權重會存放在 `runs/fruits/trainX/weights/best.pt`。

### 2. 只做辨識（不重新訓練）

把要辨識的圖片放進 `fruits/distinct/`，然後執行：

```bash
python fruits/predict_distinct.py
```

程式會自動找到最新的 `best.pt`，在終端機印出每張圖片的 Top-5 類別與信心度，並以網格圖顯示預測結果。

![distinct 圖片辨識結果](images/15-run-result.png)

---

## 實驗結果

| 指標 | 數值 |
| --- | --- |
| Top-1 Accuracy | <!-- TODO：填入 model.val() 輸出的數值 --> |
| Top-5 Accuracy | <!-- TODO --> |
| 訓練時間 | <!-- TODO --> |

**訓練曲線**（來自 `runs/fruits/trainX/results.png`）

![訓練曲線](runs/fruits/train/results.png)

**混淆矩陣**（來自 `runs/fruits/trainX/confusion_matrix_normalized.png`）

![混淆矩陣](runs/fruits/train/confusion_matrix_normalized.png)

**結果討論**

<!-- TODO：分析哪些類別容易混淆（例如新鮮與腐壞的外觀接近時）、可能的原因，以及 distinct 圖片的辨識表現 -->

---

## 未來改進

- 嘗試較大的模型（例如 `yolov8s-cls`）或更高的影像解析度，觀察準確率變化
- 加入資料增強，或蒐集更多實拍照片，降低背景與光線差異的影響
- 擴充更多水果種類，或加入「新鮮程度分級」
- 部署成網頁或手機應用，讓使用者可以即時拍照辨識

---

## 致謝與參考資料

- [Ultralytics YOLOv8](https://docs.ultralytics.com/) 文件與預訓練模型
- [PyTorch](https://pytorch.org/)
- 資料集提供：<!-- TODO：老師姓名或資料集來源 -->

<!-- TODO（選用）：授權條款，例如 MIT License -->
