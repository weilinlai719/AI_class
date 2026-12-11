# AI 圖像辨識———海蛞蝓
羅東高中 賴洧霖\
專案網址 https://github.com/weilinlai719/sea-slugs-classify/
## 概述
用 YOLOv8 分類模型辨識 9 種海蛞蝓，並製作「偵測裁切 → 分類」的兩段式實驗流程。
先使用 Hugging Face transformers 的 `OWLv2`模型尋找海蛞蝓，再裁切送入`YOLOv8-s`內進行訓練與辨識。
## 亮點
- 兩段式訓練，增加準確率
- 有/無 兩段式進行比較，實驗不同處理流程的輸出結果
## 結果 
![有/無裁切結果比較](images/result-compare.png)
## 心得與反思
這個專案使用了課堂上所學習到:在colab上使用 YOLOv8圖片辨識模型進行訓練、判斷圖片，我將其流程移到本地採用 Nvidia 顯卡 Cuda套件跑模型，並獲得不錯輸出，相當有成就感。\
當然，這個專案目前仍有許多不足，未來希望能建置一套完整的流程並提供給不同人使用。
## 資料來源
1. 海蛞蝓照片(羅高生態調查團隊提供)
2. [`sasha/australian_sea_slugs`](https://huggingface.co/datasets/sasha/australian_sea_slugs)（Hugging Face，只取其中與上表重疊的物種）
3. [GBIF](https://www.gbif.org/) 公開紀錄的照片，用 `fetch_gbif.py` 依學名下載
