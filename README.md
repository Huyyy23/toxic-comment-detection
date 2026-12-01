# Vietnamese Toxic Comment Detection

**Phát hiện bình luận độc hại tiếng Việt bằng Machine Learning, Deep Learning và Ensemble Learning.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Demo-F97316)

Đồ án cuối kỳ học phần **Học máy (Machine Learning)** — Khoa Công nghệ thông tin, Trường Đại học Sài Gòn (SGU). Dự án xây dựng quy trình nghiên cứu thực nghiệm từ dữ liệu thô đến ứng dụng dự đoán, tập trung vào cải tiến mô hình có đối chứng, khả năng tái lập và phân tích lỗi.

## Điểm nổi bật

| **43.400** | **94** | **82,41%** | **16/16** |
| :---: | :---: | :---: | :---: |
| Bản ghi nguồn | GPU runs chính thức nhánh TV4 V1–V3 | Macro-F1 validation OOF của cross-ensemble lịch sử | Replay inference checkpoint huấn luyện lại đạt yêu cầu |

## 1. Bài toán

Phân loại nhị phân bình luận tiếng Việt:

- **CLEAN (0):** bình luận không độc hại.
- **TOXIC (1):** bình luận độc hại theo quy ước nhãn gộp của dự án.

Hệ thống xử lý các đặc trưng tiếng Việt như teencode, lỗi chính tả, từ viết tắt, dấu câu và sự mất cân bằng nhãn. Kết quả dự đoán hỗ trợ nghiên cứu kiểm duyệt nội dung, không thay thế đánh giá của con người.

## 2. Dữ liệu

| Nguồn | Số bản ghi gốc | Quy đổi nhãn |
| --- | ---: | --- |
| [UIT-ViHSD](https://huggingface.co/datasets/ura-hcmut/UIT-ViHSD) | 33.400 | CLEAN → 0; OFFENSIVE/HATE → 1 |
| [ViCTSD](https://huggingface.co/datasets/tarudesu/ViCTSD) | 10.000 | Toxicity 0/1 |
| **Tổng** | **43.400** | Phân loại nhị phân |

Sau loại trùng và loại nhóm có nhãn mâu thuẫn, N2 gồm 40.327 mẫu. N4 bổ sung 5.675 mẫu TOXIC vào **train** (chỉ tập huấn luyện), giữ nguyên validation và test.

| Phiên bản | Train | Validation | Test | TOXIC trong train |
| --- | ---: | ---: | ---: | ---: |
| N2 — dữ liệu gốc đã xử lý | 28.231 | 6.048 | 6.048 | 15,9% |
| N4 — augmentation | 33.906 | 6.048 | 6.048 | 30,0% |

Quy trình kiểm tra bao gồm đối chiếu hash, loại 205 nhóm nhãn mâu thuẫn (466 bản ghi) và kiểm tra trùng nội dung giữa các split theo phép chuẩn hóa được mô tả trong tài liệu. Không tuyên bố đã loại bỏ mọi near-duplicate hoặc thread leakage.

Chi tiết: [Data requirements và provenance](docs/dataset-requirements.md) · [Notebook EDA N2/N4](notebooks/EXP-EDA-N2-N4.ipynb).

## 3. Kiến trúc tổng thể

```mermaid
flowchart TD
    A[UIT-ViHSD + ViCTSD] --> B[Audit, EDA, mapping nhãn]
    B --> C[N2: Train / Validation / Test]
    C --> D[N4: Augmentation train-only]
    C --> E[Huấn luyện và ablation]
    D --> E
    E --> F[Traditional ML]
    E --> G[Scratch Deep Learning]
    E --> H[Pretrained Transformers]
    F --> I[Validation và MLflow]
    G --> I
    H --> I
    I --> J[Ensemble / Calibration / Error Analysis]
    I --> K[Ba checkpoint phục vụ demo]
    K --> L[Inference Registry]
    L --> M[Gradio UI]
    L --> N[FastAPI REST API]
```

## 4. Các hướng thực nghiệm

| Nhóm | Phương pháp |
| --- | --- |
| Traditional ML | TF-IDF word/character n-gram, Logistic Regression, Linear SVM |
| Embedding | FastText học từ dữ liệu huấn luyện |
| Recurrent | LSTM, BiLSTM, BiLSTM + Attention |
| Scratch CNN / Hybrid | Word-CNN, Char-CNN, BiGRU, gated fusion, TRI-GATED-FT |
| Transfer learning | Fine-tuning PhoBERT và XLM-R |
| Ensemble | Weighted soft voting và Logistic Regression stacking |
| Calibration | Platt scaling, temperature scaling, isotonic regression trong các thí nghiệm phù hợp |

Các thí nghiệm sử dụng nhiều seed, đối chiếu cấu hình, lưu run ID, metrics và validation predictions. Nhánh TV4 ghi nhận 54 GPU runs V1, 24 V2 và 16 V3 trên RTX 4060 Laptop 8 GB.

### Kết quả nghiên cứu

Macro-F1 được chọn làm metric chính vì dữ liệu mất cân bằng; chỉ số này coi trọng cả hai lớp thay vì để lớp CLEAN chi phối kết quả. F1 TOXIC, PR-AUC, ECE và phân tích theo nguồn là các chỉ số bổ sung.

| Mô hình / phương án | Validation Macro-F1 | Giao thức |
| --- | ---: | --- |
| N6-LR-A | 0.7128 | Raw; trung bình 3 seed |
| N6-LR-D | 0.7901 | Raw; trung bình 3 seed |
| V3-TRI-GATED-FT | 0.7907 ± 0.0034 | Historical raw; 3 seed |
| V3-PHOBERT-V2 | 0.8133 ± 0.0023 | Historical raw; 3 seed |
| V3-ENS-TV4-ALL | 0.8212 | Historical validation 5-fold OOF Platt |
| **V3-ENS-CROSS-VOTING** | **0.8241** | Historical validation 5-fold OOF Platt |

Cross-ensemble lịch sử kết hợp PhoBERT, XLM-R, BiGRU, TRI và SVM calibrated. Báo cáo ghi nhận Macro-F1 historical test 0.8393, **không phải blind test**. Các checkpoint lịch sử bị thiếu được huấn luyện lại riêng; không đánh đồng chúng với weights gốc. Các giao thức raw và OOF khác nhau, vì vậy bảng trên là tổng hợp nghiên cứu, không phải benchmark độc lập đồng nhất.

Nguồn: [N6 LR](docs/TV1_N6_REPORT.md) · [V3 final report](docs/TV4_V3_FINAL_REPORT.md) · [Reproducibility report](docs/experiments/reproducibility_report.md).

## 5. Demo và REST API

Bundle triển khai sử dụng Gradio và FastAPI với ba mô hình để người dùng so sánh kết quả, độ tin cậy và latency trên cùng bình luận.

| Mô hình demo | Validation Macro-F1 | F1 TOXIC | Calibration runtime |
| --- | ---: | ---: | --- |
| N6-LR-D (seed 42) | 0.7901 | 0.6419 | Raw |
| V3-TRI-GATED-FT (retrained, seed 43) | 0.7930 | 0.6467 | Temperature scaling |
| V3-PHOBERT-V2 (retrained, seed 44) | 0.8195 | 0.6943 | Raw |

Các số liệu trên là validation của checkpoint được chọn cho demo, không phải kết quả test hay trung bình nhiều seed. Chỉ TRI bật calibration vì đáp ứng tiêu chí kích hoạt được ghi trong tài liệu triển khai.

### Chạy local

```bash
git clone https://github.com/Huyyy23/toxic-comment-detection.git
cd toxic-comment-detection/deployment/hf-gradio
python -m venv .venv
```

Kích hoạt môi trường bằng `.venv\Scripts\Activate.ps1` (Windows PowerShell) hoặc `source .venv/bin/activate` (Linux/macOS), rồi:

```bash
pip install -r requirements.txt
python app.py
```

**Điều kiện:** Python 3.12, ba file weights đúng hash theo [hướng dẫn triển khai](deployment/hf-gradio/README.md), đặt tại `deployment/hf-gradio/models/`: `n6_lr_d.joblib`, `tri_best.pt`, `phobert_best.pt`. Các weights này không có trong cây Git hiện tại; cần nhận từ nhóm qua kênh được phép. PhoBERT cần kết nối Hugging Face để tải tokenizer/config. Chỉ sử dụng checkpoint đáng tin cậy.

- Gradio UI: http://127.0.0.1:7860
- Swagger: http://127.0.0.1:7860/docs

| Method | Endpoint | Chức năng |
| --- | --- | --- |
| POST | `/predict` | Dự đoán bằng một mô hình |
| POST | `/compare` | So sánh ba mô hình |
| GET | `/health` | Kiểm tra trạng thái |
| GET | `/model-info` | Thông tin mô hình |
| GET | `/models` | Danh sách mô hình |

Ví dụ body cho `POST /predict`:

```json
{
  "text": "Cảm ơn bạn đã chia sẻ bài viết!",
  "model_id": "n6_lr_d"
}
```

Hugging Face Spaces (Gradio SDK / ZeroGPU) là hướng triển khai được chuẩn bị. Xem [deployment guide](deployment/hf-gradio/README.md) về quyền phân phối, eligibility và các bước kiểm tra hosted. Chưa xác minh URL demo công khai từ repository.

## 6. Cấu trúc repository

```text
toxic-comment-detection/
├── src/                  # Data, features, models, evaluation, tracking, inference
├── configs/              # Cấu hình các thí nghiệm
├── notebooks/            # EDA và phân tích kết quả
├── models/               # Metadata, metrics và artifacts mô hình
├── artifacts/            # Bằng chứng thực nghiệm
├── data/                 # Dữ liệu theo quy trình của dự án
├── backend/              # Backend API
├── frontend/             # Frontend React
├── deployment/hf-gradio/ # Bundle demo Gradio + FastAPI
├── tests/                # Kiểm thử
├── docs/                 # Báo cáo, đặc tả, quyết định
├── requirements.txt
├── requirements-dev.txt
└── SPEC.md
```

## 7. Tái lập thực nghiệm

Từ thư mục gốc, tạo virtual environment Python 3.12 và kích hoạt, sau đó:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Trên Windows, cài PyTorch CPU/CUDA phù hợp riêng vì requirements gốc có điều kiện loại torch trên win32. Một số kiểm thử hoặc thí nghiệm cần dataset/artifact local chưa được phân phối; chuẩn bị dữ liệu hợp lệ theo tài liệu trước khi chạy.

Ví dụ chạy lại ablation Logistic Regression N6 sau khi chuẩn bị N2/N4:

```bash
python -m src.models.lr_binary_pipeline --variant all --tune
```

Các báo cáo lưu data hashes, seeds, config theo run, metrics và provenance. Báo cáo tái lập ghi nhận 16/16 checkpoint V3 huấn luyện lại vượt qua kiểm tra inference replay trên validation, khớp nhãn với predictions đã lưu của chính run mới.

| Tài liệu | Nội dung |
| --- | --- |
| [SPEC](SPEC.md) | Đặc tả dự án |
| [N6 Logistic Regression](docs/TV1_N6_REPORT.md) | Ablation, tuning, tái lập |
| [N6 SVM](docs/TV2_N6_REPORT.md) | Thực nghiệm SVM |
| [N5 FastText](docs/N5_TOXIC_TUNING_REPORT.md) | Embedding và tuning |
| [V3 Final Report](docs/TV4_V3_FINAL_REPORT.md) | CNN, Transformers và Ensemble |
| [Error Analysis](docs/experiments/error_analysis.md) | Phân tích lỗi validation |
| [Reproducibility](docs/experiments/reproducibility_report.md) | Kiểm tra khả năng tái lập |
| [Team Context](docs/TEAM_WORK_CONTEXT.md) | Phân công và phối hợp |

## 8. Giới hạn và hướng phát triển

- Khác biệt định nghĩa toxic giữa hai nguồn dữ liệu; mô hình có thể nhầm phủ định, mỉa mai và ngữ cảnh hội thoại.
- Test có historical exposure; cần một tập đánh giá độc lập mới để xác nhận khả năng tổng quát hóa.
- Cần hoàn tất xác minh quyền phân phối dữ liệu và model weights trước khi tái phân phối; không suy ra quyền từ việc repository công khai.
- Tiếp tục đánh giá near-duplicate, thread leakage, fairness và calibration trên dữ liệu độc lập.

## Tài liệu tham khảo

- Luu et al. (2021), [A Large-scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts](https://arxiv.org/abs/2103.11528).
- [ViCTSD: Vietnamese Constructive and Toxic Speech Detection](https://arxiv.org/abs/2103.10069).
- [PhoBERT model card](https://huggingface.co/vinai/phobert-base-v2).
- [XLM-R model card](https://huggingface.co/FacebookAI/xlm-roberta-base).

---

Đồ án nhóm phục vụ nghiên cứu và học tập tại Trường Đại học Sài Gòn.
