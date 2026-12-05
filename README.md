# Đồ án Tiền xử lý Dữ liệu (Data Preprocessing Project)

## Thông tin sinh viên

- **Họ và tên:** Giáp Đăng Khoa
- **MSSV:** `24127186`
- **Học phần:** Tiền xử lý dữ liệu — Bộ môn Khoa học Máy tính
- **Repository:** https://github.com/khoagiap1312/data-preprocessing-project
- **Jupyter Book (GitHub Pages):** https://khoagiap1312.github.io/data-preprocessing-project/

---

## Tổng quan đồ án và tập dữ liệu

Đồ án trình bày quy trình phân tích thống kê khám phá (EDA), thiết kế pipeline tiền xử lý có kiểm soát chống rò rỉ dữ liệu và đánh giá định lượng trên hai loại hình dữ liệu: **dữ liệu dạng bảng** (Phần a) và **dữ liệu văn bản** (Phần b). Toàn bộ dữ liệu thô không được đưa vào repository mà được nạp tự động từ Kaggle thông qua module [`24127186/src/data_loader.py`](24127186/src/data_loader.py) sử dụng `kagglehub`.

| Phần | Dạng dữ liệu | Tập dữ liệu | Nguồn công khai (Kaggle) | Quy mô & đặc thù |
|---|---|---|---|---|
| **Phần (a)** | Dữ liệu bảng | Credit Card Transactions Fraud Detection | https://www.kaggle.com/datasets/kartik2112/fraud-detection | Mẫu phân tầng 30.000 dòng, 22 thuộc tính; mất cân bằng cực cao 0,38% gian lận (1:259,9); khuyết ~5,98% trên `city_pop` (MCAR, $p = 0{,}7722$); đa cộng tuyến tọa độ ($\text{VIF} > 550$). |
| **Phần (b)** | Dữ liệu văn bản | IMDB Dataset of 50K Movie Reviews | https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews | 50.000 bài đánh giá cân bằng 50/50 (49.582 bài sau khử 418 bản sao); 58,40% bài chứa thẻ `<br />`; tuân thủ định luật Zipf ($R^2 = 0{,}9957$ trên vùng lõi). |

---

## Cấu trúc thư mục

```text
24127186/
├── README.md                              # Tổng quan đồ án, thông tin sinh viên, hướng dẫn cài đặt & build book
├── requirements.txt                       # Danh sách thư viện Python và phiên bản tối thiểu
├── src/
│   └── data_loader.py                     # Module tải & chuẩn bị tái lập 2 tập dữ liệu từ Kaggle (kagglehub)
├── book/                                  # Mã nguồn cuốn Jupyter Book v2 (MyST)
│   ├── myst.yml                           # Cấu hình cuốn book và cây mục lục (TOC)
│   ├── index.md                           # Trang mở đầu giới thiệu đồ án và lộ trình thực nghiệm
│   ├── 01_EDA_tabular.ipynb               # Chương 1: Khám phá dữ liệu bảng (D'Agostino-Pearson, VIF, Little's MCAR)
│   ├── 02_preprocessing_tabular.ipynb     # Chương 2: Tiền xử lý dữ liệu bảng (Imputation, Outliers, Scaling, Encoding, FS, SMOTE/ADASYN/RUS)
│   ├── 03_EDA_text.ipynb                  # Chương 3: Khám phá dữ liệu văn bản (MWU, Top-50, Word Cloud thuần matplotlib, TTR, Zipf)
│   ├── 04_preprocessing_text.ipynb        # Chương 4: Tiền xử lý văn bản (Normalization, 4 Tokenizers/BPE, Stop words/MI, Stem/Lemma, Word2Vec PyTorch, MiniLM)
│   └── report.md                          # Chương báo cáo tổng hợp: phân tích so sánh và thảo luận kết quả
└── data/
    ├── .gitignore                         # Loại trừ dữ liệu thô, dữ liệu đã xử lý và cache khỏi Git
    ├── raw/                               # Dữ liệu gốc tải tự động bởi src/data_loader.py (không commit)
    └── processed/                         # Dữ liệu sạch xuất ra sau tiền xử lý (không commit)
```

---

## Hướng dẫn cài đặt môi trường

Yêu cầu **Python 3.10+** (đồ án được kiểm thử hoàn chỉnh trên Python 3.13.5).

### 1. Cài đặt các thư viện phụ thuộc

Toàn bộ mã nguồn chỉ sử dụng các thư viện trong danh mục cho phép của đồ án:

```bash
cd 24127186
pip install -r requirements.txt
```

### 2. Tải dữ liệu từ điển NLTK và dữ liệu gốc Kaggle

Module `src/data_loader.py` tự động tải hai tập dữ liệu công khai từ Kaggle qua `kagglehub` và lưu vào `24127186/data/raw/`:

```bash
python src/data_loader.py
```

Tải sẵn các gói từ điển NLTK cần dùng cho Chương 3 và Chương 4 (notebook Chương 4 cũng có bước kiểm tra và tự động tải nếu máy chưa có):

```bash
python -c "import nltk; [nltk.download(p) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']]"
```

Mô hình pretrained [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (~90 MB) sẽ tự động được tải về cache Hugging Face ở lần chạy đầu tiên của Chương 4.

---

## Hướng dẫn thực thi lại notebook và build Jupyter Book

### Chạy lại toàn bộ 4 notebook từ đầu đến cuối

```bash
python -m jupyter nbconvert --to notebook --execute --inplace book/01_EDA_tabular.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace book/02_preprocessing_tabular.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace book/03_EDA_text.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 book/04_preprocessing_text.ipynb
```

### Build cuốn Jupyter Book (Jupyter Book v2 / MyST)

Đứng tại thư mục `24127186/book`:

```bash
cd book

# Xem trực tiếp trên trình duyệt cục bộ
jupyter-book start

# Xuất trang web HTML tĩnh để triển khai lên GitHub Pages
jupyter-book build --html
```

Khi triển khai lên **GitHub Pages** tại đường dẫn dự án (`/data-preprocessing-project`), đặt biến môi trường `BASE_URL` trước khi build:

```bash
BASE_URL="/data-preprocessing-project" jupyter-book build --html
```

Sản phẩm HTML tĩnh sau khi build nằm trong `24127186/book/_build/html/`.

---

## Tài nguyên tham khảo

- Credit Card Transactions Fraud Detection Dataset (Kaggle): https://www.kaggle.com/datasets/kartik2112/fraud-detection
- IMDB Dataset of 50K Movie Reviews (Kaggle): https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- Pretrained Sentence Transformer `all-MiniLM-L6-v2` (Hugging Face): https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Jupyter Book v2 & MyST Markdown Documentation: https://jupyterbook.org/
