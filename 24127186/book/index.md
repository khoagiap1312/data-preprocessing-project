# Đồ án Tiền xử lý Dữ liệu

**Môn học:** Tiền xử lý dữ liệu — Bộ môn Khoa học Máy tính  
**Mã số sinh viên:** `24127186`

---

## Giới thiệu và mục tiêu

Tiền xử lý dữ liệu không dừng ở các thao tác làm sạch mang tính cảm tính mà là một chuỗi quyết định kỹ thuật cần được kiểm chứng bằng thống kê và đối chứng thực nghiệm. Một phép biến đổi hợp lý trên bài toán này hoàn toàn có thể làm suy giảm chất lượng dữ liệu ở bài toán khác: xóa ngoại lai theo ngưỡng IQR có thể loại bỏ phần lớn giao dịch gian lận thật trong dữ liệu tài chính, còn xóa toàn bộ stop words một cách máy móc lại làm đảo chiều ngữ nghĩa của các cụm phủ định trong phân tích cảm xúc.

Cuốn sách này trình bày đầy đủ quy trình khám phá thống kê (EDA), thiết kế pipeline tiền xử lý có kiểm soát và đánh giá định lượng tác động trên hai dạng dữ liệu có cấu trúc đối lập nhau:

- **Phần (a) — Dữ liệu dạng bảng:** bài toán phát hiện gian lận giao dịch thẻ tín dụng với đặc trưng mất cân bằng lớp cực cao, đa cộng tuyến không gian và khuyết dữ liệu.
- **Phần (b) — Dữ liệu văn bản:** bài toán phân loại cảm xúc đánh giá phim với đặc trưng nhiễu HTML từ web, phân phối từ vựng đuôi dài theo định luật Zipf và không gian đặc trưng siêu thưa.

Mọi kỹ thuật trong cuốn sách đều được cài đặt theo trình tự thống nhất: trình bày cơ sở lý thuyết và công thức toán học, thực thi mã nguồn tái lập với hạt giống cố định, sau đó đối chiếu kết quả định lượng để biện luận phương án phù hợp nhất.

---

## Tổng quan hai tập dữ liệu

Cả hai tập dữ liệu đều được khai thác công khai từ Kaggle và nạp tự động thông qua module `src/data_loader.py` (sử dụng `kagglehub`), không lưu trực tiếp dữ liệu thô trong repository:

| Hạng mục | Phần (a) — Dữ liệu bảng | Phần (b) — Dữ liệu văn bản |
|---|---|---|
| **Tên tập dữ liệu** | Credit Card Transactions Fraud Detection | IMDB Dataset of 50K Movie Reviews |
| **Nguồn Kaggle** | [`kartik2112/fraud-detection`](https://www.kaggle.com/datasets/kartik2112/fraud-detection) | [`lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) |
| **Quy mô sử dụng** | 30.000 mẫu phân tầng, 22 thuộc tính đầu vào | 50.000 bài đánh giá (49.582 bài sau khử trùng) |
| **Phân bố nhãn** | Mất cân bằng cực cao: 115 ca gian lận (0,38%, tỉ lệ 1:259,9) | Cân bằng 50/50 giữa `positive` và `negative` |
| **Đặc thù cần xử lý** | Khuyết ~6% trên `city_pop` (MCAR, $p = 0{,}7722$), đa cộng tuyến tọa độ ($\text{VIF} > 550$), biến phân loại high-cardinality | 418 bản sao trùng lặp, 58,40% bài chứa thẻ `<br />`, quy luật Zipf ($R^2 = 0{,}9957$ trên vùng lõi), phụ thuộc ngữ cảnh phủ định |

---

## Cấu trúc cuốn sách

Nội dung đồ án được tổ chức thành 4 chương thực nghiệm dưới dạng Jupyter Notebook chạy độc lập từ đầu đến cuối, nối tiếp bằng chương báo cáo phân tích tổng hợp:

1. **Chương 1 — Khám phá dữ liệu bảng ([`01_EDA_tabular.ipynb`](01_EDA_tabular.ipynb)):** Kiểm tra chất lượng dữ liệu, phân tích nghịch lý độ chính xác (Accuracy Paradox) trên dữ liệu mất cân bằng, kiểm định chuẩn D'Agostino-Pearson, đo đa cộng tuyến bằng tương quan Pearson/Spearman và VIF, trực quan hóa khuyết dữ liệu với `missingno`, kiểm định cơ chế khuyết bằng Little's MCAR test, cùng phân tích hành vi gian lận theo giá trị giao dịch và khung giờ.
2. **Chương 2 — Tiền xử lý dữ liệu bảng ([`02_preprocessing_tabular.ipynb`](02_preprocessing_tabular.ipynb)):** Trích xuất đặc trưng không gian-thời gian (khoảng cách Haversine, giờ giao dịch, tuổi chủ thẻ), đối chứng 5 chiến lược điền khuyết qua kịch bản tạo khuyết 10% MCAR, so sánh 4 họ phát hiện ngoại lai (IQR, Z-score, Isolation Forest, LOF, DBSCAN) kèm độ chồng chéo Jaccard và kiểm định KS, đánh giá 5 phép chuẩn hóa bằng Levene's test và violin plot, cài đặt 5 phương pháp mã hóa phân loại kèm đo VIF, lọc và giảm chiều đặc trưng theo 3 tầng với 5-fold CV F1-score, cùng phần `[Nâng cao]` xử lý mất cân bằng lớp bằng SMOTE, ADASYN và Random Under-sampling.
3. **Chương 3 — Khám phá dữ liệu văn bản ([`03_EDA_text.ipynb`](03_EDA_text.ipynb)):** Khảo sát cấu trúc kho ngữ liệu và mức độ nhiễu web thô, kiểm định Mann-Whitney U cho sự khác biệt độ dài giữa hai lớp, lập bảng Top-50 từ phổ biến và trực quan hóa Word Cloud (cài đặt thuần bằng `matplotlib` + `numpy`), đánh giá độ phong phú từ vựng qua Type-Token Ratio (TTR), và kiểm chứng định luật Zipf trên biểu đồ log-log.
4. **Chương 4 — Tiền xử lý và biểu diễn văn bản ([`04_preprocessing_text.ipynb`](04_preprocessing_text.ipynb)):** Khử trùng trước khi chia tập và đo biến động từ vựng qua 4 bước chuẩn hóa có bảo toàn điểm chấm phim (`rating_X_of_10`), so sánh 4 chiến lược tokenization (Word, Sentence, Character, Subword BPE) qua tỉ lệ OOV trên tập Test, khảo sát tác động của loại bỏ stop words bằng Mutual Information và Multinomial Naive Bayes, so sánh Porter Stemmer, Snowball Stemmer và WordNet Lemmatizer qua collision rate và Logistic Regression 5-fold CV, đối chiếu 5 không gian vector hóa (BoW, TF-IDF $n \in \{1, 2, 3\}$ và Word2Vec Skip-gram tự huấn luyện bằng PyTorch), cùng phần `[Nâng cao]` so sánh `all-MiniLM-L6-v2` với TF-IDF trên phân cụm K-Means và phân loại Linear SVM.
5. **Báo cáo tổng hợp — Phân tích so sánh và thảo luận ([`report.md`](report.md)):** Tổng hợp bằng chứng định lượng xuyên suốt bốn chương, đối chiếu ưu nhược điểm giữa các nhóm kỹ thuật, chỉ ra các bẫy thực hành thường gặp và đúc kết khuyến nghị thiết kế pipeline tiền xử lý cho hai miền dữ liệu.

---

## Nguyên tắc phương pháp luận và tính tái lập

Bốn nguyên tắc kỹ thuật được duy trì nhất quán trong toàn bộ mã nguồn:

- **Ngăn chặn rò rỉ dữ liệu (Zero Data Leakage):** Mọi khâu có ước lượng tham số từ dữ liệu — bao gồm điền khuyết, chuẩn hóa, mã hóa mục tiêu (`TargetEncoder`), tái cân bằng lớp (SMOTE/ADASYN/RUS), xây dựng từ điển tokenization/BPE, tính trọng số TF-IDF và huấn luyện Word2Vec — đều chỉ được khớp (`fit`) trên tập huấn luyện sau khi tách tập phân tầng 80/20.
- **Đối chứng định lượng và kiểm định thống kê:** Mỗi lựa chọn pipeline đều gắn với chỉ số đo cụ thể được lưu trong biến Python tường minh (RMSE, Jaccard, KS test, Levene's test, VIF, OOV rate, Mutual Information, Collision rate, Sparsity, Silhouette, 5-fold CV F1-Macro) thay vì đánh giá định tính thuần túy.
- **Tuân thủ danh mục thư viện chuẩn:** Toàn bộ cài đặt chỉ sử dụng các thư viện trong phạm vi cho phép của đồ án (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `statsmodels`, `missingno`, `imbalanced-learn`, `nltk`, `tokenizers`, `torch`, `sentence-transformers`, `kagglehub`).
- **Tái lập hoàn toàn:** Hạt giống ngẫu nhiên cố định (`random_state = 42`), dữ liệu đã tiền xử lý được xuất tự động vào `data/processed/`, và toàn bộ notebook thực thi sạch từ đầu đến cuối không phát sinh lỗi runtime.
