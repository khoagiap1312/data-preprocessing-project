# Báo cáo Tổng hợp: Phân tích So sánh và Thảo luận

Chương này tổng hợp các bằng chứng thực nghiệm thu được qua bốn chương nghiên cứu trên hai dạng dữ liệu bảng (*Credit Card Transactions Fraud Detection*) và văn bản (*IMDB 50K Movie Reviews*). Mục tiêu không dừng ở việc liệt kê lại số liệu, mà tập trung đối chiếu bản chất toán học của từng nhóm kỹ thuật tiền xử lý, lý giải vì sao nhiều thao tác tưởng như mặc định lại phản tác dụng trong điều kiện thực tế, và đề xuất kiến trúc pipeline có căn cứ định lượng cho từng miền bài toán.

---

## Phần 1: Phân tích so sánh trên dữ liệu dạng bảng

### 1.1. Mối liên hệ giữa chẩn đoán EDA và thiết kế pipeline

Toàn bộ các quyết định xử lý ở Chương 2 đều xuất phát trực tiếp từ bốn phát hiện kiểm định ở Chương 1 thay vì áp dụng công thức cứng nhắc:

- **Bác bỏ giả định phân phối chuẩn:** Kiểm định D'Agostino-Pearson trên cả 7 thuộc tính số đều cho $p < 10^{-108}$ (`amt` có độ lệch skewness `19,125` và kurtosis `795,108`; `city_pop` có skewness `5,586`). Điều này loại trừ việc sử dụng trung bình làm thước đo đại diện duy nhất và giải thích vì sao các phép biến đổi tuyến tính không thể tự làm đồng nhất phương sai.
- **Đa cộng tuyến tọa độ nghiêm trọng:** Hai cặp biến địa lý `lat`–`merch_lat` ($r = 0{,}9935$, $\text{VIF} = 77{,}50$) và `long`–`merch_long` ($r = 0{,}9991$, $\text{VIF} = 553{,}77$) mang thông tin gần như trùng khớp. Thay thế cặp tọa độ điểm bán bằng khoảng cách địa lý Haversine `distance_km` kết hợp rút trích `hour`, `day_of_week`, `age` vừa triệt tiêu đa cộng tuyến vừa chuyển hóa tọa độ thô thành tín hiệu hành vi.
- **Xác lập cơ chế khuyết MCAR:** Thuộc tính `city_pop` thiếu `1.794` giá trị (`5,98%`). Kiểm định Little's MCAR trên 7 biến số cho $d^2 = 3{,}2859$ ($df = 6$, $p = 0{,}7722 \ge 0{,}05$), được củng cố bởi các kiểm định độc lập với `amt` (Welch $t$-test $p = 0{,}6568$, Mann-Whitney U $p = 0{,}6594$), `is_fraud` ($\chi^2$, $p = 0{,}8061$) và `category` ($\chi^2$, $p = 0{,}1584$). Kết quả chứng minh dữ liệu khuyết hoàn toàn ngẫu nhiên, cho phép thiết lập kịch bản tạo khuyết nhân tạo 10% MCAR để chấm điểm khách quan các thuật toán điền khuyết.
- **Mất cân bằng cực đoan và tín hiệu hành vi:** Lớp gian lận chỉ chiếm `0,38%` (`115/30.000` giao dịch, tỉ lệ `1 : 259,9`), tạo ra nghịch lý độ chính xác (mô hình dự đoán toàn bộ là hợp lệ vẫn đạt Accuracy `99,62%` nhưng Recall gian lận bằng `0%`). Hai đặc trưng phân biệt mạnh nhất là số tiền giao dịch (trung vị gian lận `$730,65` so với hợp lệ `$47,38`, gấp `15,4` lần, Mann-Whitney U $p = 2{,}54 \times 10^{-37}$) và khung giờ đêm `22h–03h` (tập trung `101/115` vụ = `87,8%`, tỉ lệ gian lận cao gấp `23,8` lần ban ngày).

### 1.2. So sánh các chiến lược điền khuyết dữ liệu

Trên kịch bản che nhân tạo `10%` giá trị `city_pop` (`2.288` điểm trên tập Train) theo cơ chế MCAR, sự chênh lệch độ chính xác giữa hai họ phương pháp là cực lớn:

| Chiến lược điền khuyết | RMSE | MAE | Đánh giá cơ chế |
|---|---:|---:|---|
| **k-NN không gian ($k = 3$)** | **214,58** | **4,49** | Khai thác trực tiếp cấu trúc cục bộ `(lat, long)` |
| k-NN không gian ($k = 5$) | 4.434,48 | 136,07 | Bắt đầu pha loãng bởi đô thị lân cận |
| k-NN không gian ($k = 10$) | 21.521,50 | 1.436,00 | Phủ sang nhiều vùng dân cư khác quy mô |
| MICE (`IterativeImputer`) | 240.413,95 | 116.188,82 | Giả định quan hệ tuyến tính giữa tọa độ và dân số |
| Trung bình (Mean) | 242.914,95 | 121.201,54 | Bị kéo lệch mạnh bởi đuôi phải các siêu đô thị |
| Trung vị (Median) | 252.365,73 | 71.633,30 | Giảm MAE so với Mean nhưng sai số bình phương lớn |
| Yếu vị (Mode) | 252.886,05 | 72.102,94 | Kém nhất về RMSE |

MICE thường được coi là phương pháp đa biến mạnh, nhưng lại thua `k-NN (k=3)` tới **1.120 lần** về RMSE trong bài toán này. Nguyên nhân nằm ở cấu trúc dữ liệu địa lý: dân số thành phố là hàm phi tuyến gãy khúc theo tọa độ `(lat, long)` — một thị trấn nhỏ có thể nằm ngay cạnh một đô thị triệu dân, nên hồi quy tuyến tính chuỗi của MICE không thể xấp xỉ quan hệ này. Ngược lại, các giao dịch của những chủ thẻ sống cùng một thành phố có tọa độ gần như trùng nhau, giúp `k-NN (k=3)` tìm lại chính xác dân số của đúng địa phương đó với sai số tuyệt đối trung bình chỉ `4,49` người. Khi tăng $k$ lên 5 và 10, vùng lân cận mở rộng sang các thành phố khác khiến sai số tăng theo cấp số nhân. Kết quả này nhấn mạnh rằng không có bộ điền khuyết vạn năng; việc chọn phương pháp phải dựa trên hình học quan hệ giữa các biến.

### 1.3. Nghịch lý phát hiện ngoại lai trên bài toán gian lận

Bảng tổng hợp bốn họ thuật toán phát hiện ngoại lai trên tập Train (`24.000` giao dịch, `92` ca gian lận) phơi bày một rủi ro nghiêm trọng nếu xử lý ngoại lai theo lối mòn:

| Phương pháp | Ngoại lai phát hiện | Tỉ lệ (%) | Gian lận bị gắn cờ | KS-stat (`amt`) | KS $p$-value |
|---|---:|---:|---|---:|---:|
| IQR ($1{,}5\times$) | 5.391 | 22,46 | **69/92 (75,0%)** | 0,0492 | $1{,}71 \times 10^{-22}$ |
| Z-score ($|z| > 3$) | 878 | 3,66 | 53/92 (57,6%) | 0,0115 | 0,0863 |
| Isolation Forest ($c = 0{,}01$) | 240 | 1,00 | 19/92 (20,7%) | 0,0041 | 0,9859 |
| Isolation Forest ($c = 0{,}05$) | 1.200 | 5,00 | 55/92 (59,8%) | 0,0142 | 0,0175 |
| Isolation Forest ($c = 0{,}10$) | 2.400 | 10,00 | 59/92 (64,1%) | 0,0248 | $1{,}76 \times 10^{-6}$ |
| LOF ($k = 10 / 20 / 50$) | 1.200 | 5,00 | 16,3% – 26,1% | 0,0117 – 0,0160 | 0,0050 – 0,0819 |
| DBSCAN (`eps = 1.2`) | 83 | 0,35 | 16/92 (17,4%) | 0,0030 | 0,9999 |

Điểm đáng chú ý nhất là mọi phương pháp đều đánh dấu phần lớn giao dịch gian lận là ngoại lai — lên tới **75,0%** với IQR và **64,1%** với Isolation Forest ($c = 0{,}10$). Đồng thời, kiểm định Kolmogorov-Smirnov xác nhận việc xóa tập ngoại lai từ IQR hoặc IF ($c = 0{,}05, 0{,}10$) làm biến dạng có ý nghĩa thống kê phân phối gốc của `amt` ($p < 0{,}05$). Trong phát hiện gian lận, giá trị cực đoan chính là **tín hiệu mục tiêu** chứ không phải lỗi đo lường. Vì vậy, toàn bộ mẫu ngoại lai được **bảo toàn** trong tập dữ liệu huấn luyện; thay vì xóa bỏ, các mô hình phân loại tuyến tính hoặc dựa trên khoảng cách chỉ cần áp dụng chuẩn hóa bền vững hoặc biến đổi phi tuyến để kiểm soát biên độ.

### 1.4. Chuẩn hóa dữ liệu và mã hóa biến phân loại

Đối chiếu năm phép chuẩn hóa qua kiểm định đồng nhất phương sai Levene's test cho thấy sự phân tách rõ ràng giữa nhóm biến đổi tuyến tính và nhóm biến đổi thứ hạng phi tuyến:

- **Nhóm tuyến tính (Min-Max, Z-score, Robust Scaling):** Cả ba phép biến đổi đều giữ nguyên tuyệt đối độ lệch `20,279` của `amt` và không thể đạt tính đồng nhất phương sai giữa các biến ($p = 0$) cũng như giữa hai lớp hợp lệ/gian lận trên `amt` ($W = 593{,}95$, $p = 1{,}31 \times 10^{-129}$). Robust Scaling dựa trên trung vị và IQR vẫn là lựa chọn an toàn khi muốn giữ nguyên khoảng cách tương đối giữa các giao dịch giá trị lớn.
- **Nhóm biến đổi lượng phân vị (Quantile Transform):** Phiên bản đầu ra `Uniform` đưa phương sai của cả 5 biến số về trạng thái đồng nhất ($W = 0{,}85$, $p = 0{,}4938 \ge 0{,}05$), trong khi phiên bản `Normal` gần như triệt tiêu hoàn toàn độ lệch (`skewness = 0,001`) và đạt đồng nhất phương sai giữa hai lớp trên `amt` ($W = 3{,}51$, $p = 0{,}0609 \ge 0{,}05$). Điểm cần cân nhắc là biến đổi Quantile nén mạnh vùng đuôi phải, có thể làm giảm độ tương phản biên độ giữa giao dịch `$500` và `$5.000` ở các mô hình cây quyết định.

Ở khâu mã hóa biến phân loại, phân tích VIF minh họa trực quan cái bẫy đa cộng tuyến kinh điển: One-Hot Encoding không loại bỏ cột chuẩn (`drop=None`) sinh ra bẫy biến giả (Dummy Variable Trap) với $\text{VIF}_{\max} = 3{,}05 \times 10^{10}$, trong khi chỉ cần thiết lập `drop='first'` đã kéo $\text{VIF}_{\max}$ xuống `2,19`. Đối với 4 biến high-cardinality (`city` 840 giá trị, `merchant` 693, `job` 477, `state` 50), việc kết hợp `TargetEncoder` tính trong 5-fold CV (tránh target leakage, $\text{VIF}_{\max} = 3{,}62$), Frequency Encoding ($\text{VIF}_{\max} = 2{,}35$) và Binary Encoding (`35` bit, $\text{VIF}_{\max} = 1{,}50$) cho phép xây dựng ma trận tổng hợp `31` chiều hoàn toàn sạch đa cộng tuyến (**Mean VIF = `1,75`**, **Max VIF = `3,69 < 5`**).

### 1.5. Lựa chọn đặc trưng và xử lý mất cân bằng lớp (`[Nâng cao]`)

Thử nghiệm lọc đặc trưng 3 tầng trên tập `31` biến đem lại một kết quả rõ rệt về hiệu ứng "nhiều đặc trưng hơn chưa chắc tốt hơn": sử dụng toàn bộ `31` đặc trưng chỉ đạt 5-fold CV F1-Macro `0,6899` (Gradient Boosting), trong khi chọn đúng top `k = 3` đặc trưng theo tầm quan trọng của Gradient Boosting đẩy F1-Macro lên đỉnh **`0,7876`** (`k = 5` đạt `0,7873`), cao hơn gần 10 điểm phần trăm. Các phương pháp lọc phi tuyến như Mutual Information (`0,7644` ở `k = 5`) và Random Forest (`0,7545` ở `k = 3`) đều vượt xa lọc tuyến tính ANOVA F-test (`0,6516` ở `k = 3`, chỉ lên `0,7210` ở `k = 20`) vì quan hệ giữa khung giờ đêm, loại cửa hàng và gian lận mang tính tương tác phi tuyến. Phân tích PCA cũng củng cố kết luận dữ liệu không còn dư thừa tuyến tính: cần tới `24/31` thành phần chính để giải thích `90%` phương sai (`26/31` cho `95%`), còn 2 thành phần đầu chỉ giữ `12,66%` phương sai.

Ở phần `[Nâng cao]` đánh giá xử lý mất cân bằng lớp trên tập Test gốc chưa tái cân bằng (`6.000` giao dịch, `23` vụ gian lận):

| Chiến lược (chỉ áp dụng trên Train) | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | F1-Macro | AUC-ROC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (Không resampling)** | **0,7143** | 0,4348 | **0,5405** | **0,7696** | **0,9944** | **0,6550** |
| SMOTE (Over-sampling) | 0,3750 | 0,6522 | 0,4762 | 0,7367 | 0,9875 | 0,6018 |
| ADASYN (Adaptive Over-sampling) | 0,3721 | 0,6957 | 0,4848 | 0,7410 | 0,9763 | 0,5699 |
| Random Under-sampling (RUS) | 0,0559 | **0,9130** | 0,1053 | 0,5372 | 0,9856 | 0,3366 |

Bảng đối chứng cho thấy ba bài học cốt lõi. Thứ nhất, **AUC-ROC có thể gây ngộ nhận nặng** trên dữ liệu mất cân bằng cực cao: RUS đạt AUC-ROC lên tới `0,9856` nhưng Precision thực tế chỉ còn `5,59%` (gần 17 cảnh báo giả cho mỗi 1 vụ gian lận thật), điều mà chỉ **PR-AUC (`0,3366`)** phản ánh trung thực. Thứ hai, SMOTE và ADASYN không cải thiện F1 tổng thể nhưng **tăng mạnh Recall gian lận** (từ `43,48%` lên `65,22%` và `69,57%`), đổi lấy việc giảm Precision xuống ~`37%`. Trong vận hành ngân hàng, nơi chi phí bỏ sót một vụ gian lận lớn hơn nhiều chi phí gửi tin nhắn xác thực OTP cho khách hàng, ADASYN hoặc SMOTE kết hợp tinh chỉnh ngưỡng quyết định trên mô hình Baseline mang ý nghĩa thực tiễn cao hơn là tối ưu F1 thuần túy. Thứ ba, việc **tuyệt đối không tái cân bằng trước khi chia Train/Test** là nguyên tắc sống còn: nếu chạy SMOTE trên toàn bộ dữ liệu trước khi tách, các điểm tổng hợp sinh ra từ lân cận của mẫu Test sẽ lọt vào Train, tạo ra sự rò rỉ thông tin trực tiếp khiến kết quả kiểm thử cao giả tạo và vô giá trị khi triển khai thực tế.

---

## Phần 2: Phân tích so sánh trên dữ liệu văn bản

### 2.1. Đặc tính ngôn ngữ từ Text EDA và hàm ý cho tiền xử lý

Phân tích trên toàn bộ `50.000` bài đánh giá phim IMDB ở Chương 3 chỉ ra bốn đặc trưng chi phối trực tiếp pipeline Chương 4:

- **Trùng lặp và nhiễu web:** Tập dữ liệu chứa `418` bản sao y hệt (`0,84%`) cần khử trước khi chia Train/Test để chặn rò rỉ dữ liệu. Thẻ HTML `<br />` xuất hiện ở `58,40%` bài viết khiến token rác `br` đứng tận **hạng 8** trên bảng tần suất thô; chữ số xuất hiện ở `56,01%` bài (bao gồm cả điểm chấm phim như `10/10`, `1/10`).
- **Ý nghĩa thống kê so với ý nghĩa thực tiễn của độ dài:** Kiểm định Mann-Whitney U cho thấy số từ giữa hai lớp khác biệt có ý nghĩa thống kê ($p = 0{,}0287 < 0{,}05$) nhờ cỡ mẫu lớn (`50.000`), nhưng hiệu ứng thực tế gần như bằng không (trung vị `172` so với `174` từ, hệ số rank-biserial $r = 0{,}0113$; số ký tự không khác biệt với $p = 0{,}1733$). Độ dài bài viết vì vậy không phải là đặc trưng phân biệt cảm xúc độc lập.
- **Định luật Zipf và đuôi từ vựng siêu dài:** Toàn kho ngữ liệu có `119.370` từ duy nhất trên `11.690.359` lượt từ (Corpus TTR = `0,01021`, Document TTR trung bình `0,6450` ở Positive và `0,6500` ở Negative, $p = 1{,}20 \times 10^{-11}$). Phân bố tần suất bám rất sát định luật Zipf trên vùng lõi hạng 10–10.000 ($R^2 = 0{,}9957$, $\alpha = 1{,}22$), với **41,04%** vốn từ (`48.986` từ) chỉ xuất hiện duy nhất một lần (*hapax legomena*) trong khi Top-100 từ chiếm tới `51,36%` tổng lượt xuất hiện.
- **Giao thoa từ khóa cảm xúc và cấu trúc phủ định:** Tính từ `good` xuất hiện dày đặc gần như ngang nhau ở cả hai lớp (`14.986` lượt ở Positive so với `14.669` lượt ở Negative), song hành với tần suất cao của `don't` (`10.206` lượt ở Negative), báo trước rủi ro lớn nếu xóa bỏ từ phủ định hoặc chỉ dựa vào từ đơn.

### 2.2. Hiệu quả chuẩn hóa văn bản và so sánh 4 chiến lược Tokenization

Chuỗi chuẩn hóa 4 bước ở Chương 4 cho thấy sự phân bổ rõ rệt của tác động thu gọn từ vựng: chuyển chữ thường giảm `10,89%` (`438.729 → 390.931`), gỡ HTML/URL/`@`/`#` giảm thêm `6,61%` (`365.103`), và bước lọc ký tự đặc biệt/chữ số có điều kiện tạo cú giảm mạnh nhất `-69,68%` (tích lũy **`-74,77%`**, còn `110.699` token) do tách bỏ các dấu câu dính vào từ. Việc đặt điều kiện bảo toàn điểm số phim cứu được tín hiệu `rating_X_of_10` trong `2.940` bài viết (`5,93%`) đồng thời giữ nguyên cấu trúc các từ rút gọn phủ định (`don't`, `isn't`).

Đối chiếu bốn chiến lược tokenization (huấn luyện trên `39.665` bài Train, đánh giá trên `9.917` bài Test):

| Chiến lược Tokenization | Từ vựng Train | OOV Token Test (%) | OOV Type Test (%) | Độ dài TB Test | Nhận định sử dụng |
|---|---:|---:|---:|---:|---|
| Sentence-level (NLTK) | 470.221 | 96,82 | 98,40 | 12,11 câu | Không thể dùng làm từ điển nguyên tử; chỉ để phân đoạn văn bản |
| Word-level (NLTK) | 92.169 | 0,46 | 17,12 | 233,70 từ | Gọn chuỗi, phù hợp BoW/TF-IDF nhưng nhạy với từ hiếm & tên riêng |
| Character-level | 39 | 0,00 | 0,00 | 1.247,21 ký tự | Triệt tiêu OOV nhưng chuỗi dài gấp 5,3 lần, mất ngữ nghĩa từ |
| **Subword BPE (HF, `V=8k`)** | **8.000** | **0,00** | **0,00** | **267,18 subword** | **Điểm cân bằng tối ưu: giảm 91,3% từ vựng so với Word, OOV 0%, chuỗi chỉ tăng 14,3%** |

BPE giải quyết triệt để mâu thuẫn cố hữu giữa Word-level và Character-level: những từ phổ biến giữ nguyên một đơn vị trong khi các từ ghép hoặc từ hiếm (`groundbreaking`, `overacted`) được tách thành các hình vị quen thuộc (`ground` + `breaking`, `over` + `acted`), vừa nén kích thước bảng nhúng hơn 11 lần vừa loại bỏ hoàn toàn OOV.

### 2.3. Phản biện việc loại bỏ Stop Words và Chuẩn hóa hình thái

Hai thực nghiệm đối chứng ở Phần 3 và Phần 4 Chương 4 bác bỏ hai quan niệm phổ biến thường được áp dụng máy móc trong tiền xử lý văn bản:

1. **Loại bỏ stop words không phải lúc nào cũng cải thiện mô hình:**

| Cấu hình (`CountVectorizer`, `min_df=5`) | Số chiều | MI TB ($\times 10^{-4}$) | NB 5-fold CV F1 | NB Test F1 |
|---|---:|---:|---:|---:|
| Giữ nguyên (Unigram) | 34.714 | 0,9830 | 0,8434 | 0,8490 |
| Xóa toàn bộ SW (Unigram) | 34.337 | 0,9141 | 0,8562 | 0,8562 |
| Xóa SW, giữ phủ định (Unigram) | 34.360 | 0,9288 | 0,8574 | 0,8554 |
| Giữ nguyên (Uni+Bigram) | 223.265 | 0,5387 | 0,8750 | 0,8767 |
| Xóa toàn bộ SW (Uni+Bigram) | 118.065 | 0,5634 | **0,8718** *(giảm)* | 0,8757 |
| **Xóa SW, giữ phủ định (Uni+Bigram)** | **123.079** | **0,5693** | **0,8754** | **0,8797** |

Trên Unigram, xóa stop words giúp Naive Bayes tăng `+1,28%` CV F1 do loại bỏ nhiễu xác suất từ các hư từ như `the` ($\text{MI} = 0{,}00012$). Thế nhưng ngay khi mở rộng sang Uni+Bigram, việc xóa mù toàn bộ stop words lại **làm tụt hiệu năng** (`0,8750 → 0,8718` CV F1) và cắt mất gần nửa tổng Mutual Information (`12,03 → 6,65`), vì các từ phủ định mang lượng thông tin rất cao (`no` có $\text{MI} = 0{,}01130$, gấp gần `100` lần `the`; `don't` đạt `0,00554`) bị xóa sạch, phá hỏng các cụm đảo chiều như `not good`, `no plot`, `don't waste`. Lọc stop words có chọn lọc (bảo toàn 28 từ phủ định) đồng thời cắt gọn `44,9%` chiều và đạt Test F1 cao nhất (`0,8797`).

2. **Stemming mạnh tay làm giảm nhẹ hiệu năng trên kho ngữ liệu lớn:** Trên `100.690` từ duy nhất của tập Train, tỉ lệ va chạm hình thái (*Collision Rate*) tăng dần từ **WordNet Lemmatizer (`17,77%`)** đến **Porter Stemmer (`27,73%`)** và **Snowball Stemmer (`36,88%`)**. Khi đánh giá bằng `LogisticRegression` 5-fold CV, giữ nguyên từ gốc đạt hiệu năng cao nhất (**CV F1 = `0,8945`**, **Test F1 = `0,8978`**), kế sát là WordNet Lemmatizer (**CV F1 = `0,8942`**, giảm `23,9%` số chiều TF-IDF), trong khi Porter (`0,8924`) và Snowball (`0,8929`) đều giảm nhẹ. Lỗi *over-stemming* giải thích trực tiếp hiện tượng này: Porter/Snowball gộp `origin` (trung tính) chung với `original` và `originality` (khen ngợi), hay trộn `universe` với `universal`. Với gần 40.000 mẫu huấn luyện, mô hình tuyến tính có điều chuẩn $L_2$ đã đủ dữ liệu để phân biệt sắc thái tinh tế giữa các biến thể từ; nếu cần giảm bộ nhớ, WordNet Lemmatizer là phương án cân bằng hơn stemming.

### 2.4. So sánh không gian thưa (BoW, TF-IDF) và không gian đặc (Word2Vec, Sentence Transformer)

Kết quả tổng hợp 5 phương pháp vector hóa trên tập Test (`2.000` bài phân tầng) ở Phần 5 và đối chứng `[Nâng cao]` ở Phần 6 (`3.200` Train / `800` Test) cho thấy sự bổ trợ rõ rệt giữa cấu trúc hình học không giám sát và hiệu năng phân loại có giám sát:

| Không gian biểu diễn | Số chiều | Độ thưa (%) | $\Delta$ Cosine (Cùng − Khác) | Silhouette (Cos gốc) | Silhouette (t-SNE 2D) |
|---|---:|---:|---:|---:|---:|
| BoW (Unigram) | 34.714 | 99,61 | +0,0034 | 0,0073 | 0,0013 |
| TF-IDF ($n=1$) | 34.714 | 99,61 | +0,0026 | 0,0030 | 0,0211 |
| TF-IDF ($n=1..2$) | 223.265 | 99,87 | +0,0013 | 0,0014 | 0,0106 |
| TF-IDF ($n=1..3$) | 399.039 | 99,91 | +0,0011 | 0,0011 | 0,0131 |
| **Word2Vec (PyTorch SGNS)** | **100** | **0,00** | **+0,0049** | **0,0520** | **0,0354** |

Trên ma trận thưa, mở rộng bậc n-gram đẩy số chiều tăng 11,5 lần và độ thưa lên `99,91%`, khiến các vector văn bản trở nên gần như trực giao trong không gian gốc (Cosine trung bình giảm xuống `0,0390`). Trong khi đó, BoW thô có Cosine rất cao ở cả hai phía (`0,5356` cùng lớp và `0,5322` khác lớp) nhưng chủ yếu là độ tương đồng giả tạo do hư từ chi phối, dẫn tới Silhouette trên t-SNE 2D thấp nhất (`0,0013`). Word2Vec tự huấn luyện bằng PyTorch (`100` chiều đặc, học được các cụm ngữ nghĩa miền phim như `boring`–`lifeless`–`uninteresting`–`predictable` và `terrible`–`awful`) đạt độ tách biệt hình học vượt trội: Silhouette Cosine gốc cao gấp hơn **17 lần** TF-IDF Unigram (`0,0520` vs `0,0030`).

Ở cuộc đối chứng `[Nâng cao]` giữa **`all-MiniLM-L6-v2` (384 chiều đặc)** và **TF-IDF (`n=1..2`, 47.974 chiều thưa)**:

| Thước đo đánh giá (3.200 Train / 800 Test) | TF-IDF (`n=1..2`) | `all-MiniLM-L6-v2` (384d) | Phương pháp ưu thế |
|---|---:|---:|---|
| K-Means ($K=2$) Cosine Silhouette | 0,0080 | **0,0584** *(gấp 7,3 lần)* | Sentence Transformer |
| True-label Cosine Silhouette | 0,0019 | **0,0140** *(gấp 7,2 lần)* | Sentence Transformer |
| K-Means ARI / NMI | 0,0138 / 0,0110 | **0,0198 / 0,0157** | Sentence Transformer |
| LinearSVC 5-fold CV F1-Macro | **0,8683** | 0,7971 | TF-IDF |
| LinearSVC Test Precision / Recall | **0,8589 / 0,8803** | 0,7985 / 0,7805 | TF-IDF |
| **LinearSVC Test F1-Macro** | **0,8675** | 0,7912 | **TF-IDF (+7,63%)** |

Kết quả tưởng như nghịch lý — mô hình Transformer hiện đại thua TF-IDF cổ điển hơn 7,6 điểm phần trăm trên LinearSVC dù thắng áp đảo gấp 7,3 lần ở phân cụm K-Means — được lý giải chặt chẽ bởi ba cơ chế đã kiểm chứng:

1. **Nút thắt cắt cụt 256 token WordPiece:** `all-MiniLM-L6-v2` chỉ đọc ~200 từ đầu tiên, trong khi **40,12%** bài đánh giá trên tập Test vượt quá ngưỡng này. Phần kết luận cảm xúc thường nằm ở cuối bài sau phần tóm tắt cốt truyện; kiểm định trên các trường hợp bất đồng xác nhận `113` bài chỉ TF-IDF đoán đúng có độ dài trung bình **250,8 từ**, cao hơn có ý nghĩa thống kê so với **206,1 từ** ở `52` bài chỉ MiniLM đoán đúng (Mann-Whitney U $p = 0{,}0368 < 0{,}05$).
2. **Độ lệch mục tiêu tiền huấn luyện:** `all-MiniLM-L6-v2` được huấn luyện tương phản cho bài toán *độ tương đồng ngữ nghĩa/truy xuất* (STS), nên hai bài review cùng nhận xét một bộ phim kinh dị — một khen một chê — vẫn đứng khá gần nhau theo chủ đề (điều này cũng giải thích vì sao K-Means ARI chỉ đạt ~`0,02` do cụm không giám sát phân tách theo thể loại phim mạnh hơn theo cảm xúc). Khi giữ đóng băng trọng số không tinh chỉnh (frozen embeddings), 384 chiều phải chia sẻ dung lượng cho cả chủ đề lẫn sắc thái.
3. **Bù trừ lẫn nhau:** Ngược lại, trên những bài ngắn hơn chứa ẩn dụ hoặc từ đồng nghĩa ngoài tập từ khóa mạnh, `all-MiniLM-L6-v2` vẫn dự đoán chính xác `52` trường hợp mà TF-IDF sai hoàn toàn — cho thấy hướng kết hợp đặc trưng lai (hybrid TF-IDF + dense semantic embedding) hoặc fine-tune Transformer cửa sổ dài có tiềm năng vượt cả hai phương pháp đơn lẻ.

---

## Phần 3: So sánh xuyên miền và bài học phương pháp luận

Đặt hai pipeline bảng và văn bản cạnh nhau làm nổi bật sự khác biệt căn bản về bản chất dữ liệu và cách tư duy tiền xử lý:

| Khía cạnh kỹ thuật | Dữ liệu dạng bảng (Credit Card Fraud) | Dữ liệu văn bản (IMDB Reviews) |
|---|---|---|
| **Nguồn gốc rò rỉ dữ liệu nguy hiểm nhất** | Resampling (SMOTE/ADASYN), `TargetEncoder`, scaler, imputer fit trước khi chia Train/Test | 418 bản sao bài viết trùng lặp giữa Train/Test; xây từ điển BPE/TF-IDF/Word2Vec trên toàn bộ dữ liệu |
| **Bản chất của "nhiễu" và "ngoại lai"** | Điểm cực trị (`amt` lớn, khung giờ đêm) là **tín hiệu mục tiêu** — xóa bỏ sẽ làm mất tới 75% lớp gian lận | Thẻ HTML (`<br />`), dấu câu dính từ là nhiễu thật; nhưng từ phủ định và số điểm (`10/10`) lại là **tín hiệu cảm xúc** |
| **Đặc trưng số chiều & độ thưa** | Số chiều thấp–trung bình (`31` chiều đặc), vấn đề chính là **đa cộng tuyến** (VIF) và biến phân loại nhiều giá trị | Số chiều cực lớn (`34k–399k`), độ thưa `99,6%–99,9%`; đánh đổi giữa không gian từ vựng thưa và vector ngữ nghĩa đặc |
| **Bẫy thước đo đánh giá** | Accuracy (`99,62%`) và AUC-ROC (`0,9856` của RUS) che khuất Precision thấp (`5,59%`) $\to$ cần PR-AUC & F1-Macro | Độ dài khác biệt $p = 0{,}0287$ nhưng hiệu ứng $r = 0{,}0113$ gần bằng 0; Cosine BoW cao giả tạo do hư từ |
| **Pipeline khuyến nghị** | Haversine + trích thời gian $\to$ k-NN không gian ($k=3$) $\to$ giữ nguyên ngoại lai $\to$ OHE (`drop='first'`) + Target CV + Freq $\to$ lọc đặc trưng phi tuyến (GB/MI) $\to$ tinh chỉnh ngưỡng hoặc ADASYN theo chi phí nghiệp vụ | Khử trùng trước chia tập $\to$ chuẩn hóa 4 bước giữ `rating_X_of_10` và phủ định $\to$ không stemming mạnh tay (giữ nguyên hoặc WordNet) $\to$ lọc SW bảo toàn phủ định + TF-IDF Uni+Bigram (tuyến tính) hoặc BPE + Transformer fine-tuned cửa sổ dài |

Từ toàn bộ các thí nghiệm có kiểm soát, bốn nguyên tắc tổng quát được rút ra cho thực hành khoa học dữ liệu:

1. **Mọi bước tiền xử lý đều phải chứng minh bằng đối chứng định lượng:** Không có kỹ thuật nào luôn đúng trong mọi ngữ cảnh — MICE thua k-NN trên tọa độ địa lý, IQR phá hủy lớp gian lận, xóa stop words làm tụt điểm Bigram Naive Bayes, stemming làm giảm nhẹ Logistic Regression, và embedding Transformer đóng băng thua TF-IDF trên văn bản dài.
2. **Bảo vệ ranh giới Train/Test tuyệt đối ngay từ bước đầu:** Mọi khâu có trạng thái (khử trùng, điền khuyết, mã hóa mục tiêu, tái cân bằng lớp, học từ vựng, huấn luyện embedding) đều phải đặt đúng vị trí tương đối so với bước phân chia dữ liệu.
3. **Chọn thước đo phù hợp với hình học bài toán:** Luôn kết hợp kiểm định thống kê với cỡ hiệu ứng (effect size) và dùng nhóm thước đo nhạy với lớp thiểu số (PR-AUC, Precision/Recall) hoặc cấu trúc cụm (Silhouette, ARI) thay vì dựa vào một con số tổng hợp duy nhất.
4. **Hiểu rõ thiên kiến quy nạp của biểu diễn và mô hình:** Không gian thưa nhiều chiều (TF-IDF n-gram) kết hợp bộ phân loại tuyến tính điều chuẩn mạnh cực kỳ hiệu quả khi tín hiệu từ vựng tường minh và văn bản dài; ngược lại, không gian đặc ngữ nghĩa (Word2Vec, Sentence Transformer) vượt trội về phân cụm, truy xuất và xử lý diễn đạt gián tiếp.

---

## Phần 4: Hạn chế của nghiên cứu và hướng mở rộng

Báo cáo ghi nhận một số giới hạn thực nghiệm cần minh bạch để định hướng cải tiến trong các nghiên cứu tiếp theo:

- **Tài nguyên tính toán CPU ở phần biểu diễn văn bản sâu:** Do thực thi hoàn toàn trên CPU (tốc độ mã hóa `all-MiniLM-L6-v2` đạt ~`31` bài/giây), thực nghiệm đối chứng ở Phần 6 Chương 4 sử dụng tập con phân tầng `4.000` bài (`3.200` Train / `800` Test) và giữ nguyên trọng số đóng băng thay vì tinh chỉnh toàn bộ mạng. Trong môi trường có GPU, việc huấn luyện tinh chỉnh (fine-tuning) các mô hình có cửa sổ ngữ cảnh dài hơn (512–4.096 token như DeBERTa-v3 hoặc Longformer) hoặc kết hợp vector lai `[TF-IDF || MiniLM]` sẽ khắc phục đồng thời nút thắt cắt cụt 256 token và độ lệch mục tiêu tiền huấn luyện.
- **Chuẩn hóa hình thái không kèm gán nhãn từ loại theo ngữ cảnh:** WordNet Lemmatizer trong Chương 4 áp dụng tuần tự chuẩn hóa động từ rồi danh từ để tối ưu tốc độ trên 50.000 bài, dẫn tới một vài trường hợp ngoại lệ nhỏ (như `bees` ánh xạ về `be`). Gắn thêm bộ gán nhãn POS theo ngữ cảnh sẽ loại bỏ hoàn toàn hiện tượng này.
- **Đặc thù mẫu dữ liệu bảng:** Tập dữ liệu giao dịch sử dụng mẫu phân tầng `30.000` dòng với cơ chế khuyết `city_pop` mang tính MCAR (`5,98%`). Trong hệ thống ngân hàng thực tế, dữ liệu khuyết thường tuân theo cơ chế MAR hoặc MNAR (chẳng hạn giao dịch quốc tế thiếu mã bưu điện), đòi hỏi thêm biến chỉ báo khuyết (*missingness indicator*) và mô hình chuỗi thời gian theo lịch sử từng chủ thẻ (`cc_num`) kết hợp tối ưu ngưỡng phân loại theo hàm chi phí tài chính thực tế.
