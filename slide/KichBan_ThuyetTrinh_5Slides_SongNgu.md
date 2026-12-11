# Kịch Bản Thuyết Trình Song Ngữ (5 Slides — Nhóm 25 | CS 467 C)

- **Đề tài:** Multi-Task Sentiment and Topic Classification of Vietnamese Student Feedback Using PhoBERT
- **Giảng viên hướng dẫn:** Dr. Vikram Puri — Duy Tan University
- **Thời lượng dự kiến:** ~4 – 4.5 phút (trước khi mở Live Web App để Demo trực tiếp)
- **Phân vai trình bày:**
  - **Lê Văn Hoài Rin (MSSV: 29211332113):** Slide 1, Slide 2, Slide 3 (~2 phút 15 giây)
  - **Nguyễn Trung Hiếu (MSSV: 29211362521):** Slide 4, Slide 5 + Dẫn sang Live Demo (~2 phút)
- **Ký hiệu luyện nói:** `//` = nghỉ nhịp ngắn (~0.5 giây); **chữ in đậm** = nhấn giọng nhẹ.

---

## Slide 1 — Cover (Giới thiệu chung)

**Người trình bày:** Lê Văn Hoài Rin (~25 giây)

### English Script (Lời thoại tiếng Anh)
> Good morning, Dr. Puri and everyone. // I am **Hoai Rin**, and my teammate is **Trung Hieu** from **Team 25**.
>
> Today, we present our Advanced AI project: **"Multi-Task Sentiment and Topic Classification of Vietnamese Student Feedback."**
>
> Our goal is simple: from one raw Vietnamese comment, // our model predicts **both** its **Sentiment** (3 classes) and its **Topic** (4 classes) at the same time // on the **UIT-VSFC** benchmark of **16,175 sentences**.
>
> We compare a fast **TF-IDF baseline** against a fine-tuned **PhoBERT Multi-Task** model. // Let's start with the problem and dataset.

### Bản dịch & Giải thích Tiếng Việt
> Chào buổi sáng thầy Puri và mọi người. Em là **Hoài Rin**, cùng bạn chung nhóm là **Trung Hiếu** đến từ **Nhóm 25**.
>
> Hôm nay nhóm em trình bày đồ án môn Trí tuệ Nhân tạo Nâng cao: **"Phân loại đa nhiệm Cảm xúc và Chủ đề Phản hồi Sinh viên Tiếng Việt."**
>
> Mục tiêu của nhóm rất rõ ràng: từ một câu nhận xét tiếng Việt thô, mô hình sẽ dự đoán **đồng thời** cả **Cảm xúc** (3 lớp) lẫn **Chủ đề** (4 lớp) trên bộ dữ liệu chuẩn **UIT-VSFC** gồm **16.175 câu**.
>
> Nhóm so sánh giữa mô hình cơ sở tốc độ cao **TF-IDF** và mô hình **PhoBERT Đa nhiệm** đã tinh chỉnh. Em xin bắt đầu từ bài toán và dữ liệu.

---

## Slide 2 — Problem & Dataset (Bài toán & Dữ liệu)

**Người trình bày:** Lê Văn Hoài Rin (~50 giây)

### English Script (Lời thoại tiếng Anh)
> On Slide 2, we use the official **UIT-VSFC** split: **11,426** sentences for training, **1,583** for validation, and **3,166** for testing.
>
> There are two key challenges in this dataset. // First, **Vietnamese word structure**: compound words like *"giang vien"* lose their meaning if split into separate syllables. // So we apply **PyVi** word segmentation with underscores before training. // Also, many student comments are very short and omit the subject.
>
> Second, **class imbalance** is severe. // In Sentiment, **Neutral** makes up only **4.32%** of the corpus (698 sentences). // In Topic, **Facility** accounts for only **4.40%** (712 sentences), while **Lecturer** dominates at nearly **72%**.
>
> This imbalance makes macro-F1 the most honest metric. // Next, let's look at our dual-track methodology.

### Bản dịch & Giải thích Tiếng Việt
> Ở Slide 2, nhóm dùng đúng bộ chia chuẩn của **UIT-VSFC**: **11.426** câu huấn luyện, **1.583** câu kiểm định và **3.166** câu kiểm tra.
>
> Dữ liệu này có hai thách thức lớn. Thứ nhất là **cấu trúc từ tiếng Việt**: những từ ghép như *"giảng viên"* sẽ mất nghĩa nếu tách rời từng âm tiết, nên nhóm dùng thư viện **PyVi** để nối từ ghép bằng dấu gạch dưới trước khi đưa vào mô hình. Ngoài ra, nhiều nhận xét sinh viên rất ngắn và thường lược bỏ chủ ngữ.
>
> Thứ hai là **mất cân bằng lớp rất nặng**. Ở tác vụ Cảm xúc, nhãn **Trung tính (Neutral)** chỉ chiếm **4,32%** toàn bộ dữ liệu (698 câu). Ở tác vụ Chủ đề, nhãn **Cơ sở vật chất (Facility)** chỉ chiếm **4,40%** (712 câu), trong khi nhãn **Giảng viên (Lecturer)** chiếm gần **72%**.
>
> Chính sự mất cân bằng này khiến chỉ số **Macro-F1** trở thành thước đo trung thực nhất. Tiếp theo, em xin trình bày phương pháp hai nhánh của nhóm.

---

## Slide 3 — Dual-Track Methodology (Phương pháp hai nhánh)

**Người trình bày:** Lê Văn Hoài Rin (~60 giây)

### English Script (Lời thoại tiếng Anh)
> On Slide 3, we build and compare two tracks fairly on the exact same splits.
>
> **Track 1** is our **Classical Baseline**: PyVi segmentation, followed by **TF-IDF** with 1-to-2 n-grams (25,000 features), feeding two independent balanced **Logistic Regression** models. // It is super lightweight and fast.
>
> **Track 2** is our **PhoBERT Multi-Task** model, built on **vinai/phobert-base-v2**. // Instead of using only the `[CLS]` token, we apply **Masked Mean Pooling** across all valid tokens, // then pass the vector into two separate **2-layer MLP heads** — one for Sentiment and one for Topic.
>
> To train effectively without overfitting, we **freeze layers 0 to 5** and fine-tune only **layers 6 to 11** with differential learning rates (`3e-5` for PhoBERT and `4.5e-4` for the heads). // We also combine **smoothed class weights** (power `0.35`) and **label smoothing** (`0.03`) to boost rare classes.
>
> Now **Trung Hieu** will share our benchmark results and wrap up before the live demo.

### Bản dịch & Giải thích Tiếng Việt
> Ở Slide 3, nhóm xây dựng và so sánh công bằng hai nhánh trên cùng một bộ chia dữ liệu.
>
> **Nhánh 1 là Mô hình Cơ sở truyền thống (Classical Baseline):** tách từ bằng PyVi, trích đặc trưng **TF-IDF** với 1-2 n-gram (tối đa 25.000 đặc trưng), rồi đưa qua hai mô hình **Logistic Regression** độc lập có cân bằng trọng số. Mô hình này rất nhẹ và chạy cực nhanh.
>
> **Nhánh 2 là Mô hình PhoBERT Đa nhiệm đề xuất**, dùng backbone **vinai/phobert-base-v2**. Thay vì chỉ lấy mỗi token `[CLS]`, nhóm dùng **Masked Mean Pooling** để tính trung bình toàn bộ các token hợp lệ, sau đó đưa qua **hai nhánh đầu ra MLP 2 tầng** riêng biệt — một cho Cảm xúc và một cho Chủ đề.
>
> Để huấn luyện hiệu quả và tránh quá khớp (overfitting), nhóm **đóng băng 6 tầng đầu (layer 0 đến 5)** và chỉ tinh chỉnh **6 tầng trên (layer 6 đến 11)** với tốc độ học khác nhau (`3e-5` cho PhoBERT và `4.5e-4` cho hai đầu MLP). Nhóm cũng kết hợp **trọng số lớp làm mượt** (lũy thừa `0.35`) và **label smoothing** (`0.03`) để nâng điểm các lớp hiếm.
>
> Sau đây bạn **Trung Hiếu** sẽ trình bày kết quả thực nghiệm và phần tổng kết trước khi nhóm mở bản demo trực tiếp.

---

## Slide 4 — Empirical Results (Kết quả thực nghiệm)

**Người trình bày:** Nguyễn Trung Hiếu (~55 giây)

### English Script (Lời thoại tiếng Anh)
> Thank you, **Hoai Rin**. // Looking at Slide 4, here are our results on the unseen test set of **3,166 sentences**.
>
> Across every accuracy and F1 metric, **PhoBERT Multi-Task** clearly beats the TF-IDF baseline:
> - **Sentiment Accuracy** jumps from **87.81%** to **93.97%**, a gain of **+6.16%**.
> - **Sentiment Macro-F1** jumps by **+11.53%**, reaching **84.29%**.
> - **Topic Accuracy** reaches **88.72%** (+6.06%) and **Topic Macro-F1** reaches **80.30%** (+6.61%).
>
> More importantly, look at the rare-class chart below. // On **Neutral Sentiment** — which is only 4.32% of the data — F1 jumps by **+25.28%** (from 36.46% to 61.74%). // On the **Others** topic, F1 rises by **+14.01%**.
>
> Of course, there is a clear **trade-off**: on CPU, TF-IDF runs at nearly **23,900 sentences per second**, while PhoBERT runs at **16.84 sentences per second**. // So TF-IDF fits ultra-high-throughput batch jobs, while PhoBERT is ideal for accurate real-time analysis.

### Bản dịch & Giải thích Tiếng Việt
> Cảm ơn **Hoài Rin**. Nhìn vào Slide 4, đây là kết quả đánh giá trên tập kiểm tra độc lập gồm **3.166 câu**.
>
> Trên toàn bộ các chỉ số độ chính xác và F1, **PhoBERT Đa nhiệm** đều vượt trội rõ rệt so với mô hình cơ sở TF-IDF:
> - **Độ chính xác Cảm xúc** tăng từ **87,81%** lên **93,97%** (**+6,16%**).
> - **Sentiment Macro-F1** tăng mạnh **+11,53%**, đạt **84,29%**.
> - **Độ chính xác Chủ đề** đạt **88,72%** (+6,06%) và **Topic Macro-F1** đạt **80,30%** (+6,61%).
>
> Quan trọng hơn, nhìn vào biểu đồ các lớp hiếm bên dưới: với nhãn **Cảm xúc Trung tính** (chỉ chiếm 4,32% dữ liệu), điểm F1 tăng vọt **+25,28%** (từ 36,46% lên 61,74%). Với chủ đề **Khác (Others)**, F1 cũng tăng **+14,01%**.
>
> Tất nhiên vẫn có sự **đánh đổi rõ ràng**: trên CPU, TF-IDF xử lý gần **23.900 câu/giây**, còn PhoBERT đạt **16,84 câu/giây**. Vì vậy TF-IDF phù hợp cho xử lý lô lớn siêu nhanh, còn PhoBERT là lựa chọn tối ưu cho phân tích chính xác theo thời gian thực.

---

## Slide 5 — Thank You & Transition to Live Demo (Cảm ơn & Chuyển sang Demo)

**Người trình bày:** Nguyễn Trung Hiếu (~20 giây)

### English Script (Lời thoại tiếng Anh)
> To conclude, our **PhoBERT Multi-Task** system solves both Sentiment and Topic jointly with strong gains on minority classes.
>
> All source code, trained weights (v1.0.0), and our error analysis are available on **GitHub**, and we also deployed a **Live Web App** dashboard.
>
> Thank you for your attention, Dr. Puri and everyone! // Now, let us switch directly to our **Live Web App** to demonstrate real-time predictions and model comparison.

### Bản dịch & Giải thích Tiếng Việt
> Tóm lại, hệ thống **PhoBERT Đa nhiệm** của nhóm giải quyết đồng thời cả hai tác vụ Cảm xúc và Chủ đề, cải thiện rất mạnh trên các lớp thiểu số.
>
> Toàn bộ mã nguồn, bộ trọng số đã huấn luyện (v1.0.0) và phần phân tích lỗi đều được công khai trên **GitHub**, kèm **Ứng dụng Web trực tuyến** đã triển khai.
>
> Cảm ơn thầy Puri và mọi người đã lắng nghe! Bây giờ nhóm em xin phép chuyển thẳng sang **Ứng dụng Web Live** để demo khả năng dự đoán thời gian thực và so sánh trực tiếp giữa hai mô hình.

---

## Phụ lục: 3 Câu Hỏi Vấn Đáp Nhanh (Q&A Cheat-Sheet)

1. **Q: Why did you freeze layers 0–5 instead of fine-tuning all 12 layers of PhoBERT?**
   - **A:** *"Lower layers learn general Vietnamese syntax, while layers 6–11 capture task semantics. Freezing 0–5 cuts overfitting on 11k sentences and speeds up training without hurting Macro-F1."*
   - **Dịch:** Các tầng thấp học cú pháp tiếng Việt tổng quát, còn tầng 6–11 nắm ngữ nghĩa tác vụ. Đóng băng 0–5 giúp giảm quá khớp trên 11 nghìn câu và huấn luyện nhanh hơn mà không giảm Macro-F1.

2. **Q: Why does PhoBERT only reach 16.84 sentences/sec on CPU, and is that usable?**
   - **A:** *"Yes — 16.84 sentences/sec means ~60 milliseconds per feedback comment, which is completely smooth for interactive single-comment analysis, while TF-IDF handles massive batch jobs."*
   - **Dịch:** Có — 16,84 câu/giây tương đương khoảng 60 mili-giây cho mỗi câu nhận xét, hoàn toàn mượt khi phân tích tương tác từng câu, còn TF-IDF đảm nhiệm xử lý hàng loạt cực lớn.

3. **Q: Why is Neutral Sentiment F1 (61.74%) still lower than Positive or Negative?**
   - **A:** *"Neutral is only 4.32% of UIT-VSFC and often overlaps with short, borderline comments, as detailed in our README error analysis. Our smoothed class weights lifted it by +25.28% over the baseline."*
   - **Dịch:** Trung tính chỉ chiếm 4,32% dữ liệu và hay chồng lấn với các câu ngắn mơ hồ (như đã phân tích trong README). Việc dùng trọng số lớp làm mượt đã giúp kéo chỉ số này tăng +25,28% so với Baseline.
