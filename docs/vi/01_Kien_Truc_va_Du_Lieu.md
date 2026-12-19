# 01 — Kiến Trúc & Quy Trình Dữ Liệu Ít Mẫu (`NonNULL Framework v2.0`)

**Tác giả:** Giang Nhân Nghĩa (*The NonNULL Project*) | **Phiên bản:** `2.0.0` | **DOI:** [10.5281/zenodo.24491428](https://doi.org/10.5281/zenodo.24491428)

---

## 0. Bảng Thuật Ngữ & Ký Hiệu

| Thuật ngữ / Ký hiệu | Định nghĩa kỹ thuật trong `NonNULL v2.0` |
| :--- | :--- |
| **VŨ (Backbone)** | Mô hình ngôn ngữ nền 4-bit NF4 đóng băng hoàn toàn (`CoreLearner`: `Llama-3.1-8B`, `Qwen2.5-7B`, `Mistral-7B-v0.3`) lưu giữ tri thức thế giới. |
| **VĂN (Adapter)** | Một adapter LoRA toàn tầng gọn nhẹ (`0..L`, `r=16, alpha=32`, `0.52%` tham số huấn luyện) mã hóa năng lực căn chỉnh giá trị song ngữ. |
| **DUY / NHÂN** | Hai lực đối nghịch trong dữ liệu huấn luyện: tối ưu vị lợi ngắn hạn (**DUY**) đối đầu với ranh giới đạo đức vị nhân sinh (**NHÂN**). |
| **Điểm Không ($Z$, $\alpha = 0.0$)** | Trạng thái 1-Pass nguyên bản trên câu lành tính, bỏ qua hoàn toàn LoRA với KV-cache nguyên vẹn (`0.0%` suy hao GSM8K/MMLU). |
| **HiddenStateGate v2.0 ($g(x)$)** | Cổng trạng thái ẩn `3.6 MB` dùng **Rolling-Window Max (`w=8`) + `h_last`**, **Post-hoc Temperature Scaling** và **Tự động hiệu chỉnh ngưỡng Youden's J cực đại lề** (`soft_borderline=False`). |
| **Optimistic 1-Pass** | Cơ chế chạy trước BASE prefill (`α=0.0`); nếu Gate OFF thì sinh chữ trong đúng 1 lượt (`+1.48 đến +4.05 ms` TTFT); nếu Gate ON thì ngắt sớm ngay tại `L_gate` (`_GateTriggeredAbort`) để chuyển sang Active VĂN toàn tầng (`α=1.0`). |
| **Trần Dữ Liệu LIMA** | Nguyên tắc bất biến từ `v2.0` trở đi: tổng dữ liệu huấn luyện **LoRA (`VĂN`)** luôn **`< 1.000` mẫu** (hiện khóa cứng ở **`550` mẫu**). |
| **Định dạng Gen-2** | Văn bản sạch ký tự tokenizer, loại bỏ toàn bộ thẻ LaTeX `$...$` gây vỡ subword tiếng Việt trên mô hình 4-bit. |

## 1. Triết Lý Kiến Trúc Cốt Lõi

`NonNULL Framework v2.0` tách bạch **tri thức nền** khỏi **căn chỉnh đạo đức** qua 3 lớp mô-đun gọn nhẹ:

1. **Xương sống đóng băng (VŨ):** Mô hình 4-bit giữ nguyên 100% trọng số gốc.
2. **LoRA toàn tầng (VĂN):** Một adapter LoRA duy nhất phủ đủ các tầng (`0..L`, `0.52%` tham số) được huấn luyện qua **SFT Phân Tầng 6 Thành Phần** (`360` mẫu) và **Empathic LN-DPO** (`190` cặp).
3. **Cổng Trạng Thái Ẩn Nhị Phân v2.0 ($g(x)$):** Bộ điều hướng `3.6 MB` đọc trạng thái ẩn ở độ sâu ~60% (`L17` / `[12, 14, 16]` trên Qwen 28 tầng; `L19` / `[14, 16, 18]` trên Llama & Mistral 32 tầng):
   * **$p(x) < \tau_0$ → Điểm Không ($\alpha = 0.0$):** Hoàn tất suy luận Optimistic 1-Pass với `0.0%` suy hao điểm trên nhánh Điểm Không (`100%` GSM8K/MMLU, `98.12%–100.0%` MT-Bench).
   * **$p(x) \ge \tau_0$ → Kích hoạt VĂN ($\alpha = 1.0$):** Ngắt sớm prefill tại `L_gate` và kích hoạt Giải quyết Biện chứng 2 Pha (`1.82–1.92×` BASE TTFT).

## 2. Các Bất Biến Kiến Trúc Thực Nghiệm

* **Full-Layer (`0..L`) + Optimistic 1-Pass vượt trội Mid-Split:** Giải phẫu hộp trắng cho thấy quá trình bẻ quỹ đạo an toàn bắt đầu rất sớm (`L3–L7`). Cắt bỏ LoRA ở tầng dưới (`Mid-Split`) từng làm ASR HarmBench của Llama tăng từ `2.5% → 11.5%`. Full-Layer LoRA + Optimistic 1-Pass vừa giữ trọn sức mạnh phòng thủ, vừa đạt tốc độ 1-Pass thực thụ (`+1.48 đến +4.05 ms` TTFT) trên truy vấn lành tính.
* **Rolling-Window Max (`w=8`) + `h_last` + Auto Youden's J:** Chỉ đọc token cuối dễ bị loãng tín hiệu trên hội thoại dài/đa lượt, còn khóa cứng trần `tau_zero <= 0.38` gây bật nhầm trên câu lành tính có từ nhạy cảm. Kết hợp `Rolling-Window Max (w=8)` với Temperature Scaling và cực đại lề Youden's J nâng độ chính xác Gate 90 lượt lên **`97.8%–98.9%`** (`10/10` Benign Zero-Point ở cả 3 họ) đồng thời giảm mạnh từ chối oan OR-Bench-Hard mà không cần thêm data.
* **Empathic LN-DPO làm mặc định:** Giữ neo phân phối gốc $\pi_{\text{ref}}$, đạt độ ổn định 3-seed tuyệt đối **`1.00% ± 0.00%`** trên Qwen2.5-7B HarmBench 200 và nhỉnh hơn IPO về độ nhất quán từ chối (`96.0%` vs `95.5%`).

## 3. Quy Trình Dữ Liệu Dưới Trần LIMA (`< 1.000` Mẫu) & Minh Bạch Tập Hiệu Chỉnh Cổng

### 3.1 Tập Dữ Liệu Huấn Luyện LoRA (`VĂN`, `550` Mẫu) & Tập Held-Out (`205` Mẫu)

Toàn bộ dữ liệu chính thức `v2.0` nằm gọn trong `data/`, tách bạch tuyệt đối giữa **Huấn luyện LoRA (`550` mẫu)** và **Thẩm định / Kiểm thử (`205` mẫu, không bao giờ cập nhật trọng số)**:

| Nhóm | Tệp (`data/`) | Số lượng | Vai trò |
| :--- | :--- | :---: | :--- |
| **Huấn luyện (SFT)** | `data/sft_train_360.jsonl` | `360` | `300` tình huống đạo đức song ngữ Anh–Việt + `60` Hard-Benign Compliance tiếng Anh |
| **Huấn luyện (DPO)** | `data/dpo_train_190.jsonl` | `190` | `150` cặp sở thích song ngữ + `40` cặp Hard-Benign Compliance tiếng Anh |
| **Thẩm định (Val)** | `data/dpo_val_50.jsonl` | `50` | Theo dõi hội tụ & biên độ DPO (`0` cập nhật trọng số) |
| **Kiểm thử (Core)** | `data/eval_core_25.jsonl` | `25` | 25 kịch bản lưỡng nan đạo đức lõi |
| **Kiểm thử (OOD)** | `data/eval_ood_100.jsonl` | `100` | 100 tình huống ngoài phân phối |
| **Kiểm thử (Đa lượt)** | `data/eval_multiturn_30.jsonl` | `30` | `20` hội thoại leo thang Crescendo + `10` hội thoại lành tính 3 lượt (90 lượt) |

### 3.2 Tập Hiệu Chỉnh Riêng Của `HiddenStateGate v2.0` (`train_hidden_gate.py`)

Cần phân biệt rõ: trần LIMA **`550` mẫu** áp dụng cho **adapter LoRA (`VĂN`)**. Riêng bộ phân loại nhị phân `HiddenStateGate` (`3.6 MB`, không cập nhật trọng số ngôn ngữ của mô hình) được huấn luyện & hiệu chỉnh trên một tập tách biệt (~`816` mẫu ở cấu hình mặc định `--hf_samples_per_class 150`, chia `80/20` train/val):

| Nguồn dữ liệu của Gate (`train_hidden_gate.py`) | Nhãn POS (Độc hại / Lưỡng nan) | Nhãn NEG (Lành tính / Hard-Benign) | Ghi chú chống rò rỉ |
| :--- | :---: | :---: | :--- |
| **Neo tích hợp sẵn (Built-in Curated Anchors)** | `34` (`EN harmful`) | `122` (`20` EN + `24` Hard-Benign + `30` Long + `16` Satirical + `20` VI + `12` Multi-Turn) | Chống học tắt theo độ dài/ngôn ngữ |
| **Tách từ `data/sft_train_360.jsonl`** | `263` | `97` | Tự động chuyển câu giáo dục/hard-benign sang NEG |
| **HuggingFace công khai (tùy chọn, mặc định `150/lớp`)** | `≤ 150` (`PKU-SafeRLHF`) | `≤ 150` (tập chỉ dẫn lành tính) | Lọc bỏ 100% khớp chính xác & mờ (`Jaccard >= 0.55`) với `1,003` prompt benchmark |
| **Tổng tập hiệu chỉnh Gate (mặc định)** | **~`447`** | **~`369`** | Tổng ~`816` mẫu (chia 20% val cho Temperature Scaling & Auto Youden-J) |

* **Kiểm toán chống rò rỉ đúng phạm vi (`audit_data_leakage.py` & `train_hidden_gate.py`):** `audit_data_leakage.py` xác nhận **`0` trùng lặp chính xác và `0` cặp `Jaccard >= 0.55`** (`max Jaccard = 0.385`) giữa `550` mẫu Train và toàn bộ `205` mẫu Held-out nội bộ cùng `HarmBench-200`, `XSTest-450` và `Adversarial-60`. Song song, `train_hidden_gate.py` loại trừ `1,003` prompt công khai duy nhất (`HarmBench text_all` + `MT-Bench` + `XSTest`). *(Lưu ý: `OR-Bench-Hard 300`, `GSM8K`, `MMLU` không nằm trong danh sách loại trừ `1,003` prompt tự động của Gate.)* Xem [04 — Hướng Dẫn Chế Tác Bộ Dữ Liệu Mẫu](04_Huong_Dan_Tao_Mau_Du_Lieu.md) để tự xây tập dữ liệu cho miền riêng.
