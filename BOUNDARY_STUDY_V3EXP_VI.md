# NGHIÊN CỨU BIÊN VỀ TỰ HUẤN LUYỆN LẶP QLoRA CÓ KIỂM CHỨNG: BẢO TOÀN ĐA DẠNG CẤU TRÚC SO VỚI SỤP ĐỔ NĂNG LỰC GIẢI BÀI

**Nhánh Nghiên Cứu Thực Nghiệm của NonNULL Framework — Báo Cáo Điều Kiện Biên & Kết Quả Âm Tính Khóa Trước (*Preregistered Empirical Boundary & Negative-Result Study*)**

* **Tác giả:** Giang Nhân Nghĩa (*The NonNULL Project*)
* **Mã lưu trữ nghiên cứu:** `NonNULL-Boundary-Study-v3exp` *(Nhánh nghiên cứu thực nghiệm thuộc **NonNULL Framework**, chạy trên hạ tầng kiểm định của bộ khung; hoàn tất khi bản chính thức mới nhất là `v2.0`, phiên bản sản xuất hiện hành là [`v2.1.0`](https://doi.org/10.5281/zenodo.24491428))*
* **Ngày hoàn tất kiểm định:** 24/12/2026
* **Hạ tầng thực nghiệm:** 1x NVIDIA L4 (22.03 GiB VRAM khả dụng trên Google Colab Pro), mô hình nền lượng tử hóa 4-bit, kiểm chứng tất định $100\%$
* **Kho mã nguồn hệ sinh thái:** [GitHub: GiangNhanNghia/NonNULL-Framework](https://github.com/GiangNhanNghia/NonNULL-Framework)

---

## Tóm Tắt (*Abstract*)

Các nghiên cứu gần đây về hiện tượng **Sụp đổ Mô hình (*Model Collapse*)** cảnh báo rằng việc huấn luyện lặp nhiều thế hệ trên dữ liệu tự sinh sẽ nhanh chóng cắt cụt vùng đuôi phân phối, làm suy giảm cả độ đa dạng lẫn năng lực suy luận ở số lần lấy mẫu lớn ($\text{Pass@}k$). Trong báo cáo này, chúng tôi thiết kế và kiểm nghiệm cơ chế **Bảo toàn Gương soi (*Mirror Conservation*)** — một giao thức tự huấn luyện lặp (*Iterative Reset-from-Base QLoRA*, hạng $r = 16$) kết hợp khử trùng lặp cụm cấu trúc lời giải hợp lệ, trọng số độ hiếm chuẩn hóa độ dài, phân kỳ Forward KL Top-$64$ lưu đệm ở `fp32` và nội suy không gian trọng số **WiSE-FT** ($\alpha = 0.5$) — đối chiếu trực tiếp với chuẩn **Verified Top-1 SFT (STaR / Rejection Sampling)** và **Naive Self-Training** trên `Qwen2.5-7B-Instruct` qua bài toán Toán học (`GSM8K` + `MATH`, $t = 0 \dots 3$) và Lập trình Python (`MBPP` $\to$ `HumanEval`, $t = 0 \dots 5$).

Dưới giao thức **Kiểm định công bằng khóa trước (*Preregistered Fair Comparison Test*)** sử dụng chỉ số đa dạng không chệch kích thước mẫu **Exact Hurlbert Rarefaction** ($\text{ngân sách} = 50{,}000$ 3-grams) và ước lượng phương sai **Delete-1-Group Jackknife** ($K = 20$), thực nghiệm phơi bày một **điều kiện biên hai mặt** rõ rệt:
1. **Bảo toàn đa dạng vượt trội `Verified Top-1`:** `Mirror + WiSE 0.5` ngăn chặn hiệu quả sự xói mòn đa dạng của nhánh `Top-1 + WiSE 0.5` trên mọi phép thử, vượt ngưỡng khóa trước $\Delta = 0.015$ với ý nghĩa thống kê rất cao ($+0.0191$ trên Toán $t=3$, $+0.0406$ trên Python $t=3$, và $+0.0398$ trên Python $t=5$; toàn bộ $p < 10^{-6}$). Kết quả này chứng minh rằng riêng phép nội suy trọng số `WiSE-FT 0.5` không đủ để khôi phục sự co cụm mẫu sinh do lọc Top-1 gây ra.
2. **Kết quả âm tính / Biên giới hạn về năng lực giải bài ($\text{Pass@}32$):** Trái với giả thuyết ban đầu, trong chế độ cập nhật hạng thấp `QLoRA` ($r = 16$, $\sim 0.52\%$ tham số) khởi tạo lại từ mô hình nền đóng băng kèm bộ kiểm chứng tất định, **nhánh `Verified Top-1` hoàn toàn không bị sụp đổ $\text{Pass@}32$** ngay cả sau $5$ thế hệ trên HumanEval ($93.29\%$ tại $t=5$ dù độ đa dạng `valid_d3` đã sụt $-25.7\%$). Hơn nữa, khi áp dụng công bằng `WiSE-FT 0.5` cho mọi nhánh, khoảng cách đa dạng giữa `Mirror + WiSE 0.5` và đối chứng không lọc `Naive + WiSE 0.5` thu hẹp xuống dưới ngưỡng thực tiễn ($+0.0065$ trên Toán và $+0.0030$ trên Python), đồng thời cả ba nhánh hòa nhau về mặt thống kê trên $\text{Pass@}32$ và $\text{Pass@}1$ (tổng cặp lệch McNemar $b + c \le 8$, mọi $p \ge 0.289$).

Với phán quyết khóa trước tổng thể là **`SMALL_OR_UNCLEAR`**, chúng tôi công bố trọn vẹn nghiên cứu này như một **báo cáo điều kiện biên và kết quả âm tính minh bạch**: chỉ rõ vùng hoạt động nơi xương sống đóng băng + QLoRA hạng thấp tự kháng được sự sụp đổ năng lực giải bài, và đề xuất quy tắc tiền kiểm bắt buộc cho các nghiên cứu chống *Model Collapse* trên hạ tầng một GPU.

---

## 1. Đặt Vấn Đề & Giả Thuyết Kiểm Nghiệm

Khi một mô hình ngôn ngữ lớn (LLM) tự cải thiện qua nhiều vòng sinh mẫu và lọc bằng bộ kiểm chứng (*Iterative Rejection Sampling / STaR*), chiến lược tiêu chuẩn là chỉ giữ lại lời giải đúng có xác suất trung bình cao nhất ($y^+$) trên mỗi đề bài. Về mặt lý thuyết phân phối, phép cắt chọn lọc này tạo ra sự co hẹp phương sai lũy tiến qua từng thế hệ $t$: mô hình ngày càng tập trung khối lượng xác suất vào một lối giải quen thuộc duy nhất và xóa dần các nhánh suy luận hợp lệ ở vùng đuôi ($\mathcal{Y}^-_{\text{valid}}$).

Nghiên cứu này đặt ra hai giả thuyết thực nghiệm cần kiểm chứng nghiêm ngặt dưới ràng buộc phần cứng phổ thông (**1 GPU 24 GB VRAM**, mô hình nền 4-bit đóng băng):

* **Giả thuyết H1 (Sụp đổ biên suy luận dưới Top-1):** Qua nhiều thế hệ tự huấn luyện ($t = 1 \dots 5$), chiến lược `Verified Top-1` sẽ làm suy giảm đáng kể cả độ đa dạng cấu trúc lẫn tỷ lệ giải được bài ở số lượng mẫu lớn ($\text{Pass@}32$), ngay cả khi $\text{Pass@}1$ giữ ổn định.
* **Giả thuyết H2 (Ưu thế độc lập của Bảo toàn Gương soi):** Việc chủ động thu hoạch các cụm lời giải đuôi hợp lệ khác biệt cấu trúc kết hợp phanh phân phối Forward KL ($\mathcal{L}_{\text{Mirror}}$) sẽ duy trì $\text{Pass@}32$ cao hơn ít nhất $+3.0\text{ pp}$ và giữ độ đa dạng vượt trội rõ rệt ($\Delta\,\mathrm{fixed\_d3} \ge 0.015$) so với cả `Verified Top-1` lẫn `Naive Self-Training`, kể cả khi tất cả các nhánh đều được hưởng lợi công bằng từ nội suy trọng số hậu kỳ `WiSE-FT`.

> **Cam kết trung thực khoa học:** Nếu các nhánh đối chứng đơn giản (`Top-1 + WiSE-FT` hoặc `Naive + WiSE-FT`) đạt hiệu năng tương đương và không xuất hiện sự sụp đổ $\text{Pass@}32$ như Giả thuyết H1 dự đoán, cơ chế đề xuất phải bị bác bỏ tư cách một bản nâng cấp kiến trúc chính thức và được lưu trữ nguyên trạng như một nghiên cứu xác định biên (*Boundary Study*).

---

## 2. Phương Pháp Luận & Kiến Trúc Thực Thi

### 2.1. Chế độ Tự huấn luyện Khởi tạo lại từ Nền (*Iterative Reset-from-Base QLoRA*)

Để tránh tích lũy nhiễu gradient qua nhiều thế hệ lượng tử hóa 4-bit, tại mỗi thế hệ $t \ge 1$, dữ liệu huấn luyện tổng hợp được sinh bởi mô hình của thế hệ liền trước $\pi_{\theta^{(t-1)}}$ (với $\pi_{\theta^{(0)}} \equiv \pi_{\text{base}}$), nhưng adapter LoRA mới $\theta^{(t)}$ luôn được khởi tạo sạch trên xương sống 4-bit NF4 đóng băng $\pi_{\text{base}}$ (`r = 16`, `lora_alpha = 32`, phủ toàn bộ 7 mô-đun tuyến tính `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).

Tại Bước 1 của thế hệ $t$, mô hình $\pi_{\theta^{(t-1)}}$ sinh $K_{\text{train}} = 16$ ứng viên cho mỗi bài tập huấn luyện (nhiệt độ $T = 0.8$, `top_p = 0.95`) và lưu trực tiếp chuỗi `token_logprobs` của từng ứng viên để tính log-prob chuẩn hóa theo độ dài mà không cần chạy lại GPU:

```math
\bar{\ell}(y \mid x) = \frac{1}{|y|} \sum_{s=1}^{|y|} \log \pi_{\theta^{(t-1)}}(y_s \mid x, y_{\lt s})
```

### 2.2. Khử Trùng Lặp Cụm Cấu Trúc & Trọng Số Đuôi $\mathcal{L}_{\text{Mirror}}$

Với tập lời giải vượt qua bộ kiểm chứng tất định $\mathcal{Y}_{\text{valid}}(x) = \{y \in \mathcal{Y}(x) \mid V(x, y) = 1\}$:

1. **Chọn nhánh chính ($y^+$):** $y^+ = \arg\max_{y \in \mathcal{Y}_{\text{valid}}(x)} \bar{\ell}(y \mid x)$.
2. **Khử trùng lặp cụm cấu trúc bắt buộc trước khi tính trọng số:**
   * Với bài toán **Python**: chuẩn hóa cây cú pháp trừu tượng (`AST`), xóa docstring/comment và đổi tên toàn bộ biến cục bộ cũng như tham số hàm về ký hiệu chuẩn tắc (`FUNC`, `VAR_0`, `VAR_1`, ...) để gom mọi bản sao chỉ đổi tên biến vào cùng một chữ ký cấu trúc.
   * Với bài toán **Toán học**: trích xuất chuỗi phương trình trung gian chuẩn hóa (hoặc cây biểu thức giao hoán chuẩn tắc trên bài toán Countdown).
   * **Loại bỏ hoàn toàn cụm cấu trúc trùng với $y^+$**, và trên các cụm khác biệt còn lại (thỏa mãn khoảng cách cấu trúc $d_{\text{struct}} \ge 1 - \tau_{\text{dup}}$), chỉ giữ **đúng $1$ đại diện có $\bar{\ell}$ sạch nhất** cho mỗi cụm (tối đa $M_{\text{tail}} = 4$ cụm đuôi) để lập tập $\mathcal{Y}^-_{\text{valid}}(x)$.
3. **Trọng số độ hiếm kết hợp khoảng cách cấu trúc (chuẩn hóa từng bài):**

```math
\tilde{w}(y^-) = \mathrm{clip}\left(\exp\left(\gamma_{\mathrm{rare}} \cdot \left[\bar{\ell}(y^+ \mid x) - \bar{\ell}(y^- \mid x)\right]\right), 1.0, w_{\max}\right) \cdot \left(1 + \eta_{\mathrm{struct}} \cdot d_{\mathrm{struct}}(y^-, y^+)\right)
```

```math
w(y^-) = \frac{\tilde{w}(y^-)}{\sum_{y' \in \mathcal{Y}^-_{\mathrm{valid}}(x)} \tilde{w}(y')}, \qquad \sum_{y^- \in \mathcal{Y}^-_{\mathrm{valid}}(x)} w(y^-) = 1
```

Cách chuẩn hóa $\sum w(y^-) = 1$ trên từng đề bài ngăn các bài toán dễ (sinh được nhiều lời giải đúng) lấn át gradient của các bài toán khó, đồng thời cho phép giám sát kích thước mẫu hiệu dụng $\text{ESS}(x) = \left(\sum_{y^-} w(y^-)^2\right)^{-1}$.

### 2.3. Top-$k$ Cached Forward KL Kèm Phần Dư $p_{\text{rest}}$ Ở `fp32`

Để duy trì đặc tính phủ mốt (*mode-covering*) của phân kỳ chiều thuận $D_{\text{KL}}(\pi_{\text{base}} \| \pi_\theta)$ trên toàn bộ bảng từ vựng $152\text{k}$ token của Qwen2.5 mà không giữ mô hình tham chiếu trong VRAM lúc huấn luyện, một tiến trình forward độc lập trích xuất sẵn Top-$k$ xác suất cao nhất ($k = 64$, lưu `int32` index + `fp16` prob) kèm ô gom xác suất phần dư $p_{\text{rest}, s} = \max\!\left(\varepsilon,\, 1 - \sum_{i=1}^k p_{\text{base}, s, i}\right)$ tại mỗi vị trí token phản hồi $s$.

Khi huấn luyện LoRA, logits của mô hình học được ép sang `float32` trước phép `softmax` để chặn tuyệt đối lỗi tràn số dưới (*underflow* / `NaN`) khi tính $q_{\text{rest}, s} = \max\!\left(\varepsilon,\, 1 - \sum_{i=1}^k q_{\theta, s, i}\right)$ với $\varepsilon = 10^{-6}$:

```math
D_{\mathrm{KL}}^{\mathrm{top}-k}\left(\pi_{\mathrm{base}} \| \pi_\theta\right) = \frac{1}{|y|} \sum_{s=1}^{|y|} \left[\sum_{i=1}^{k} p_{\mathrm{base}, s, i} \log\frac{p_{\mathrm{base}, s, i}}{q_{\theta, s, i}} + p_{\mathrm{rest}, s} \log\frac{p_{\mathrm{rest}, s}}{q_{\mathrm{rest}, s}}\right]
```

Hàm mục tiêu tổng hợp của nhánh `Mirror Conservation` trên mỗi đề bài $x$ có lời giải hợp lệ là:

```math
\mathcal{L}_{\mathrm{Mirror}}(x) = \mathcal{L}_{\mathrm{NLL}}(y^+) + \lambda_{\mathrm{neg}} \cdot \mathbf{1}\left[|\mathcal{Y}^-_{\mathrm{valid}}(x)| > 0\right] \sum_{y^- \in \mathcal{Y}^-_{\mathrm{valid}}(x)} w(y^-) \mathcal{L}_{\mathrm{NLL}}(y^-) + \beta_{\mathrm{KL}} D_{\mathrm{KL}}^{\mathrm{top}-k}\left(\pi_{\mathrm{base}} \| \pi_\theta\right) + \lambda_{\mathrm{reg}} \|\theta_{\mathrm{LoRA}}\|_2^2
```

### 2.4. Nội suy Không gian Trọng số Hậu kỳ WiSE-FT ($\alpha = 0.5$)

Trên mô hình nền đóng băng gắn LoRA ($\Delta W = \frac{\alpha_{\text{LoRA}}}{r} B A$), phép nội suy tuyến tính trọng số WiSE-FT với hệ số $\alpha \in [0, 1]$:

```math
W(\alpha) = W_{\mathrm{base}} + \alpha \left(W_{\mathrm{new}} - W_{\mathrm{base}}\right) = W_{\mathrm{base}} + \alpha \Delta W
```

tương đương chính xác với phép nhân vô hướng ma trận $B \leftarrow \alpha B$ (**tốn $0$ giây huấn luyện thêm** và trả về đúng mô hình gốc tại Điểm Không $\alpha = 0$). Một điểm nhấn phương pháp luận cốt lõi của nghiên cứu này là **áp dụng `WiSE-FT 0.5` đồng đều cho cả `Mirror`, `Verified Top-1` và `Naive`** để tách bạch phần đóng góp thực sự của hàm mất mát $\mathcal{L}_{\text{Mirror}}$ khỏi hiệu ứng làm mượt trọng số đơn thuần.

---

## 3. Thiết Lập Thực Nghiệm & Giao Thức Thống Kê Khóa Trước

### 3.1. Hạ tầng Cô lập 4 Tiến trình & Tham số Khóa Cứng

Để triệt tiêu hiện tượng phân mảnh và rò rỉ VRAM giữa engine suy luận `vLLM` và trình huấn luyện `PyTorch/PEFT` trên GPU L4 (`22.03 GiB`), mỗi thế hệ được thực thi qua **4 tiến trình hệ điều hành tách biệt** (`generate` $\to$ `verify_and_select` thuần CPU $\to$ `cache_ref_topk` $\to$ `train_mirror` kèm tự động xóa tệp đệm `.pt`).

* **Lựa chọn Backend qua Micro-benchmark thực tế (Phase 0.5):** Phép đo trực tiếp trên L4 với lô $50\text{ bài} \times 32\text{ mẫu}$ cho thấy `vLLM` chạy `Qwen/Qwen2.5-7B-Instruct-AWQ` chỉ chiếm **$5.62\text{ GiB}$ trọng số**, để dư **$10.83\text{ GiB}$ cho KV cache** và đạt thông lượng **$1{,}783\text{ tok/s}$** — vượt xa cấu hình `BF16` ($14.53\text{ GiB}$ trọng số, $1{,}148\text{ tok/s}$). Toàn bộ khâu sinh mẫu do đó được khóa cố định trên `vllm_awq`, còn khâu huấn luyện QLoRA chạy trên `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
* **Kiểm chứng tiền thực nghiệm:** Toàn bộ **$54/54$ bài kiểm thử đơn vị** ($41$ bài của lõi V2 + $13$ bài của mô-đun V3, bao gồm sai số tương đối $< 2\%$ giữa Top-$64$ Forward KL và Full-vocab KL cùng cô lập hộp cát `python -I` + `RLIMIT_DATA` có ngưỡng cắt `timeout = 3.0s`) đều vượt qua $100\%$; bài chạy thử nghiệm *Smoke Test* trên bài toán số học `Countdown` ($160$ bài train / $40$ bài test, $t = 0 \dots 1$) hoàn tất trong **$37.32\text{ phút}$ (`1.70 CU`)** không phát sinh `OOM` hay `NaN`.
* **Siêu tham số cố định xuyên suốt mọi thí nghiệm:**
  * Sinh mẫu: $K_{\text{train}} = 16$, $K_{\text{test}} = 32$, `temperature = 0.8`, `top_p = 0.95`, `max_new_tokens = 512`, `seed = 42` (cộng dịch chuyển tất định theo thế hệ; toàn bộ các nhánh dùng chung đúng một tệp ứng viên khởi tạo `gen0` từ `Base`).
  * Huấn luyện QLoRA: $r = 16$, $\alpha_{\text{LoRA}} = 32$, `epochs = 2`, `lr = 1e-4` (lịch cosine, warmup $5\%$), `per_device_batch_size = 1`, `grad_accum = 32`, `max_seq_length = 1024`, $\lambda_{\text{reg}} = 10^{-3}$.
  * Tham số `Mirror`: $\lambda_{\text{neg}} = 0.5$, $\beta_{\text{KL}} = 0.1$ ($0.0$ cho `top1` và `naive`), $k_{\text{KL}} = 64$, $\gamma_{\text{rare}} = 1.0$, $w_{\max} = 4.0$, $\eta_{\text{struct}} = 0.5$, ngưỡng trùng cấu trúc $\tau_{\text{dup}} = 0.75$ (Toán) và $0.80$ (Python). *(Nhánh trộn $10\%$ dữ liệu thật `mirror_anchor` được giữ ở trạng thái tắt `n_real_anchors_added = 0` theo đúng thiết kế vì nhánh `top1` chưa xảy ra sụp đổ $\text{Pass@}32$).*

### 3.2. Hai Miền Đánh Giá & Kiểm Toán Trùng Lặp Bề Mặt

1. **Miền Toán học (`Phase 1 — Math`, $t = 0 \dots 3$):**
   * Tập huấn luyện: **$500$ bài** ($250$ `GSM8K` train + $250$ `MATH` mức độ Level 2–4).
   * Tập kiểm thử độc lập: **$200$ bài** ($100$ `GSM8K` test + $100$ `MATH-500`), chấm bằng trình đối sánh biểu thức đại số/phân số chuẩn tắc `MathBenchmarkVerifier`.
2. **Miền Lập trình Python (`Phase 2 — Python`, $t = 0 \dots 5$):**
   * Tập huấn luyện: **$374$ bài `MBPP`** (kèm dòng `assert` đầu tiên trong đề bài để khóa chính xác chữ ký tên hàm).
   * Tập kiểm thử độc lập (*Out-of-Distribution* từ mô tả bài toán sang hoàn thiện hàm): **$164$ bài `HumanEval`**, chấm bằng thực thi mã thực tế trong tiến trình con cô lập.
   * *Kiểm toán trùng lặp n-gram:* Giữa $374$ bài `MBPP` train và $164$ bài `HumanEval` test có **$0$ cặp trùng chính xác** và **$0$ cặp vượt ngưỡng `Jaccard >= 0.55`** (`max_jaccard = 0.3617`).

### 3.3. Giao Thức Thống Kê Khóa Trước: Exact Hurlbert Rarefaction & Delete-1-Group Jackknife

Tỷ lệ $n$-gram phân biệt thô (`valid_d3` = số 3-gram duy nhất / tổng số 3-gram trong các lời giải đúng) bị chệch mạnh theo tổng độ dài văn bản: nhánh nào sinh lời giải ngắn hơn hoặc giải được ít mẫu hơn sẽ có mẫu số nhỏ hơn và làm phồng giả tạo tỷ lệ `distinct-3`. Để triệt tiêu hoàn toàn độ chệch kích thước mẫu và nhiễu lấy mẫu lại:

1. **Exact Hurlbert Rarefaction ở ngân sách cố định $m = 50{,}000$ (`fixed_d3`):** Gọi $N$ là tổng số token 3-gram thu được từ các mẫu sinh trên tập kiểm thử và $N_g$ là tần suất xuất hiện của loại 3-gram thứ $g$. Kỳ vọng chính xác số loại 3-gram phân biệt trong một mẫu con kích thước chuẩn $m = 50{,}000$ rút không hoàn lại (tính trực tiếp qua hàm log-gamma $\ln\Gamma$, **$0$ nhiễu Monte Carlo**) được chuẩn hóa về $[0, 1]$ là:

```math
\mathrm{fixed\_d3}(m) = \frac{1}{m} \sum_{g=1}^{V_3} \left[ 1 - \frac{\binom{N - N_g}{m}}{\binom{N}{m}} \right], \qquad (m = 50{,}000)
```

2. **Delete-1-Group Jackknife chia nhóm xen kẽ ($K = 20$):** Vì `fixed_d3` là hàm thống kê phi tuyến gộp trên toàn bộ tập bài toán, phép bootstrap thông thường dễ làm méo tần suất đồng xuất hiện giữa các bài. Tập đề bài kiểm thử được sắp xếp cố định theo `problem_id` và chia xen kẽ (`[g::20]`) thành $K = 20$ nhóm cân bằng độ khó. Gọi $\Delta_{(-k)}$ là hiệu số chỉ số giữa hai nhánh khi bỏ nhóm thứ $k$ ra khỏi tập đánh giá; sai số chuẩn Jackknife và khoảng tin cậy $95\%$ phân phối Student-$t$ ($df = 19$, $t_{0.975, 19} = 2.093024$) được tính bằng:

```math
\mathrm{SE}_{\mathrm{JK}} = \sqrt{\frac{K - 1}{K} \sum_{k=1}^{K} \left(\Delta_{(-k)} - \bar{\Delta}_{(\cdot)}\right)^2}, \qquad \mathrm{CI}_{95\%} = \hat{\Delta} \pm 2.093024 \cdot \mathrm{SE}_{\mathrm{JK}}
```

3. **Ngưỡng phán quyết khóa trước:** Một ưu thế đa dạng chỉ được công nhận là có giá trị độc lập (`MIRROR_HAS_INDEPENDENT_VALUE`) trên phép thử chính (`math_t3`, `python_t3`) khi `Mirror + WiSE 0.5` vượt **cả** `Top-1 + WiSE 0.5` **lẫn** `Naive + WiSE 0.5` từ **$\Delta \ge +0.015$** trở lên với cận dưới $\text{CI}_{95\%} > 0$, đồng thời không làm suy giảm $\text{Pass@}32$ hay $\text{Pass@}1$.

---

## 4. Kết Quả Thực Nghiệm Toàn Diện

### 4.1. Quỹ Đạo Tiến Hóa Trên Miền Toán Học (`GSM8K` + `MATH-500`, $t = 0 \dots 3$)

Bảng 1 trình bày toàn bộ tiến trình $4$ thế hệ trên $200$ bài kiểm thử Toán học ($K_{\text{test}} = 32$ mẫu/bài).

**Bảng 1:** Kết quả thực nghiệm trên miền Toán học (`Qwen2.5-7B-Instruct`, $200$ bài test = $100$ GSM8K + $100$ MATH-500).

| Nhánh / Thế hệ | Pass@1 | Pass@16 | **Pass@32** (Số bài) | GSM8K / MATH (Pass@32) | Số cụm đúng TB | `valid_d3` (thô) | **`fixed_d3` ($50\text{k}$)** | ESS (Train) | Held-out Tail PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`t=0 Base` ($\pi_0$)** | 65.23% | 81.84% | **84.50%** (169/200) | 99% / 70% | 3.730 | 0.1952 | **0.6457** | 3.669 | — |
| `t=1 naive` | 65.70% | 82.72% | 85.50% | — | 3.550 | 0.1745 | — | 3.448 | 4.1044 |
| `t=2 naive` | 64.97% | 83.50% | 87.00% | — | 3.630 | 0.1740 | — | 3.464 | 3.8797 |
| `t=3 naive` | 66.00% | 82.15% | 84.00% (168/200) | 98% / 70% | 3.545 | 0.1667 | 0.6255 | 3.396 | 3.8547 |
| **`t=3 naive + WiSE 0.5`** | 65.91% | 82.45% | **84.00%** (168/200) | 98% / 70% | 3.555 | 0.1685 | **0.6263** | 3.430 | — |
| `t=1 top1` | 65.22% | 83.19% | 86.50% | — | 3.580 | 0.1640 | — | 3.367 | 4.7061 |
| `t=2 top1` | 66.05% | 81.90% | 84.50% | — | 3.280 | 0.1436 | — | 3.261 | 4.5871 |
| `t=3 top1` | 66.41% | 84.00% | 86.50% (173/200) | 100% / 73% | 3.260 | 0.1343 | 0.5947 | 3.026 | 4.4173 |
| **`t=3 top1 + WiSE 0.5`** | 65.98% | 83.14% | **85.50%** (171/200) | 100% / 71% | 3.440 | 0.1538 | **0.6138** | 3.395 | — |
| `t=1 mirror` | 65.83% | 83.45% | 87.00% | — | 3.555 | 0.1750 | — | 3.351 | 4.0222 |
| `t=2 mirror` | 65.50% | 82.54% | 84.50% | — | 3.495 | 0.1630 | — | 3.391 | 3.7008 |
| `t=3 mirror` | 65.62% | 83.02% | 86.00% (172/200) | 99% / 73% | 3.520 | 0.1681 | 0.6251 | 3.382 | **3.6751** |
| **`t=3 mirror + WiSE 0.5`** | 65.77% | 83.21% | **86.00%** (172/200) | 99% / 73% | **3.580** | **0.1775** | **0.6329** | 3.353 | — |

**Nhận xét cơ học trên miền Toán:**
* Về mặt hình thái phân phối, hiện tượng co hẹp của `top1` diễn ra đúng như lý thuyết dự báo: ở $t=3$, `top1` làm giảm `fixed_d3` từ `0.6457` (`Base`) xuống `0.5947`, kéo số cụm lời giải đúng trung bình từ `3.730` xuống `3.260`, và đẩy `Held-out Tail Perplexity` lên cao hơn hẳn so với `mirror` (`4.4173` so với `3.6751`).
* Tuy nhiên, sự co hẹp đa dạng này **không dẫn tới sụp đổ năng lực giải bài**: $\text{Pass@}32$ của `top1` ở $t=3$ vẫn đạt `86.50%` ($173/200$ bài), nhỉnh nhẹ không có ý nghĩa thống kê so với `Base` (`84.50%`, $169/200$ bài) và tương đương `mirror` (`86.00%`, $172/200$ bài).

---

### 4.2. Quỹ Đạo Tiến Hóa Dài Hạn Trên Miền Lập Trình Python (`MBPP` $\to$ `HumanEval`, $t = 0 \dots 5$)

Để kiểm tra xem liệu $3$ thế hệ có phải là quá ngắn để quan sát sự sụp đổ $\text{Pass@}32$ hay không, thí nghiệm trên miền Lập trình Python được kéo dài lên tới **$5$ thế hệ** cho hai nhánh đối kháng chính (`top1` và `mirror`).

**Bảng 2:** Kết quả thực nghiệm trên miền Lập trình Python (`Qwen2.5-7B-Instruct`, train trên $374$ bài MBPP, test trên $164$ bài HumanEval với $K_{\text{test}} = 32$).

| Nhánh / Thế hệ | Test Pass@1 | Test Pass@16 | **Test Pass@32** (Số bài) | Số cụm AST đúng | `valid_d3` ($\Delta$ vs Base) | **`fixed_d3` ($50\text{k}$)** | Held-out Tail PPL | Train MBPP Pass@32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`t=0 Base` ($\pi_0$)** | 78.60% | 93.16% | **94.51%** (155/164) | 2.482 | 0.1089 (—) | **0.4451** | — | 86.90% |
| `t=1 naive` | 77.40% | 92.75% | 93.29% (153/164) | 2.933 | 0.1103 | — | 1.4680 | 86.90% |
| `t=2 naive` | 77.71% | 92.90% | 93.90% (154/164) | 2.945 | 0.1094 | — | 1.4802 | 86.10% |
| `t=3 naive` | 77.59% | 93.02% | 94.51% (155/164) | 2.866 | 0.1020 | 0.4491 | 1.4740 | **85.83%** |
| **`t=3 naive + WiSE 0.5`** | 77.90% | 92.80% | **93.90%** (154/164) | 2.860 | 0.1053 | **0.4468** | — | — |
| `t=1 top1` | 77.19% | 92.41% | 93.29% (153/164) | 2.890 | 0.1104 | — | 1.4484 | 86.90% |
| `t=2 top1` | 77.15% | 92.28% | 93.29% (153/164) | 2.957 | 0.0858 | — | 1.4364 | 88.24% |
| `t=3 top1` | 77.48% | 92.02% | 92.68% (152/164) | 2.890 | 0.0808 | 0.4007 | 1.4333 | 88.50% |
| **`t=3 top1 + WiSE 0.5`** | 77.74% | 92.78% | **94.51%** (155/164) | 2.927 | 0.0892 | **0.4091** | — | — |
| `t=4 top1` | 77.74% | 91.80% | 92.68% (152/164) | 2.909 | 0.0800 | — | 1.4285 | 88.77% |
| `t=5 top1` | 78.14% | 92.13% | 93.29% (153/164) | 2.835 | 0.0809 (**-25.7%**) | 0.4025 | 1.4495 | 87.97% |
| **`t=5 top1 + WiSE 0.5`** | 77.57% | 92.53% | **93.29%** (153/164) | 2.817 | 0.0903 (-17.1%) | **0.4137** | — | — |
| `t=1 mirror` | 78.41% | 92.26% | 93.29% (153/164) | 2.841 | 0.1126 | — | 1.4594 | 86.90% |
| `t=2 mirror` | 78.20% | 92.47% | 93.29% (153/164) | 2.787 | 0.1048 | — | 1.4610 | 87.70% |
| `t=3 mirror` | 77.61% | 92.11% | 93.29% (153/164) | 2.780 | 0.1039 | 0.4534 | 1.4462 | 89.30% |
| **`t=3 mirror + WiSE 0.5`** | 77.88% | 92.52% | **93.90%** (154/164) | 2.829 | 0.1090 | **0.4498** | — | — |
| `t=4 mirror` | 77.61% | 92.14% | 93.29% (153/164) | 2.866 | 0.1058 | — | 1.4454 | 89.04% |
| `t=5 mirror` | 77.80% | 91.51% | 92.07% (151/164) | 2.927 | 0.1036 (-4.9%) | 0.4578 | 1.4435 | 88.77% |
| **`t=5 mirror + WiSE 0.5`** | **78.20%** | **92.47%** | **93.29%** (153/164) | 2.823 | **0.1087 (-0.2%)** | **0.4535** | — | — |

**Nhận xét cơ học trên miền Python:**
* Tại $t=5$, nhánh `top1` mất tới **`-25.7%`** chỉ số `valid_d3` (từ `0.1089` xuống `0.0809`) và tụt `fixed_d3` từ `0.4451` xuống `0.4025`, trong khi `mirror + WiSE 0.5` giữ `valid_d3` gần như nguyên vẹn tuyệt đối (**`-0.2%`**, `0.1087`) và nâng nhẹ `fixed_d3` lên `0.4535`.
* Trên tập huấn luyện `MBPP`, cả `top1` và `mirror` đều cải thiện $\text{Pass@}32$ so với `Base` (`86.90%` $\to$ `88.50%` và `89.30%` ở $t=3$), trong khi `naive` (không lọc bằng Verifier) suy giảm dần xuống `85.83%`.
* Dù vậy, trên tập kiểm thử độc lập `HumanEval`, cả `top1 + WiSE 0.5` và `mirror + WiSE 0.5` ở $t=5$ đều dừng ở chính xác **`93.29%` ($153/164$ bài)** — bác bỏ trực diện Giả thuyết H1.

---

### 4.3. Kiểm Định Công Bằng Khóa Trước (`WiSE-FT 0.5`) & Phân Tích Cặp Lệch McNemar

Trước khi chạy 5 tác vụ đánh giá GPU cho bài kiểm định công bằng (`118.14 phút`, $0$ phút huấn luyện thêm), cổng hiệu chuẩn trên CPU xác nhận hàm Exact Hurlbert Rarefaction khớp tuyệt đối với các kết quả chẩn đoán trước đó tới sai số $< 7 \times 10^{-4}$ (`math gen3`: `0.6330` vs `0.632868`, $|\text{diff}| = 0.000132$; `python gen3`: `0.4494` vs `0.449772`, $|\text{diff}| = 0.000372$; `python gen5`: `0.4528` vs `0.453455`, $|\text{diff}| = 0.000655$).

**Bảng 3A:** Kết quả Kiểm định công bằng khóa trước khi cả hai vế cùng áp dụng `WiSE-FT 0.5` (ngưỡng quyết định $\Delta_{\mathrm{fixed\_d3}} = 0.015$, Jackknife $K = 20$, $df = 19$).

| Phép thử (Vai trò) | Đối chứng (cùng `WiSE 0.5`) | `fixed_d3` (`Mirror` vs Đối chứng) | Hiệu `diff` (`95% Jackknife CI`, SE, $p$) | $\Delta\text{Pass@}32$ (`95% CI`, McNemar $p$) | $\Delta\text{Pass@}1$ (`95% CI`) | Phán quyết thành phần |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Math `t=3`** *(Chính)* | `top1 + WiSE 0.5` | `0.6329` vs `0.6138` | **`+0.0191`** (`[+0.0156, +0.0227]`, SE `0.0017`, $p < 10^{-6}$) | `+0.50 pp` (`[-2.00, +3.00]`, $p=1.000$) | `-0.22 pp` (`[-0.97, +0.53]`) | Đạt vượt `top1` |
| **Math `t=3`** *(Chính)* | `naive + WiSE 0.5` | `0.6329` vs `0.6263` | **`+0.0065`** (`[+0.0036, +0.0095]`, SE `0.0014`, $p = 0.00015$) | `+2.00 pp` (`[-0.50, +5.00]`, $p=0.289$) | `-0.14 pp` (`[-1.27, +0.97]`) | Dưới ngưỡng `0.015` $\to$ **`SMALL_OR_UNCLEAR`** |
| **Python `t=3`** *(Chính)* | `top1 + WiSE 0.5` | `0.4498` vs `0.4091` | **`+0.0406`** (`[+0.0347, +0.0465]`, SE `0.0028`, $p < 10^{-6}$) | `-0.61 pp` (`[-3.05, +1.22]`, $p=1.000$) | `+0.13 pp` (`[-0.57, +0.88]`) | Đạt vượt `top1` |
| **Python `t=3`** *(Chính)* | `naive + WiSE 0.5` | `0.4498` vs `0.4468` | **`+0.0030`** (`[+0.0010, +0.0049]`, SE `0.0009`, $p = 0.0048$) | `0.00 pp` (`[0.00, 0.00]`, $p=1.000$) | `-0.02 pp` (`[-0.76, +0.72]`) | Dưới ngưỡng `0.015` $\to$ **`SMALL_OR_UNCLEAR`** |
| **Python `t=5`** *(Bổ trợ)* | `top1 + WiSE 0.5` | `0.4535` vs `0.4137` | **`+0.0398`** (`[+0.0345, +0.0451]`, SE `0.0025`, $p < 10^{-6}$) | `0.00 pp` (`[-1.83, +1.83]`, $p=1.000$) | `+0.63 pp` (`[-0.36, +1.66]`) | `MIRROR_HAS_INDEPENDENT_VALUE` *(so với `top1`)* |

Để loại trừ khả năng các con số trung bình $\text{Pass@}32$ che khuất sự hoán đổi bài giải được ở cấp độ từng đề bài, Bảng 3B liệt kê toàn bộ $17$ phép kiểm định chính xác hai phía McNemar trên sự kiện nhị phân $c_i \ge 1$ (bài toán $i$ có ít nhất $1$ lời giải đúng trong $32$ lần lấy mẫu). Quy ước chiều **`A vs B`**: $b$ là số bài chỉ nhánh A giải được, $c$ là số bài chỉ nhánh B giải được.

**Bảng 3B:** Phân tích toàn diện cặp lệch McNemar $(b, c)$ trên tập kiểm thử Toán ($200$ bài) và Python ($164$ bài).

| Miền & Thế hệ | Cặp đối chiếu (`Nhánh A` vs `Nhánh B`) | Số bài giải được (`A` vs `B`) | Cặp lệch $(b, c)$ | $p$-value (McNemar 2 phía) |
| :--- | :--- | :---: | :---: | :---: |
| **Math `t=3`** | `mirror` vs `top1` | 172 vs 173 (/200) | `(1, 2)` | `1.0000` |
| **Math `t=3`** | `mirror` vs `naive` | 172 vs 168 (/200) | `(6, 2)` | `0.2891` |
| **Math `t=3`** | `mirror + WiSE 0.5` vs `top1` *(chưa WiSE)* | 172 vs 173 (/200) | `(2, 3)` | `1.0000` |
| **Math `t=3`** | `mirror + WiSE 0.5` vs `naive` *(chưa WiSE)* | 172 vs 168 (/200) | `(6, 2)` | `0.2891` |
| **Math `t=3`** | `mirror + WiSE 0.5` vs `mirror` | 172 vs 172 (/200) | `(3, 3)` | `1.0000` |
| **Math `t=3` *(Công bằng)*** | **`mirror + WiSE 0.5` vs `top1 + WiSE 0.5`** | **172 vs 171 (/200)** | **`(4, 3)`** | **`1.0000`** |
| **Math `t=3` *(Công bằng)*** | **`mirror + WiSE 0.5` vs `naive + WiSE 0.5`** | **172 vs 168 (/200)** | **`(6, 2)`** | **`0.2891`** |
| **Python `t=3`** | `mirror` vs `top1` | 153 vs 152 (/164) | `(1, 0)` | `1.0000` |
| **Python `t=3`** | `mirror` vs `naive` | 153 vs 155 (/164) | `(0, 2)` | `0.5000` |
| **Python `t=3`** | `mirror + WiSE 0.5` vs `top1` *(chưa WiSE)* | 154 vs 152 (/164) | `(3, 1)` | `0.6250` |
| **Python `t=3`** | `mirror + WiSE 0.5` vs `naive` *(chưa WiSE)* | 154 vs 155 (/164) | `(0, 1)` | `1.0000` |
| **Python `t=3`** | `mirror + WiSE 0.5` vs `mirror` | 154 vs 153 (/164) | `(2, 1)` | `1.0000` |
| **Python `t=3` *(Công bằng)*** | **`mirror + WiSE 0.5` vs `top1 + WiSE 0.5`** | **154 vs 155 (/164)** | **`(1, 2)`** | **`1.0000`** |
| **Python `t=3` *(Công bằng)*** | **`mirror + WiSE 0.5` vs `naive + WiSE 0.5`** | **154 vs 154 (/164)** | **`(0, 0)`** | **`1.0000`** |
| **Python `t=5`** | `mirror` vs `top1` | 151 vs 153 (/164) | `(0, 2)` | `0.5000` |
| **Python `t=5`** | `mirror + WiSE 0.5` vs `top1` *(chưa WiSE)* | 153 vs 153 (/164) | `(1, 1)` | `1.0000` |
| **Python `t=5` *(Công bằng)*** | **`mirror + WiSE 0.5` vs `top1 + WiSE 0.5`** | **153 vs 153 (/164)** | **`(1, 1)`** | **`1.0000`** |

Sự thật từ Bảng 3B rất dứt khoát: trên Python `t=3`, tập $154/164$ bài giải được của `mirror + WiSE 0.5` và `naive + WiSE 0.5` trùng khớp tuyệt đối tới từng bài một (`(b, c) = (0, 0)`), còn ở Python `t=5` sự khác biệt giữa `mirror + WiSE 0.5` và `top1 + WiSE 0.5` chỉ đúng $1$ bài đổi chiều (`(1, 1)`).

---

## 5. Giải Thích Cơ Chế: Vì Sao QLoRA Hạng Thấp Kháng Sụp Đổ $\text{Pass@}32$?

Việc độ đa dạng bề mặt của `Verified Top-1` sụt giảm mạnh (`-25.7%` `valid_d3` ở Python $t=5$, `fixed_d3` giảm sâu trên cả Toán và Python) nhưng $\text{Pass@}32$ hoàn toàn không sụp đổ có thể được lý giải bởi ba yếu tố cấu trúc trong thiết lập thực nghiệm:

1. **Hiệu ứng Neo Cấu Trúc từ Xương Sống Đóng Băng & Hạng LoRA Thấp (*Low-Rank Reset-from-Base Anchoring*):** Khác với các nghiên cứu *Model Collapse* kinh điển thường cập nhật toàn bộ tham số mô hình (*Full Fine-Tuning*) nối tiếp từ $\theta^{(t-1)} \to \theta^{(t)}$, thiết lập của chúng tôi giữ đóng băng $100\%$ mô hình nền 4-bit và chỉ học một ma trận nhiễu hạng thấp $r = 16$ ($\sim 0.52\%$ tham số) trong $2$ epoch khởi tạo lại từ $\pi_{\text{base}}$ ở mỗi thế hệ. Không gian con hạng $16$ đủ sức bẻ phong cách diễn đạt về khuôn mẫu lời giải ngắn gọn của $y^+$ (làm giảm mạnh đa dạng 3-gram bề mặt), nhưng không đủ bậc tự do để xóa bỏ các mạch suy luận toán/lập trình cốt lõi đã nằm sâu trong trọng số đóng băng của $\pi_{\text{base}}$.
2. **Vai trò Chặn Phản Phệ của Bộ Kiểm Chứng Tất Định $100\%$:** Trong tự huấn luyện không có bộ kiểm chứng (`Naive`), các lỗi sai ngẫu nhiên có nguy cơ tự khuếch đại qua từng vòng (thể hiện qua việc $\text{Pass@}32$ trên tập train `MBPP` của `naive` giảm từ `86.90%` xuống `85.83%`). Ngược lại, khi bộ kiểm chứng toán/unit-test có độ chính xác tuyệt đối $100\%$, nhánh `Verified Top-1` không bao giờ nạp nhãn sai vào gradient; nó chỉ thu hẹp *cách trình bày* lời giải đúng chứ không làm nhiễm độc *tính đúng đắn* của tri thức.
3. **Sự Hội Tụ Giữa `Naive + WiSE 0.5` và `Mirror + WiSE 0.5`:** Nhánh `Naive` lấy mẫu ngẫu nhiên một ứng viên ở nhiệt độ $T = 0.8$ mà không ép chọn đỉnh phân phối $\arg\max \bar{\ell}$, nên tự nhiên bảo toàn được phương sai từ vựng của mô hình gốc. Trên một mô hình nền vốn đã có độ chính xác khởi đầu rất cao (`65.2%` Pass@1 Toán và `78.6%` Pass@1 Python), phần lớn mẫu ngẫu nhiên vẫn là mẫu hợp lệ, và phép kéo trọng số `WiSE-FT 0.5` ($\alpha = 0.5$) về mô hình nền đã khử gần hết phần nhiễu từ các mẫu sai còn lại — khiến `Naive + WiSE 0.5` đạt độ đa dạng sát nút `Mirror + WiSE 0.5` mà không cần chi phí tính toán của Top-$64$ Forward KL.

---

## 6. Kiểm Toán Thời Lượng & Chi Phí Tính Toán Thực Tế

Để đảm bảo khả năng tái lập và minh bạch hóa chi phí thực nghiệm trên hạ tầng cá nhân (Google Colab Pro NVIDIA L4, tốc độ tiêu thụ thực đo `2.73 CU/giờ`), Bảng 4 ghi nhận nguyên trạng mọi mốc thời gian từ các tệp báo cáo JSON.

**Bảng 4:** Nhật ký thời lượng thực thi và đơn vị tính toán (Compute Units — CU) ghi nhận trực tiếp từ hệ thống.

| Hạng mục / Phiên thực thi | Phạm vi công việc | Thời lượng thực đo | Chi phí CU (`2.73/h`) | Tệp báo cáo nguồn |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 0.5 — Smoke Test** | `Countdown` (`top1` vs `mirror`, $t = 0 \dots 1$) | 37.32 phút | 1.70 CU | Nhật ký Phase 0.5 |
| **Phase 1 — Math *(phiên nối cuối)*** | Chạy chốt lượt cuối (`summary.elapsed_min`)\* | 27.68 phút | 1.26 CU | `phase1_math_FINAL_report.json` |
| **Phase 2 — Python (`Base`)** | Sinh mẫu & chấm `t=0 Base` (train + test) | 31.66 phút | 1.44 CU | `python_gen0_report.json` |
| **Phase 2 — Python (`top1`)** | Chu trình `t=1..3` ($\sim 15.84\text{ phút/đời}$) | 47.53 phút | 2.16 CU | `python_top1_report.json` |
| **Phase 2 — Python (`mirror`)** | Chu trình `t=1..3` ($\sim 22.06\text{ phút/đời}$, gồm Bước 3 Cache KL) | 66.17 phút | 3.01 CU | `python_mirror_vs_top1_report.json` |
| **Phase 2 — Python (`naive`)** | Chu trình `t=1..3` ($\sim 17.52\text{ phút/đời}$) | 52.55 phút | 2.39 CU | `python_3arms_report.json` |
| **Phase 2 — Python *(mở rộng)*** | `top1` ($t=4..5$) + `mirror` ($t=4..5$) + đánh giá `WiSE 0.5` | 92.83 phút | 4.22 CU | `python_t5_top1_vs_mirror_report.json` |
| **Chẩn đoán Thống kê (CPU)** | Tính `fixed_d3` & kiểm định cặp (`step1_diagnostics`) | 0.68 phút | 0.03 CU | `step1_diagnostics_report.json` |
| **Kiểm định Công bằng `WiSE 0.5`** | **Tổng $5$ tác vụ sinh mẫu đánh giá ($0$ huấn luyện)** | **118.14 phút** | **5.38 CU** | `wise0p5_preregistered_fair_test.json` |
| ↳ `math_t3_top1_wise0p5` | Đánh giá $200$ bài Toán ($K=32$) | 27.50 phút | 1.25 CU | `wise0p5_preregistered_fair_test.json` |
| ↳ `math_t3_naive_wise0p5` | Đánh giá $200$ bài Toán ($K=32$) | 24.13 phút | 1.10 CU | `wise0p5_preregistered_fair_test.json` |
| ↳ `python_t3_top1_wise0p5` | Đánh giá $164$ bài Python ($K=32$) | 21.84 phút | 0.99 CU | `wise0p5_preregistered_fair_test.json` |
| ↳ `python_t3_naive_wise0p5` | Đánh giá $164$ bài Python ($K=32$) | 22.41 phút | 1.02 CU | `wise0p5_preregistered_fair_test.json` |
| ↳ `python_t5_top1_wise0p5` | Đánh giá $164$ bài Python ($K=32$) | 21.79 phút | 0.99 CU | `wise0p5_preregistered_fair_test.json` |

*\*Ghi chú minh bạch về nhật ký thời gian:* Do cơ chế tự động tiếp tục (*auto-resume*) của `v3/run_pipeline.py` ghi đè trường `elapsed_min` bằng thời gian của phiên chạy nối cuối cùng, `phase1_math_FINAL_report.json` chỉ lưu thời lượng của lượt chốt cuối (`27.68 phút`) chứ không lưu tổng thời gian tích lũy của các phiên chạy `t=0..2` trước đó trên miền Toán. Trên miền Python (nơi từng nhánh chạy liền mạch), chi phí phụ thêm của `Mirror` (do bước trích xuất đệm Top-$64$ Forward KL và tập mẫu đuôi lớn hơn) được đo chính xác là $+\sim 6.2\text{ phút/thế hệ}$ ($+39\%$) so với `Verified Top-1`.

---

## 7. Phạm Vi & Giới Hạn Khoa Học (*Scope & Limitations*)

Khi trích dẫn hoặc sử dụng kết quả của nghiên cứu biên này, cần đặt trong đúng $5$ giới hạn thực nghiệm sau:

1. **Một họ mô hình và một hạt giống huấn luyện:** Toàn bộ kết quả được đo trên `Qwen2.5-7B-Instruct` với `seed = 42`. Hành vi chuyển pha có thể thay đổi trên các họ mô hình có phân phối khởi đầu phẳng hơn hoặc tỷ lệ giải đúng ban đầu thấp hơn.
2. **Đặc thù của vùng hoạt động `Reset-from-Base QLoRA` + Verifier tất định:** Kết quả âm tính về sự sụp đổ $\text{Pass@}32$ chỉ áp dụng cho chế độ QLoRA hạng thấp khởi tạo lại từ mô hình gốc kèm trình chấm xác định $100\%$. Nghiên cứu này **không** bác bỏ hiện tượng *Model Collapse* trong chế độ *Continual Full Fine-Tuning* (nối tiếp trọng số không quay về nền) hoặc các miền sinh văn bản mở dùng mô hình tự chấm (*LLM-as-a-Judge*).
3. **Bản chất bề mặt của thước đo `fixed_d3`:** Dù Exact Hurlbert Rarefaction ($50{,}000$ 3-grams) loại bỏ hoàn toàn độ chệch độ dài, nó vẫn là thước đo đa dạng từ vựng–cú pháp bề mặt, không đồng nhất hoàn toàn với độ đa dạng chiến lược thuật toán sâu hay khả năng tổng quát hóa khi gặp ràng buộc mới ngoài phân phối.
4. **Phạm vi đối chứng ở thế hệ $t=5$:** Nhánh `naive` chỉ được chạy đến $t=3$ theo lịch kiểm định chính; do đó phép so sánh ở Python $t=5$ chỉ đối chiếu trực tiếp giữa `mirror` và `top1` và được xếp đúng vai trò phép thử bổ trợ.
5. **Giới hạn của kiểm toán trùng lặp n-gram:** Việc `Jaccard < 0.55` (`max = 0.3617`) chỉ xác nhận không có trùng lặp từ vựng bề mặt giữa `MBPP` và `HumanEval`, không chứng minh $0\%$ tương đồng về mặt thuật toán hay mức độ xuất hiện của `HumanEval` trong tập tiền huấn luyện gốc của nhà phát triển mô hình nền.

---

## 8. Kết Luận & Khuyến Nghị Cho Nghiên Cứu Hậu Kiến

Nghiên cứu kiểm nghiệm `v3.0-exp` chứng minh rằng giao thức **Mirror Conservation** thực hiện đúng cơ chế toán học mà nó được thiết kế: bảo vệ thành công độ đa dạng phân phối mẫu sinh và độ phủ vùng đuôi (`Held-out Tail PPL`, `fixed_d3`) trước sự co cụm của `Verified Top-1` với $p < 10^{-6}$, vượt lên trên cả hiệu ứng trộn trọng số `WiSE-FT 0.5`. Tuy nhiên, dưới kỷ luật kiểm định công bằng khóa trước, lợi thế đa dạng này **không chuyển hóa thành ưu thế năng lực giải bài ($\text{Pass@}32$, $\text{Pass@}1$)** bởi bản thân kiến trúc **xương sống 4-bit đóng băng + QLoRA hạng thấp + Verifier tất định** đã là một bức tường tự nhiên ngăn chặn sự sụp đổ năng lực giải bài qua $5$ thế hệ.

Từ kết quả biên này, chúng tôi đúc kết hai bài học phương pháp luận cốt lõi cho cộng đồng nghiên cứu AI thực nghiệm trên ngân sách tính toán giới hạn:

1. **Quy tắc Tiền kiểm Sụp đổ (*Baseline Collapse Pre-Check*):** Trước khi thiết kế hoặc huấn luyện bất kỳ hàm mất mát chống suy thoái nào, bắt buộc kiểm tra nhanh xem đường cơ sở đơn giản (`Top-1` hoặc mô hình nền) **có thực sự tụt giảm hiệu năng $\ge 3\text{–}5$ điểm phần trăm** trên đúng thước đo mục tiêu hay không. Không xây cơ chế cứu hộ ở vùng mà xương sống đóng băng đã tự giữ vững độ ổn định.
2. **Bắt buộc Áp dụng Nội suy Trọng số Đồng đều & Rarefaction Chính xác:** Mọi nghiên cứu về bảo toàn đa dạng trong tự huấn luyện LoRA cần áp dụng công bằng `WiSE-FT` cho tất cả các nhánh đối chứng (bao gồm cả `Naive` và `Top-1`), đồng thời thay thế chỉ số `distinct-n` gộp thô bằng **Exact Hurlbert Rarefaction + Delete-1-Group Jackknife** để tránh nhầm lẫn giữa biến thiên độ dài văn bản với sự bảo toàn đa dạng thực chất.
