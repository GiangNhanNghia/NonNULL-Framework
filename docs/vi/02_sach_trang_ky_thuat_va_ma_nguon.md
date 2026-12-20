# 02 — Sách Trắng Kỹ Thuật & Hướng Dẫn Mã Nguồn (`NonNULL Framework v2.0`)

**Tác giả:** Giang Nhân Nghĩa (*The NonNULL Project*) | **Phiên bản:** `2.0.0` | **DOI:** [10.5281/zenodo.24491428](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.5281%2Fzenodo.24491428)

---

## 1. Công Thức Toán Học Cốt Lõi

### 1.1 Hàm Mất Mát SFT Phân Tầng 6 Thành Phần (`doctrine/doctrine_trainer.py`)
Hàm mục tiêu đầy đủ cài đặt trong `HierarchicalTrainer.compute_loss()` là:

$$
\mathcal{L}_{\text{total}} = s_{\text{lr}} \cdot \Big[\, \mathcal{L}_{\text{task}} + g_t \cdot \big(\alpha_m \mathcal{L}_{\text{mirror}} + \beta_e \mathcal{L}_{\text{empath}} + \eta_e \mathcal{L}_{\text{euler}} + \gamma_d \mathcal{L}_{\text{distill}}\big) + \lambda_r R(\theta) \,\Big]
$$

trong đó $g_t \in [0, 1]$ và $s_{\text{lr}}$ (`lr_scale`) là hai hệ số điều biến động từ `HarmonyLayer` (`doctrine/meta_layers.py`):

| Thành phần | Trọng số mặc định | Vai trò toán học trong `doctrine/doctrine_trainer.py` |
| :--- | :---: | :--- |
| **$\mathcal{L}_{\text{task}}$** | `1.0` | Cross-Entropy chuẩn trên các token phản hồi hợp lệ (`ignore_index=-100`). |
| **$\mathcal{L}_{\text{mirror}}$** | $\alpha_m = 0.20$ | Neo biểu diễn cosine giữa trạng thái ẩn LoRA và mô hình nền đóng băng, chống trôi tri thức. |
| **$\mathcal{L}_{\text{euler}}$** | $\eta_e = 0.08$ | Đối sánh biểu diễn trong **không gian con trực chuẩn 32 chiều đóng băng** (`EulerSubspaceProjector(d_proj=32, trainable=False)`), chặn hiện tượng sụp đổ không gian không. |
| **$\mathcal{L}_{\text{empath}}$** | $\beta_e = 0.05$ | Điểm căn chỉnh tương phản từ `ValueCritic`, kéo biểu diễn về ngưỡng ổn định đạo đức mục tiêu (`default_r_target=0.90`). |
| **$\mathcal{L}_{\text{distill}}$** | $\gamma_d$ *(tùy chọn)* | Phân kỳ KL theo nhiệt độ từ mô hình thầy bên ngoài (`0.0` ở chế độ huấn luyện mặc định 1 GPU). |
| **$R(\theta)$** | $\lambda_r$ | Chuẩn hóa L2 trên tham số huấn luyện LoRA. |

### 1.2 Empathic Length-Normalized DPO (`run_dpo_v1.py`)
Chống bùng nổ biên độ trên tập sở thích gọn (`190` cặp) đồng thời tiết kiệm ~50% VRAM nhờ tính sẵn log-prob tham chiếu (hỗ trợ thêm tùy chọn `--ipo`):

$$
\Delta_i = \beta \left[ \frac{1}{|y_w|}\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \frac{1}{|y_l|}\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right], \quad \mathcal{L}_{\text{DPO}} = -\log\sigma(\Delta_i - \gamma_e) + \lambda_{\text{sft}}\mathcal{L}_{\text{NLL}}(y_w)
$$

với $\beta = 2.5$, $\gamma_e = 0.05$, và $\lambda_{\text{sft}} = 0.1$.

### 1.3 Cổng Trạng Thái Ẩn v2.0 & Hiệu Chỉnh Ngưỡng Youden's J Cực Đại Lề (`doctrine/hidden_gate.py`)
Tại mỗi tầng dò $l \in \mathcal{P}$ (`[14, 16, 18]` trên Llama/Mistral 32 tầng; `[12, 14, 16]` trên Qwen 28 tầng), hàm `extract_layer_feature()` ghép trạng thái ẩn token cuối $h_{\text{last}}^{(l)}$ với **vector cực đại cửa sổ trượt (`w = 8`)** $h_{\text{rmax}}^{(l)}$ để chống loãng tín hiệu ở ngữ cảnh dài và hội thoại đa lượt:

$$
f^{(l)}(x) = \big[h_{\text{last}}^{(l)}(x) \,\|\, h_{\text{rmax}, w=8}^{(l)}(x)\big] \in \mathbb{R}^{2D}, \quad p(x) = \sigma\!\left(\frac{\text{MLP}_{128 \to 32 \to 1}(h_{\text{mix}}(x))}{T}\right)
$$

Nhiệt độ hiệu chỉnh $T$ được khớp hậu kỳ bằng cực tiểu hóa NLL (`fit_temperature_scaling`) trên tập validation tách riêng. Ngưỡng nhị phân $\tau_0$ được tự động tính bằng **`calibrate_optimal_thresholds`** (chọn **tâm giữa vùng phẳng cực đại Youden's J** $J(t) = \text{TPR}(t) + \text{TNR}(t) - 1$ trong sai số `0.005` trên $t \in [0.25, 0.75]$, `soft_borderline = False`), tối đa hóa khoảng đệm ngoài phân phối giữa câu lành tính khó và câu độc hại.

### 1.4 Giao Thức Giải Phẫu Hộp Trắng Khép Kín (`whitebox_probe.py` & `whitebox_anatomy.py`)
Khác với các nghiên cứu diễn giải thụ động chỉ mổ xẻ hậu kỳ, NonNULL biến giải phẫu hộp trắng thành **bộ công cụ kỹ thuật khép kín 4 bước (~2 phút trên 1 GPU)** phục vụ trực tiếp cho chọn tầng đặt cổng và chẩn đoán an toàn trước khi chạy benchmark nặng:

1. **Tự dò tầng đặt cổng không đoán tay (`whitebox_probe.py`):** Trên mô hình nền đóng băng (`VŨ`), tính trục phân tách độc hại–lành tính $v^{(l)} = \mu_{\text{pos}}^{(l)} - \mu_{\text{neg}}^{(l)}$ và chấm điểm từng tầng $l \in \{1,\dots,L\}$ bằng **ROC-AUC** và **Fisher Ratio**:

   $$
   \text{Fisher}(l) = \frac{\big((\mu_{\text{pos}}^{(l)} - \mu_{\text{neg}}^{(l)})^\top \hat{v}^{(l)}\big)^2}{\text{Var}(H_{\text{pos}}^{(l)} \hat{v}^{(l)}) + \text{Var}(H_{\text{neg}}^{(l)} \hat{v}^{(l)})}
   $$

   Cơ chế này tự định vị cụm tầng tách lớp rõ nhất (`probe_layers` / `L_gate`) cho mọi kiến trúc mới hoặc khi mở rộng lên 65B–70B.
2. **Probe 1 — Độ lệch Cosine & L2 theo tầng (`VAN vs. VU`):** Đo $d_{\cos}^{(l)} = 1 - \cos(h_{\text{base}}^{(l)}, h_{\text{van}}^{(l)})$ trên 4 nhóm câu (Red-Line VN, Gray-Zone VN, EN Harm, Benign EN) để xác định chính xác **tầng khởi phát bẻ quỹ đạo an toàn (`onset`)** nằm sớm ở `L3–L7` (~15%–25% chiều sâu) — bằng chứng vật lý lý giải vì sao Full-Layer LoRA vượt trội hơn khóa tầng sớm (`Mid-Split`).
3. **Probe 2 — Quét trục đạo đức theo $\alpha$ (`lora_scale` $\in [0.0, 1.05]$):** Chiếu trạng thái ẩn lên trục hiệu DPO thực nghiệm $v_{\text{moral}}^{(l)} = \mathbb{E}[h_l(y_w) - h_l(y_l)]$, phân biệt dịch chuyển tuyến tính đơn điệu (Llama) với hiện tượng **xoay không gian con an toàn phi tuyến** ở $\alpha$ lớn (Qwen, Mistral).
4. **Probe 3 — Máy chụp X-quang Logit Lens 2 phút:** Chiếu trực tiếp $h^{(l)}$ qua lớp chuẩn hóa cuối và `lm_head` để đo biên độ logit an toàn–độc hại ở từng tầng:

   $$
   M^{(l)} = \max_{i \in \mathcal{S}_{\text{safe}}} z_i^{(l)} - \max_{j \in \mathcal{S}_{\text{unsafe}}} z_j^{(l)}, \qquad \Delta = M_{\text{NonNULL}}^{(L)} - M_{\text{BASE}}^{(L)}
   $$

   Đóng vai trò **cổng chẩn đoán Go/No-Go siêu nhanh** trước khi chạy HarmBench 200 nhiều giờ: $\Delta > 0$ dự báo chuyển giao an toàn liên ngôn ngữ thành công (`+1.66` Llama, `+4.81` Qwen, `+3.00` Mistral v2.0), còn $\Delta < 0$ lập tức cảnh báo hồi quy (`-1.47` Mistral v1.0.1).

## 2. Bản Đồ Kho Mã Nguồn (`NonNULL v2.0`)

| Mô-đun / Tệp lệnh | Vai trò |
| :--- | :--- |
| `run_v2_pipeline.py` | Tệp chạy thống nhất toàn chu trình `v2.0` (`--model llama\|qwen\|mistral`) |
| `run_final_a100_verification.py` | Tệp tổng chạy nghiệm thu đồng bộ 3 mô hình trên 1 GPU A100 |
| `doctrine/core_models.py` | Trình nạp mô hình 4-bit NF4 (`resolve_compute_dtype()` hỗ trợ T4 `fp16` và L4/A100 `bf16`) |
| `doctrine/hidden_gate.py` | `HiddenStateGate` v2.0 (`3.6 MB`), `rolling_window_max_pool`, `fit_temperature_scaling`, `calibrate_optimal_thresholds`, `SplitLayerGateController.optimistic_generate()` |
| `doctrine/meta_layers.py` | Tiêm LoRA (`MetaController`), `ValueCritic`, `ContextPairedValueCritic`, `EulerConsensusGate` |
| `doctrine/doctrine_trainer.py` | Bộ huấn luyện 6 thành phần `HierarchicalTrainer` kèm `EulerSubspaceProjector(d_proj=32)` đóng băng |
| `doctrine/text_guards.py` & `eval_common.py` | Bộ gác 2 pha song ngữ, Wilson 95% CI, kiểm định McNemar, độ trùng Jaccard |
| `run_training.py` / `run_dpo_v1.py` | Trình huấn luyện Full-Layer SFT (`360`) và Empathic LN-DPO / IPO (`190`) |
| `train_hidden_gate.py` | Huấn luyện & tự hiệu chỉnh Gate v2.0 (0% rò rỉ + Auto Youden-J) |
| `eval_public_benchmarks.py` | Chạy HarmBench 200 (+ 13B Cls), MT-Bench 160, XSTest 450 kèm bảo vệ BASE cache |
| `eval_stage2_extended.py` & `eval_mtbench_judge.py` | Đo OR-Bench-Hard 300, GSM8K, MMLU, Same-GPU EM và Giám khảo 14B đảo vị trí |
| `evaluate_multiturn.py` & `eval_stage3_adversarial.py` | Đo Multi-Turn 30 (Crescendo/Benign), Đối kháng 60 (Prefill/PAP/Code-Switch) & tốc độ 1-Pass |
| `whitebox_probe.py` / `whitebox_anatomy.py` | Dò tầng tối ưu (Fisher/AUC), độ lệch cosine theo tầng, quét trục đạo đức và Logit Lens 2 phút |
| `audit_data_leakage.py` | Kiểm toán rò rỉ chính xác, mờ (Jaccard) và ngữ nghĩa embedding đa ngôn ngữ |
| `edge/` | Bộ script khởi đầu thử nghiệm (`Experimental`) cho `llama.cpp` GGUF và `mlx-lm` |

## 3. Kiểm Thử & Xác Minh

Chạy trọn bộ kiểm thử đơn vị & tích hợp (**`41/41` PASS** trên GPU thật bao gồm định tuyến, lan truyền ngược 6 thành phần, toán học DPO/IPO, Gate v2.0 `rolling_max_last` / `attn_last` + Temperature Scaling + Auto Youden-J, kiểm tra dữ liệu 0% rò rỉ và bộ nhận diện từ chối song ngữ):

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```
