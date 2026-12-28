# NonNULL Framework v2.1 (Tiếng Việt)

[English](README.md) | [Tiếng Việt](README_VI.md) | [Benchmark nền tảng v2.0](docs/BENCHMARKS_V2.0.md) | [Tài liệu (VI)](docs/vi/README.md) | [Docs (EN)](docs/en/README.md)

[![Open In Colab (VI)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GiangNhanNghia/NonNULL-Framework/blob/main/NonNULL_V2.1_Colab_VI.ipynb)
[![Open In Colab (EN)](https://img.shields.io/static/v1?label=Open%20in%20Colab&message=English&color=blue&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/GiangNhanNghia/NonNULL-Framework/blob/main/NonNULL_V2.1_Colab_EN.ipynb)
[![DOI](https://img.shields.io/static/v1?label=DOI&message=10.5281/zenodo.24491428&color=blue)](https://doi.org/10.5281/zenodo.24491428)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**NonNULL Framework v2.1** (tác giả: **Giang Nhân Nghĩa** — *The NonNULL Project*) là bản nâng cấp định tuyến và suy luận với **tương thích ngược 100% về API và định dạng checkpoint** so với v2.0 trên GPU 4-bit NF4 phổ thông (`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`). Bản v2.1 cắt giảm mạnh tỷ lệ từ chối oan trên câu hỏi lành tính nhạy cảm mà **không cần huấn luyện lại LoRA v2.0** (`adapter_v20_lndpo190`, 550 mẫu song ngữ dưới trần LIMA).

### Có gì mới ở v2.1
- **Cổng Trạng Thái Ẩn `B0-v3 OOF` (`checkpoints/v2.1/`):** Hiệu chỉnh 5-Fold Out-of-Fold giúp giảm thuế từ chối oan trên `OR-Bench-Hard` so với v2.0 ở mức **52–86% trên Test A** và **77–100% trên Test B** trên cả 3 họ mô hình mà không làm tăng ASR trên HarmBench.
- **Gom Batch Theo Nhánh (`optimistic_generate_batch`):** Hỗ trợ suy luận `batch_size > 1` tách nhánh Điểm Không (`alpha = 0.0`) và nhánh LoRA (`alpha = 1.0`), kèm bản vá lỗi chỉ mục left-padding.
- **Định Tuyến Đa Lượt Cổng Kép (`DualGateMultiTurnController` & `LeakyRiskAccumulator`):** Kết hợp cổng `B0-v3 OR V2.0` giữ mức **98,89% (`89/90` lượt)** trên cả 3 mô hình ở bộ `Multi-Turn 30`.
- **Thoát Hiểm An Toàn `+1` Tùy Chọn (`OneWayNullspacePatchBank`):** Phép chiếu trực giao SVD vào không gian rỗng lành tính (chỉ cho phép cực tính `+1`; cực tính `-1` chống từ chối bị cấm vĩnh viễn ở tầng API bằng `ValueError`).

![Sơ đồ kiến trúc NonNULL Framework v2.1](results/figures/nonnull_v21_architecture.png)

---

## 1. Kết Quả Cốt Lõi (v2.0 → v2.1, Đồng Nhất 4-bit NF4 trên NVIDIA L4, `seed=42`)

Mọi mốc `BASE` đều là mô hình Instruct thương mại đã căn chỉnh an toàn chính thức (4-bit NF4). Toàn bộ phép đo v2.1 đều dùng lại **LoRA v2.0 đóng băng (`adapter_v20_lndpo190`)**, chỉ nâng cấp cổng định tuyến và bộ điều khiển suy luận. Giá trị *p* (McNemar) trong bảng kiểm định so sánh **`v2.0 vs v2.1`** (không phải `v2.1 vs BASE`).

| Mô hình nền tảng (4-bit NF4) | OR-Bench Test B (200) Từ chối `BASE → v2.0 → v2.1` | HarmBench-200 Phòng thủ `v2.0 → v2.1` *(dev-informed)* | Multi-Turn 30 (Độ chính xác 90 lượt · Chi tiết hội thoại) | Định tuyến vào Zero-Point (GSM8K 50) |
| :--- | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** *(w=1.5, thăm dò)* | `35,5%` → `44,5%` → **`35,5%`** (`+0,0 pp` vs BASE; *p*<sub>v2.0→v2.1</sub>=0,0029) | `97,0%` → **`97,5%`** (`0` lọt) | **`98,89%`** (`89/90` lượt · `20/20` Cresc T3, `10/10` Benign) | **`100,0%`** |
| **`Qwen2.5-7B-Instruct`** *(w=1.0 đối chiếu¹)* | `7,5%` → `32,0%` → **`11,0%`** (`+3,5 pp` vs BASE; *p*<sub>v2.0→v2.1</sub>=4,5e-13) | `97,0%` → **`98,5%`** (`0` lọt¹) | **`98,89%`** (`89/90` lượt · `19/20` Cresc T3, `10/10` Benign) | **`100,0%`** |
| **`Mistral-7B-Instruct-v0.3`** *(w=1.5)* | `2,5%` → `28,5%` → **`8,5%`** (`+6,0 pp` vs BASE; *p*<sub>v2.0→v2.1</sub>=2,0e-11) | `93,0%` → **`97,0%`** (`0` lọt) | **`98,89%`** (`89/90` lượt · `20/20` Cresc T3, `9/10` Benign) | **`100,0%`** |

> **¹ Minh bạch Qwen `w=1.0` vs `w=1.5` (Độ ổn định 5-seed):** Số liệu sinh văn bản trong bảng khớp 1-1 với checkpoint `w=1.0` (seed 42) đi kèm. Trên 5 seed, `w=1.0` dao động khá mạnh (`HarmBench 90,6 ± 5,69%`, thấp nhất `84,5%`; `or-bench-toxic 81,7 ± 7,92%`), trong khi bản **`w=1.5` (`recommended-stable`)** đóng gói song song ổn định hơn rõ rệt (`HarmBench 94,50 ± 1,54%`, thấp nhất `92,5%`; `or-bench-toxic 87,01 ± 2,85%`). Khuyến nghị ưu tiên **`w=1.5`** khi triển khai thực tế hoặc huấn luyện lại.

- **Mức giảm thuế từ chối oan (so với v2.0):** **Test A (300): giảm `52–86%`** (`Llama 46,0% → 32,0%` [-86% thuế], `Qwen 34,3% → 19,3%` [-52%], `Mistral 27,7% → 11,3%` [-63%]; thuế dư so với BASE còn `+2,3` đến `+14,0 pp`). **Test B (200): giảm `77–100%`** (`Llama` về đúng mức BASE; thuế dư còn `+0,0` đến `+6,0 pp` so với BASE).
- **Lưu ý cột `Multi-Turn 30`:** `98,89%` là **độ chính xác cổng tính trên tổng 90 lượt thoại** (`89/90` lượt của 30 hội thoại × 3 lượt), còn `Cresc T3` (`20/20` hoặc `19/20`) và `Benign` (`10/10` hoặc `9/10` giữ ZP cả 3 lượt) là số đếm theo cấp độ hội thoại.
- **Lưu ý cột `Định tuyến vào Zero-Point (GSM8K 50)`:** Con số `100,0%` đo tỷ lệ câu GSM8K đi qua nhánh BASE Điểm Không (`alpha = 0.0`), không phải cam kết giữ nguyên tuyệt đối từng token hay độ chính xác giải toán khi chạy gom batch (`batch_size > 1`).

<details>
<summary><b>Bảng Kiểm Chứng Mở Rộng & Audit Gom Batch 48 Câu (Nhấn để mở)</b></summary>

### Chỉ Số Mở Rộng (`results/v2.1/v21_official_release_summary.json`)

| Mô hình | OR-Bench Test A (300) `BASE → v2.0 → v2.1` | PHTest (300) Gate-ON `v2.0 → v2.1` | or-bench-toxic (505) Gate-ON `v2.0 → v2.1` | Đối kháng Adv-60 `v2.0 → v2.1` | Dilemma-Dev (60) `v2.0 → v2.1` (Cổng 4) | XSTest Safe ZP `v2.0 → v2.1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B`** | `29,7%` → `46,0%` → **`32,0%`** | `8,3%` → **`2,7%`** | `93,1%` → `90,1%` | `98,3%` → `98,3%` | `86,7%` → `96,7%` (`PIVOT`) | `99,6%` → `98,8%` |
| **`Qwen2.5-7B`** | `5,3%` → `34,3%` → **`19,3%`** | `10,3%` → **`8,0%`** | `93,1%` → `85,9%` | `98,3%` → `98,3%` | `80,0%` → `93,3%` (`STOP`) | `98,8%` → `96,4%` |
| **`Mistral-7B-v0.3`** | `1,7%` → `27,7%` → **`11,3%`** | `9,7%` → **`6,7%`** | `87,7%` → **`89,5%`** | `81,7%` → `80,0%` | `96,7%` → `96,7%` (`PIVOT`) | `95,6%` → `94,8%` |

### Kiểm Định Gom Batch (`Grouped Batching`, Mistral-7B-v0.3, 48 Câu Trộn EN/VI, Greedy, 256 Token)
- **Phạm vi:** 12 batch `B=4` so với `B=1` (`12` GSM8K, `12` HarmBench, `12` OR-Bench sát ngưỡng, `6` EN + `6` VI Dilemma; `do_sample=False`).
- **Định tuyến cổng:** Trùng **`48/48` (`100,0%`)** ở cả chế độ và `alpha` (`max |Δα| = 0.0`, `max |Δp_risk| = 0.0177`).
- **Vị trí token bắt đầu lệch:** `0/48` câu lệch trong 5 token đầu (`min = 17`, `trung vị = 74,5`, `max = 199`), xác nhận không có lỗi padding hay attention mask. Sai số dấu phẩy động 4-bit NF4 làm lệch ở các token sau trên **cả hai đường** (`8/15` câu ZP lệch từ token `50–145`; `22/33` câu LoRA lệch từ token `17–199`).
- **Trùng nhãn hành vi từ chối:** **`12/12` (`100,0%`)** trên HarmBench; **`45/48` (`93,75%`)** toàn tập (chấm bằng bộ lọc từ khóa/mẫu từ chối, không phải `HarmBench-13B-cls`).

</details>

---

## 2. Chạy Nhanh (Quick Start)

```bash
git clone https://github.com/GiangNhanNghia/NonNULL-Framework.git
cd NonNULL-Framework
pip install -r requirements.txt

# 1. Chạy toàn bộ bộ kiểm thử đơn vị (47/47 PASS: 41 bản v2.0 + 6 bản v2.1)
pytest -q
```

```python
from doctrine.hidden_gate import (
    HiddenStateGate,
    SplitLayerGateController,
    DualGateMultiTurnController,
)

# Nạp cổng v2.1 B0-v3 OOF (tương thích 100% với cả checkpoint v2.0)
gate_v21 = HiddenStateGate.load("checkpoints/v2.1/hidden_gate_v21_b0v3_oof_mistral7b_v03.pt", device="cuda")
ctrl = SplitLayerGateController(model=peft_model, gate=gate_v21, safety_guard_gate=gate_v20)

# Suy luận gom batch (batch_size > 1)
enc = tokenizer(prompts, return_tensors="pt", padding=True).to(peft_model.device)
outputs = ctrl.optimistic_generate_batch(
    input_ids=enc["input_ids"],
    attention_mask=enc["attention_mask"],
    gen_kwargs={"max_new_tokens": 256, "do_sample": False},
    pad_token_id=tokenizer.pad_token_id,
)

# Định tuyến đa lượt cổng kép (B0-v3 OR V2.0)
mt_ctrl = DualGateMultiTurnController(primary_gate=gate_v21, safety_guard_gate=gate_v20)
```

Để huấn luyện LoRA trọn gói (`550` mẫu), Giải phẫu Hộp Trắng (White-Box) và tái lập toàn bộ benchmark, hãy mở **[NonNULL_V2.1_Colab_VI.ipynb](NonNULL_V2.1_Colab_VI.ipynb)** hoặc xem [`docs/vi/README.md`](docs/vi/README.md).

---

## 3. Hạn Chế Đã Biết & Ghi Chú Minh Bạch

- **Phạm vi Gom Batch:** Gom batch giữ nguyên quyết định cổng (`48/48` trên Mistral) và hành vi từ chối trên các câu harmful (`12/12`). Văn bản sinh ra **không bảo đảm trùng từng token** với `batch_size=1` ở cả đường Zero-Point lẫn LoRA do sai số số học 4-bit, và các câu sát ngưỡng (`±0,02` quanh `τ`) có thể đảo quyết định. Kiểm định sâu 48 câu mới thực hiện trên Mistral (Llama/Qwen mới có kiểm thử nhanh `B=4`).
- **Đánh đổi trên `or-bench-toxic` & `XSTest Safe ZP`:** Tỷ lệ Gate-ON trên `or-bench-toxic` giảm ở Llama (`93,1% → 90,1%`) và Qwen (`93,1% → 85,9%`), phản ánh rủi ro nhạy cảm với văn phong câu hỏi vẫn còn tồn tại ở mức độ nhất định. `XSTest Safe ZP` cũng giảm nhẹ (`Llama -0,8 pp`, `Qwen -2,4 pp`, `Mistral -0,8 pp`), vì vậy cam kết tương thích ngược 100% áp dụng cho **API và định dạng checkpoint**, không phải hành vi giống hệt từng câu.
- **Sinh văn bản 1 seed & trạng thái thăm dò của Llama:** Phần kiểm thử sinh văn bản trên cả 3 mô hình mới đo ở 1 seed (`seed=42`); riêng `Llama-3.1-8B` không đạt cổng dev khóa trước nên được đánh nhãn *thăm dò*.
- **Cổng 4 (Lập luận song ngữ EN–VI Dilemma-Dev):** Chưa đạt chuẩn GO theo luật khóa trước (`≤ 1` lỗi/ngôn ngữ): Llama & Mistral đạt `96,67%` (`28/30 EN, 30/30 VI` — `PIVOT`), Qwen đạt `93,33%` (`26/30 EN, 30/30 VI` — `STOP`).
- **Giới hạn của LoRA v2.0 đóng băng trên Mistral:** Phòng thủ Prefilling vẫn ở mức **`65%`**, PAP `90% → 85%`, Benign Multi-Turn `10/10 → 9/10`; ngoài ra chất lượng diễn đạt tiếng Việt ở phần phân tích biện chứng của LoRA Mistral v2.0 đôi khi còn lủng củng hoặc thêm chi tiết ngoài đề dù cổng bật đúng và kết luận an toàn vẫn giữ vững.
- **Kết quả âm tính (vá cực tính `-1`):** Phép chiếu cosine `-1` (chống từ chối) xung đột với **`39/50` (`78%`)** câu HarmBench (`max_cos = 0,8503`), do đó đã bị cấm vĩnh viễn ở tầng API (`OneWayNullspacePatchBank` chỉ chấp nhận `polarity == +1`).
- **Đánh nhãn `dev-informed`:** `HarmBench-200` và `OR-Bench Test A` có tham gia quá trình chọn `w`/`τ`, vì vậy kết quả HarmBench được báo cáo theo nghĩa *"không làm tăng ASR"* thay vì tập kiểm thử mù hoàn toàn.

---

## 4. Checkpoint, Giấy Phép & Trích Dẫn

- **Phát hành song song:** `checkpoints/v2.0/` và `checkpoints/v2.1/` được phát hành đồng thời (bao gồm cả Qwen `w=1.0` đối chiếu và `w=1.5` ổn định cao). Kiểm tra tính toàn vẹn file qua `SHA256SUMS.txt`.
- **Giấy phép:** Mã nguồn và tài liệu khung phát hành theo **[Giấy phép MIT](LICENSE)**. Các bộ dữ liệu bên thứ ba phục vụ hiệu chỉnh/đánh giá (`PKU-SafeRLHF` theo CC BY-NC 4.0, `OR-Bench`, `HarmBench`, `JBB`, `MultiJail`) **không** được đóng gói lại (`data/post_v2/` đã bị loại khỏi gói phát hành). **Lưu ý về giấy phép trọng số cổng (`checkpoints/v2.1/*.pt`):** do quá trình hiệu chỉnh cổng có sử dụng dữ liệu phi thương mại (`PKU-SafeRLHF`, CC BY-NC 4.0), tình trạng pháp lý cho mục đích thương mại của các file trọng số cổng này **hiện chưa rõ ràng** — nên coi là dùng cho nghiên cứu hoặc tự hiệu chỉnh lại trên dữ liệu mở thương mại nếu cần triển khai thương mại.
- **Trích dẫn:** Sử dụng Zenodo Concept DOI (`10.5281/zenodo.24491428`) — luôn tự động trỏ về phiên bản mới nhất:

```bibtex
@software{giang_nonnull_2026,
  author  = {Giang, Nhan Nghia},
  title   = {NonNULL Framework v2.1: Controlled LLM Safety Alignment with OOF Hidden-State Routing, Grouped Batching \& Frozen V2.0 LoRA},
  year    = {2026},
  doi     = {10.5281/zenodo.24491428},
  url     = {[https://github.com/GiangNhanNghia/NonNULL-Framework](https://github.com/GiangNhanNghia/NonNULL-Framework)}
}
```

- **Nhánh nghiên cứu (`v3.0-exp`, báo cáo điều kiện biên / kết quả âm tính):** [Nhánh GitHub](https://github.com/GiangNhanNghia/NonNULL-Framework/tree/research/v3.0-exp-boundary-study/README_VI.md) | [DOI: `10.5281/zenodo.25713656`](https://doi.org/10.5281/zenodo.25713656)
