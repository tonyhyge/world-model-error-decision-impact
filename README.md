# Ảnh hưởng của sai số world model đến quyết định của tác tử

Khóa luận tốt nghiệp của Phạm Quang Minh, chuyên ngành Trí Tuệ Nhân Tạo,
Trường Đại học Văn Lang. Giảng viên hướng dẫn: ThS. Nguyễn Thái Anh.

Khung thực nghiệm đo **sai số dự báo → giá trị hành động → đổi quyết định → hiệu năng**.
Phạm vi là nghiên cứu thực nghiệm nhỏ, không đề xuất thuật toán DRL mới.
[Giao thức đầy đủ](docs/PROTOCOL.md) giải thích cấu hình, thống kê và giới hạn.

## Chạy lại

Python 3.11 được dùng cho bộ kết quả hiện tại. Từ thư mục repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q
python experiments/run_all.py        # khoảng 11 phút (651 s trên Apple Silicon; nhóm 8 và 9 chạy song song theo seed)
python scripts/analyze_results.py    # khoảng 1 phút, gồm bootstrap Bonferroni trên MuJoCo
python scripts/verify_results.py
```

`run_all.py` ghi đè bộ CSV theo cấu hình cố định: 30 seed 11k, k = 1..30.
`analyze_results.py` chỉ đọc CSV và dữ liệu đóng băng, rồi xuất summary, PDF
vector, PNG 600 dpi. `verify_results.py` kiểm tra nguồn/dữ liệu khớp manifest cùng
các bất biến thiết kế. Thời gian và phiên bản thực tế nằm trong
`results/manifest.json`. `requirements-lock.txt` ghi phiên bản bộ chạy hiện tại;
kết quả số có thể khác khi thay nền tảng hoặc phiên bản thư viện dù dùng cùng seed.

Chạy thử nhanh mà không ghi đè gì trong repo:

```bash
python experiments/run_all.py --out /tmp/wm-check --seeds 3
```

Chạy lại riêng một thí nghiệm tại chỗ (ví dụ nhóm 3, khoảng 15 giây) và ghi vào manifest
là lần chạy từng phần:

```bash
python experiments/run_all.py --only 3
```

Lệnh chạy thử ở trên ghi `results/` và manifest riêng vào `/tmp/wm-check`, chỉ dùng 3 seed
đầu của lưới cố định. Bỏ `--seeds` để chạy đủ 30 seed ở thư mục riêng và so CSV
với repo bằng `shasum -a 256`. Sau khi chỉ sửa chú thích, tài liệu hay script phân
tích, `python experiments/run_all.py --refresh-manifest` băm lại mã nguồn mà không
chạy thí nghiệm; lệnh dừng nếu CSV hay dữ liệu đóng băng không khớp manifest, và
giữ mã băm của mã nguồn lúc chạy trong `source_sha256_at_run`.

Xuất hình, macro và bảng vào thư mục báo cáo LaTeX riêng:

```bash
python scripts/analyze_results.py --report /path/to/report-folder
```

Lệnh ghi `generated/numbers.tex` (mọi con số báo cáo trích dẫn), các bảng
`generated/*_table.tex` và `Figures/*.pdf`; không ghi chỗ nào khác.

## Chín thực nghiệm

| Bài | Thiết kế | Kết quả |
|---|---|---|
| GridWorld 5×5 | Nhiễu L1 có kiểm soát; cặp phản chiếu khả thi | 14.400 quan sát và 14.400 dòng cặp, rút từ 142 can thiệp khả dĩ; Q tối ưu, đổi hành động, tổn thất chính sách |
| CartPole-v1 | 5 MLP/seed, 600 transition, 120 epoch | 60.000 điểm test; 600 rollout/policy; margin theo điểm tham chiếu thủ công |
| Baseline GridWorld 4×4 | Q-learning, Q-learning + replay và Dyna-Q, 5.000 tương tác thật; thêm phép kiểm tra hậu kiểm với α chia 6 | Return greedy đánh giá chính xác mỗi 100 bước; nhiễu planning 0/15/35% |
| Họ 25 Fork-MDP | Cặp phản chiếu cực trị theo V*, severity ghép cặp | 1.782 cặp; giá trị sửa chữa có dấu; bootstrap cụm theo MDP |
| MuJoCo ×3 | 12 cấu hình: Hopper/Walker2d/HalfCheetah × seed 42, 43 × checkpoint 50k, 150k | Bảng 2.000 trạng thái/cấu hình đóng băng từ phần chạy GPU; Spearman và AUROC tính lại trên CPU |
| CartPole-v1 held-out | 20 episode/seed sinh bởi chính sách tham chiếu | 92.750 trạng thái; điểm đặc quyền so với không đặc quyền |
| GridWorld giải chính xác | Quét khối lượng phản chiếu trên lưới đều | 600 can thiệp; đối chiếu xấp xỉ bậc nhất, ngưỡng theo mọi đối thủ và dạng đóng Sherman–Morrison |
| CartPole-v1 mốc LQR | Cùng ensemble nhóm 2; mốc thủ công và mốc LQR cùng chi phí D; sai số của mô hình nhân k ∈ {0, 1, 3, 10, 30, 100, 300, 1000} | 9.600 episode trên tập rollout ghép cặp; lợi tức, tỷ lệ chọn khác, thứ hạng margin, biên an toàn K95 |
| CartPole-v1 xuất phát nghiêng | Cùng ensemble và mốc LQR của nhóm 8; gậy nghiêng thêm 0°, 3°, 6°, 9° lúc xuất phát; cùng lưới k | 19.200 episode; biên an toàn K95 theo mức nghiêng, sai số điểm hành động e_Q, bước vi phạm m ≤ 2e_Q, sai số góc dự báo |

Mỗi bài có thể chạy riêng bằng script `experiments/exp1_gridworld_margins.py`
đến `exp9_cartpole_start.py`. Chạy riêng làm manifest cũ không còn bảo đảm bao
phủ lần chạy mới; dùng `run_all.py` để xuất một manifest cho cả bộ.

## Kết quả và giới hạn

Mọi số dưới đây có macro tương ứng trong `generated/numbers.tex`; bảng Holm cho
mười khẳng định chính nằm ở `generated/holm_table.tex`.

- **Cặp phản chiếu GridWorld.** L1 thực tế bão hòa ở 0,15 dù mức yêu cầu lên tới
  0,70, nên chỉ có 71 cặp (trạng thái, cặp kế tiếp) × 2 mức = 142 can thiệp khả dĩ.
  Nhánh chiếu âm lên V* đổi hành động tại trạng thái can thiệp 8,68% (liệt kê chính
  xác), nhánh chiếu dương 0%. Hiệu tổn thất âm − dương **đổi dấu theo mức**:
  +0,000423 [0,000371; 0,000474] ở 0,05 và −0,000495 [−0,000580; −0,000409] ở
  0,15 (liệt kê chính xác +0,000400 và −0,000468). Số gộp trên bốn mức yêu cầu
  phụ thuộc trọng số 3/4 của mức bão hòa nên không dùng làm kết luận; độ lớn của
  nó cỡ 5×10⁻⁵ J*.
- **CartPole trên hộp đều.** 345 lần đổi trên 60.000 điểm. AUROC của −margin là
  0,994, nhưng mô hình rỗng (động học thật cộng nhiễu Gauss cùng MSE) đã cho 0,986:
  phần lớn khả năng xếp hạng là tính chất của margin. Trong tập đủ điều kiện
  m ≤ 2e_Q (2,74% số điểm) AUROC còn 0,758; AUROC của e_Q là 0,578, của MSE 0,617.
  Margin ở đây là điểm tham chiếu thủ công, không phải Q*.
- **Return CartPole** của mô hình học trừ tham chiếu: +1,97 [−0,47; 4,41]. Với 30
  seed lực kiểm định chỉ 0,36 (hiệu nhỏ nhất phát hiện được 3,46), nên đây là giới
  hạn thiết kế, không phải bằng chứng không có hiệu ứng.
- **Xấp xỉ bậc nhất.** $\widehat Q-Q\approx\gamma(\delta\cdot V^*)$ cho tương
  quan 0,99873 với giá trị hành động. Quyết định do **margin** chi phối, và margin
  chứa số hạng của hành động cạnh tranh với dấu ngược: bỏ nó thì tương quan còn
  0,493, giữ lại thì 0,99912. Tại ô (0,1), κ = 1 + 0,083 − 0,942 = 0,141; κ < 0,15
  ở 11/24 trạng thái. Ngưỡng $t_{crit}$ phải lấy min qua mọi đối thủ (khác đối thủ
  hạng hai ở 4/24 trạng thái). Dạng đóng Sherman–Morrison khớp tới 1,2×10⁻¹² trên
  339 điểm còn giữ chính sách tối ưu. Ngưỡng dự đoán đúng 99,8%, so với mốc tầm
  thường "luôn không đổi" 91,7% (TP 49, TN 550, FN 1).
- **Fork-MDP.** Hiệu giá trị sửa chữa đóng − mở margin là 0,00894 [0,00718;
  0,01083], dương ở 23/25 MDP, nhưng gần như toàn bộ đến từ dòng của hành động đối
  thủ: dòng greedy 0,00200 [0,00000; 0,00436], dòng đối thủ 0,01589 [0,01332;
  0,01832]. Áp cặp cực trị lên GridWorld cho +0,000305 ở 0,05 và −0,000641 ở 0,15,
  cùng chiều với cặp ngẫu nhiên theo từng mức.
- **MuJoCo: tín hiệu hướng quyết định không vượt đối chứng.** $\Delta_2$ âm ở
  12/12 cấu hình, CI < 0 ở 11; $\Delta_1$ âm ở 11/12, CI < 0 ở 8; với hiệu chỉnh
  Bonferroni cho 12 cấu hình còn 9 và 7. Không có xu hướng theo lợi tức của chính
  sách (Spearman −0,17, p = 0,59, n = 12). `disag_A` xếp sai lệch hành động tốt
  nhất ở 12/12 (ρ 0,380 so với σ_dyn 0,217), nhưng nó lấy argmax trên đúng lưới
  hành động mà nhãn $y_A$ cũng dùng, nên kết quả này bị lẫn yếu tố.
- **CartPole trên quỹ đạo thật.** Tỷ lệ đổi trên quỹ đạo 0,795% **cao hơn** hộp
  đều 0,575% (hiệu +0,220 điểm % [0,050; 0,389]); trạng thái vận hành dồn về vùng
  margin thấp. AUROC đặc quyền 0,965, điểm không đặc quyền 0,932; σ_dyn dùng một mình
  không thua điểm ghép (hiệu +0,006 [−0,019; 0,032]).
- **CartPole với mốc LQR.** Thay ma trận điểm D bằng nghiệm Riccati của cùng chi phí D,
  bộ điều khiển giữ đủ 500 bước ở cả 600 episode, với động học thật lẫn với mô hình học
  (hiệu 0,00 [0,00; 0,00]); mô hình chọn khác ở 0,66% số bước, đều ở nhóm margin thấp nhất
  (thứ hạng trung bình 0,9%). Nhân sai số của mô hình: k = 10 còn 499,1 [497,6; 500,6],
  k = 30 còn 461,0 [443,5; 478,5], k = 100 còn 270,8 [234,1; 307,5]; biên an toàn K95 = 10.
  Thứ hạng margin của các lần chọn khác lên 29,7% ở k = 100; từ k = 300 nhiều dự báo vượt
  biên nên quyết định rơi vào quy tắc phá hòa. Với mốc thủ công, hiệu lợi tức so với k = 0
  có CI chứa 0 ở k = 1, 10, 30 và 100, còn k = 3 cao hơn khoảng 9 bước (so sánh thăm dò):
  mốc yếu che ảnh hưởng của sai số lên lợi tức.
- **CartPole từ điểm xuất phát nghiêng.** Cùng ensemble và mốc LQR, gậy nghiêng thêm
  0°, 3°, 6°, 9° lúc xuất phát (mức 0° tái tạo đúng nhóm 8). K95 = 10 ở 0° nhưng chỉ 3 ở cả
  ba mức nghiêng; ở k = 10 lợi tức giảm đều 499,1 → 486,3 → 411,8 → 256,2 [197,2; 315,2].
  Dọc quỹ đạo thật, sai số góc dự báo chỉ tăng 0,010° → 0,020° và margin trung vị
  0,748 → 0,675, nhưng e_Q ở k = 1 tăng 0,005 → 0,036 và tỷ lệ bước m ≤ 2e_Q từ 2,47%
  lên 4,85%; ở k = 10 từ 9°, góc đỉnh 11,1°, sai số góc 0,22°, vi phạm 44,5% so với 22,2%.
  Mọi lần chọn khác nằm trong một bước vi phạm (`verify_results.py`).
- **Dyna-Q.** Ở mốc 5.000 bước, nhiễu 35% trừ Q-learning là −2,416 [−3,400;
  −1,432]; 15% là −0,710 [−1,595; 0,175]; 0% là +0,208 [−0,383; 0,799]. Trên cả
  đường cong, Dyna-Q 0% kém Q-learning −0,362 [−0,603; −0,120]. So với Dyna-Q 0%
  (hậu kiểm), nhiễu 15% là −0,918 [−1,807; −0,030], p Holm 0,13. Dyna-Q 0% học
  nhanh hơn lúc đầu (+6,11 [5,39; 6,82] tại 300 tương tác). Q-learning + replay, cùng số lần
  cập nhật với Dyna-Q, kém Q-learning −1,22 [−1,39; −1,05] trên cả đường cong, nên mô hình
  last-sample không phải nguyên nhân chính của dao động. Với α chia 6 (hậu kiểm), replay và
  Dyna-Q 0% ngang Q-learning (hiệu 0,00 và 0,02) và Dyna-Q 35% đạt 6,04 ở bước cuối.

Cấu hình thesis-v3 (30 seed, 2.000 điểm test/seed) được cố định trước bộ chạy
cuối, sau khi đã xem bản thăm dò thesis-v1; 5 seed của v1 là tiền tố của 30 seed.
Việc thêm mức cho cặp phản chiếu đã đổi đại lượng ước lượng gộp, nên kết quả đó
được báo theo mức. CI Student t được tính sau tổng hợp trong seed; không coi từng
trạng thái là một lần chạy độc lập. CI t của tỷ lệ có thể vượt [0,1] khi ít biến
cố; CI [0,0] không chứng minh rủi ro bằng 0. So sánh baseline cùng tương tác thật
nhưng Dyna-Q có thêm 25.000 update planning.

![Sai số và margin trên GridWorld](figures/grid_error_margin.png)

## Cấu trúc

- `src/`: môi trường, quy hoạch động, can thiệp, chỉ số, mô hình, baseline.
- `experiments/`: cấu hình và bộ chạy cố định.
- `tests/`: kiểm thử môi trường, Bellman, phản chiếu, terminal, Gymnasium, LQR, hai nhóm phóng đại sai số và các hàm thống kê.
- `results/`: CSV gốc, summary và manifest SHA-256.
- `results/mujoco_signal_audit/`: bảng theo từng trạng thái và thống kê gốc đã đóng băng của 12 cấu hình MuJoCo.
- `scripts/`: phân tích, xuất hình/bảng/macro, kiểm tra kết quả.
- `docs/`: giao thức và ghi chú sửa lỗi.

Báo cáo được giữ riêng trong thư mục `VLU___KLTN_HK261_TTNT_Minh` cạnh repo.

## Tài liệu nền

- Sutton và Barto, [Reinforcement Learning: An Introduction](https://mitpress.mit.edu/9780262039246/reinforcement-learning/), 2018.
- Farahmand và cộng sự, [Value-Aware Loss Function](https://proceedings.mlr.press/v54/farahmand17a.html), 2017.
- [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/).

## Hình giải thích và môi trường

Tám hình giải thích và môi trường (`scripts/illustrate_methods.py`), bốn hình bề
mặt và bản đồ (`scripts/plot_surfaces.py`) và mười ba hình kết quả
(`scripts/plot_results.py`, gọi từ `analyze_results.py`) tạo thành bộ 25 hình.
Mọi hình dùng chung `scripts/figstyle.py`: vẽ đúng bề rộng chữ của báo cáo
(424,06 pt) nên LaTeX chèn ở tỉ lệ 1:1, font serif TeX Gyre Termes khớp thân
bài và đủ dấu tiếng Việt, mỗi series phân biệt bằng màu, kiểu nét và marker
để đọc được khi in đen trắng.

```bash
python -m pip install -r requirements-figures.txt
python scripts/illustrate_methods.py --report /path/to/report-folder
python scripts/plot_surfaces.py --report /path/to/report-folder
```

Hình RL, margin, ensemble và baseline là minh họa phương pháp. Bố cục
GridWorld đọc từ môi trường; cặp phản chiếu và chính sách trước–sau tái dựng
đúng RNG của bộ chạy và đối chiếu CSV. `figures/case_study.json` lưu khóa dòng,
quy tắc chọn ví dụ, chính sách và mã băm nguồn dữ liệu. CartPole gồm render
Gymnasium tại trạng thái đặt trước và sơ đồ biến trạng thái; không dùng
ảnh minh họa này để đánh giá hiệu năng.
