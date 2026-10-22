# Thiết kế thực nghiệm thesis-v3

Tài liệu mô tả bộ chạy cuối cùng của khóa luận.
Không chọn seed hoặc cấu hình dựa trên chiều kết luận mong muốn.
Seed cố định: 11k với k = 1..30, tức 11, 22, ..., 330. Năm seed đầu trùng
thesis-v1. Đơn vị tổng hợp bất định là seed.

## Khác biệt so với thesis-v1

thesis-v2 (giữ nguyên trong thesis-v3) không đổi quy tắc quyết định hay hộp trạng
thái kiểm tra. Hai thay đổi đầu chỉ tăng độ chính xác. Thay đổi thứ ba **có đổi
đại lượng ước lượng** của cặp phản chiếu, nên kết quả đó được báo theo từng mức:

- Seed 5 → 30. Seed là đơn vị suy diễn, nên đây là đòn bẩy chính thu hẹp CI.
- CartPole: 400 → 2.000 điểm kiểm tra mỗi seed. Ở tỷ lệ flip quan sát được,
  một seed 400 điểm có thể không chứa flip nào và AUROC của seed đó không xác
  định. Mức 2.000 làm thống kê theo seed tính được ở mọi seed.
- Cặp phản chiếu: quét qua cùng bốn mức yêu cầu như nhánh nhiễu ngẫu nhiên
  thay vì chỉ mức 0,35. Sai số thực tế bão hòa nên chỉ có hai mức phân biệt
  (0,05 và 0,15); ba mức yêu cầu 0,15/0,35/0,70 cho cùng một can thiệp. Hiệu gộp
  trên bốn mức vì vậy đếm mức bão hòa ba lần (trọng số 3/4), và vì hiệu tổn thất
  đổi dấu giữa hai mức thực tế (+ ở 0,05, − ở 0,15), con số gộp là một đại lượng
  khác với bản v1 chỉ dùng mức 0,35. Báo cáo dùng hiệu theo từng mức
  (`generated/pair_level_table.tex`, `\PairDiffLow`, `\PairDiffHigh`) và giá trị
  liệt kê chính xác (`\PairExactLow`, `\PairExactHigh`).
- Số episode rollout giữ nguyên 20 vì chi phí. Phương sai của trung bình theo
  seed gồm phần giữa seed cộng phần nhiễu giữa các episode chia cho số episode;
  trong bộ chạy này khoảng 42% phương sai đó đến từ nhiễu trong seed (phương sai
  trong seed `\CartVarWithin`, giữa seed `\CartVarBetween`), nên tăng số episode
  vẫn thu hẹp CI của hiệu return CartPole.

Cấu hình được cố định trước bộ chạy cuối, sau khi đã xem kết quả thăm dò
thesis-v1 (5 seed); 5 seed đó là tiền tố của 30 seed. Không lặp lại
việc tăng cỡ mẫu cho tới khi đạt ý nghĩa thống kê. Các kết luận vẫn chưa có ý
nghĩa thống kê sau khi mở rộng đều được báo cáo nguyên trạng.

## GridWorld

Lưới 5×5, đích (4,4), xuất phát (0,0), vùng phạt (1,2), (2,2), (3,2).
Bốn hành động; đi đúng hướng 0,85; trượt sang mỗi hướng vuông góc 0,075.
Đụng biên giữ nguyên vị trí. Reward R(s,a) là reward **kỳ vọng** cố định:
-0,1 + 10 P(goal|s,a) - 5 P(hazard|s,a); đích hấp thụ reward 0.
Khi tiêm nhiễu P, giữ R cố định để cô lập sai số chuyển trạng thái.
Gamma 0,95. Value iteration tol 1e-12; policy evaluation giải hệ Bellman.

Thí nghiệm ngẫu nhiên: mọi trạng thái không phải đích, chỉ sửa dòng của
hành động greedy thật. Tạo u~Dirichlet(1,...,1); delta = alpha(u-p), với
alpha=min(magnitude/||u-p||1,1). Mức yêu cầu 0,05/0,15/0,35/0,70;
5 lần lặp mỗi state/mức/seed, tổng 14.400 dòng. Lưu sai số **thực tế**.
Ngưỡng nhóm margin là trung vị 24 trạng thái của MDP thật, không chọn theo flip.
So sánh nhóm là mô tả có điều kiện trên một bố cục; không cô lập nhân quả của margin.

Cặp phản chiếu: chọn ngẫu nhiên hai successor trong support với V(low)<V(high).
Delta chuyển t=min(magnitude/2,p(low),p(high)) từ high sang low;
nhánh còn lại dùng -delta. Hai phân phối cùng khả thi, cùng L1 và đối xứng.
Quét bốn mức yêu cầu 0,05/0,15/0,35/0,70. Vì t bị chặn bởi p(low) và p(high),
L1 thực tế chỉ nhận hai giá trị 0,05 và 0,15; ba mức yêu cầu từ 0,15 trở lên
cho cùng một can thiệp. Trần bão hòa này được báo cáo, không bị che đi.
24×4×5×30=14.400 cặp, không phải 14.400 MDP độc lập.
Nhãn down/up là dấu delta·V*, không cam kết dấu biến dạng margin sau tái tối ưu.
Đo flip tại state can thiệp, số flip toàn lưới và loss từ state xuất phát.
Đổi hành động và mất return là hai đại lượng khác nhau.

## CartPole

Gymnasium CartPole-v1 chuẩn dùng để thu thập và rollout. Hàm động học nội bộ
được đối chiếu với Gymnasium gồm reward=1 ở bước kết thúc. Có 4 trạng thái,
2 hành động; Euler dt=0,02. Hàm tham chiếu W(s)=50/(1+s' D s),
D=diag(1;0,5;10;1), gamma=0,98. Điểm hành động là 1+gamma W(s_next),
hoặc 1 khi kết thúc. Đây không phải V*, nghiệm LQR, hay critic được huấn luyện.

Mỗi seed: 20 episode × tối đa 30 bước, 20% hành động ngẫu nhiên, còn lại
greedy theo điểm tham chiếu dùng mô hình thật. 5 MLP khởi tạo độc lập, cùng
minibatch (không bootstrap), mỗi MLP có 2 lớp ẩn 64 ReLU, dự báo delta trạng thái.
Adam 1e-3, batch 32, 120 epoch, loss MSE thô, không chuẩn hóa các thành phần.
PyTorch CPU 1 thread, manual_seed và deterministic algorithms được bật.

2.000 điểm kiểm tra/seed lấy độc lập từ hộp đều: x, x_dot, theta_dot∈[-0,8;0,8],
theta∈[-0,12;0,12]. Đánh giá cả hai hành động bằng mô hình thật và mô hình học.
Tập kiểm tra này là hộp trạng thái đã chỉ định, không phải occupancy của policy.
Không dùng test để chọn mạng, epoch, hàm tham chiếu hay ngưỡng.
Phân vị 30% của margin chỉ dùng mô tả; không là ngưỡng dự báo đã huấn luyện.
AUROC của -margin và MSE đo riêng theo seed; seed chỉ có một lớp thì không xác định.
Với 2.000 điểm/seed, cả 30 seed đều có đủ hai lớp trong bộ chạy hiện tại.
Rollout: 20 reset seed giống nhau cho hai policy ở mỗi training seed; tối đa 500 bước.
Tập rollout tách khỏi tập thu thập và hộp test. Báo cả return và hiệu ứng ghép cặp.
Không dùng reference-score regret làm thay thế return thật.

## Baseline

Lưới 4×4, cùng cơ chế reward/transition, gamma 0,95. Q-learning so với Dyna-Q
lưu transition gần nhất cho mỗi (s,a), gồm reward, successor, terminal.
Mô hình last-sample của Dyna-Q không chính xác hoàn toàn trong MDP ngẫu nhiên,
kể cả khi không thêm nhiễu. Mỗi update thật có 5 update planning.
Planning chọn đều state đã thấy rồi đều action đã thấy tại state đó.
Nhiễu với xác suất 0/0,15/0,35 thay successor bởi một state đều ngẫu nhiên;
reward và terminal label của transition ghi nhớ được giữ nguyên. Đây là
mô hình hỏng thông tin successor, không phải 15%/35% L1 hay MSE.
Nếu terminal=True, không bootstrap, nên thay successor không tác động target đó.

Mỗi cấu hình/seed dùng 5.000 tương tác thật, epsilon 0,15, alpha 0,15.
Reset sau đích hoặc 100 bước; truncation không là terminal Bellman.
RNG cho planning tách khỏi RNG tương tác. Các policy có thể tạo quỹ đạo khác nhau,
nên seed ghép cặp không đồng nghĩa hoàn toàn cùng dữ liệu.
Mỗi 100 bước đánh giá chính sách greedy bằng policy evaluation trong MDP thật.
Không làm mượt đường cong. Báo chi phí planning (25.000 update phụ ở Dyna-Q).

Đối chứng bổ sung (thêm ngày 24/12/2026 theo góp ý "thêm benchmark" của hội đồng
giữa kỳ, thiết kế ghi trước khi chạy): Q-learning + experience replay. Bộ nhớ lưu
mọi transition thật (tối đa 5.000 nên không phải xóa); sau mỗi update thật rút đều
có hoàn lại 5 transition và cập nhật Q với cùng alpha, tức cùng số lần cập nhật Q
với Dyna-Q (6 mỗi tương tác). Cùng seed, cùng RNG tương tác, RNG replay là RNG của
planning. Không tinh chỉnh siêu tham số nào. Hai hiệu được báo: replay trừ
Q-learning và Dyna-Q 0% trừ replay, tại bước cuối và trung bình cả đường cong.
Vì được thêm sau khi đã xem kết quả bốn cấu hình đầu, hai hiệu này báo CI 95%
riêng và không đưa vào họ Holm mười kết luận.

Phép kiểm tra hậu kiểm (thêm sau khi thấy replay kém Q-learning, ngày 24/12/2026):
chạy lại replay, Dyna-Q 0% và Dyna-Q 35% với alpha chia 6 (0,025), để độ lớn cập
nhật Q trên mỗi tương tác thật ngang Q-learning. Mục đích là phân biệt lỗi cài đặt
với dao động do nhiều lần cập nhật ở tốc độ học cố định. Đây không phải tinh chỉnh
siêu tham số: chỉ một giá trị được định trước bởi tỷ số 6 lần cập nhật.

## Xấp xỉ bậc nhất (nhóm 7)

Phát biểu kiểm chứng, với reward giữ nguyên khi tiêm nhiễu P:

    Qhat(s,a) - Q(s,a) = gamma * [ delta . Vhat + P(.|s,a) . (Vhat - V*) ]
                      ~= gamma * (delta . V*)

Chỉ số hạng delta.(Vhat-V*) là bậc hai. Số hạng P.(Vhat-V*) là bậc nhất, tỉ lệ
với trọng số quay lại chiết khấu c(s) của chính dòng bị can thiệp, nên phát biểu
chặt hơn là

    Qhat - Q = gamma * (delta . V*) * (1 + gamma c(s)) + O(delta^2)

Cả hai dự đoán đều được ghi để đo mức cải thiện.

Quyết định do margin chi phối, không phải Q(s,a*). Can thiệp dòng của a* làm
Vhat đổi, nên Q(s,a2) của hành động xếp thứ hai cũng đổi dù dòng của nó không
bị đụng. Đạo hàm bậc nhất của margin vì vậy là

    d[margin] = gamma (delta . V*) * kappa(s),
    kappa(s)  = 1 + gamma c_{a*}(s) - gamma c_{a2}(s)

Trong bố cục này kappa xuống tới ~0,14 vì gamma c_{a2} đạt 0,94 ở nơi
gamma c_{a*} chỉ 0,15. Ngưỡng đổi quyết định:

    t_crit = m(s) / (gamma * (V*(s_high) - V*(s_low)) * kappa(s))

Phiên bản đặt kappa = 1 cũng được ghi để đối chiếu: nó đạt 99,0% độ khớp nhưng
chỉ vì ba state duy nhất vượt trần khả thi đều có kappa gần 1.

Quét trên lưới đều 25 mức từ 4% đến 100% trần khả thi, tại mọi trạng thái không
phải đích, dùng hành động greedy thật. Lưới lấy theo tỉ lệ trần chứ không theo
tỉ lệ t_crit: trần khả thi ở bố cục này bằng 0,0713 tại mọi trạng thái trong khi
t_crit lớn gấp 3-6 lần ở phần lớn trạng thái, nên lưới theo t_crit sẽ để đa số
trạng thái không có điểm khả thi.

Cả hai vế đều tính được chính xác bằng quy hoạch động, nên đây là kiểm chứng
số chứ không phải ước lượng thống kê; không có seed và không có khoảng tin cậy.
`verify_results.py` yêu cầu tương quan > 0,99, không có flip dưới 0,8·t_crit và
tỷ lệ flip > 90% trên 1,5·t_crit.

Đây là xấp xỉ bậc nhất, không phải chặn đúng với mọi delta.

Giới hạn: phát biểu chỉ mô tả một dòng bị can thiệp trên MDP bảng, không mở
rộng sang mô hình nơ-ron hay sang tổn thất return toàn cục.

## Fork-MDP (nhóm 4)

Hai mươi lăm Fork-MDP sinh độc lập, seed 42..66. Mỗi thiết kế rút theo đúng thứ
tự: độ dài nhánh {2,3}; p_left~U(0,80;0,95); p_right=clip(p_left-U(0,02;0,12));
r_left~U(0,9;1,1); r_right=clip(r_left-U(0,02;0,20)); step_cost~U(0,005;0,02);
gamma∈{0,90;0,95;0,98}. Bố cục là hàm của thứ tự rút, nên thứ tự này cố định.

Với mỗi (s,a) không phải terminal và mỗi mức trong chín mức 0,02..0,35, khối
lượng được chuyển giữa hai successor cực trị theo V*, chặn ở 95% của successor
nhỏ hơn. Bỏ qua dòng có support < 2, dòng có V*(high) ≤ V*(low)+1e-8, và khối
lượng < 1e-4.

Nhãn hai nhánh theo tác động lên **margin**, không theo hướng giá trị: giảm
Q(s,a) chỉ đóng margin khi a là hành động greedy. Gán nhãn theo hướng giá trị
làm đảo dấu tổng hợp vì phần lớn (s,a) không greedy.

Đại lượng: giá trị sửa chữa J(pi*) - J(pi_hat) trong MDP thật, **không kẹp về 0**
vì dấu chính là thứ so sánh. Đơn vị suy diễn là MDP; CI dùng bootstrap lấy lại
nguyên cụm MDP, 10.000 lần lặp.

## Audit MuJoCo (nhóm 5)

Thiết kế đầy đủ 12 ô: {Hopper-v4, Walker2d-v4, HalfCheetah-v4} × seed {42,43}
× checkpoint {50k,150k}. Mỗi ô 2.000 trạng thái trên 25 quỹ đạo.

Tín hiệu ứng viên S_cont = sigma_grad_aQ/(h_hat + eps_H). Đối chứng: sigma_dyn
(phân tán dự báo trạng thái) và sigma_Q (phân tán giá trị). Nhãn: y_A sai lệch
hành động cảm sinh (chính), y_B sai số động học, y_C sai số giá trị.

Phần huấn luyện và tính tín hiệu trên GPU **không chạy lại**. Bảng theo từng
trạng thái đóng băng trong `results/mujoco_signal_audit/`; mọi thống kê tính lại
từ đó trên CPU. Bootstrap lấy lại nguyên cụm quỹ đạo, 2.000 lần lặp.
`verify_results.py` băm lại file đóng băng và đối chiếu từng hệ số Spearman với
bảng gốc, dừng nếu lệch. disag_A lấy argmax trên đúng lưới hành động mà nhãn y_A
cũng dùng, nên thứ hạng tốt của nó với y_A bị lẫn yếu tố này.

Giới hạn: đây là quan hệ xếp hạng trên phân phối trạng thái do policy host sinh
ra, không phải phát biểu về hiệu năng học. Không kết luận gì về MBPO hay các
biến thể value-aware từ nhóm này.

## CartPole trên quỹ đạo held-out (nhóm 6)

Giữ nguyên quy trình thu thập và huấn luyện của nhóm 2. Đánh giá trên 20 episode
held-out mỗi seed, reset seed = seed*1000 + 700 + episode, tách khỏi cả tập thu
thập (offset 0) lẫn tập rollout (offset 500). Quỹ đạo sinh bởi chính chính sách
tham chiếu nên tập trạng thái không phụ thuộc điểm số đang được chấm.

Hai loại điểm báo riêng. Đặc quyền: -m của tham chiếu thật, không dùng được khi
triển khai vì cần chính tham chiếu mà mô hình phải thay thế. Không đặc quyền:
sigma_dyn/(m_hat + 1e-3) và sigma_dyn, chỉ dùng đại lượng mô hình tự có.

## CartPole với mốc LQR và sai số phóng đại (nhóm 8)

Mục đích: trả lời vế lợi tức của câu hỏi 3 bằng một bộ điều khiển đủ tốt, và đo
lợi tức thay đổi thế nào khi sai số của chính world model lớn dần.

World model: giữ nguyên quy trình thu thập và huấn luyện của nhóm 2 (cùng seed,
cùng dữ liệu, cùng 5 MLP). Không huấn luyện thêm.

Hai bộ điều khiển có cùng cấu trúc nhìn trước một bước với điểm 1+gamma W(s_next),
W(s)=50/(1+s' M s), gamma=0,98:
- Thủ công: M = D = diag(1; 0,5; 10; 1) như nhóm 2.
- LQR: M là nghiệm phương trình Riccati rời rạc của mô hình tuyến tính hóa quanh
  điểm cân bằng (Euler dt=0,02), chi phí trạng thái D, chi phí lực 1/F^2 với
  F=10 N, rồi nhân hệ số sao cho M[theta,theta]=10. Ma trận tính một lần từ
  phương trình (`src/planning/lqr.py`), không chọn theo kết quả.

Phóng đại sai số: bộ lập kế hoạch thấy s_next + k (s_hat - s_next), với s_next là
trạng thái kế tiếp thật và s_hat là dự báo trung bình của ensemble. Lưới cố định
k ∈ {0, 1, 3, 10, 30, 100, 300, 1000}; k=0 là động học thật, k=1 là chính mô hình
học được. Dự báo vượt biên (|x|>2,4 hoặc |theta|>12°) cho điểm 1 như nhóm 2.

Rollout: 20 episode mỗi seed, reset seed = seed*1000 + 500 + episode (đúng tập
rollout ghép cặp của nhóm 2), tối đa 500 bước, cho mỗi bộ điều khiển và mỗi k.
Mỗi bước so quyết định của bộ lập kế hoạch với quyết định của cùng bộ điều khiển
dùng động học thật tại cùng trạng thái. Một bước "chọn khác" khi hai quyết định
khác nhau và điểm thật của hai hành động không bằng nhau; bằng nhau chỉ xảy ra
khi cả hai cú đẩy đều kết thúc tập. Thứ hạng margin của một lần chọn khác là phần
trăm số bước trong cùng episode có margin thật nhỏ hơn.

Kiểm tra nhất quán: với bộ điều khiển thủ công, k=0 và k=1 phải tái tạo đúng lợi
tức của chính sách tham chiếu và chính sách mô hình học trong nhóm 2.

Đại lượng báo cáo, trung bình trong seed trước, CI t theo 30 seed:
1. Lợi tức theo k của từng bộ điều khiển; tỷ lệ episode giữ đủ 500 bước.
2. Hiệu lợi tức ghép cặp k=1 trừ k=0 của từng bộ điều khiển.
3. Tỷ lệ bước chọn khác theo k; thứ hạng margin trung bình của các lần chọn khác.
4. Biên an toàn K95 của bộ điều khiển LQR: mức k lớn nhất trong lưới mà cận dưới
   CI 95% của lợi tức vẫn ít nhất bằng 95% lợi tức trung bình ở k=0. Đây là mô
   tả trên lưới rời rạc, không phải ước lượng liên tục của ngưỡng.

Ghi chú thêm sau lần chạy, làm rõ cách tính đã cài đặt chứ không đổi nó: trong
một seed, tỷ lệ chọn khác tính trên tổng số bước của seed, còn thứ hạng margin lấy
trung bình theo mọi lần chọn khác của seed. Tập so sánh thứ hạng gồm cả bước cuối
của episode bị kết thúc, nơi hai điểm thật bằng nhau (margin 0). Ở k ≥ 300, nhiều
dự báo vượt biên nên cả hai hành động cùng nhận điểm 1 và bộ lập kế hoạch rơi vào
quy tắc phá hòa (chọn hành động 1); tỷ lệ chọn khác và thứ hạng ở các mức này phản
ánh cả sự bão hòa đó. Mọi so sánh ghép cặp ngoài k=1 trừ k=0 là thăm dò.

Trước khi cố định thiết kế này, một kiểm tra khả thi 8 seed × 10 episode với chi
phí trạng thái diag(1; 1; 10; 1) đã cho thấy mốc LQR giữ đủ 500 bước. Thiết kế
cuối dùng D để hai bộ điều khiển có cùng chi phí trạng thái và chỉ khác tầm nhìn.

## CartPole với mốc LQR từ các điểm xuất phát nghiêng (nhóm 9)

Mục đích: đo biên an toàn của nhóm 8 thay đổi thế nào theo tình huống xuất phát,
khi bộ điều khiển phải đi qua các trạng thái mà dữ liệu huấn luyện phủ mỏng.

Giả thuyết ghi trước khi chạy: biên an toàn giảm khi gậy xuất phát nghiêng hơn,
vì sai số điểm hành động e_Q của mô hình lớn hơn ở trạng thái xa cân bằng, nên
điều kiện bảo toàn m > 2 e_Q bị vi phạm sớm hơn trên lưới k.

World model, bộ điều khiển LQR, lưới k và tập rollout: giữ nguyên nhóm 8. Chỉ
chạy mốc LQR; mốc thủ công không chạy lại.

Điểm xuất phát: reset của nhóm 8 (seed*1000 + 500 + episode, nhiễu đều ±0,05 trên
bốn thành phần), rồi cộng thêm góc nghiêng theta_0 ∈ {0°, 3°, 6°, 9°} vào thành
phần góc; vận tốc góc và hai thành phần của xe giữ nguyên nhiễu reset. Góc được
cộng vào trạng thái nội bộ (float64) của Gymnasium, và quan sát trả về được ép
float32 đúng như Gymnasium làm. Mức 0° không chạm vào trạng thái của môi trường,
nên tái tạo đúng từng giá trị các dòng mốc LQR của nhóm 8.

Kiểm tra khả thi trước khi cố định thang độ khó, chỉ dùng động học thật: LQR giữ
đủ 500 bước ở cả 600 lần xuất phát của từng mức 0°, 3°, 6°, 9° (góc đỉnh lớn nhất
11,9° ở mức 9°). Mức 11° và mức "9° đang đổ" (vận tốc góc 0,5 rad/s như trong
video minh họa) không được chọn vì ngay động học thật cũng chỉ giữ đủ 500 bước ở
67,3% và 85,5% số lần xuất phát: nhiễu reset ±2,9° đưa góc vượt 12° trước khi bộ
điều khiển kịp phản ứng.

Đại lượng theo bước, thêm vào nhóm 8:
- Sai số điểm hành động e_Q = max_a |q_thấy(a) − q_thật(a)|, với q_thấy là điểm
  bộ lập kế hoạch thấy ở mức k và q_thật là điểm của động học thật.
- Bước vi phạm điều kiện: m ≤ 2 e_Q với m > 0 (dung sai 1e-9). Theo Chương 2,
  mọi lần chọn khác đều nằm trong các bước này; `verify_results.py` kiểm tra bất
  biến đó trên từng episode.
- Sai số góc dự báo |theta_hat' − theta'| của chính mô hình (không nhân k), trung
  bình theo hai hành động, tính ở mọi k kể cả k = 0.
- Góc nghiêng lớn nhất |theta| trên quỹ đạo.

Đại lượng báo cáo, trung bình trong seed trước, CI t theo 30 seed, cho từng mức
theta_0:
1. Lợi tức theo k; tỷ lệ episode giữ đủ 500 bước; biên an toàn K95 với lợi tức ở
   k = 0 của cùng mức làm chuẩn. Đại lượng chính là K95 theo mức.
2. Tỷ lệ bước chọn khác, thứ hạng margin và tỷ lệ bước vi phạm điều kiện theo k.
3. Trung vị e_Q trong episode rồi trung bình trong seed, ở k = 1; sai số góc dự
   báo trung bình ở k = 0 (dọc cùng một quỹ đạo của động học thật cho mọi seed)
   và ở k = 1.

Kiểm tra nhất quán: mức 0° trùng từng giá trị với các dòng LQR của nhóm 8 ở bảy
cột chung; k = 0 không có chọn khác, không vi phạm, e_Q = 0; số lần chọn khác ≤ số
bước vi phạm trong mọi episode.

Ghi chú thêm sau lần chạy, không đổi cách tính: K95 bằng 3 ở cả ba mức nghiêng vì
lưới k chỉ có 1, 3, 10, 30; ba mức được phân biệt bằng lợi tức ở k = 10, đã có trong
đại lượng 1. Macro margin trung vị (trung bình trong seed của trung vị theo episode,
ở động học thật và ở k = 1) được thêm vào phần phân tích sau khi xem kết quả, để câu
"margin chỉ giảm nhẹ" trong báo cáo cũng đi qua số liệu sinh tự động; đây là mô tả,
không phải tiêu chí.

## Thống kê và giới hạn kết luận

Tính trung bình trong seed trước; CI 95% dùng Student t với n-1 bậc tự do.
Hiệu ứng ghép cặp lấy chênh lệch trong seed rồi mới tính CI.
CI t được giữ nguyên, có thể vượt [0,1] với tỷ lệ/AUROC hoặc vượt cận return;
đây là xấp xỉ kém khi ít seed hoặc ít biến cố, không là xác suất hợp lệ ngoài miền.
Không diễn giải CI [0,0] do mọi seed không có flip thành rủi ro bằng 0.
Không coi các state/repetition trong cùng seed là quan sát độc lập để tính p-value.
CI đường cong là pointwise, không là dải đồng thời. Không kiểm định hàng loạt checkpoint.
Ba mươi seed cho CI hẹp hơn bản thăm dò năm seed nhưng vẫn chỉ áp dụng cho
một bố cục lưới và hai môi trường nhỏ; không tuyên bố ưu thế thuật toán phổ quát.
