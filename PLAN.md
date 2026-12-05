# Kế hoạch 2 tuần — Smart Warehouse AI Challenge

## 1. Kiến trúc 3 phiên bản so sánh

```mermaid
flowchart LR
    OBS["obs (grid, position, carrying, slip, steps_remaining, rewards)"]
    B1["1. Baseline: A* Online Replanning"]
    M1["2. MDP Cơ bản: Stationary VI (gamma=0.99)"]
    M2["3. MDP Cải tiến (agent.py): Finite-Horizon VI (gamma=1.0) + Tối ưu"]
    OBS --> B1
    OBS --> M1
    OBS --> M2
```

### Phiên bản 1 (Baseline): `A* Online Replanning`
* **Cách làm:** Chạy A\* trên trạng thái `(row, col, carrying)` với $f(n) = g(n) + h(n)$. Heuristic $h(n)$ là khoảng cách Manhattan 2 giai đoạn:
  $$h(r, c, \text{carrying}) = \begin{cases} |r - r_P| + |c - c_P| + |r_P - r_G| + |c_P - c_G| & \text{nếu } \text{carrying} = \text{False} \\ |r - r_G| + |c - c_G| & \text{nếu } \text{carrying} = \text{True} \end{cases}$$
* Mỗi bước kiểm tra vị trí hiện tại: nếu bị trượt lệch khỏi đường đi dự kiến thì lập tức chạy lại A\*.
* **Điểm yếu để phân tích trong báo cáo:** A\* tối ưu quãng đường ngắn nhất (giả định môi trường tất định), nên thường chọn đường **ôm sát vật cản `#`**, dẫn đến khi `slip = 0.2` robot hay bị trượt đâm tường (`-0.50`/lần) và dễ kẹt ở hành lang hẹp.

### Phiên bản 2 (MDP Cơ bản): `Stationary Value Iteration`
* **Cách làm:** Dựng mô hình MDP từ `obs` với xác suất chuyển $T(s, a, s')$ (0.8 đi thẳng, 0.1 rẽ trái, 0.1 rẽ phải; đâm tường đứng yên) và hàm thưởng $R(s, a, s')$ khớp `core/environment.py`.
* Chạy **Stationary Value Iteration** ($\gamma = 0.99$, lặp đến khi $\max_s |V_{k+1}(s) - V_k(s)| < 10^{-6}$), trích xuất chính sách cố định bằng 1-step Expectimax:
  $$\pi^*(s) = \arg\max_{a \in A} \sum_{s'} T(s, a, s')\big[R(s, a, s') + \gamma V^*(s')\big]$$
* **Cải thiện so với A\*:** Hiểu được xác suất trượt nên tự động đi hành lang rộng, né tường và tăng `mean_reward` rõ rệt.
* **Hạn chế còn sót:** Chính sách $\pi^*(s)$ không nhìn `steps_remaining` và dùng $\gamma < 1$, nên không tối ưu tuyệt đối cho bài toán giới hạn đúng `100` bước (hoặc khi `max_steps` ngắn hơn).

### Phiên bản 3 (MDP Cải tiến — Nộp trong `agent.py`): `Finite-Horizon Value Iteration + Tối ưu kỹ thuật`
* **Cải tiến 1 — Finite-Horizon Nonstationary Policy ($\gamma = 1.0$):**
  * Dùng **Synchronous Value Iteration** với $\gamma = 1.0$ cho $k = 1 \dots H$ ($H = \text{obs['steps\_remaining']}$):
    $$V_0(s) = 0, \qquad V_k(s) = \max_{a \in A} \sum_{s'} T(s, a, s')\big[R(s, a, s') + V_{k-1}(s')\big]$$
    $$\pi_k^*(s) = \arg\max_{a \in A} \sum_{s'} T(s, a, s')\big[R(s, a, s') + V_{k-1}(s')\big]$$
  * Tối ưu **chính xác hàm mục tiêu** của bộ chấm (tổng thưởng không chiết khấu trong $H$ bước) và tạo ra hành vi thông minh theo thời gian: *còn nhiều bước thì đi an toàn, sắp hết giờ tự động chuyển sang đường ngắn nhất*.
* **Cải tiến 2 — Tối ưu hiệu năng & Chống edge-case trên bản đồ ẩn:**
  1. **Đọc động 100% từ `obs`:** Không hard-code kích thước lưới, `slip_probability`, `max_steps` hay bảng `rewards`.
  2. **Early-Stop Convergence:** Dừng sớm khi $\max_s |V_k(s) - V_{k-1}(s)| < 10^{-7}$ và dùng $\pi_{k_{\max}}^*$ cho mọi $k \ge k_{\max}$.
  3. **Policy Cache hợp lệ ở cấp class:** Cache theo `(tuple(grid), slip_probability, max_steps, tuple(sorted(rewards.items())))` (không phụ thuộc `seed`). Cold-start ~20–40ms/episode trên $8\times 8$, có cache < 1ms.
  4. **Adaptive Fallback cho bản đồ lớn:** Nếu $|S| \times H > 200{,}000$ (VD map ẩn $30\times 30$), tự chuyển sang *In-place Discounted VI ($\gamma = 0.99$)* có giới hạn thời gian để không bị timeout.
  5. **Deterministic Tie-Breaking:** Phá hòa tất định khi hai hành động có $Q$-value bằng nhau (ưu tiên giảm khoảng cách Manhattan tới mục tiêu hiện tại, rồi theo thứ tự `ACTIONS`).

---

## 2. Phân công đều cho 3 thành viên

| Hạng mục | Thành viên A *(MDP Cải tiến Lead)* | Thành viên B *(A\* & MDP Cơ bản Lead)* | Thành viên C *(Benchmark & Thí nghiệm Lead)* |
|---|---|---|---|
| **Code thuật toán** | Cài `MDPModel` đọc động `obs` + **MDP Cải tiến (Finite-Horizon VI + Early-Stop + Cache + Fallback)** trong `agent.py`. | Cài **A\* Online Replanning** (`experiments/astar_agent.py`) + **MDP Cơ bản (Stationary VI)** (`experiments/mdp_basic_agent.py`). | Cài **Benchmark Pipeline** (`experiments/run_benchmarks.py`) + bộ **4 bản đồ ẩn tự thiết kế** (hành lang hẹp, bẫy chữ U, cản dày, $12\times 12$). |
| **Test & Công cụ** | Viết `tests/test_mdp_model.py` đối chiếu từng xác suất & reward với `Warehouse.transition_outcomes()` đảm bảo sai số $= 0.0$. | Viết script **vẽ Policy Arrows & Value Heatmap** + đối chiếu quỹ đạo A\* vs MDP cơ bản vs MDP cải tiến. | Viết script xuất JSON tự động vào `results/` + vẽ 3–4 biểu đồ (so sánh 3 phiên bản, sweep `slip`, sweep $\gamma$, sweep `max_steps`). |
| **Kiểm thử chéo *(Bắt buộc)*** | Review & test code **A\* + MDP cơ bản** của **B** (kiểm tra tính admissible của heuristic A\* & độ hội tụ VI). | Review & test **Benchmark Pipeline + số liệu JSON + 4 map ẩn** của **C** (kiểm tra tính tái lập seed). | Review & stress-test **`agent.py` bản nộp** của **A** (test stdlib-only, cold-start không cache, edge-case `slip=0/0.5/1.0`, `max_steps=15`, chạy trên `evaluate.py` & `web/server.py`). |
| **Phần Báo cáo** | Thiết kế MDP (PEAS + Bellman), kiến trúc `agent.py` (5 tối ưu hóa), tài nguyên tính toán. | Cơ sở lý thuyết A\* vs MDP cơ bản, hình trực quan Policy/Value & lý do chọn phương pháp. | Phương pháp đánh giá, bảng kết quả 30 & 300 episodes, biểu đồ nhạy cảm, phân tích ca thất bại & hướng cải tiến. |

> **Mẹo:** Dùng repo GitHub private từ Ngày 1: mỗi bạn làm trên 1 nhánh riêng, tạo Pull Request để người kia review và comment kiểm thử chéo trước khi merge. Lịch sử commit + PR là minh chứng tốt nhất cho `contributions.md`.

---

## 3. Lộ trình chi tiết

### Tuần 1: Dựng nền tảng, Lập trình 3 phiên bản & Đóng băng `agent.py`

#### Ngày 1 — Dựng môi trường, chia nhánh Git & làm quen bộ mã nguồn
* **Cả nhóm:**
  1. Cài Python >= 3.9 (khuyên dùng Python 3.11 hoặc 3.12, nhớ tick *Add Python to PATH*), kiểm tra bằng `python --version`.
  2. Chủ repo mời 2 thành viên còn lại vào repo trên GitHub (*Settings → Collaborators*). Hai bạn còn lại chạy `git clone https://github.com/vinh25042005/smart-warehouse-ai.git`.
  3. Chạy kiểm tra bộ khung gốc trên máy cả 3 người:
     * `python -m unittest discover -s tests -v` (xác nhận pass đủ 7 test gốc)
     * `python evaluate.py --agent agent.py --seeds 10 --slip 0.2` (xác nhận chạy bình thường, bản placeholder ra `success=0.0%`)
     * `python web/server.py` → mở `http://127.0.0.1:8765`, chạy thử 1 episode trên `warehouse_a` để thấy trực quan cơ chế trượt.
  4. Đọc kỹ `core/environment.py` (tập trung vào `move()`, `transition_outcomes()`, `observation()`, `step()`) và `core/runner.py` để nắm rõ: mỗi episode khởi tạo mới `Agent()`, không chỉnh sửa `core/` và `web/`.
  5. Tạo 3 nhánh làm việc riêng từ `main`:
     * **A:** `git checkout -b feat/mdp-improved`
     * **B:** `git checkout -b feat/astar-mdp-basic`
     * **C:** `git checkout -b feat/benchmarks`
* **Đầu ra cuối Ngày 1:** Cả 3 máy chạy mượt `evaluate.py` và web UI; cả 3 đã ở trên nhánh Git riêng; thống nhất cấu trúc thư mục làm việc (`experiments/`, `results/`, `tests/`).

#### Ngày 2 — Ôn lý thuyết cốt lõi, tính tay Bellman & chốt giao diện nội bộ
* **Cả nhóm:**
  1. Tự đọc kỹ 4 tài liệu trọng tâm ở Mục 4.1 (A\*, bài toán nới lỏng, MDP, phương trình Bellman, Value Iteration, Policy Extraction, đánh giá thực nghiệm).
  2. Họp nhóm thực hành **tính tay trên giấy** với một lưới mini $2 \times 3$ có `S`, `P`, `G`, 1 ô `#`, `slip = 0.2` và đúng bảng reward của `environment.py`:
     * Tính tay $V_1(s)$, $V_2(s)$ và trích xuất $\pi_2(s)$ tại 1 ô kề `G` (`carrying=True`) và 1 ô sát tường `#`.
     * Kiểm chứng bằng tay phép tính `0.8 * (...) + 0.1 * (...) + 0.1 * (...)`, quy tắc cộng gộp xác suất khi 2 hướng cùng đâm tường và điều kiện `if new_cargo == cargo:` của `shaping_weight`.
  3. Chốt quy ước tên file & API chung để script benchmark gọi thống nhất cả 3 phiên bản:
     * `agent.py` → `Agent` (MDP cải tiến)
     * `experiments/astar_agent.py` → `Agent` (A\* Online Replanning)
     * `experiments/mdp_basic_agent.py` → `Agent` (MDP cơ bản, có tham số cấu hình `gamma`, mặc định `0.99`)
* **Đầu ra cuối Ngày 2:** Cả 3 nắm chắc công thức Bellman và quy tắc môi trường; chốt xong cấu trúc API cho thư mục `experiments/`.

#### Ngày 3 — Code vòng 1: Lõi `MDPModel`, `A*` và Khung Benchmark + 4 Map ẩn
* **Thành viên A (`feat/mdp-improved`):**
  1. Viết `MDPModel` trong `agent.py` đọc động toàn bộ từ `obs`: `grid`, `pickup`, `goal`, `slip_probability`, `rewards`; sinh danh sách toàn bộ trạng thái hợp lệ `(r, c, carrying)` (bỏ qua ô `#`).
  2. Cài `transitions(state, action)` trả về danh sách `(prob, next_state, reward, terminal)` khớp tuyệt đối `Warehouse.move()` và `Warehouse.transition_outcomes()` (cộng dồn `prob` khi nhiều hướng trượt cùng đâm tường giữ nguyên vị trí).
  3. Viết `tests/test_mdp_model.py` so sánh `MDPModel.transitions(s, a)` với `Warehouse.transition_outcomes(s, a)` trên toàn bộ trạng thái của `warehouse_a/b/c` với `slip ∈ {0.0, 0.2, 0.5}`, kiểm tra sai số `< 1e-12`.
* **Thành viên B (`feat/astar-mdp-basic`):**
  1. Tạo `experiments/astar_agent.py` với lớp `Agent` (`reset(obs)`, `act(obs)`).
  2. Cài hàm heuristic Manhattan 2 giai đoạn $h(r, c, \text{carrying})$ và A\* Graph Search bằng `heapq` (`g_score`, `came_from`, trạng thái đích `carrying == True and (r, c) == goal`).
  3. Cài **Online Replanning**: lưu đường đi hiện tại; mỗi lượt `act(obs)` nếu vị trí thực tế khác vị trí dự kiến (do bị trượt) thì lập lại kế hoạch từ vị trí hiện tại; có fallback trả hành động hợp lệ nếu map không có đường đi.
  4. Chạy thử `python evaluate.py --agent experiments/astar_agent.py --seeds 10 --slip 0.0` (phải đạt `100%`) và `--slip 0.2`.
* **Thành viên C (`feat/benchmarks`):**
  1. Tạo `experiments/custom_maps.py` chứa 4 bản đồ ẩn tự thiết kế (mỗi map xác nhận hợp lệ qua `parse_grid` và có đường `S -> P -> G`):
     * `narrow_corridor` ($8 \times 8$, hành lang hẹp 1 ô nhiều tường sát cạnh)
     * `u_trap` ($8 \times 8$, vật cản chữ U chắn trước `P` và `G`)
     * `dense_obstacles` ($8 \times 8$, mật độ vật cản `#` cao ~35%)
     * `large_12x12` ($12 \times 12$, kiểm tra khả năng mở rộng)
  2. Tạo khung `experiments/run_benchmarks.py` dùng `core.runner.load_agent`, `run_episode`, `evaluate` để chạy hàng loạt agent theo cấu hình `(maps, seeds, slip, max_steps)`.
* **Đầu ra cuối Ngày 3:** A pass 100% `tests/test_mdp_model.py`; B có `astar_agent.py` chạy pass 100% ở `slip=0.0`; C có 4 map ẩn hợp lệ và khung `run_benchmarks.py` chạy được.

#### Ngày 4 — Code vòng 2: Hoàn thiện Finite-Horizon VI, MDP Cơ bản & xuất JSON
* **Thành viên A (`feat/mdp-improved`):**
  1. Cài **Synchronous Finite-Horizon Value Iteration ($\gamma = 1.0$)** trong `agent.py`: khởi tạo $V_0(s) = 0$, lặp $k = 1 \dots H$ (`H = obs['steps_remaining']`), tính `V_new[s]` hoàn toàn từ `V_old` và lưu bảng hành động tối ưu `policy[k][s]`.
  2. Cài **Deterministic Tie-Breaking**: khi chênh lệch $Q$-value giữa các hành động `< 1e-9`, ưu tiên hành động giảm khoảng cách Manhattan tới mục tiêu hiện tại, sau đó ưu tiên theo thứ tự cố định `('UP', 'RIGHT', 'DOWN', 'LEFT')`.
  3. Cài `act(obs)` tra cứu $O(1)$ theo `(r, c, carrying)` và `steps_remaining`.
  4. Chạy kiểm tra ngay `python evaluate.py --agent agent.py --seeds 10 --slip 0.2`.
* **Thành viên B (`feat/astar-mdp-basic`):**
  1. Tạo `experiments/mdp_basic_agent.py` cài **Stationary Value Iteration** (tham số `gamma` mặc định `0.99`, ngưỡng dừng `eps = 1e-6`, `max_iters = 1000`).
  2. Cài bước **Policy Extraction** 1-step Expectimax để lưu bảng `policy[state]` cố định (không xét `steps_remaining`), ghi lại số vòng hội tụ `self.iterations` và thời gian `self.plan_time_ms`.
  3. Chạy `python evaluate.py --agent experiments/mdp_basic_agent.py --seeds 10 --slip 0.2` và đối chiếu nhanh với `astar_agent.py`.
* **Thành viên C (`feat/benchmarks`):**
  1. Bổ sung vào `experiments/run_benchmarks.py` phần thống kê đủ 4 chỉ số tổng hợp **và** tách riêng từng bản đồ (`warehouse_a/b/c`), kèm thời gian chạy trung bình (ms/episode).
  2. Cài hàm xuất kết quả ra file JSON và CSV vào thư mục `results/`.
  3. Hỗ trợ đánh giá trên 4 bản đồ ẩn trong `custom_maps.py` bằng `Warehouse(grid=...)` (tuyệt đối không sửa `core/environment.py`).
* **Đầu ra cuối Ngày 4:** Cả 3 phiên bản đều chạy trọn vẹn qua `evaluate.py`; `run_benchmarks.py` xuất được bảng tổng hợp và file JSON sạch vào `results/`.

#### Ngày 5 — Chạy thử tích hợp & Họp Peer Teaching (Dạy chéo toàn nhóm)
* **Buổi sáng/chiều — So sánh sơ bộ & quan sát trực quan:**
  1. Push cả 3 nhánh lên GitHub, chạy thử `run_benchmarks.py` trên 3 bản đồ công khai × 10 seeds (`slip = 0.2`) cho cả 3 phiên bản để có số liệu đối chiếu đầu tiên.
  2. Chạy lần lượt `python web/server.py --agent experiments/astar_agent.py` và `python web/server.py --agent agent.py` trên cùng 1 seed của `warehouse_b` và `warehouse_c` để cả nhóm xem trực tiếp sự khác biệt trong cách chọn đường đi.
* **Buổi tối — Họp Peer Teaching (60–90 phút):**
  3. **B trình bày (25 phút):** Giải thích chi tiết code A\* (trạng thái 2 tầng, tính admissible của heuristic, online replanning) và Stationary VI.
  4. **A trình bày (30 phút):** Giải thích `MDPModel`, điều kiện shaping khi pickup, lý do phải dùng cập nhật đồng bộ (synchronous) cho Finite-Horizon VI, và cơ chế tie-breaking.
  5. **C trình bày (20 phút):** Giải thích kiến trúc `run_benchmarks.py`, 4 bản đồ ẩn và cách tái lập từng thí nghiệm.
  6. **Phản biện chéo (15 phút):** Mỗi người đặt tối thiểu 2 câu hỏi sâu cho 2 bạn còn lại để vá ngay lỗ hổng kiến thức.
* **Đầu ra cuối Ngày 5:** Có kết quả chạy nháp 3 phiên bản trên 30 episodes; cả 3 thành viên hiểu cách vận hành code của cả 2 bạn còn lại.

#### Ngày 6 — Tối ưu hóa `agent.py`, công cụ trực quan & Stress-Test
* **Thành viên A (`feat/mdp-improved`):**
  1. Thêm **Early-Stop Convergence** trong vòng lặp FH-VI: dừng sớm ở `k_max` khi `max_delta < 1e-7` (sau tối thiểu số bước lan truyền cần thiết) và dùng `policy[k_max]` cho mọi `steps_remaining >= k_max`.
  2. Thêm **Class-level Policy Cache** (giới hạn kích thước VD tối đa 64 mục) với khóa `(tuple(grid), slip_probability, max_steps, tuple(sorted(rewards.items())))`, kèm cờ `USE_CACHE = True` để dễ tắt khi đo cold-start.
  3. Thêm **Adaptive Fallback** cho bản đồ lớn: nếu `len(states) * max_steps > 200_000` thì tự chuyển sang *In-place Discounted VI ($\gamma = 0.99$)* có giới hạn số vòng/thời gian (~0.35s) để tránh timeout.
  4. Rà soát lại `agent.py`: chỉ dùng thư viện chuẩn Python, viết docstring và chú thích sạch đẹp, rõ ràng ở mọi hàm.
* **Thành viên B (`feat/astar-mdp-basic`):**
  1. Viết `experiments/visualize_policy.py` in/vẽ **Policy Arrow Map** (`↑ → ↓ ←`) cho cả 2 tầng `carrying=False` và `carrying=True` cùng **Value Heatmap** trên `warehouse_a/b/c`.
  2. Bổ sung hàm vẽ so sánh trực tiếp 2 quỹ đạo (A\* vs MDP cải tiến) trên cùng 1 bản đồ và cùng 1 seed.
* **Thành viên C (`feat/benchmarks`):**
  1. Viết bộ kiểm thử áp lực `tests/test_agent_stress.py` để test chéo `agent.py` của A:
     * Kiểm tra chỉ dùng Python stdlib (không import thư viện ngoài).
     * Test `slip ∈ {0.0, 0.2, 0.5, 1.0}` đảm bảo không crash và luôn trả 1 trong 4 action hợp lệ.
     * Test `max_steps ∈ {1, 15, 100, 500}` và các bộ `rewards` lạ (`collision = -2.0`, `shaping_weight = 0.0`).
     * Test bản đồ lớn $20 \times 20$ để kiểm tra nhánh Adaptive Fallback chạy nhanh và hợp lệ.
     * Đo thời gian cold-start (`USE_CACHE = False`) và warm-start (`USE_CACHE = True`).
* **Đầu ra cuối Ngày 6:** `agent.py` hoàn thiện đủ 5 tối ưu hóa; có script trực quan Policy/Heatmap; có bộ stress-test tự động cho `agent.py`.

#### Ngày 7 — Kiểm thử chéo (Cross-Testing) & Đóng băng `agent.py` (MVP Freeze)
* **Quy trình Cross-Test 3 chiều trên GitHub Pull Request:**
  1. **A review & test PR của B:** Chạy kiểm tra `astar_agent.py` và `mdp_basic_agent.py`, xác nhận heuristic admissible, kiểm tra sự hội tụ của VI và comment kết quả review lên PR.
  2. **B review & test PR của C:** Chạy `run_benchmarks.py` 2 lần liên tiếp cùng seed để xác nhận tái lập 100%, kiểm tra 4 map ẩn đều giải được, comment review lên PR.
  3. **C review & test PR của A:** Chạy `tests/test_mdp_model.py`, `tests/test_agent_stress.py`, `evaluate.py --agent agent.py --seeds 10 --slip 0.2`, chạy thử 5 episode trên `web/server.py`, và chạy `git diff main -- core/ web/` đảm bảo trả về rỗng (không sửa engine).
  4. Sửa dứt điểm toàn bộ lỗi phát hiện được, merge cả 3 PR vào `main`, gắn tag `v1.0-mvp` và lưu link PR làm bằng chứng cho `contributions.md`.
* **Đầu ra cuối Ngày 7 (Mốc Tuần 1):** Nhánh `main` chốt bản `agent.py` sạch, pass toàn bộ test chéo và đạt ~100% `success_rate` trên bộ chuẩn 30 episodes (`slip = 0.2`).

---

### Tuần 2: Thí nghiệm sâu, Phân tích lỗi, Báo cáo & Luyện Vấn đáp

#### Ngày 8 — Chạy bộ Thí nghiệm Chính & Khảo sát độ nhạy (`slip`, $\gamma$)
* **Thành viên C (chạy toàn bộ từ nhánh `main` và lưu vào `results/`):**
  1. **Thí nghiệm 1 — Bộ chuẩn bắt buộc (30 episodes):** Chạy A\*, MDP cơ bản ($\gamma=0.99$) và MDP cải tiến trên 3 map × 10 seeds (`slip = 0.2`) → lưu `results/exp1_standard_30.json`.
  2. **Thí nghiệm 1b — Bộ mở rộng giảm phương sai (300 episodes):** Chạy 3 phiên bản trên 3 map × 100 seeds (`slip = 0.2`), xuất đủ 4 chỉ số tổng hợp và tách riêng theo từng map `warehouse_a/b/c` → lưu `results/exp1_extended_300.json`.
  3. **Thí nghiệm 2 — Độ nhạy theo xác suất trượt `slip`:** Quét `slip ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` (30 seeds/map) cho cả 3 phiên bản → lưu `results/exp2_slip_sweep.json`.
  4. **Thí nghiệm 3 — Độ nhạy theo $\gamma$:** Quét $\gamma \in \{0.80, 0.85, 0.90, 0.95, 0.99\}$ cho MDP cơ bản đối chiếu với MDP cải tiến ($\gamma = 1.0$) trên 300 episodes (`slip = 0.2`) → lưu `results/exp3_gamma_ablation.json`.
* **Thành viên A & B:**
  5. Rà soát tính hợp lý của số liệu ngay khi có JSON (kiểm tra: ở `slip=0.0` cả 3 phải ngang nhau; khi `slip` tăng, khoảng cách `mean_reward` giữa MDP và A\* phải giãn rộng rõ rệt).
* **Đầu ra cuối Ngày 8:** 4 bộ JSON thí nghiệm chính đã lưu trong `results/` và được kiểm tra tính nhất quán.

#### Ngày 9 — Thí nghiệm Áp lực thời gian, 4 Bản đồ ẩn & Phân tích Ca thất bại
* **Thành viên C + B (Thí nghiệm 4 — Áp lực `max_steps`):**
  1. Chạy MDP cơ bản ($\gamma=0.99$) vs MDP cải tiến ($\gamma=1.0$, nonstationary) với `max_steps ∈ {20, 25, 30, 50, 100}` ở `slip = 0.25` (100 seeds/map) → lưu `results/exp4_horizon_pressure.json`.
  2. Xác định mốc `max_steps` (thường `25–30`) nơi MDP cải tiến vượt rõ rệt về `success_rate`/`mean_reward` nhờ đổi chiến lược khi sắp hết bước.
* **Thành viên C + A (Thí nghiệm 5 & 6 — 4 Bản đồ ẩn & Tài nguyên tính toán):**
  3. Chạy cả 3 phiên bản trên 4 bản đồ ẩn (`narrow_corridor`, `u_trap`, `dense_obstacles`, `large_12x12`), 30 seeds/map, `slip = 0.2` → lưu `results/exp5_unseen_maps.json`.
  4. Đo chi tiết thời gian `reset(obs)` (cold-start & warm-start), thời gian `act(obs)` (µs/step) và bộ nhớ đỉnh bằng `tracemalloc` → lưu `results/exp6_resources.json`.
* **Cả nhóm (Mổ xẻ ít nhất 2 ca thất bại / giới hạn):**
  5. **Ca 1 (A\* kém tối ưu/thất bại so với MDP):** Lọc từ `exp1_extended_300.json` ra 1 seed trên `warehouse_b` hoặc `warehouse_c` có khoảng cách reward lớn nhất giữa A\* và MDP; lưu trajectory JSON, mở replay trên `web/server.py`, đếm chính xác số lần va tường và chỉ ra đoạn hành lang A\* bị trượt lặp.
  6. **Ca 2 (Giới hạn của MDP cải tiến):** Ghi nhận 1 seed bị timeout ở `slip = 0.5` hoặc `max_steps = 20` do xui ngẫu nhiên, kết hợp chạy thử 1 ca *model mismatch* (cho agent giả định `slip=0.2` trong khi môi trường thật trượt `0.45`) → phân tích giới hạn phụ thuộc mô hình $T$ biết trước và đề xuất hướng ước lượng xác suất trượt online.
* **Đầu ra cuối Ngày 9:** Đủ 6 file JSON thí nghiệm + hồ sơ phân tích định tính (trajectory, số lần va tường, ảnh chụp replay) cho ít nhất 2 ca lỗi/giới hạn.

#### Ngày 10 — Vẽ toàn bộ Biểu đồ, Hình trực quan & Khóa số liệu
* **Thành viên C (xuất ảnh PNG 300 DPI vào `results/figures/`):**
  1. `fig1_main_comparison.png`: Biểu đồ cột nhóm so sánh `mean_reward` và `success_rate` của 3 phiên bản trên từng map (`warehouse_a/b/c`) và trung bình.
  2. `fig2_slip_sensitivity.png`: Biểu đồ đường thể hiện `success_rate` và `mean_reward` theo `slip ∈ [0.0, 0.5]` cho 3 phiên bản.
  3. `fig3_horizon_and_unseen.png`: Biểu đồ so sánh MDP cơ bản vs MDP cải tiến theo `max_steps`, và kết quả trên 4 bản đồ ẩn.
* **Thành viên B:**
  4. `fig4_policy_and_trajectory.png`: Hình trực quan **Policy Arrows + Value Heatmap** đặt cạnh nhau giữa A\* và MDP cải tiến trên `warehouse_b` (hoặc `warehouse_c`), khoanh tròn rõ các ô MDP chủ động đi vòng né tường.
* **Thành viên A:**
  5. Kiểm chứng tái lập toàn bộ bảng số liệu từ các file JSON trong `results/`, tổng hợp ra 1 file bảng số liệu chuẩn để cả 3 dùng thống nhất khi viết báo cáo (không chép tay nhầm số).
* **Đầu ra cuối Ngày 10:** Bộ 4 hình PNG sắc nét (chữ to, rõ trục, đủ chú giải) + bộ bảng số liệu đã khóa 100%.

#### Ngày 11 — Soạn thảo nháp hoàn chỉnh Báo cáo
* **Cả nhóm viết song song trên cùng template theo đúng 6 mục của `REQUIREMENTS.md §2.2`:**
  1. **Thành viên A viết:** Mô hình hóa bài toán (PEAS, không gian trạng thái `(r, c, carrying)`, hàm chuyển $T$, hàm thưởng $R$), kiến trúc MDP cải tiến (Finite-Horizon VI + 5 tối ưu kỹ thuật) và bảng phân tích tài nguyên tính toán (`exp6_resources.json`).
  2. **Thành viên B viết:** Cơ sở lý thuyết & cách cài đặt Baseline A\* và MDP cơ bản, giải thích lý do lựa chọn phương pháp (ưu/nhược điểm so với các hướng tiếp cận khác), chèn và bình luận `fig4_policy_and_trajectory.png`.
  3. **Thành viên C viết:** Thiết kế thực nghiệm, bảng kết quả 30 & 300 episodes (đủ 4 chỉ số + từng map riêng), phân tích độ nhạy (`fig1`, `fig2`, `fig3`), trình bày 2 ca thất bại/giới hạn và đề xuất cải thiện.
  4. **Cả nhóm chốt:** Viết phần Kết luận ngắn gọn, súc tích dựa trên số liệu thực tế.
* **Đầu ra cuối Ngày 11:** Bản nháp báo cáo đầy đủ 100% nội dung, bảng và 4 biểu đồ.

#### Ngày 12 — Biên tập Báo cáo, hoàn thiện `contributions.md` & Xuất PDF
* **Buổi sáng — Biên tập & Rà soát chéo báo cáo (Cả nhóm):**
  1. Cả 3 đọc chéo toàn văn bản để sửa lỗi chính tả, thống nhất ký hiệu ($s, a, T, R, \gamma, V_k, \pi_k^*$), đối chiếu lại mọi con số với `results/*.json`.
  2. Căn chỉnh bố cục (bảng không bị cắt trang, biểu đồ đủ nét khi zoom 100%), xuất file PDF cuối cùng và mở kiểm tra lỗi font tiếng Việt.
* **Buổi chiều — Hoàn thiện `contributions.md` & dọn `results/` (Cả nhóm):**
  3. Viết `contributions.md` rõ ràng gồm: bảng phân công 3 thành viên, danh sách file code/test mỗi người phụ trách, nhật ký kiểm thử chéo (ai review phần nào của ai, sửa lỗi gì) và thống kê commit/PR từ `git log --stat`.
  4. Dọn gọn thư mục `results/` chỉ giữ các file JSON và ảnh biểu đồ chính thức, kèm 1 file `results/README.txt` ngắn ghi lệnh tái lập kết quả.
* **Đầu ra cuối Ngày 12:** File báo cáo PDF hoàn chỉnh, `contributions.md` đầy đủ minh chứng, thư mục `results/` gọn sạch.

#### Ngày 13 — Kiểm thử đóng gói sạch & Tập Vấn đáp + Live-Edit
* **Phần 1 — Kiểm thử đóng gói trong thư mục sạch (30 phút, C thực hiện, A & B giám sát):**
  1. Tạo gói nén thử `AI_Warehouse_GroupXX.zip` chứa `agent.py`, file báo cáo PDF, `contributions.md`, và `results/`.
  2. Giải nén duy nhất `agent.py` từ gói ZIP vào **một thư mục mới hoàn toàn sạch** chỉ có mã nguồn `smart_warehouse_student` gốc (không có thư mục `experiments/` hay package ngoài).
  3. Chạy kiểm chứng lần cuối trong thư mục sạch đó:
     * `python evaluate.py --agent agent.py --seeds 10 --slip 0.2`
     * `python evaluate.py --agent agent.py --seeds 30 --slip 0.4`
     * `python web/server.py --agent agent.py --port 8765` (chạy thử replay 1 episode và evaluate all maps trên trình duyệt).
* **Phần 2 — Tập Vấn đáp giả lập & Live-Edit (90 phút, Cả nhóm):**
  4. **Code Walkthrough chéo (30 phút):** Mở `agent.py` (không nhìn chú thích), lần lượt mỗi người giải thích phần **người khác viết** (B giải thích `MDPModel`, C giải thích vòng lặp FH-VI & Fallback, A giải thích thiết kế thí nghiệm & các biểu đồ).
  5. **Hỏi đáp lý thuyết & số liệu (30 phút):** Bốc thăm trả lời đủ 7 câu ở Mục 4.2 kèm 3 câu hỏi trực tiếp về số liệu nhóm thu được (tại sao map B/C chênh lệch lớn hơn map A, tại sao `slip=0.4` A\* giảm mạnh...).
  6. **Thực hành Live-Edit bấm giờ 5 phút (30 phút):** Cả 3 người lần lượt tự thao tác đủ 3 bài tập Live-Edit ở Mục 4.2 trên máy mình và chạy `evaluate.py` đọc giải thích kết quả thay đổi.
* **Đầu ra cuối Ngày 13:** Gói ZIP sạch chạy không lỗi ở môi trường độc lập; cả 3 thành viên tự tin giải thích toàn bộ code, công thức và sửa tham số trực tiếp.

#### Ngày 14 — Rà soát cuối cùng & Nộp bài sớm
* **Cả nhóm (30 phút trước giờ nộp):**
  1. Kiểm tra lại tên gói nộp đúng định dạng `AI_Warehouse_GroupXX.zip` (điền đúng số nhóm `XX`).
  2. Mở trực tiếp file ZIP kiểm tra danh sách tệp: không lẫn `.git/`, `__pycache__/`, `.DS_Store`, hay file rác; mở file PDF bên trong ZIP xác nhận đọc tốt.
  3. Chạy xác nhận lại `agent.py` lấy từ trong file ZIP một lần cuối qua `evaluate.py`.
  4. Nộp lên Canvas LMS trước hạn chót ít nhất **6 tiếng**, chụp ảnh màn hình xác nhận nộp thành công gửi lên nhóm chat.
* **Đầu ra cuối Ngày 14:** Đã nộp bài an toàn, sẵn sàng bước vào buổi demo & vấn đáp.

---

## 4. Lộ trình học thuật toán & Chuẩn bị Vấn đáp

### 4.1. Đọc đúng 4 tài liệu trọng tâm
1. `Bai 2-Tim kiem mu.pdf`: PEAS, $E[U(a)]$, hạn chế của kế hoạch open-loop trong môi trường ngẫu nhiên, state abstraction.
2. `Bài 3 - Tìm kiếm theo kinh nghiệm.pdf`: A\*, Admissible heuristic, Bài toán nới lỏng.
3. `2025_MDPs_Part 1.pdf`: GridWorld trượt 0.2, Finite horizon & nonstationary policy, Bellman equations, Value Iteration (synchronous vs in-place), Policy Extraction.
4. `Bài 10 - Đánh giá hiệu năng.pdf`: chống leakage, repeated evaluation, 6 tiêu chí đánh giá, Occam's Razor.

### 4.2. Bộ câu hỏi vấn đáp & bài tập Live-Edit (tập vào Ngày 13)
* **Câu hỏi phải trả lời trôi chảy:**
  1. Tại sao A\* có đường ngắn nhất nhưng lại thua MDP ở `slip = 0.2`?
  2. Trạng thái `s = (r, c, carrying)` có ý nghĩa gì? Bỏ `carrying` có chạy được MDP không? *(Không, vì vi phạm tính chất Markov).*
  3. Tại sao khi trích xuất $\pi^*(s)$ phải tính tổng kỳ vọng $\sum_{s'} T(s,a,s')[R + \gamma V(s')]$ thay vì chỉ bước sang ô bên cạnh có $V(s')$ lớn nhất?
  4. Khác biệt giữa **MDP cơ bản (Stationary VI, $\gamma < 1$)** và **MDP cải tiến (Finite-Horizon VI, $\gamma = 1.0$, synchronous)** là gì?
  5. Tại sao trong `core/environment.py`, ở bước chạm `P` lần đầu lại không cộng `shaping_weight`?
  6. Nếu GV thay đổi bản đồ to hơn, đổi `slip` hoặc đổi `rewards`, `agent.py` có tự thích nghi không? *(Có, đọc động hoàn toàn từ `obs` + fallback).*
  7. Tại sao không dùng Logic/CSP, Minimax hay Neural Network cho bài này?
* **Live-Edit 5 phút (mỗi người tự thử):**
  1. Đổi `agent.py` từ Finite-Horizon ($\gamma=1.0$) sang Stationary VI ($\gamma=0.85$), chạy `evaluate.py` và giải thích sự thay đổi.
  2. In ra 4 giá trị $Q(s, a)$ tại vị trí hiện tại để chứng minh lý do robot chọn hành động.
  3. Tắt Policy Cache trong `agent.py` để đo thời gian cold-start thực tế chứng minh không gian lận.
