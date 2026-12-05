# Smart Warehouse AI Challenge — Bộ mã nguồn dành cho sinh viên

**Học phần:** Trí tuệ nhân tạo (AI)  
**Thời gian:** 10–14 ngày  
**Quy mô nhóm:** 2–3 sinh viên  
**Ngôn ngữ:** Python >= 3.9, không yêu cầu thư viện ngoài

## Mục tiêu

Xây dựng **một tác tử (agent) sử dụng thuật toán tự chọn** để điều khiển robot lấy hàng tại `P` và giao tại `G` trên bản đồ GridWorld. Không bắt buộc A*, Value Iteration, Q-learning hay bất kỳ thuật toán cụ thể nào.

### Bản đồ mẫu

```text
S..#....
.#...#..
...#....
..#..P..
.....#..
.#...#..
...#....
......G.
```

`S`: xuất phát; `P`: lấy hàng; `G`: giao hàng; `#`: vật cản; `.`: ô trống. Robot có bốn hành động `UP`, `RIGHT`, `DOWN`, `LEFT`. Mặc định môi trường có xác suất trượt `0.2` (đi đúng hướng 0.8, rẽ trái/phải mỗi hướng 0.1). Thời hạn một episode: 100 bước.

### Giao diện bắt buộc của `agent.py`

```python
class Agent:
    def __init__(self):
        pass

    def reset(self, obs):
        # Được gọi đầu mỗi episode; đọc bản đồ/chuẩn bị agent
        pass

    def act(self, obs):
        # Trả về một trong 'UP', 'RIGHT', 'DOWN', 'LEFT'
        return 'UP'
```

Một `Agent()` mới được tạo cho mỗi episode, sau đó gọi `reset(obs)` và lặp `act(obs)`. Agent được phép lưu trạng thái nội bộ và cài hàm phụ trợ ngay trong `agent.py`. **Chỉ nộp `agent.py`**, vì vậy không đặt phụ thuộc bắt buộc vào script ngoài file này. Có thể dùng thư viện chuẩn Python.

`obs` là dictionary chứa: `grid`, `position` (row, col), `carrying`, `pickup`, `goal`, `step`, `steps_remaining`, `slip_probability`, `rewards`, `actions`, `map_name`. Agent không biết trước kết quả trượt ở bước tiếp theo.

## Chạy bằng dòng lệnh

Tại thư mục chứa `agent.py`:

```bash
python -m unittest discover -s tests -v
python evaluate.py --agent agent.py --seeds 10 --slip 0.2
python evaluate.py --agent agent.py --maps warehouse_a --seeds 5 --output results/eval.json
```

Không còn tham số `--algorithm` hoặc `--train-episodes`. Đánh giá mặc định 3 bản đồ × 10 seeds = **30 episodes**. Các chỉ số: `success_rate`, `mean_reward`, `mean_steps`, `mean_steps_successful`.

## Giao diện web (chạy local)

```bash
python web/server.py
```

Mở `http://127.0.0.1:8765`. Có thể chọn bản đồ, seed, slip, chạy một episode và xem replay; hoặc chọn tất cả bản đồ để đánh giá nhiều seed.

Kiểm tra một file nộp khác do giảng viên đã tải về:

```bash
python web/server.py --agent /path/to/submitted/agent.py --port 8765
```

Chạy lại máy chủ khi muốn đổi sang file khác. **Chỉ chạy mã nguồn đáng tin cậy trên máy cá nhân; server này không có sandbox bảo mật.**

## Cấu trúc dự án

```text
smart_warehouse_ai/
├── agent.py                 # PHẦN SINH VIÊN CÀI ĐẶT
├── core/
│   ├── environment.py       # Engine chuẩn; không chỉnh sửa
│   └── runner.py            # Runner cho Agent() tùy ý
├── evaluate.py              # Đánh giá tự động
├── web/
│   ├── server.py            # API local
│   └── index.html           # Replay, thống kê
├── tests/test_environment.py
├── README.md
└── REQUIREMENTS.md
```

## Yêu cầu nộp và cách chấm

Nhóm 2–3 sinh viên nộp `AI_Warehouse_GroupXX.zip` gồm `agent.py`, `report.pdf` (tối đa 4 trang), `contributions.md`, và `results/` (nếu có). Mỗi thành viên phải có đóng góp lập trình hoặc kiểm thử/thí nghiệm và tham gia kiểm thử chéo.

| Thành phần | Tỷ trọng |
|---|---:|
| Thuật toán (`agent.py`) | 40% |
| Báo cáo (`report.pdf`) | 30% |
| Vấn đáp cá nhân | 30% |

Điểm thuật toán và báo cáo tính theo nhóm; vấn đáp chấm riêng từng sinh viên.

> Mã nguồn khởi tạo cố tình dùng hành động placeholder `UP` và chưa giải được nhiệm vụ. Đây **không phải đáp án**; sinh viên tự cài đặt giải pháp.
