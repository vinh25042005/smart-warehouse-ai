# SMART WAREHOUSE AI CHALLENGE

**Bài tập nhóm – Học phần Trí tuệ nhân tạo (AI)**  
**Chủ đề:** Xây dựng, tối ưu và đánh giá tác tử AI trong môi trường kho hàng thông minh  
**Quy mô nhóm:** Tối thiểu 2 sinh viên, tối đa 3 sinh viên/nhóm  

> **Mục tiêu:** Thiết kế, cài đặt và đánh giá một tác tử AI điều khiển robot vận chuyển hàng hóa trong kho. **Sinh viên được tự do lựa chọn thuật toán hoặc kết hợp nhiều thuật toán**, miễn tuân thủ giao diện lập trình trong `agent.py`, luật môi trường và quy định đánh giá. Mỗi thành viên phải trực tiếp lập trình, kiểm thử hoặc thực hiện thí nghiệm bằng mã nguồn, đồng thời tham gia kiểm thử chéo.

## 1. Bối cảnh và mô tả bài toán

Một kho hàng thông minh được biểu diễn bằng bản đồ lưới (GridWorld), kích thước điển hình **8 × 8** ô. Một robot xuất phát từ điểm **S (Start)**, cần di chuyển đến **P (Pickup)** để lấy một kiện hàng, sau đó vận chuyển đến **G (Goal)** để giao hàng. Trong kho có các ô vật cản (`#`) mà robot không thể đi xuyên qua.

Các ký hiệu bản đồ:

| Ký hiệu | Ý nghĩa |
|---|---|
| `S` | Vị trí robot xuất phát |
| `P` | Vị trí nhận hàng; robot tự nhận hàng khi đi vào ô này |
| `G` | Vị trí giao hàng; hoàn thành khi robot mang hàng đến đây |
| `#` | Vật cản, không thể đi qua |
| `.` | Ô trống có thể di chuyển |

Ví dụ minh họa:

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

Robot có bốn hành động: `UP`, `RIGHT`, `DOWN`, `LEFT`. Nếu hành động đưa robot vào tường hoặc ra ngoài bản đồ, robot vẫn ở vị trí cũ và có thể bị phạt.

### Môi trường xác định và ngẫu nhiên

- **Xác định:** Khi `slip_probability = 0`, robot luôn di chuyển đúng hướng yêu cầu (trừ khi bị chặn).
- **Ngẫu nhiên:** Mặc định `slip_probability = 0.20`. Robot di chuyển đúng hướng yêu cầu với xác suất 0,80; lệch sang một trong hai hướng vuông góc, mỗi hướng xác suất 0,10.
- Robot quan sát được trạng thái hiện tại và bản đồ nhưng **không được biết trước kết quả ngẫu nhiên của bước di chuyển tiếp theo**.
- Nhiệm vụ thành công khi robot đã lấy hàng tại `P` và giao hàng tại `G` trong tối đa **100 bước**.

### Mô hình MDP

- **Trạng thái:** `s = (row, column, carrying)`, trong đó `carrying ∈ {False, True}`.
- **Không gian hành động:** `A = {UP, RIGHT, DOWN, LEFT}`.
- **Hàm chuyển trạng thái:** Phụ thuộc vào vị trí, vật cản và xác suất trượt.
- **Hàm thưởng mặc định:**

| Sự kiện | Reward |
|---|---:|
| Mỗi bước di chuyển | −0,10 |
| Va vào vật cản / ranh giới (cộng thêm) | −0,50 |
| Nhận kiện hàng lần đầu | +2,00 |
| Giao hàng thành công | +10,00 |
| Tiến gần mục tiêu hiện tại 1 ô theo Manhattan | +0,15 |
| Đi xa mục tiêu hiện tại 1 ô theo Manhattan | −0,15 |

*Lưu ý:* Reward theo khoảng cách chỉ được áp dụng khi không có chuyển giai đoạn nhặt hàng trong bước đó. Quy tắc chuẩn được cài đặt trong `core/environment.py`; sinh viên không được sửa engine để thay đổi kết quả đánh giá.

## 2. Yêu cầu thực hiện

### 2.1. Xây dựng tác tử AI (agent)

Mỗi nhóm thiết kế và cài đặt **một tác tử AI** để hoàn thành quy trình nhận và giao hàng. Sinh viên **không bị giới hạn hoặc bắt buộc sử dụng bất kỳ thuật toán cụ thể nào**; có thể tự lựa chọn phương pháp tìm kiếm, lập kế hoạch, tối ưu hóa, học tăng cường, heuristic hoặc kết hợp nhiều kỹ thuật phù hợp.

Yêu cầu tối thiểu:

1. Agent hoạt động trên các bản đồ được cung cấp, nhận trạng thái quan sát hiện tại và đưa ra hành động hợp lệ.
2. Agent phải thực hiện được nhiệm vụ đi từ `S` đến `P`, nhận kiện hàng, sau đó đến `G` để giao hàng; xử lý vật cản và sự không chắc chắn trong chuyển động.
3. Tuân thủ **giao diện của lớp `Agent` trong `agent.py`**, đặc biệt `reset(obs)` và `act(obs)`; `act(obs)` chỉ được trả về một trong bốn hành động `UP`, `RIGHT`, `DOWN`, `LEFT`.
4. Không sử dụng thông tin về kết quả ngẫu nhiên của các bước tương lai, không hard-code chuỗi hành động theo bản đồ/seed đánh giá và không sửa môi trường để thay đổi kết quả chấm.
5. Mã nguồn phải có khả năng chạy lặp lại, được chú thích đủ để giải thích phương pháp và tái lập kết quả.

### 2.2. Thử nghiệm, cải tiến và phân tích

Mỗi nhóm cần:

1. Xây dựng **một phiên bản cơ sở (baseline)** và ít nhất **một phiên bản cải tiến** hoặc hai cấu hình có ý nghĩa để so sánh.
2. Đánh giá trên **ít nhất 3 bản đồ × 10 random seeds = 30 lượt chạy cho mỗi phiên bản/cấu hình**, với `slip_probability = 0.2` (trừ khi giảng viên công bố cấu hình khác).
3. Báo cáo các chỉ số: **success rate**, **mean reward**, **mean steps** và **mean steps (successful)**.
4. Thực hiện ít nhất một thí nghiệm thay đổi điều kiện môi trường (ví dụ xác suất trượt) hoặc tham số/chức năng của agent; phân tích ảnh hưởng tới kết quả.
5. Phân tích ít nhất một trường hợp thất bại, hành vi chưa tối ưu hoặc giới hạn của giải pháp; đề xuất hướng cải thiện.
6. Giải thích rõ **vì sao lựa chọn phương pháp**, cách cài đặt, ưu/nhược điểm và mức tài nguyên tính toán hoặc dữ liệu cần sử dụng (nếu có huấn luyện).

**Nguyên tắc chấm:** Không áp đặt một thuật toán tối ưu duy nhất. Kết quả vận hành, tính đúng đắn, chất lượng thực nghiệm, khả năng giải thích và mức độ tham gia của các thành viên đều được đánh giá.

## 3. Tệp mã nguồn và quy định chỉnh sửa

Giảng viên cung cấp gói `smart_warehouse_student.zip` gồm:

```text
smart_warehouse_ai/
├── agent.py                  # Sinh viên cài đặt và nộp tệp này
├── core/
│   ├── environment.py        # Môi trường, bản đồ, luật di chuyển, reward
│   └── runner.py             # Chạy agent và thu thập kết quả
├── evaluate.py               # Đánh giá bằng dòng lệnh
├── web/
│   ├── server.py             # Máy chủ web chạy trên localhost
│   └── index.html            # Giao diện trực quan, replay, thống kê
├── tests/
│   └── test_environment.py   # Kiểm thử engine
├── README.md
└── REQUIREMENTS.md
```

**Sinh viên nộp `agent.py` theo cấu trúc được cung cấp.** Có thể viết thêm hàm, lớp phụ trợ ngay trong tệp này; có thể tạo notebook hoặc script thí nghiệm riêng khi phát triển. Không chỉnh sửa `core/` hoặc `web/` để thay đổi luật mô phỏng hay kết quả đánh giá.

Giao diện chính cần giữ tương thích với bộ chạy:

```python
agent = Agent()
agent.reset(obs)
action = agent.act(obs)  # 'UP', 'RIGHT', 'DOWN' hoặc 'LEFT'
```

**Bộ mã nguồn đã chuẩn hóa:** Công cụ chạy chỉ gọi `Agent()`, `reset(obs)` và `act(obs)`; không còn tham số chọn thuật toán. Nhóm triển khai phương pháp tùy chọn ngay trong `agent.py`, không đổi tên lớp và các phương thức bắt buộc.

## 4. Hướng dẫn chạy thử và tự đánh giá

Cài Python 3.9+ và giải nén bộ mã nguồn. Từ thư mục gốc dự án, chạy kiểm thử môi trường:

```bash
python -m unittest discover -s tests -v
```

Để đánh giá agent trên cả ba bản đồ (mỗi bản đồ 10 random seeds):

```bash
python evaluate.py --agent agent.py --seeds 10 --slip 0.2
```

Không có tham số `--algorithm`: bộ đánh giá gọi trực tiếp agent do nhóm tự cài đặt.

Để quan sát robot di chuyển qua giao diện web:

```bash
python web/server.py
```

Mở trình duyệt tại **http://127.0.0.1:8765**. Chọn bản đồ và tham số thử nghiệm, sau đó chạy một episode hoặc đánh giá nhiều seed trên một hoặc cả ba bản đồ.

**Chú ý:** `agent.py` được cung cấp chỉ là bộ khung; nhóm cần thay thế hoặc mở rộng logic chọn hành động để thực hiện giải pháp riêng. Các cấu hình và bộ kiểm thử ẩn có thể được giảng viên sử dụng khi chấm.
## 5. Tổ chức nhóm và yêu cầu tham gia

Mỗi nhóm gồm **từ 2 đến 3 sinh viên** (tối thiểu 2, tối đa 3); không chấp nhận nhóm 1 người hoặc nhóm từ 4 người trở lên. Nhóm tự phân công công việc phù hợp với giải pháp đã lựa chọn, chẳng hạn thiết kế thuật toán, cài đặt, kiểm thử, tổ chức thí nghiệm và phân tích kết quả; **không bắt buộc chia theo tên thuật toán**.

- **Mỗi thành viên phải trực tiếp viết code hoặc script kiểm thử/thí nghiệm**, không chỉ làm slide hoặc báo cáo.
- **Mỗi thành viên phải kiểm thử chéo** ít nhất một phần do người khác lập trình.
- Mọi thành viên phải hiểu giải pháp chung, có thể giải thích code, thay đổi tham số và nhận xét kết quả.
- Trong buổi demo, giảng viên có quyền chỉ định ngẫu nhiên một sinh viên giải thích hoặc chỉnh sửa một phần bất kỳ trong giải pháp của nhóm.

## 6. Sản phẩm và phương thức nộp trên Canvas

Mỗi nhóm nộp **một tệp ZIP**, đặt tên `AI_Warehouse_GroupXX.zip`, bao gồm:

1. **`agent.py`:** Cài đặt giải pháp AI do nhóm lựa chọn, tương thích API đã quy định và chạy được qua ít nhất một nhánh đánh giá hỗ trợ.
2. **`slide_report.pdf`:** Trình bày lý do chọn phương pháp, mô tả cách cài đặt, kết quả định lượng, so sánh baseline và phiên bản cải tiến, tối thiểu hai biểu đồ/bảng, phân tích tình huống thất bại và kết luận.
3. **`contributions.md`:** Bảng phân công và minh chứng đóng góp của từng thành viên (phần code, thí nghiệm, kiểm thử chéo, commit nếu có).
4. **Thư mục `results/` (nếu có):** Kết quả JSON, đồ thị và log chạy thử để giảng viên tái lập.

**Hạn nộp:** Theo lịch GV thông báo qua Canvas LMS.  

## 7. Cách chấm điểm

Điểm bài tập được xác định theo ba thành phần:

| Thành phần | Trọng số | Hình thức đánh giá |
|---|---:|---|
| **Thuật toán (`agent.py`)** | **40%** | Đánh giá giải pháp qua mã nguồn, khả năng thực hiện nhiệm vụ và kết quả chạy thử trên môi trường kiểm thử. |
| **Báo cáo (`slide_report.pdf`)** | **30%** | Đánh giá mô tả giải pháp, thiết kế thực nghiệm, phân tích kết quả và kết luận. |
| **Vấn đáp (cá nhân)** | **30%** | Đánh giá hiểu biết của từng sinh viên về giải pháp của nhóm, khả năng giải thích mã nguồn, kết quả và trả lời câu hỏi của giảng viên. |
| **Tổng cộng** | **100%** | |

**Lưu ý:** Thành phần thuật toán và báo cáo được đánh giá theo sản phẩm chung của nhóm; thành phần vấn đáp được chấm riêng cho từng sinh viên. Vì vậy, các thành viên trong cùng nhóm có thể nhận điểm tổng kết khác nhau.

## 8. Quy định bổ sung

- Không hard-code đường đi hoặc kết quả dựa trên các seed/bản đồ công khai; giảng viên sẽ kiểm tra trên bản đồ và seed khác.
- Được tham khảo tài liệu và công cụ hỗ trợ lập trình theo quy định của giảng viên, nhưng nhóm phải giải thích được nội dung mình nộp.
- Mã nguồn là mã Python được thực thi trực tiếp; **không công khai máy chủ web trên Internet và không chạy các submission không tin cậy ngoài môi trường cách ly**.
- Các nhóm dùng cùng môi trường, cấu hình, reward và bộ chỉ số khi so sánh kết quả.

---
**Tệp đính kèm cần công bố cùng bài tập:** `smart_warehouse_student.zip` (bộ mã nguồn sinh viên).  
**Hỗ trợ:** Sử dụng mục Discussions/Announcements của học phần trên Canvas để trao đổi các câu hỏi về API, môi trường và quy chế nộp bài.
