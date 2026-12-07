ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}

LEFT_OF = {
    'UP': 'LEFT',
    'RIGHT': 'UP',
    'DOWN': 'RIGHT',
    'LEFT': 'DOWN',
}

RIGHT_OF = {
    'UP': 'RIGHT',
    'RIGHT': 'DOWN',
    'DOWN': 'LEFT',
    'LEFT': 'UP',
}


class MDPModel:
    """Mô phỏng lại luật chơi của kho hàng từ gói dữ liệu `obs`"""

    def __init__(self, obs):
        # Đọc thông tin bản đồ và xác suất trượt từ obs
        self.grid = tuple(obs['grid'])
        self.height = len(self.grid)                  # Số hàng của bản đồ
        self.width = len(self.grid[0])                # Số cột của bản đồ
        self.pickup = tuple(obs['pickup'])            # Tọa độ ô lấy hàng P: (hàng, cột)
        self.goal = tuple(obs['goal'])                # Tọa độ ô giao hàng G: (hàng, cột)
        self.slip_probability = float(obs['slip_probability'])  # Xác suất trượt (mặc định 0.2)

        # Đọc bảng điểm thưởng/phạt R từ obs
        rewards = obs['rewards']
        self.step_penalty = float(rewards['step'])            # Phạt mỗi bước đi (-0.10)
        self.collision_penalty = float(rewards['collision'])  # Phạt đâm tường/biên (-0.50)
        self.pickup_reward = float(rewards['pickup'])         # Thưởng nhặt hàng lần đầu (+2.00)
        self.delivery_reward = float(rewards['delivery'])     # Thưởng giao hàng tại G (+10.00)
        self.shaping_weight = float(rewards['shaping_weight'])# Thưởng/phạt tiến gần/xa đích (±0.15)

        # Bước 1: Liệt kê tất cả trạng thái hợp lệ: (row, col, carrying)
        # Mỗi ô trống (khác '#') đều nhân đôi thành 2 trạng thái:
        #   - False: đứng ở ô đó khi CHƯA cầm hàng (đang tìm P)
        #   - True : đứng ở ô đó khi ĐÃ cầm hàng (đang mang tới G)
        self.states = []
        for row in range(self.height):
            for col in range(self.width):
                if self.grid[row][col] != '#':
                    self.states.append((row, col, False))
                    self.states.append((row, col, True))

        # Bước 2: Tính sẵn bảng chuyển trạng thái transitions[state][action]
        self.transitions = {}
        for state in self.states:
            self.transitions[state] = {}
            for action in ACTIONS:
                outcomes = self._build_outcomes(state, action)
                self.transitions[state][action] = outcomes

    def is_terminal(self, state):
        """Kiểm tra đã xong game chưa: chỉ thắng khi ĐÃ cầm hàng (True) VÀ đang đứng ở G."""
        row = state[0]
        col = state[1]
        carrying = state[2]

        if carrying and (row, col) == self.goal:
            return True
        else:
            return False

    def _move(self, state, direction):
        """Giả lập 1 bước đi CHẮC CHẮN theo `direction` (chưa tính trượt).
        Trả về: (trạng_thái_mới, điểm_thưởng_R_của_bước_này).
        """
        row = state[0]
        col = state[1]
        carrying = state[2]

        # Cộng độ lệch hướng đi để ra tọa độ ô định bước tới
        delta_row, delta_col = DELTAS[direction]
        next_row = row + delta_row
        next_col = col + delta_col

        # Kiểm tra có bước ra ngoài biên bản đồ hoặc đâm vào tường '#' không
        out_of_bounds = (
            (next_row < 0)
            or (next_row >= self.height)
            or (next_col < 0)
            or (next_col >= self.width)
        )
        if out_of_bounds:
            hit_wall = True
        elif self.grid[next_row][next_col] == '#':
            hit_wall = True
        else:
            hit_wall = False

        # Nếu đâm tường hoặc biên thì robot đứng yên tại ô cũ
        if hit_wall:
            next_row = row
            next_col = col

        # Cập nhật trạng thái cầm hàng: nếu đã cầm thì giữ nguyên, hoặc vừa bước vào P thì thành True
        if carrying:
            new_carrying = True
        elif (next_row, next_col) == self.pickup:
            new_carrying = True
        else:
            new_carrying = False

        next_state = (next_row, next_col, new_carrying)

        # Tính khoảng cách Manhattan = |r1 - r2| + |c1 - c2| tới mục tiêu TRƯỚC bước đi
        if carrying:
            target_before = self.goal
        else:
            target_before = self.pickup
        distance_before = abs(row - target_before[0]) + abs(col - target_before[1])

        # Tính khoảng cách Manhattan tới mục tiêu SAU bước đi
        if new_carrying:
            target_after = self.goal
        else:
            target_after = self.pickup
        distance_after = abs(next_row - target_after[0]) + abs(next_col - target_after[1])

        # Cộng dồn reward R(s, direction, s')
        reward = self.step_penalty                     # Phí bước đi (-0.10)
        if hit_wall:
            reward = reward + self.collision_penalty   # Phạt va tường/biên (-0.50)
        if (not carrying) and new_carrying:
            reward = reward + self.pickup_reward       # Thưởng nhặt hàng lần đầu (+2.00)
        if self.is_terminal(next_state):
            reward = reward + self.delivery_reward     # Thưởng giao hàng tại G (+10.00)

        # Chỉ áp dụng reward shaping khi không đổi giai đoạn (trước và sau đều False hoặc đều True)
        if new_carrying == carrying:
            reward = reward + self.shaping_weight * (distance_before - distance_after)

        return next_state, reward

    def _build_outcomes(self, state, action):
        """Tính tất cả kết quả có thể xảy ra khi ở `state` và bấm nút `action` (có tính trượt).
        Trả về list gồm các tuple: (xác_suất, trạng_thái_mới, reward, đã_kết_thúc_chưa).
        """
        # Nếu đã ở trạng thái kết thúc (đích G) thì đứng yên, xác suất 1.0, không thêm điểm
        if self.is_terminal(state):
            return [(1.0, state, 0.0, True)]

        # Chia thành 3 nhánh: đi đúng hướng (1 - slip), trượt trái (slip/2), trượt phải (slip/2)
        # Ví dụ slip = 0.2 -> 0.8 đi thẳng, 0.1 trượt trái, 0.1 trượt phải
        slip = self.slip_probability
        branches = [
            (action, 1.0 - slip),
            (LEFT_OF[action], slip / 2.0),
            (RIGHT_OF[action], slip / 2.0),
        ]

        # Cộng gộp xác suất nếu nhiều nhánh cho ra CÙNG 1 kết quả
        # Ví dụ ở góc (0,0) bấm UP: cả UP (0.8) và trượt LEFT (0.1) đều đập biên về (0,0) -> gộp thành 0.9
        merged_outcomes = {}
        for direction, probability in branches:
            if probability == 0.0:
                continue

            next_state, reward = self._move(state, direction)
            is_done = self.is_terminal(next_state)
            outcome_key = (next_state, reward, is_done)

            if outcome_key in merged_outcomes:
                merged_outcomes[outcome_key] = merged_outcomes[outcome_key] + probability
            else:
                merged_outcomes[outcome_key] = probability

        # Đổi từ dict sang list để vòng lặp dễ duyệt
        result = []
        for outcome_key, total_prob in merged_outcomes.items():
            next_state = outcome_key[0]
            reward = outcome_key[1]
            is_done = outcome_key[2]
            result.append((total_prob, next_state, reward, is_done))

        return result


class Agent:
    """Giải MDP bằng Value Iteration (gamma = 1.0)."""

    def __init__(self, eps=0.0000001, tie_tol=0.000000001):
        # eps (0.0000001): ngưỡng dừng sớm — nếu điểm cả bản đồ đổi ít hơn số này thì dừng vòng lặp
        self.eps = eps

        # tie_tol (0.000000001): ngưỡng coi 2 hướng là "hòa điểm"
        # Ví dụ: RIGHT được 9.5000000001 và DOWN được 9.5000000000 -> chênh <= tie_tol -> coi như bằng nhau
        self.tie_tol = tie_tol

        self.model = None
        # policies là từ điển 2 tầng: self.policies[k][state] = hướng đi tốt nhất khi còn k bước
        self.policies = {}
        # k_max: số vòng thực tế đã tính trước khi dừng sớm
        self.k_max = 0

    def reset(self, obs):
        """Chạy đúng 1 lần đầu mỗi ván: dựng mô hình MDP và tính xong toàn bộ bảng chỉ đường."""
        max_steps = int(obs.get('steps_remaining', 100))
        if max_steps < 1:
            max_steps = 1

        self.model = MDPModel(obs)
        # Giải chính xác theo đúng số bước còn lại (Finite-Horizon Value Iteration)
        self.policies, self.k_max = self._finite_horizon_vi(self.model, max_steps)

    def _compute_q(self, model, value_table, state, action, gamma):
        """Tính điểm kỳ vọng Q(state, action) nếu đứng ở `state` và bấm thử nút `action`.
        Công thức: Q = tổng [ xác_suất * (điểm_nhận_ngay + gamma * điểm_tương_lai_của_ô_mới) ]
        """
        q_value = 0.0
        outcomes = model.transitions[state][action]

        for probability, next_state, reward, is_done in outcomes:
            # Nếu bước này đã vào tới đích G (is_done = True) thì hết game -> tương lai = 0
            if is_done:
                future_value = 0.0
            else:
                future_value = value_table[next_state]

            branch_score = reward + gamma * future_value
            q_value = q_value + probability * branch_score

        return q_value

    def _choose_best_action(self, model, value_table, state, gamma):
        """Thử cả 4 hướng UP/RIGHT/DOWN/LEFT, trả về (hướng_tốt_nhất, điểm_Q_cao_nhất).
        Nếu có từ 2 hướng BẰNG ĐIỂM NHAU (hòa điểm), ưu tiên hướng đưa robot lại gần mục tiêu hơn.
        """
        best_q = float('-inf')  # Khởi tạo bằng âm vô cực để chắc chắn cập nhật ở hướng đầu tiên
        action_scores = []

        # Bước 1: Tính điểm Q cho từng hướng trong 4 hướng và tìm điểm cao nhất best_q
        for action in ACTIONS:
            q_val = self._compute_q(model, value_table, state, action, gamma)
            action_scores.append((action, q_val))
            if q_val > best_q:
                best_q = q_val

        # Bước 2: Gom tất cả các hướng có điểm Q bằng (hoặc gần bằng trong mức tie_tol) best_q
        tied_actions = []
        for action, q_val in action_scores:
            if best_q - q_val <= self.tie_tol:
                tied_actions.append(action)

        # Nếu chỉ có duy nhất 1 hướng cao điểm nhất (không bị hòa) -> chọn luôn hướng đó
        if len(tied_actions) == 1:
            return tied_actions[0], best_q

        # Bước 3: Xử lý hoà điểm (từ 2 hướng ngon ngang nhau, VD RIGHT=9.5 và DOWN=9.5)
        # -> Thử bước 1 ô theo từng hướng đang hòa, hướng nào giảm khoảng cách Manhattan tới đích hơn thì chọn
        row = state[0]
        col = state[1]
        carrying = state[2]
        if carrying:
            target = model.goal    # Đã cầm hàng -> so khoảng cách tới G
        else:
            target = model.pickup  # Chưa cầm hàng -> so khoảng cách tới P

        best_tied_action = tied_actions[0]
        best_distance = float('inf')

        for action in tied_actions:
            delta_row, delta_col = DELTAS[action]
            next_row = row + delta_row
            next_col = col + delta_col

            # Nếu hướng đó đâm tường/biên thì coi như đứng yên tại ô cũ
            out_of_bounds = (
                (next_row < 0)
                or (next_row >= model.height)
                or (next_col < 0)
                or (next_col >= model.width)
            )
            if out_of_bounds or (model.grid[next_row][next_col] == '#'):
                next_row = row
                next_col = col

            distance = abs(next_row - target[0]) + abs(next_col - target[1])
            if distance < best_distance:
                best_distance = distance
                best_tied_action = action

        return best_tied_action, best_q

    def _finite_horizon_vi(self, model, max_steps):
        """Thuật toán chính: Finite-Horizon Value Iteration (gamma = 1.0).
        Tính ngược từ k = 1 (còn 1 bước cuối) lên k = max_steps (còn 100 bước).
        Tính bảng mới hoàn toàn từ bảng cũ và dừng sớm (Early-Stop).
        """
        # Vòng k = 0 (hết giờ, còn 0 bước): mọi trạng thái có điểm bằng 0.0
        value_table = {}
        for state in model.states:
            value_table[state] = 0.0

        policies = {}
        k_max = 0

        for k in range(1, max_steps + 1):
            new_value_table = {}  # Bảng điểm mới cho vòng k (tách riêng khỏi bảng cũ k-1)
            policy_k = {}         # Bảng mũi tên chỉ đường riêng cho lúc còn đúng k bước
            max_delta = 0.0       # Theo dõi ô thay đổi điểm nhiều nhất ở vòng này

            for state in model.states:
                # Ô đích G (carrying=True) không cần đi nữa nên điểm luôn là 0.0
                if model.is_terminal(state):
                    new_value_table[state] = 0.0
                    policy_k[state] = ACTIONS[0]
                    continue

                # Thử 4 hướng với gamma = 1.0 
                best_action, best_q = self._choose_best_action(
                    model, value_table, state, gamma=1.0
                )
                new_value_table[state] = best_q
                policy_k[state] = best_action

                # Đo xem ô này vừa thay đổi bao nhiêu so với vòng trước
                diff = abs(best_q - value_table[state])
                if diff > max_delta:
                    max_delta = diff

            # Lưu bảng mũi tên của vòng k và chuyển sang dùng bảng điểm mới
            policies[k] = policy_k
            k_max = k
            value_table = new_value_table

            # Dừng sớm (Early-Stop): nếu cả bản đồ gần như hết đổi điểm -> dừng luôn cho nhanh
            # Từ bước lớn hơn k_max trở đi, chiến lược tối ưu cũng giống hệt vòng k_max
            if max_delta < self.eps:
                break

        return policies, k_max

    def act(self, obs):
        """Được gọi ở MỖI BƯỚC robot di chuyển thật: chỉ tra bảng đáp án đã tính sẵn."""
        position = obs['position']
        row = position[0]
        col = position[1]
        carrying = bool(obs['carrying'])
        current_state = (row, col, carrying)

        # Xem còn bao nhiêu bước nữa hết giờ để chọn đúng bảng policies[k]
        steps_remaining = int(obs.get('steps_remaining', 1))
        if steps_remaining < 1:
            steps_remaining = 1

        # Nếu còn nhiều hơn k_max bước (do đã dừng sớm) thì dùng bảng của k_max
        k = steps_remaining
        if k > self.k_max:
            k = self.k_max

        if (k in self.policies) and (current_state in self.policies[k]):
            return self.policies[k][current_state]
        else:
            return ACTIONS[0]
