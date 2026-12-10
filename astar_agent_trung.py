"""A* Online Replanning Baseline (Thành viên C).

Ý tưởng chính:
- Chia nhiệm vụ làm 2 chặng theo trạng thái `carrying`: đi tìm P trước, lấy xong mới đi về G.
- Dùng A* với heuristic Manhattan để tìm đường ngắn nhất không vướng tường.
- Vì môi trường có trượt ngẫu nhiên (slip), mỗi lượt đều chạy lại A* từ vị trí mới (`act`),
  chỉ lấy bước đầu tiên của đường đi để kịp điều chỉnh nếu bị trượt lệch hướng.
"""

import heapq

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')  # 4 hành động hợp lệ theo chuẩn core/environment.py
DELTAS = {
    'UP': (-1, 0),    # lên 1 hàng (row giảm)
    'RIGHT': (0, 1),  # sang phải 1 cột (col tăng)
    'DOWN': (1, 0),   # xuống 1 hàng (row tăng)
    'LEFT': (0, -1),  # sang trái 1 cột (col giảm)
}


class Agent:
    """Agent Baseline dùng A* lập kế hoạch lại ở từng bước (Online Replanning)."""

    def __init__(self):
        self.grid = ()
        self.height = 0
        self.width = 0
        self.pickup = (0, 0)
        self.goal = (0, 0)

    def reset(self, obs):
        """Được gọi đầu mỗi episode để đọc bản đồ và tọa độ đích mới."""
        self.grid = tuple(obs['grid'])
        self.height = len(self.grid)
        self.width = len(self.grid[0]) if self.height > 0 else 0  # đọc động kích thước để chạy mọi map ẩn
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])

    @staticmethod
    def _manhattan(a, b):
        """Khoảng cách Manhattan |r1 - r2| + |c1 - c2|.

        Robot chỉ đi 4 hướng với chi phí mỗi bước = 1, nên khoảng cách Manhattan
        không bao giờ ước lượng quá số bước thật (admissible) -> A* luôn ra đường ngắn nhất.
        """
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_walkable(self, r, c):
        """Kiểm tra ô (r, c) nằm trong bản đồ và không bị chặn bởi tường '#'."""
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r][c] != '#'

    def _neighbors(self, pos):
        """Sinh tối đa 4 ô kề hợp lệ kèm hành động đi từ `pos` sang ô đó."""
        r, c = pos
        for action in ACTIONS:
            dr, dc = DELTAS[action]
            nr, nc = r + dr, c + dc
            if self._is_walkable(nr, nc):
                yield action, (nr, nc)

    def _astar_first_action(self, start, target):
        """Chạy A* từ `start` tới `target` và trả về hành động đầu tiên."""
        # Nếu đã đứng ngay tại đích thì bước ra ô trống bất kỳ để tránh đứng yên đâm tường
        if start == target:
            for action, _ in self._neighbors(start):
                return action
            return ACTIONS[0]

        counter = 0  # số thứ tự tăng dần để phá hòa khi nhiều ô có cùng f_score
        open_heap = [(self._manhattan(start, target), counter, start)]  # (f, counter, pos)
        g_score = {start: 0}  # g(n): số bước ít nhất đã biết từ `start` tới ô n
        parent = {}           # map: ô_con -> (ô_cha, action) dùng để truy vết đường đi
        closed = set()        # tập các ô đã mở rộng xong với g_score tối ưu

        while open_heap:
            _, _, current = heapq.heappop(open_heap)

            # Lazy deletion: một ô có thể được đẩy vào heap nhiều lần khi tìm thấy đường ngắn hơn,
            # lần pop đầu tiên luôn có f nhỏ nhất nên các bản sao cũ phía sau bỏ qua luôn.
            if current in closed:
                continue

            if current == target:
                # Lần ngược từ `target` về ô ngay sát `start` để lấy đúng hành động đầu tiên
                node = current
                while parent[node][0] != start:
                    node = parent[node][0]
                return parent[node][1]

            closed.add(current)
            next_g = g_score[current] + 1  # chi phí bước trên lưới đồng nhất bằng 1

            for action, nxt in self._neighbors(current):
                if nxt in closed:
                    continue
                if next_g < g_score.get(nxt, float('inf')):  # tìm được đường tới `nxt` ngắn hơn trước đó
                    g_score[nxt] = next_g
                    parent[nxt] = (current, action)
                    counter += 1
                    f_score = next_g + self._manhattan(nxt, target)  # f(n) = g(n) + h(n)
                    heapq.heappush(open_heap, (f_score, counter, nxt))

        # Fallback an toàn nếu bản đồ bị bịt kín đường tới mục tiêu
        for action, _ in self._neighbors(start):
            return action
        return ACTIONS[0]

    def act(self, obs):
        """Chọn bước đi tiếp theo bằng cách lập lại kế hoạch A* ở mỗi lượt."""
        pos = tuple(obs['position'])
        target = self.goal if obs['carrying'] else self.pickup  # chưa có hàng -> nhắm P, đã lấy -> nhắm G

        # Lưu ý hạn chế của Baseline: A* coi đường đi là tất định (không xét slip_probability),
        # nên vẫn có xu hướng đi sát tường và dễ bị phạt -0.50 khi trượt vào '#'.
        return self._astar_first_action(pos, target)
