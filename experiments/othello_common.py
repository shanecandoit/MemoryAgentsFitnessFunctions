from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


BOARD_SIZE = 8
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
PASS_ACTION = NUM_CELLS
ACTION_DIM = NUM_CELLS + 1
OBS_DIM = NUM_CELLS + 2
BLACK = 1
WHITE = -1
EMPTY = 0
DIRECTIONS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass
class EpisodeFrame:
    board: list[int]
    label: str
    black_count: int
    white_count: int
    last_action: int | None = None
    last_player: str | None = None


@dataclass
class EpisodeTrace:
    environment: str
    seed: int
    total_reward: float
    winner: str
    black_count: int
    white_count: int
    frames: list[EpisodeFrame]


def initial_board() -> np.ndarray:
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    mid = BOARD_SIZE // 2
    board[mid - 1, mid - 1] = WHITE
    board[mid, mid] = WHITE
    board[mid - 1, mid] = BLACK
    board[mid, mid - 1] = BLACK
    return board


def action_to_coords(action: int) -> tuple[int, int]:
    return divmod(action, BOARD_SIZE)


def action_to_label(action: int | None) -> str:
    if action is None:
        return "-"
    if action == PASS_ACTION:
        return "pass"
    row, col = action_to_coords(action)
    return f"{chr(ord('A') + col)}{row + 1}"


def count_discs(board: np.ndarray) -> tuple[int, int]:
    black_count = int(np.count_nonzero(board == BLACK))
    white_count = int(np.count_nonzero(board == WHITE))
    return black_count, white_count


def winner_from_board(board: np.ndarray) -> str:
    black_count, white_count = count_discs(board)
    if black_count > white_count:
        return "black"
    if white_count > black_count:
        return "white"
    return "draw"


def disc_diff(board: np.ndarray) -> int:
    black_count, white_count = count_discs(board)
    return black_count - white_count


def _collect_flips(board: np.ndarray, row: int, col: int, player: int) -> list[tuple[int, int]]:
    if board[row, col] != EMPTY:
        return []
    flips: list[tuple[int, int]] = []
    for dr, dc in DIRECTIONS:
        r = row + dr
        c = col + dc
        line: list[tuple[int, int]] = []
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == -player:
            line.append((r, c))
            r += dr
            c += dc
        if line and 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == player:
            flips.extend(line)
    return flips


def legal_moves(board: np.ndarray, player: int) -> list[int]:
    moves: list[int] = []
    for action in range(NUM_CELLS):
        row, col = action_to_coords(action)
        if _collect_flips(board, row, col, player):
            moves.append(action)
    return moves if moves else [PASS_ACTION]


def apply_action(board: np.ndarray, player: int, action: int) -> np.ndarray:
    next_board = board.copy()
    if action == PASS_ACTION:
        return next_board
    row, col = action_to_coords(action)
    flips = _collect_flips(next_board, row, col, player)
    if not flips:
        raise ValueError(f"Illegal Othello action: {action}")
    next_board[row, col] = player
    for flip_row, flip_col in flips:
        next_board[flip_row, flip_col] = player
    return next_board


def board_to_observation(board: np.ndarray, legal_for_black: list[int]) -> np.ndarray:
    flat_board = board.astype(np.float64, copy=False).reshape(-1)
    pass_flag = 1.0 if legal_for_black == [PASS_ACTION] else 0.0
    progress = float(np.count_nonzero(board != EMPTY) / NUM_CELLS)
    return np.concatenate([flat_board, np.array([pass_flag, progress], dtype=np.float64)])


def _score_move_for_player(board: np.ndarray, player: int, action: int) -> tuple[int, int, int]:
    next_board = apply_action(board, player, action)
    player_count = int(np.count_nonzero(next_board == player))
    opponent_count = int(np.count_nonzero(next_board == -player))
    corners_owned = 0
    for row, col in ((0, 0), (0, BOARD_SIZE - 1), (BOARD_SIZE - 1, 0), (BOARD_SIZE - 1, BOARD_SIZE - 1)):
        if next_board[row, col] == player:
            corners_owned += 1
    return player_count - opponent_count, corners_owned, action


def choose_greedy_opponent_action(board: np.ndarray, rng: np.random.Generator) -> int:
    legal = legal_moves(board, WHITE)
    if legal == [PASS_ACTION]:
        return PASS_ACTION
    scored = [_score_move_for_player(board, WHITE, action) for action in legal]
    best_diff = max(score[0] for score in scored)
    finalists = [score for score in scored if score[0] == best_diff]
    best_corner_count = max(score[1] for score in finalists)
    finalists = [score for score in finalists if score[1] == best_corner_count]
    finalists.sort(key=lambda item: item[2])
    pick = finalists[int(rng.integers(0, len(finalists)))]
    return int(pick[2])


class OthelloVsGreedyEnv:
    def __init__(self) -> None:
        self.rng = np.random.default_rng()
        self.board = initial_board()
        self.done = False

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, int]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.board = initial_board()
        self.done = False
        legal = legal_moves(self.board, BLACK)
        return board_to_observation(self.board, legal), {"legal_count": len(legal)}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self.done:
            raise RuntimeError("Environment is done; call reset().")

        board_before = self.board.copy()
        legal_black = legal_moves(board_before, BLACK)
        illegal_override = False
        if action not in legal_black:
            illegal_override = True
            action = legal_black[0]

        board_after_black = apply_action(board_before, BLACK, action)
        reward = float((disc_diff(board_after_black) - disc_diff(board_before)) / NUM_CELLS)
        opponent_action = PASS_ACTION

        if np.all(board_after_black != EMPTY):
            self.board = board_after_black
            self.done = True
        else:
            opponent_action = choose_greedy_opponent_action(board_after_black, self.rng)
            board_after_white = apply_action(board_after_black, WHITE, opponent_action)
            reward += float((disc_diff(board_after_white) - disc_diff(board_after_black)) / NUM_CELLS)
            self.board = board_after_white
            if np.all(self.board != EMPTY) or (action == PASS_ACTION and opponent_action == PASS_ACTION):
                self.done = True

        if self.done:
            winner = winner_from_board(self.board)
            if winner == "black":
                reward += 1.0
            elif winner == "white":
                reward -= 1.0

        legal_next = legal_moves(self.board, BLACK)
        observation = board_to_observation(self.board, legal_next)
        black_count, white_count = count_discs(self.board)
        return observation, reward, self.done, False, {
            "illegal_override": illegal_override,
            "black_action": int(action),
            "opponent_action": int(opponent_action),
            "board_before": board_before.reshape(-1).tolist(),
            "board_after": self.board.reshape(-1).tolist(),
            "black_count": black_count,
            "white_count": white_count,
            "winner": winner_from_board(self.board) if self.done else "ongoing",
            "legal_actions": legal_black,
        }


def trace_frame(board: np.ndarray, label: str, last_action: int | None, last_player: str | None) -> EpisodeFrame:
    black_count, white_count = count_discs(board)
    return EpisodeFrame(
        board=board.reshape(-1).astype(int).tolist(),
        label=label,
        black_count=black_count,
        white_count=white_count,
        last_action=last_action,
        last_player=last_player,
    )


def save_episode_trace(path: Path, trace: EpisodeTrace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(trace), indent=2), encoding="utf-8")


def load_episode_trace(path: Path) -> EpisodeTrace:
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = [EpisodeFrame(**frame) for frame in payload["frames"]]
    return EpisodeTrace(
        environment=payload["environment"],
        seed=int(payload["seed"]),
        total_reward=float(payload["total_reward"]),
        winner=str(payload["winner"]),
        black_count=int(payload["black_count"]),
        white_count=int(payload["white_count"]),
        frames=frames,
    )


def _draw_board_frame(frame: EpisodeFrame, title: str, cell_size: int = 64) -> Any:
    from PIL import Image, ImageDraw

    header_height = 96
    footer_height = 56
    board_px = BOARD_SIZE * cell_size
    image = Image.new("RGB", (board_px, header_height + board_px + footer_height), (245, 240, 228))
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, header_height, board_px, header_height + board_px), fill=(26, 97, 57))
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            x0 = col * cell_size
            y0 = header_height + row * cell_size
            x1 = x0 + cell_size
            y1 = y0 + cell_size
            draw.rectangle((x0, y0, x1, y1), outline=(14, 55, 31), width=2)

            value = frame.board[row * BOARD_SIZE + col]
            if value == EMPTY:
                continue
            fill = (12, 12, 12) if value == BLACK else (248, 248, 248)
            outline = (220, 220, 220) if value == BLACK else (50, 50, 50)
            inset = 8
            draw.ellipse((x0 + inset, y0 + inset, x1 - inset, y1 - inset), fill=fill, outline=outline, width=2)

    if frame.last_action is not None and frame.last_action != PASS_ACTION:
        row, col = action_to_coords(frame.last_action)
        x0 = col * cell_size
        y0 = header_height + row * cell_size
        x1 = x0 + cell_size
        y1 = y0 + cell_size
        color = (255, 196, 0) if frame.last_player == "black" else (97, 170, 255)
        draw.rectangle((x0 + 3, y0 + 3, x1 - 3, y1 - 3), outline=color, width=4)

    draw.text((14, 14), title, fill=(20, 20, 20))
    move_text = f"{frame.label} | last: {frame.last_player or '-'} {action_to_label(frame.last_action)}"
    draw.text((14, 44), move_text, fill=(50, 50, 50))
    score_text = f"black {frame.black_count}  white {frame.white_count}"
    draw.text((14, header_height + board_px + 16), score_text, fill=(20, 20, 20))
    return image


def export_episode_gif(trace_path: Path, output_path: Path, frame_duration_ms: int) -> None:
    trace = load_episode_trace(trace_path)
    frames = [_draw_board_frame(frame, title=f"Othello Episode | seed {trace.seed}") for frame in trace.frames]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=False,
    )


def export_episode_html(trace_path: Path, output_path: Path, frame_duration_ms: int) -> None:
    trace = load_episode_trace(trace_path)
    trace_json = json.dumps(asdict(trace))
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Othello Episode Viewer</title>
  <style>
    :root {{
      --bg: #f7f1e6;
      --ink: #1e1d1b;
      --board: #1a6139;
      --grid: #0f3e25;
      --accent: #d88b1c;
      --muted: #5b574e;
    }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      background: radial-gradient(circle at top, #fff8ec 0%, var(--bg) 60%, #efe3c7 100%);
      color: var(--ink);
    }}
    .wrap {{
      max-width: 980px;
      margin: 0 auto;
      padding: 24px;
    }}
    .meta {{
      display: flex;
      gap: 24px;
      flex-wrap: wrap;
      align-items: baseline;
      margin-bottom: 20px;
    }}
    .board {{
      width: min(80vw, 640px);
      aspect-ratio: 1;
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      background: var(--board);
      border: 10px solid #123d25;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.18);
    }}
    .cell {{
      border: 1px solid var(--grid);
      position: relative;
    }}
    .disc {{
      position: absolute;
      inset: 10%;
      border-radius: 50%;
    }}
    .disc.black {{ background: #111; box-shadow: inset 0 2px 8px rgba(255,255,255,0.15); }}
    .disc.white {{ background: #fafafa; box-shadow: inset 0 2px 8px rgba(0,0,0,0.12); }}
    .last {{
      outline: 4px solid var(--accent);
      outline-offset: -4px;
    }}
    .controls {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      align-items: center;
      margin: 18px 0 10px;
    }}
    button {{
      padding: 10px 14px;
      border: 0;
      background: #1e1d1b;
      color: #fff;
      cursor: pointer;
    }}
    input[type="range"] {{
      flex: 1;
      min-width: 220px;
    }}
    .caption {{
      color: var(--muted);
      min-height: 24px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="meta">
      <h1>Othello Episode Viewer</h1>
      <div>seed <strong>{trace.seed}</strong></div>
      <div>winner <strong>{trace.winner}</strong></div>
      <div>reward <strong>{trace.total_reward:.3f}</strong></div>
      <div>final discs <strong>{trace.black_count}-{trace.white_count}</strong></div>
    </div>
    <div id="board" class="board" aria-label="Othello board"></div>
    <div class="controls">
      <button id="play">Play</button>
      <button id="pause">Pause</button>
      <input id="scrub" type="range" min="0" max="{max(0, len(trace.frames) - 1)}" step="1" value="0">
      <div id="index">frame 1 / {len(trace.frames)}</div>
    </div>
    <div id="caption" class="caption"></div>
  </div>
  <script>
    const trace = {trace_json};
    const boardEl = document.getElementById("board");
    const scrubEl = document.getElementById("scrub");
    const captionEl = document.getElementById("caption");
    const indexEl = document.getElementById("index");
    const durationMs = {frame_duration_ms};
    let frameIndex = 0;
    let timer = null;

    function actionLabel(action) {{
      if (action === null || action === undefined) return "-";
      if (action === {PASS_ACTION}) return "pass";
      const row = Math.floor(action / 8);
      const col = action % 8;
      return String.fromCharCode("A".charCodeAt(0) + col) + String(row + 1);
    }}

    function renderFrame(index) {{
      frameIndex = index;
      const frame = trace.frames[index];
      boardEl.innerHTML = "";
      frame.board.forEach((value, cellIndex) => {{
        const cell = document.createElement("div");
        cell.className = "cell";
        if (frame.last_action === cellIndex) {{
          cell.classList.add("last");
        }}
        if (value !== 0) {{
          const disc = document.createElement("div");
          disc.className = "disc " + (value === 1 ? "black" : "white");
          cell.appendChild(disc);
        }}
        boardEl.appendChild(cell);
      }});
      scrubEl.value = String(index);
      indexEl.textContent = `frame ${{index + 1}} / ${{trace.frames.length}}`;
      captionEl.textContent = `${{frame.label}} | last: ${{frame.last_player || "-"}} ${{actionLabel(frame.last_action)}} | black ${{frame.black_count}} white ${{frame.white_count}}`;
    }}

    function play() {{
      if (timer !== null) return;
      timer = window.setInterval(() => {{
        const nextIndex = (frameIndex + 1) % trace.frames.length;
        renderFrame(nextIndex);
      }}, durationMs);
    }}

    function pause() {{
      if (timer !== null) {{
        window.clearInterval(timer);
        timer = null;
      }}
    }}

    document.getElementById("play").addEventListener("click", play);
    document.getElementById("pause").addEventListener("click", pause);
    scrubEl.addEventListener("input", () => {{
      pause();
      renderFrame(Number(scrubEl.value));
    }});

    renderFrame(0);
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
