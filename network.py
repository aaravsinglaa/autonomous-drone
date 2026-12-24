"""The learned pilot: one small network from what the drone sees to how it moves.

Inspired by how Tesla has described its end-to-end driving network, but this is our own,
much smaller version. It sees depth pictures, its own movement and where it should go. It
predicts a path, the sticks, what is blocked in front, and how likely it is to crash.

It knows nothing until it is trained. The practice pictures here only prove it can learn.
"""

import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from follow import Sticks

ROWS, COLUMNS = 72, 96  # size of the small depth pictures
PICTURES, GAP = 4, 0.2  # it sees 4 pictures, this many seconds apart
FAR = 5.0  # metres; anything further looks the same
STATE_SCALE = np.array([1, 1, 90, 2.5, 100, 100, 100, 100], dtype=np.float32)
PATH_POINTS, PATH_SECONDS = 10, 3.0
CELLS, CELL_METRES = 32, 4.0  # what is blocked in the 4 x 4 metres in front

FORWARD_LIMIT, OTHER_LIMIT = 30, 50  # percent of full stick
OLD_SECONDS = 0.5
RISK_LIMIT = 0.3
UNSURE_LIMIT = 0.5  # metres

WEIGHTS = {"path": 1.0, "sticks": 2.0, "occupancy": 1.0, "crash": 1.0}
MISSED_WALL = 3.0  # missing a real obstacle or crash costs this much more than imagining one


# --- what it sees ----------------------------------------------------------
def shrink(depth):
    """A small picture of the nearest distances, 0 to 1, and which parts are known.

    Averaging would make a thin pole vanish, so each block keeps its nearest pixel.
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("depth must be a picture")
    if depth.shape[0] % ROWS or depth.shape[1] % COLUMNS:
        depth = cv2.resize(depth, (960, 720), interpolation=cv2.INTER_NEAREST)
    blocks = depth.reshape(ROWS, depth.shape[0] // ROWS, COLUMNS, depth.shape[1] // COLUMNS)
    good = np.isfinite(blocks) & (blocks > 0)
    near = np.where(good, blocks, np.inf).min(axis=(1, 3))
    known = np.isfinite(near)
    # Unknown is 0, as if something were right there, so it can never look clear.
    return np.where(known, np.minimum(near, FAR) / FAR, 0).astype(np.float32), known


def closeness(near):
    """1 for right here, down to 0.1 for far away. Unknown (0) counts as right here.

    20 cm matters a lot at 1 metre and not at all at 4, and this makes it look that way.
    """
    return 0.5 / np.maximum(0.5, near * FAR)


def make_input(near, known, state, goal):
    """The three arrays the network takes.

    near, known: PICTURES small pictures from shrink(), oldest first
    state: forward and sideways speed (m/s), turn speed (degrees/s), height (m), last Sticks
    goal: (right, ahead) in metres from the drone
    """
    pictures = np.concatenate((closeness(np.asarray(near, np.float32)), np.asarray(known, np.float32)),
                              dtype=np.float32)
    if pictures.shape != (2 * PICTURES, ROWS, COLUMNS):
        raise ValueError(f"need {PICTURES} pictures of {ROWS}x{COLUMNS}")
    state = np.clip(np.asarray(state, np.float32) / STATE_SCALE, -2, 2)
    goal = np.clip(np.asarray(goal, np.float32) / FAR, -1, 1)
    return pictures, state, goal


def to_drone_view(points, pose):
    """Map points (x, y) to (right, ahead) of the drone."""
    off, angle = np.asarray(points, float) - np.array(pose[:2]), math.radians(pose[3])
    x, y = off[..., 0], off[..., 1]
    return np.stack((x * math.cos(angle) - y * math.sin(angle),
                     x * math.sin(angle) + y * math.cos(angle)), axis=-1)


def to_map_view(points, pose):
    """The opposite of to_drone_view."""
    points, angle = np.asarray(points, float), math.radians(pose[3])
    right, ahead = points[..., 0], points[..., 1]
    return np.stack((pose[0] + right * math.cos(angle) + ahead * math.sin(angle),
                     pose[1] - right * math.sin(angle) + ahead * math.cos(angle)), axis=-1)


# --- examples to learn from --------------------------------------------------
# A set of examples is a dictionary of arrays, one row each:
#   near, known  (n, 4, 72, 96)     state (n, 8)      goal (n, 2)       what it saw
#   path (n, 10, 2)  sticks (n, 4) from -1 to 1       crash (n,) 0 or 1  what was right
#   occupancy (n, 32, 32), row 0 furthest away and column 0 on the left
#   flight (n,)  which flight it came from
SEEN, ANSWERS = ("near", "known", "state", "goal"), ("path", "sticks", "occupancy", "crash")


def save_examples(path, examples):
    small = dict(examples, near=np.round(examples["near"] * 255).astype(np.uint8),
                 known=examples["known"].astype(bool),
                 occupancy=examples["occupancy"].astype(bool))
    np.savez_compressed(path, **small)


def load_examples(paths):
    """Read one or more files. Flights keep different numbers across files."""
    parts, first = [], 0
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        with np.load(path, allow_pickle=False) as data:
            part = {name: data[name] for name in data.files}
        part["near"] = part["near"].astype(np.float32) / 255
        _, part["flight"] = np.unique(part["flight"], return_inverse=True)
        part["flight"] = part["flight"] + first
        first = part["flight"].max() + 1
        parts.append(part)
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def split_flights(examples, share=0.2, seed=0):
    """Two sets that never share a flight: neighbouring pictures are nearly the same."""
    flights = np.unique(examples["flight"])
    np.random.default_rng(seed).shuffle(flights)
    held = np.isin(examples["flight"], flights[:max(1, round(len(flights) * share))])
    return ({name: values[~held] for name, values in examples.items()},
            {name: values[held] for name, values in examples.items()})


def mirror(examples):
    """The same examples with left and right swapped. One wrong sign means flying into walls."""
    flipped = {name: np.array(values) for name, values in examples.items()}
    for name in ("near", "known", "occupancy"):
        flipped[name] = flipped[name][..., ::-1].copy()
    for name, places in (("state", (1, 2, 4, 7)),  # sideways, turn, and the same two sticks
                         ("sticks", (0, 3)), ("goal", (0,)), ("path", (0,))):
        flipped[name][..., places] *= -1
    return flipped


# --- the network -------------------------------------------------------------
class PilotNet(nn.Module):
    """About 650,000 numbers to learn."""

    def __init__(self):
        super().__init__()
        # Looks for small patterns such as edges, then bigger ones made of those.
        # Each step halves the picture, so later layers see more of the room.
        # BatchNorm keeps the numbers a steady size. Without it, it never learned to
        # judge crash risk, however many examples it saw.
        layers, before = [], 2 * PICTURES
        for after, stride, size in ((24, 2, 5), (32, 2, 3), (48, 2, 3), (48, 1, 3)):
            layers += [nn.Conv2d(before, after, size, stride, size // 2), nn.BatchNorm2d(after), nn.ReLU()]
            before = after
        self.look = nn.Sequential(*layers, nn.Flatten())
        # Joins what it sees with how it is moving and where it wants to go.
        self.think = nn.Sequential(
            nn.Linear(48 * (ROWS // 8) * (COLUMNS // 8) + 10, 96), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(96, 96), nn.ReLU())
        # One small output for each answer, all from the same understanding.
        self.path = nn.Linear(96, PATH_POINTS * 2)
        self.unsure = nn.Linear(96, PATH_POINTS)
        self.sticks = nn.Linear(96, 4)
        self.occupancy = nn.Linear(96, CELLS * CELLS)
        self.crash = nn.Linear(96, 1)

    def forward(self, pictures, state, goal):
        idea = self.think(torch.cat((self.look(pictures), state, goal), dim=1))
        return {"path": self.path(idea).view(-1, PATH_POINTS, 2),
                "unsure": F.softplus(self.unsure(idea)) + 0.02,  # metres, never zero
                "sticks": torch.tanh(self.sticks(idea)),
                # These two are turned into chances with a sigmoid when they're used.
                "occupancy": self.occupancy(idea).view(-1, CELLS, CELLS),
                "crash": self.crash(idea).squeeze(1)}


def loss(guess, answer):
    """How wrong it is, one number for each output. Lower is better."""
    worse = torch.tensor(MISSED_WALL, device=guess["path"].device)
    off = (guess["path"] - answer["path"]).abs().sum(dim=2)
    return {
        # Being unsure makes a mistake cost less, but being unsure costs something too.
        # So the network learns to say how far off it usually is.
        "path": (off / guess["unsure"] + torch.log(guess["unsure"])).mean(),
        "sticks": F.smooth_l1_loss(guess["sticks"], answer["sticks"], beta=0.1),
        "occupancy": F.binary_cross_entropy_with_logits(
            guess["occupancy"], answer["occupancy"], pos_weight=worse),
        "crash": F.binary_cross_entropy_with_logits(guess["crash"], answer["crash"],
                                                    pos_weight=worse),
    }


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _tensors(examples, rows, device):
    pictures = np.concatenate((closeness(examples["near"][rows]), examples["known"][rows]), axis=1)
    seen = (pictures, np.clip(examples["state"][rows] / STATE_SCALE, -2, 2),
            np.clip(examples["goal"][rows] / FAR, -1, 1))
    return ([torch.as_tensor(np.asarray(v, np.float32), device=device) for v in seen],
            {name: torch.as_tensor(np.asarray(examples[name][rows], np.float32), device=device)
             for name in ANSWERS})


def measure(net, examples, batch=256):
    """Average loss on examples it isn't learning from."""
    device, totals = next(net.parameters()).device, {}
    net.eval()
    with torch.no_grad():
        for first in range(0, len(examples["goal"]), batch):
            rows = np.arange(first, min(first + batch, len(examples["goal"])))
            seen, answer = _tensors(examples, rows, device)
            for name, value in loss(net(*seen), answer).items():
                totals[name] = totals.get(name, 0.0) + value.item() * len(rows)
    return {name: value / len(examples["goal"]) for name, value in totals.items()}


def train(learn, check, save_to, rounds=30, batch=32, speed=1e-3, patience=6, seed=0,
          device=None, flips=True, say=print):
    """Learn from one set, and keep the version that does best on the other."""
    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    device = device or best_device()
    net = PilotNet().to(device)
    if flips:
        both = [learn, mirror(learn)]
        learn = {name: np.concatenate([part[name] for part in both]) for name in SEEN + ANSWERS}
    optimiser = torch.optim.AdamW(net.parameters(), lr=speed, weight_decay=1e-3)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, rounds, speed / 20)
    best, waited = math.inf, 0
    for number in range(1, rounds + 1):
        net.train()
        started, total, rows = time.monotonic(), 0.0, order.permutation(len(learn["goal"]))
        for first in range(0, len(rows), batch):
            if len(rows) - first < 2:
                break  # BatchNorm needs at least two examples
            seen, answer = _tensors(learn, np.sort(rows[first:first + batch]), device)
            parts = loss(net(*seen), answer)
            whole = sum(WEIGHTS[name] * part for name, part in parts.items())
            optimiser.zero_grad()
            whole.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            total += whole.item() * len(rows[first:first + batch])
        slower.step()
        checked = measure(net, check)
        score = sum(WEIGHTS[name] * value for name, value in checked.items())
        if not math.isfinite(score):
            raise RuntimeError("Training went wrong: the loss is no longer a number")
        if score < best:
            best, waited = score, 0
            save(net, save_to, round=number, score=score, seed=seed, examples=len(rows))
        else:
            waited += 1
        if say:
            parts = "  ".join(f"{name} {value:.3f}" for name, value in checked.items())
            say(f"Round {number:3}  learning {total / len(rows):.3f}  new {score:.3f}"
                f"{' *' if waited == 0 else '  '}  {parts}  {time.monotonic() - started:.0f} s")
        if waited >= patience:
            break
    return load(save_to, device)


def save(net, path, **settings):
    torch.save({"net": {name: value.cpu() for name, value in net.state_dict().items()},
                "settings": settings}, path)


def load(path, device=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = PilotNet()
    net.load_state_dict(saved["net"])
    return net.to(device or best_device()).eval()


# --- flying --------------------------------------------------------------------
class LearnedPilot:
    """Turns the network's answers into sticks, and hovers whenever something is off."""

    def __init__(self, net):
        self.net = net.eval()
        self.device = next(net.parameters()).device
        self.stopped = False
        self._seen = []  # (time taken, near, known), oldest first

    def stop(self):
        self.stopped = True
        self._seen = []
        return Sticks()

    def start(self):
        self.stopped = False

    def act(self, depth_map, state, goal, now, taken=None):
        """taken is when the depth picture was made, if that isn't now."""
        taken = now if taken is None else taken
        if self.stopped:
            return self._hover("Stopped.")
        if depth_map is None:
            return self._hover("No depth picture.")
        if not 0 <= now - taken <= OLD_SECONDS:
            return self._hover("The depth picture is too old.")
        if not (np.isfinite(np.asarray(state, float)).all() and np.shape(state) == (8,)
                and np.isfinite(np.asarray(goal, float)).all() and np.shape(goal) == (2,)):
            return self._hover("I don't know how I'm moving or where to go.")
        near, known = shrink(depth_map)
        if np.isfinite(depth_map).mean() < 0.5 or known.mean() < 0.5:
            return self._hover("Most of the picture is unknown.")
        if self._seen and not 0 <= taken - self._seen[-1][0] < 1.0:
            self._seen = []  # there was a gap, so the older pictures would mislead it
        if not self._seen or taken > self._seen[-1][0]:
            self._seen.append((taken, near, known))
        self._seen = [seen for seen in self._seen if taken - seen[0] < PICTURES * GAP + 0.3]
        # The newest picture from at least 0.6, 0.4, 0.2 and 0 seconds ago.
        chosen = []
        for back in range(PICTURES - 1, -1, -1):
            old_enough = [seen for seen in self._seen if taken - seen[0] >= back * GAP - 0.02]
            chosen.append(old_enough[-1] if old_enough else self._seen[0])

        inputs = make_input([seen[1] for seen in chosen], [seen[2] for seen in chosen], state, goal)
        with torch.no_grad():
            guess = self.net(*(torch.as_tensor(v, device=self.device)[None] for v in inputs))
        guess = {name: value[0].cpu().numpy() for name, value in guess.items()}
        if not all(np.isfinite(value).all() for value in guess.values()):
            return self._hover("The network gave a broken answer.")
        details = {"path": guess["path"], "unsure": guess["unsure"],
                   "occupancy": 1 / (1 + np.exp(-np.clip(guess["occupancy"], -30, 30))),
                   "crash_risk": float(1 / (1 + np.exp(-np.clip(guess["crash"], -30, 30))))}
        if details["crash_risk"] > RISK_LIMIT:
            return self._hover("I might hit something.", details)
        if details["unsure"].mean() > UNSURE_LIMIT:
            return self._hover("I'm not sure where to go.", details)
        sideways, forward, climb, turn = (int(v) for v in np.round(guess["sticks"] * 100))
        limit = OTHER_LIMIT
        sticks = Sticks(max(-limit, min(limit, sideways)),
                        max(-FORWARD_LIMIT, min(FORWARD_LIMIT, forward)),
                        max(-limit, min(limit, climb)), max(-limit, min(limit, turn)))
        return sticks, dict(details, reason="Following my own path.")

    @staticmethod
    def _hover(reason, details=None):
        empty = {"path": None, "unsure": None, "occupancy": None, "crash_risk": None}
        return Sticks(), dict(details or empty, reason=reason)


def draw(details, size=480):
    """What the network thinks is in front of it, from above, with its path."""
    image = np.full((size + 60, size, 3), 40, np.uint8)
    if details.get("occupancy") is not None:
        blocked = cv2.resize(np.float32(details["occupancy"]), (size, size))[..., None]
        image[:size] = 60 + blocked * (np.array((150, 146, 220)) - 60)

    def spot(right, ahead):
        return (int(size / 2 + right / CELL_METRES * size), int(size - ahead / CELL_METRES * size))

    if details.get("path") is not None:
        points = np.array([(size // 2, size)] + [spot(*point) for point in details["path"]])
        cv2.polylines(image, [points], False, (235, 150, 60), 5, cv2.LINE_AA)
    cv2.circle(image, (size // 2, size - 6), 7, (230, 230, 230), -1, cv2.LINE_AA)
    risk = details.get("crash_risk")
    words = details.get("reason", "") + ("" if risk is None else f"  Crash risk {risk:.0%}")
    cv2.putText(image, words, (12, size + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (225, 225, 225), 1,
                cv2.LINE_AA)
    return image


# --- proving it can learn --------------------------------------------------------
def practice(count, seed):
    """Simple made-up pictures: one post in front of a wall. Go round it on the open side.

    The goal is always straight ahead, so the only clue to the answer is in the picture.
    """
    rng = np.random.default_rng(seed)
    focal = 686 * COLUMNS / 960
    made = {name: [] for name in SEEN + ANSWERS + ("flight",)}
    for flight in range(count):
        side, close = rng.choice((-1, 1)), rng.uniform(1.0, 2.5)
        right = side * rng.uniform(0.08, 0.45)  # where the middle of the post is
        wide, wall = rng.uniform(0.15, 0.5), rng.uniform(3.0, 5.0)
        near = np.full((PICTURES, ROWS, COLUMNS), wall / FAR, np.float32)
        known = np.ones_like(near, dtype=bool)
        for index in range(PICTURES):
            away = close + 0.05 * (PICTURES - 1 - index)
            left, stop = (int(np.clip(round(COLUMNS / 2 + focal * edge / away), 0, COLUMNS))
                          for edge in (right - wide / 2, right + wide / 2))
            top = rng.integers(0, 25)
            near[index, top:, left:max(stop, left + 1)] = away / FAR
        near = np.clip(near * rng.normal(1, 0.03, near.shape), 0, 1).astype(np.float32)
        for _ in range(6):
            row, column = rng.integers(0, ROWS - 8), rng.integers(0, COLUMNS - 8)
            known[:, row:row + 5, column:column + 5] = False
        ahead = np.linspace(0.3, 3.0, PATH_POINTS) * 0.8
        around = -side * (abs(wide / 2 - abs(right)) + 0.35) * np.sin(
            np.minimum(1.0, ahead / close) * math.pi / 2)
        occupancy = np.zeros((CELLS, CELLS), bool)
        row = int(CELLS - close / CELL_METRES * CELLS)
        columns = [int((edge / CELL_METRES + 0.5) * CELLS) for edge in (right - wide / 2,
                                                                       right + wide / 2)]
        occupancy[max(0, row - 2):row, columns[0]:columns[1] + 1] = True
        for name, value in dict(
                near=np.where(known, near, 0), known=known, goal=(0.0, 4.0),
                state=(0.2, 0, 0, rng.uniform(0.8, 1.5), 0, 20, 0, 0),
                path=np.column_stack((around, ahead)), occupancy=occupancy,
                sticks=(0, 0.25, 0, -side * 0.35), crash=float(close < 1.2),
                flight=flight).items():
            made[name].append(value)
    return {name: np.array(values, np.float32 if name in ("state", "goal", "path", "sticks",
                                                         "crash") else None)
            for name, values in made.items()}


def right_side(net, examples):
    """How often the path ends on the correct side, from 0 to 1."""
    device = next(net.parameters()).device
    seen, _ = _tensors(examples, np.arange(len(examples["goal"])), device)
    with torch.no_grad():
        path = net.eval()(*seen)["path"].cpu().numpy()
    return float((np.sign(path[:, -1, 0]) == np.sign(examples["path"][:, -1, 0])).mean())


def main():
    print("Teaching it to go round a post. These are made-up pictures, not real flights.")
    net = train(practice(1500, 1), practice(200, 2), "practice.pt", rounds=20)
    new = practice(300, 3)
    print(f"Chooses the right side on new pictures: {right_side(net, new):.0%}")
    print(f"Numbers it learned: {sum(p.numel() for p in net.parameters()):,}")
    pilot = LearnedPilot(net)
    for index in range(len(new["goal"])):
        depth = np.where(new["known"][index, -1], new["near"][index, -1] * FAR, np.nan)
        started = time.perf_counter()
        _, details = pilot.act(depth, new["state"][index], new["goal"][index], float(index * 5))
        took = 1000 * (time.perf_counter() - started)
        picture = cv2.applyColorMap(np.uint8(255 * (1 - new["near"][index, -1])), cv2.COLORMAP_TURBO)
        picture = cv2.resize(picture, (720, 540), interpolation=cv2.INTER_NEAREST)
        cv2.putText(picture, f"What it sees   {took:.0f} ms", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Learned pilot", np.hstack((picture, draw(details))))
        if cv2.waitKey(1200) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
