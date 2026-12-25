"""FourRoom Distractors: a 2D navigation world with four rooms, an agent and a distractor.

A reduced version of the environment of H-JEPA (arXiv 2610.06805). The world is a 64 x 64 square cut into four rooms
by a vertical and a horizontal wall. Each wall arm has a door; at the start of an episode one of the four doors is
closed with probability 0.5. The agent (red dot) moves by `SPEED * action` at each step, with action in [-1, 1]^2.
The distractor (blue dot) moves in a straight line on its own, ignores the agent, and is teleported at random times.

Nothing is stored as an image: a dataset keeps positions, and frames are drawn on the device when they are asked for.

Rooms are numbered 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right (y grows downwards).
Doors are numbered 0 top (rooms 0-1), 1 bottom (2-3), 2 left (0-2), 3 right (1-3); -1 means no closed door.
"""
import os

import numpy as np
import torch

SIZE = 64                 # side of the world and of the image, in px
LO, HI = 4.0, 60.0        # the agent lives in [LO, HI]^2
MID, HALF_WALL = 32.0, 1.5
DOOR_AT = (18.0, 46.0)    # position of the two doors along each wall
DOOR_HALF = 4.5           # half-width of a door opening
RADIUS = 1.0              # radius of a dot for collisions
SPEED = 0.7               # px per step for an action of norm 1
TELEPORT_EVERY = 35       # mean number of steps between two teleports of the distractor
GOAL_RADIUS = 4.5         # a task is solved when the agent is closer than this to the goal position

AGENT_COLOR, DISTRACTOR_COLOR = (255, 0, 0), (0, 114, 178)

DOOR_ROOMS = ((0, 1), (2, 3), (0, 2), (1, 3))


def _next_room_table():
    table = np.zeros((5, 4, 4), np.int64)
    for closed in range(-1, 4):
        edges = [r for d, r in enumerate(DOOR_ROOMS) if d != closed]
        for goal in range(4):
            dist = {goal: 0}
            frontier = [goal]
            while frontier:
                room = frontier.pop(0)
                for a, b in edges:
                    for u, v in ((a, b), (b, a)):
                        if u == room and v not in dist:
                            dist[v] = dist[room] + 1
                            frontier.append(v)
            for start in range(4):
                options = [v for a, b in edges for u, v in ((a, b), (b, a)) if u == start and dist[v] < dist[start]]
                table[closed + 1, start, goal] = options[0] if options else start
    return table


NEXT_ROOM = _next_room_table()
DOOR_BETWEEN = {(a, b): d for d, (a, b) in enumerate(DOOR_ROOMS)} | {(b, a): d for d, (a, b) in enumerate(DOOR_ROOMS)}


def room_of(p):
    """Room index of positions p (..., 2)."""
    return (p[..., 0] > MID).astype(np.int64) + 2 * (p[..., 1] > MID).astype(np.int64)


def room_distance(start, goal, closed):
    """Number of doors on the shortest path between two rooms, given the closed door (arrays or ints)."""
    start, goal, closed = np.broadcast_arrays(np.asarray(start), np.asarray(goal), np.asarray(closed))
    n, room = np.zeros(start.shape, np.int64), start.copy()
    for _ in range(3):
        moving = room != goal
        n += moving
        room = np.where(moving, NEXT_ROOM[closed + 1, room, goal], room)
    return n


def blocked(p, closed):
    """True where a dot centred at p (n, 2) would touch a wall. closed : (n,) closed door of each world."""
    x, y = p[:, 0], p[:, 1]
    reach, gap = HALF_WALL + RADIUS, DOOR_HALF - RADIUS
    in_vertical, in_horizontal = np.abs(x - MID) < reach, np.abs(y - MID) < reach

    def in_open_door(c, first):         
        near = [np.abs(c - at) < gap for at in DOOR_AT]
        return (near[0] & (closed != first)) | (near[1] & (closed != first + 1))

    return (in_vertical & ~in_open_door(y, 0)) | (in_horizontal & ~in_open_door(x, 2))


def move(p, action, closed):
    """Positions after one step. p, action : (n, 2). A move into a wall is tried along x only, then y only."""
    step = np.clip(action, -1, 1) * SPEED
    lo, hi = LO + RADIUS, HI - RADIUS
    out = p.copy()
    for dx, dy in ((1, 1), (1, 0), (0, 1)):
        trial = np.clip(p + step * np.array([dx, dy]), lo, hi)
        ok = ~blocked(trial, closed) & (out == p).all(1)
        out[ok] = trial[ok]
    return out


def free_positions(n, closed, rng):
    """n random positions that do not touch a wall."""
    p = rng.uniform(LO + RADIUS, HI - RADIUS, (n, 2))
    while True:
        bad = blocked(p, closed)
        if not bad.any():
            return p
        p[bad] = rng.uniform(LO + RADIUS, HI - RADIUS, (int(bad.sum()), 2))


def expert_action(p, goal, closed):
    """Unit action along the shortest path from p to goal (n, 2), through the open doors."""
    room, goal_room = room_of(p), room_of(goal)
    nxt = NEXT_ROOM[closed + 1, room, goal_room]
    target = goal.copy()
    for i in np.flatnonzero(nxt != room):
        door = DOOR_BETWEEN[(room[i], nxt[i])]
        along = DOOR_AT[door % 2]                 
        axis = 0 if door < 2 else 1                 
        side = 1.0 if p[i, axis] < MID else -1.0
        aligned = abs(p[i, 1 - axis] - along) < DOOR_HALF - RADIUS - 0.3
        target[i, axis] = MID + side * (HALF_WALL + RADIUS + 2) * (1 if aligned else -1)
        target[i, 1 - axis] = along
    d = target - p
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)


class Wanderer:
    """Smooth random motion: a heading that turns slowly towards a target heading redrawn at random times."""

    def __init__(self, n, rng):
        self.rng = rng
        self.heading = rng.uniform(0, 2 * np.pi, n)
        self.target = rng.uniform(0, 2 * np.pi, n)
        self.turn = rng.normal(0, 0.05, n)
        self.speed = np.clip(rng.normal(0.75, 0.05, n), 0.05, 1)

    def action(self):
        n, rng = len(self.heading), self.rng
        switch = rng.random(n) < 1 - np.exp(-1 / 40)
        self.target[switch] = rng.uniform(0, 2 * np.pi, int(switch.sum()))
        error = (self.target - self.heading + np.pi) % (2 * np.pi) - np.pi
        self.turn = np.clip(0.95 * self.turn + 0.15 * error + rng.normal(0, 0.08, n), -0.5, 0.5)
        self.heading = (self.heading + self.turn) % (2 * np.pi)
        self.speed = np.clip(0.75 + 0.95 * (self.speed - 0.75) + rng.normal(0, 0.05, n), 0.05, 1)
        return self.speed[:, None] * np.stack([np.cos(self.heading), np.sin(self.heading)], 1)


class Worlds:
    """n independent worlds simulated together. Used to collect data and to test a planner.

    agent, distractor : (n, 2) positions; closed : (n,) closed door of each world.
    """

    def __init__(self, n, seed=0, agent=None, distractor=None, closed=None):
        self.rng = np.random.default_rng(seed)
        self.closed = np.asarray(closed) if closed is not None else np.where(
            self.rng.random(n) < 0.5, self.rng.integers(0, 4, n), -1)
        self.agent = np.array(agent, np.float64) if agent is not None else free_positions(n, self.closed, self.rng)
        self.distractor = (np.array(distractor, np.float64) if distractor is not None
                           else free_positions(n, self.closed, self.rng))
        self.heading = self.rng.uniform(0, 2 * np.pi, n)       # direction of the distractor, kept until it teleports

    def step(self, action):
        """Move the agent by `action` (n, 2), then the distractor on its own."""
        self.agent = move(self.agent, np.asarray(action, np.float64), self.closed)
        straight = np.stack([np.cos(self.heading), np.sin(self.heading)], 1)
        self.distractor = move(self.distractor, straight, self.closed)
        jump = self.rng.random(len(self.agent)) < 1 - np.exp(-1 / TELEPORT_EVERY)
        if jump.any():
            self.distractor[jump] = free_positions(int(jump.sum()), self.closed[jump], self.rng)
            self.heading[jump] = self.rng.uniform(0, 2 * np.pi, int(jump.sum()))


def collect(n_episodes, length=400, seed=0, noise=0.5):
    """Simulate n_episodes of `length` steps. Half follow a noisy shortest-path expert, half wander.

    Returns a dict of arrays, episodes end to end:
        agent, distractor (N, 2) float32 positions | action (N, 2) float32, the action taken after each frame
        closed (N,) closed door | expert (N,) True for the frames of expert episodes | ep_len (n_episodes,)
    """
    world = Worlds(n_episodes, seed)
    rng = world.rng
    is_expert = np.arange(n_episodes) % 2 == 0
    wander = Wanderer(n_episodes, rng)
    goal = free_positions(n_episodes, world.closed, rng)
    agent, distractor, action = (np.zeros((length, n_episodes, 2), np.float32) for _ in range(3))
    for t in range(length):
        reached = np.linalg.norm(world.agent - goal, axis=1) < 3
        if reached.any():
            goal[reached] = free_positions(int(reached.sum()), world.closed[reached], rng)
        a = np.where(is_expert[:, None],
                     expert_action(world.agent, goal, world.closed) + rng.normal(0, noise, (n_episodes, 2)),
                     wander.action())
        a = np.clip(a, -1, 1)
        agent[t], distractor[t], action[t] = world.agent, world.distractor, a
        world.step(a)
    flat = lambda x: np.ascontiguousarray(x.transpose(1, 0, 2).reshape(-1, 2))
    return dict(agent=flat(agent), distractor=flat(distractor), action=flat(action),
                closed=np.repeat(world.closed, length), expert=np.repeat(is_expert, length),
                ep_len=np.full(n_episodes, length))


def prepare_fourroom(folder="data/fourroom", n_train=2000, n_test=200, length=400):
    """Collect the train and test episodes once and save them in `folder`. A second call returns immediately."""
    out = os.path.join(folder, f"train{n_train}_test{n_test}_len{length}")
    paths = [os.path.join(out, name + ".npz") for name in ("train", "test")]
    if not all(os.path.exists(p) for p in paths):
        os.makedirs(out, exist_ok=True)
        np.savez(paths[0], **collect(n_train, length, seed=0))
        np.savez(paths[1], **collect(n_test, length, seed=1))
        print("saved :", out)
    return out


def _wall_masks():
    """(5, SIZE, SIZE) bool: wall pixels for closed door -1, 0, 1, 2, 3."""
    c = torch.arange(SIZE) + 0.5
    y, x = torch.meshgrid(c, c, indexing="ij")
    border = (x < LO) | (x > HI) | (y < LO) | (y > HI)
    in_v, in_h = (x - MID).abs() < HALF_WALL, (y - MID).abs() < HALF_WALL
    masks = []
    for closed in range(-1, 4):

        def in_open_door(c, first):
            near = [(c - at).abs() < DOOR_HALF for at in DOOR_AT]
            return (near[0] & (closed != first)) | (near[1] & (closed != first + 1))

        masks.append(border | (in_v & ~in_open_door(y, 0)) | (in_h & ~in_open_door(x, 2)))
    return torch.stack(masks)


WALLS = _wall_masks()


def render(agent, distractor, closed, sigma=1.5):
    """Draw worlds. agent, distractor : (..., 2) tensors, closed : (...) long tensor.

    Returns images (..., 3, SIZE, SIZE), float in [-1, 1]: white floor, black walls, red agent, blue distractor.
    """
    dev = agent.device
    c = torch.arange(SIZE, device=dev) + 0.5
    img = 1 - WALLS.to(dev)[closed + 1].float()                                   # (..., S, S): 1 floor, 0 wall
    img = img.unsqueeze(-3).expand(*closed.shape, 3, SIZE, SIZE).clone()
    for pos, color in ((distractor, DISTRACTOR_COLOR), (agent, AGENT_COLOR)):
        d2 = (c - pos[..., 0, None, None]) ** 2 + (c[:, None] - pos[..., 1, None, None]) ** 2
        alpha = torch.exp(-d2 / (2 * sigma**2)).unsqueeze(-3)                      # (..., 1, S, S)
        rgb = torch.tensor(color, device=dev).view(3, 1, 1) / 255
        img = img * (1 - alpha) + rgb * alpha
    return img * 2 - 1


class FourRoom:
    """FourRoom episodes, stored end to end as positions.

    agent, distractor (N, 2) positions | act (N, 2) actions in [-1, 1] | closed (N,) closed door
    state (N, 4) = agent xy, distractor xy | expert (N,) bool | ep_len (n_episodes,)

    A frame of level 1 is one image every `frameskip` steps. An action block is the `frameskip` actions between two
    such frames, flattened: a_dim = 2 * frameskip numbers, normalised with `action_stats` (mean, std).
    """

    def __init__(self, path, frameskip=5, device="cpu", action_stats=None):
        d = np.load(path)
        self.frameskip, self.device = frameskip, device
        self.agent = torch.from_numpy(d["agent"]).to(device)
        self.distractor = torch.from_numpy(d["distractor"]).to(device)
        self.act = torch.from_numpy(d["action"]).to(device)
        self.closed = torch.from_numpy(d["closed"]).to(device)
        self.expert = torch.from_numpy(d["expert"]).to(device)
        self.state = torch.cat([self.agent, self.distractor], 1)
        self.ep_len = d["ep_len"]
        self.a_mean, self.a_std = action_stats or (self.act.mean(0), self.act.std(0))

    def __len__(self):
        return len(self.agent)

    @property
    def size(self):
        return SIZE

    @property
    def a_dim(self):
        return 2 * self.frameskip

    @property
    def action_stats(self):
        return self.a_mean, self.a_std

    def frames(self, idx):
        """Images of the frames idx (...) -> (..., 3, SIZE, SIZE), float in [-1, 1]."""
        return render(self.agent[idx], self.distractor[idx], self.closed[idx])

    def action_blocks(self, i, n):
        """The n normalised action blocks that follow frame i. i : (B,) -> (B, n, a_dim)."""
        a = self.act[i[:, None] + torch.arange(self.frameskip * n, device=self.device)]
        return ((a - self.a_mean) / self.a_std).reshape(len(i), n, self.a_dim)

    def clip_starts(self, n_frames):
        """Indices of all the frames that can start a clip of n_frames level-1 frames inside one episode."""
        span = self.frameskip * (n_frames - 1)
        offset = np.concatenate([[0], np.cumsum(self.ep_len)[:-1]])
        starts = [np.arange(o, o + n - span) for o, n in zip(offset, self.ep_len)]
        return torch.from_numpy(np.concatenate(starts)).to(self.device)

    def get_clip(self, B, n_frames, generator=None):
        """Draw B clips at random.

        Returns (o, a, i):
            o : (B, n_frames, 3, SIZE, SIZE) images, one every `frameskip` steps
            a : (B, n_frames - 1, a_dim) action blocks between them
            i : (B,) index of the first frame of each clip
        """
        if getattr(self, "_starts_for", None) != n_frames:
            self._starts, self._starts_for = self.clip_starts(n_frames), n_frames
        i = self._starts[torch.randint(len(self._starts), (B,), device=self.device, generator=generator)]
        steps = self.frameskip * torch.arange(n_frames, device=self.device)
        return self.frames(i[:, None] + steps), self.action_blocks(i, n_frames - 1), i

    def action_bounds(self):
        """Smallest and largest value of each number of a normalised action block. Returns two tensors (a_dim,)."""
        low, high = (-1 - self.a_mean) / self.a_std, (1 - self.a_mean) / self.a_std
        return low.repeat(self.frameskip), high.repeat(self.frameskip)


def load_fourroom(folder="data/fourroom", n_train=2000, n_test=200, frameskip=5, device="cpu"):
    """Prepare the episodes if needed and load them. Returns (train, test)."""
    out = prepare_fourroom(folder, n_train, n_test)
    train = FourRoom(os.path.join(out, "train.npz"), frameskip, device)
    test = FourRoom(os.path.join(out, "test.npz"), frameskip, device, action_stats=train.action_stats)
    print(f"train : {len(train.ep_len)} episodes, {len(train)} frames | "
          f"test : {len(test.ep_len)} episodes, {len(test)} frames")
    return train, test


def make_tasks(test, n_tasks=50, goal_offset=75, min_doors=2, seed=0):
    """Draw planning tasks from the expert episodes of `test`.

    A task is a pair of frames `goal_offset` steps apart in one episode, whose rooms are at least `min_doors` doors
    apart. Returns (start, goal): two long tensors (n_tasks,) of frame indices.
    """
    offset = np.concatenate([[0], np.cumsum(test.ep_len)[:-1]])
    starts = np.concatenate([np.arange(o, o + n - goal_offset) for o, n in zip(offset, test.ep_len)])
    agent, closed = test.agent.cpu().numpy(), test.closed.cpu().numpy()
    doors = room_distance(room_of(agent[starts]), room_of(agent[starts + goal_offset]), closed[starts])
    keep = starts[(doors >= min_doors) & test.expert.cpu().numpy()[starts]]
    pick = np.random.default_rng(seed).choice(keep, n_tasks, replace=False)
    start = torch.from_numpy(pick).to(test.device)
    return start, start + goal_offset
