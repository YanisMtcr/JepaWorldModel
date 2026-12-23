"""Push-T data: download the official dataset, keep a random subset, serve batches of windows."""
import os
import urllib.request

import numpy as np
import torch

URL = "https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst"
SPLIT_SEED = 0


def subset_dir(folder, size, n_train, n_test):
    """Folder of one subset of the dataset, named after what it contains."""
    return os.path.join(folder, f"size{size}_train{n_train}_test{n_test}")


def download(url, path):
    """Download a zstd-compressed file and write it decompressed to `path`. Nothing is left at `path` on failure."""
    import zstandard

    part = path + ".part"
    with urllib.request.urlopen(url) as response, open(part, "wb") as f:
        zstandard.ZstdDecompressor(max_window_size=2**31).copy_stream(response, f)
    os.replace(part, path)


def prepare_data(folder, size=64, n_train=2000, n_test=200):
    """Download the official dataset and save a random subset of its episodes, with resized images.

    The full dataset is 13 GB compressed and 46 GB on disk; it is downloaded once and kept in `folder`.
    The episodes are shuffled with a fixed seed: the first n_test are the test set, the next n_train the train set.
    So the test set depends only on n_test, and a smaller train set is always included in a larger one.
    Writes train.npz and test.npz in subset_dir(...) and returns that folder. A second call returns immediately.
    """
    out = subset_dir(folder, size, n_train, n_test)
    paths = [os.path.join(out, name) for name in ("train.npz", "test.npz")]
    if all(os.path.exists(p) for p in paths):
        return out

    import cv2, h5py, hdf5plugin  # noqa: F401  (hdf5plugin registers the compression filter of the file)

    os.makedirs(out, exist_ok=True)
    h5 = os.path.join(folder, "pusht_expert_train.h5")
    if not os.path.exists(h5):
        print("downloading and decompressing the dataset ...", flush=True)
        download(URL, h5)

    f = h5py.File(h5, "r")
    ep_len, ep_offset = f["ep_len"][:], f["ep_offset"][:]
    if n_train + n_test > len(ep_len):
        raise ValueError(f"asked for {n_train + n_test} episodes, the dataset has {len(ep_len)}")

    def build(episodes):
        """Copy the given episodes, one after the other, with resized images."""
        n = int(ep_len[episodes].sum())
        pixels = np.zeros((n, size, size, 3), np.uint8)
        action = np.zeros((n, 2), np.float32)
        state = np.zeros((n, 7), np.float32)
        k = 0
        for e in episodes:
            a, b = int(ep_offset[e]), int(ep_offset[e] + ep_len[e])
            for image in f["pixels"][a:b]:
                pixels[k] = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
                k += 1
            action[k - (b - a):k] = f["action"][a:b]
            state[k - (b - a):k] = f["state"][a:b]
        return dict(pixels=pixels, action=action, state=state, ep_len=ep_len[episodes])

    order = np.random.default_rng(SPLIT_SEED).permutation(len(ep_len))
    np.savez(paths[1], **build(order[:n_test]))
    np.savez(paths[0], **build(order[n_test:n_test + n_train]))
    print("saved :", out)
    return out


class PushT:
    """Push-T episodes, stored end to end.

    px     (N, size, size, 3) uint8 images
    act    (N, 2) simulator actions, between -1 and 1
    state  (N, 7) agent xy, block xy, block angle, agent velocity xy, in the 512 x 512 scene
    ep_len (n_episodes,) number of images of each episode

    A window is history + 1 images spaced by `frameskip` simulator steps. An action block is the `frameskip`
    simulator actions between two images of a window, flattened: a_dim = 2 * frameskip numbers.
    Action blocks are normalised with `action_stats` (mean, std); pass the stats of the train set to the test set.
    """

    def __init__(self, path, frameskip=5, history=3, device="cpu", px_on_device=True, action_stats=None):
        d = np.load(path)
        self.frameskip, self.history, self.device = frameskip, history, device
        self.px = torch.from_numpy(d["pixels"]).to(device if px_on_device else "cpu")
        self.act = torch.from_numpy(d["action"]).to(device)
        self.state = torch.from_numpy(d["state"]).to(device)
        self.ep_len = d["ep_len"]
        self.a_mean, self.a_std = action_stats or (self.act.mean(0), self.act.std(0))
        self.starts = self.window_starts()

    def __len__(self):
        return len(self.px)

    @property
    def size(self):
        return self.px.shape[1]

    @property
    def a_dim(self):
        return 2 * self.frameskip

    @property
    def action_stats(self):
        return self.a_mean, self.a_std

    def frames(self, idx):
        """Images as the encoder expects them. idx : (...) image indices -> (..., 3, size, size), float in [-1, 1]."""
        px = self.px[idx.to(self.px.device)].to(self.device)
        return px.movedim(-1, -3).float().div(127.5).sub(1)

    def action_blocks(self, i, n):
        """The n normalised action blocks that follow image i. i : (B,) -> (B, n, a_dim)."""
        a = self.act[i[:, None] + torch.arange(self.frameskip * n, device=self.device)]
        return ((a - self.a_mean) / self.a_std).reshape(len(i), n, self.a_dim)

    def window_starts(self):
        """Indices of all the images that can start a window that stays inside one episode."""
        span = self.frameskip * self.history
        offset = np.concatenate([[0], np.cumsum(self.ep_len)[:-1]])
        starts = [np.arange(o, o + n - span) for o, n in zip(offset, self.ep_len)]
        return torch.from_numpy(np.concatenate(starts)).to(self.device)

    def get_batch(self, B, generator=None):
        """Draw B windows at random.

        Returns (o, a, i):
            o : (B, history + 1, 3, size, size) images
            a : (B, history, a_dim) action blocks between them
            i : (B,) index of the first image of each window
        """
        i = self.sample_starts(B, generator)
        return *self.windows(i), i

    def sample_starts(self, B, generator=None):
        """Draw the first image of B windows at random. Returns the indices (B,)."""
        return self.starts[torch.randint(len(self.starts), (B,), device=self.device, generator=generator)]

    def windows(self, i):
        """The windows that start at the images i (B,). Returns (o, a) as in get_batch."""
        steps = self.frameskip * torch.arange(self.history + 1, device=self.device)
        return self.frames(i[:, None] + steps), self.action_blocks(i, self.history)

    def action_bounds(self):
        """Smallest and largest value of each number of a normalised action block. Returns two tensors (a_dim,)."""
        low, high = (-1 - self.a_mean) / self.a_std, (1 - self.a_mean) / self.a_std
        return low.repeat(self.frameskip), high.repeat(self.frameskip)


def load_data(cfg, device):
    """Prepare the subset described by cfg.data if needed, and load it. Returns (train, test)."""
    d = cfg.data
    folder = prepare_data(d.folder, d.size, d.n_train, d.n_test)
    kw = dict(frameskip=d.frameskip, history=d.history, device=device, px_on_device=d.px_on_device)
    train = PushT(os.path.join(folder, "train.npz"), **kw)
    test = PushT(os.path.join(folder, "test.npz"), action_stats=train.action_stats, **kw)
    print(f"train : {len(train.ep_len)} episodes, {len(train)} images | "
          f"test : {len(test.ep_len)} episodes, {len(test)} images | {train.size} px")
    return train, test
