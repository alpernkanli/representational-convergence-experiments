"""µ6 reduced reproduction: does a sequence model carry a usable world model?

Li et al. (2023), "Emergent World Representations: Exploring a Sequence Model
Trained on a Synthetic Task" (arXiv:2210.13382), train a GPT on Othello move
sequences alone — no board, no rules — and show that (a) a probe recovers the
board state from the residual stream, and (b) *intervening* on that internal
board changes which moves the model predicts as legal. Probe + intervention
together is the evidentiary standard the rest of the micro papers inherit.

This reproduces both halves on the authors' own synthetic checkpoint
(`NeelNanda/Othello-GPT-Transformer-Lens`, `synthetic_model.pth`), with the
Othello rules and a minimal forward pass implemented here so the lab does not
take on a framework dependency. The checkpoint has LayerNorm folded into the
surrounding weights, so LN is applied without affine parameters.

Three things are measured, in the paper's order:

1. **Legality sanity check.** Does the model actually predict legal moves?
   If this fails, the forward pass or the tokenizer mapping is wrong and
   nothing downstream means anything.
2. **Probe accuracy.** Linear probe from the residual stream to each square's
   state. Run in both coordinate systems, because the follow-up literature's
   key nuance is that **mine/theirs** works far better than **black/white** —
   the board is stored relative to the mover, not in absolute colours.
3. **Intervention.** Flip one square's probe-decoded state by moving the
   residual along the probe direction, then re-run the rest of the network
   and ask whether the model's legal-move predictions change to match the
   *counterfactual* board rather than the real one.

Run:
    python3 experiments/othello_world_model.py
    python3 experiments/othello_world_model.py --games 400 --layer 6
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, STONE, TEAL, VIOLET, set_lab_style, style_axes, style_legend

HF_REPO = "NeelNanda/Othello-GPT-Transformer-Lens"
HF_FILE = "synthetic_model.pth"

CENTER = {27, 28, 35, 36}  # d4 e4 d5 e5 in row-major 0..63
PLAYABLE = [s for s in range(64) if s not in CENTER]  # 60 squares
SQUARE_TO_TOKEN = {s: i + 1 for i, s in enumerate(PLAYABLE)}  # token 0 = pass
TOKEN_TO_SQUARE = {t: s for s, t in SQUARE_TO_TOKEN.items()}
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

BLACK, WHITE, EMPTY = 1, -1, 0


# ---------------------------------------------------------------- Othello rules


def initial_board() -> np.ndarray:
    board = np.zeros((8, 8), dtype=np.int8)
    board[3, 3] = board[4, 4] = WHITE
    board[3, 4] = board[4, 3] = BLACK
    return board


def flips_for(board: np.ndarray, row: int, col: int, player: int) -> list[tuple[int, int]]:
    if board[row, col] != EMPTY:
        return []
    flipped: list[tuple[int, int]] = []
    for dr, dc in DIRECTIONS:
        run: list[tuple[int, int]] = []
        r, c = row + dr, col + dc
        while 0 <= r < 8 and 0 <= c < 8 and board[r, c] == -player:
            run.append((r, c))
            r, c = r + dr, c + dc
        if run and 0 <= r < 8 and 0 <= c < 8 and board[r, c] == player:
            flipped.extend(run)
    return flipped


def legal_moves(board: np.ndarray, player: int) -> list[int]:
    moves = []
    for square in PLAYABLE:
        row, col = divmod(square, 8)
        if flips_for(board, row, col, player):
            moves.append(square)
    return moves


def apply_move(board: np.ndarray, square: int, player: int) -> np.ndarray:
    row, col = divmod(square, 8)
    flipped = flips_for(board, row, col, player)
    if not flipped:
        raise ValueError("illegal move")
    board = board.copy()
    board[row, col] = player
    for r, c in flipped:
        board[r, c] = player
    return board


def random_game(rng: np.random.Generator, *, max_moves: int = 59):
    """Random legal game. Returns (tokens, boards_after_move, players_to_move)."""
    board = initial_board()
    player = BLACK
    tokens: list[int] = []
    boards: list[np.ndarray] = []
    movers: list[int] = []
    while len(tokens) < max_moves:
        moves = legal_moves(board, player)
        if not moves:
            player = -player
            if not legal_moves(board, player):
                break
            continue
        square = int(rng.choice(moves))
        movers.append(player)
        board = apply_move(board, square, player)
        tokens.append(SQUARE_TO_TOKEN[square])
        boards.append(board.copy())
        player = -player
    return tokens, boards, movers


# ---------------------------------------------------------- minimal forward pass


class OthelloGPT:
    """Minimal TransformerLens-format GPT (LayerNorm folded, GELU MLP)."""

    def __init__(self, state, torch):
        self.t = torch
        self.sd = state
        self.n_layers = 1 + max(
            int(k.split(".")[1]) for k in state if k.startswith("blocks.")
        )
        self.d_model = state["embed.W_E"].shape[1]
        self.n_heads = state["blocks.0.attn.W_Q"].shape[0]
        self.d_head = state["blocks.0.attn.W_Q"].shape[2]

    def _ln(self, x):
        return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True, unbiased=False) + 1e-5)

    def _attn(self, x, layer: int):
        t, sd = self.t, self.sd
        q = t.einsum("bsd,hdk->bhsk", x, sd[f"blocks.{layer}.attn.W_Q"]) + sd[f"blocks.{layer}.attn.b_Q"][None, :, None]
        k = t.einsum("bsd,hdk->bhsk", x, sd[f"blocks.{layer}.attn.W_K"]) + sd[f"blocks.{layer}.attn.b_K"][None, :, None]
        v = t.einsum("bsd,hdk->bhsk", x, sd[f"blocks.{layer}.attn.W_V"]) + sd[f"blocks.{layer}.attn.b_V"][None, :, None]
        scores = t.einsum("bhsk,bhtk->bhst", q, k) / (self.d_head**0.5)
        seq = x.shape[1]
        causal = t.triu(t.ones(seq, seq, dtype=t.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        weights = t.softmax(scores, dim=-1)
        z = t.einsum("bhst,bhtk->bhsk", weights, v)
        return t.einsum("bhsk,hkd->bsd", z, self.sd[f"blocks.{layer}.attn.W_O"]) + self.sd[f"blocks.{layer}.attn.b_O"]

    def _mlp(self, x, layer: int):
        t, sd = self.t, self.sd
        h = x @ sd[f"blocks.{layer}.mlp.W_in"] + sd[f"blocks.{layer}.mlp.b_in"]
        h = 0.5 * h * (1.0 + t.erf(h / 2**0.5))  # GELU
        return h @ sd[f"blocks.{layer}.mlp.W_out"] + sd[f"blocks.{layer}.mlp.b_out"]

    def run(self, tokens, *, stop_after: int | None = None, inject=None):
        """Forward pass. Returns (logits, residuals_per_layer).

        `inject` is either one ``(layer, tensor)`` replacement or a mapping
        from layer to replacement/callable.  The mapping form supports the
        sequential multi-layer depth intervention.
        """
        t, sd = self.t, self.sd
        resid = sd["embed.W_E"][tokens] + sd["pos_embed.W_pos"][: tokens.shape[1]]
        residuals = [resid]
        for layer in range(self.n_layers):
            resid = resid + self._attn(self._ln(resid), layer)
            resid = resid + self._mlp(self._ln(resid), layer)
            if isinstance(inject, dict) and layer in inject:
                edit = inject[layer]
                resid = edit(resid) if callable(edit) else edit
            elif inject is not None and not isinstance(inject, dict) and inject[0] == layer:
                resid = inject[1]
            residuals.append(resid)
            if stop_after is not None and layer == stop_after:
                return None, residuals
        logits = self._ln(resid) @ sd["unembed.W_U"] + sd["unembed.b_U"]
        return logits, residuals


# ------------------------------------------------------------------ experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--layer", type=int, default=6, help="residual stream layer for the probe")
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--interventions", type=int, default=120)
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="*",
        default=[1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        help="multipliers of the minimal probe-flipping step",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--iterative-layers",
        type=int,
        nargs="*",
        default=[],
        help="optional sequential multi-layer intervention, e.g. 4 5 6",
    )
    parser.add_argument("--output-dir", default="outputs/othello_world_model")
    args = parser.parse_args()

    try:
        import torch
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise SystemExit("needs torch + huggingface_hub: pip install -r requirements.txt") from exc

    torch.set_grad_enabled(False)
    path = hf_hub_download(HF_REPO, HF_FILE)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = OthelloGPT(state, torch)
    print(f"model: {model.n_layers} layers, d_model {model.d_model}, {model.n_heads} heads")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    games = [random_game(rng) for _ in range(args.games)]
    games = [g for g in games if len(g[0]) >= 20]
    print(f"generated {len(games)} games (>=20 moves)")
    train_games, test_games = _split_games(games, train_fraction=0.8, seed=args.seed)
    print(f"game-level split: {len(train_games)} train / {len(test_games)} test")

    # ---- 1. legality sanity check ---------------------------------------
    legality = _legality_check(model, torch, games[: min(50, len(games))])
    print(f"\n1. legality: model's top-1 prediction is legal {legality:.1%} of the time")
    if legality < 0.5:
        print("   WARNING: low legality suggests a forward-pass or tokenizer bug")

    # ---- 2. probe ---------------------------------------------------------
    print("\n2. board-state probes")
    probe_rows = []
    probes = {}
    for coords in ("mine_theirs", "black_white"):
        acc, probe, baseline = _train_probe(
            model,
            torch,
            train_games,
            test_games,
            layer=args.layer,
            coords=coords,
            ridge=args.ridge,
        )
        probes[coords] = probe
        probe_rows.append({"coords": coords, "layer": args.layer, "accuracy": acc, "majority_baseline": baseline})
        print(f"   {coords:<12} accuracy {acc:.3f}   (majority-class baseline {baseline:.3f})")

    # ---- 3. intervention --------------------------------------------------
    print("\n3. intervention (strength sweep over the same ordered held-out candidates)")
    print(f"   {'strength':>9}{'n':>6}{'changed':>10}{'toward':>10}{'control':>10}")
    sweep = []
    for strength in args.strengths:
        row = _intervene(
            model, torch, test_games, probes["mine_theirs"], layer=args.layer,
            n=args.interventions, seed=args.seed, strength=strength,
        )
        row["strength"] = strength
        sweep.append(row)
        print(
            f"   {strength:>9.1f}{int(row['n']):>6}{row['changed_rate']:>10.1%}"
            f"{row['toward_rate']:>10.1%}{row['control_rate']:>10.1%}"
        )
    best = max(sweep, key=lambda r: r["toward_rate"] - r["control_rate"])
    inter = best
    margin = best["toward_rate"] - best["control_rate"]
    print(
        f"\n   best margin over control: {margin:+.1%} at strength {best['strength']:.1f}"
        f"  (toward {best['toward_rate']:.1%} vs control {best['control_rate']:.1%})"
    )

    iterative = None
    if args.iterative_layers:
        print(f"\n4. sequential intervention at layers {args.iterative_layers}")
        layer_probes = {}
        for layer in args.iterative_layers:
            _, layer_probes[layer], _ = _train_probe(
                model,
                torch,
                train_games,
                test_games,
                layer=layer,
                coords="mine_theirs",
                ridge=args.ridge,
            )
        iterative = _intervene_multilayer(
            model,
            torch,
            test_games,
            layer_probes,
            n=args.interventions,
            seed=args.seed,
            strength=1.0,
        )
        print(
            f"   toward {iterative['toward_rate']:.1%} vs "
            f"same-norm-per-layer control {iterative['control_rate']:.1%}"
        )

    csv_path = output_dir / "othello_world_model.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["legality_top1", f"{legality:.4f}"])
        for row in probe_rows:
            writer.writerow([f"probe_accuracy_{row['coords']}", f"{row['accuracy']:.4f}"])
            writer.writerow([f"probe_baseline_{row['coords']}", f"{row['majority_baseline']:.4f}"])
        for row in sweep:
            for key in ("changed_rate", "toward_rate", "control_rate", "n"):
                writer.writerow([f"intervention_s{row['strength']:g}_{key}", f"{row[key]:.4f}"])
        if iterative is not None:
            writer.writerow(["iterative_layers", " ".join(map(str, args.iterative_layers))])
            for key in ("changed_rate", "toward_rate", "control_rate", "n"):
                writer.writerow([f"iterative_{key}", f"{iterative[key]:.4f}"])

    fig_path = output_dir / "othello_world_model.png"
    _plot(legality, probe_rows, sweep, args.layer, fig_path, iterative=iterative)
    print(f"\nWrote {csv_path}")
    print(f"Wrote {fig_path}")


def _boards_to_targets(boards, movers, coords: str) -> np.ndarray:
    """Per-square class: 0 empty, 1 theirs/white, 2 mine/black."""
    targets = np.zeros((len(boards), 60), dtype=np.int64)
    for i, board in enumerate(boards):
        flat = board.reshape(-1)
        # After move i the player to move is the opponent of the mover.
        perspective = -movers[i] if coords == "mine_theirs" else BLACK
        for j, square in enumerate(PLAYABLE):
            value = flat[square]
            if value == EMPTY:
                targets[i, j] = 0
            elif value == perspective:
                targets[i, j] = 2
            else:
                targets[i, j] = 1
    return targets


def _collect(model, torch, games, *, layer: int, coords: str):
    feats, targs = [], []
    for tokens, boards, movers in games:
        ids = torch.tensor([tokens], dtype=torch.long)
        _, residuals = model.run(ids, stop_after=layer)
        feats.append(residuals[layer + 1][0].numpy().astype(np.float64))
        targs.append(_boards_to_targets(boards, movers, coords))
    return np.concatenate(feats), np.concatenate(targs)


def _split_games(games, *, train_fraction: float, seed: int):
    """Split complete game trajectories so correlated positions never leak."""

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must satisfy 0 < f < 1")
    if len(games) < 2:
        raise ValueError("need at least two games for a train/test split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(games))
    split = min(max(int(round(train_fraction * len(games))), 1), len(games) - 1)
    return [games[i] for i in order[:split]], [games[i] for i in order[split:]]


def _train_probe(
    model,
    torch,
    train_games,
    test_games,
    *,
    layer: int,
    coords: str,
    ridge: float,
):
    x_tr, y_tr = _collect(model, torch, train_games, layer=layer, coords=coords)
    x_te, y_te = _collect(model, torch, test_games, layer=layer, coords=coords)

    x_tr = np.hstack([x_tr, np.ones((x_tr.shape[0], 1))])
    x_te = np.hstack([x_te, np.ones((x_te.shape[0], 1))])
    gram = x_tr.T @ x_tr + ridge * np.eye(x_tr.shape[1])
    gram[-1, -1] -= ridge  # do not regularize the intercept

    # One ridge-to-one-hot probe per square, solved jointly.
    onehot = np.zeros((y_tr.shape[0], 60 * 3))
    for sq in range(60):
        onehot[np.arange(y_tr.shape[0]), sq * 3 + y_tr[:, sq]] = 1.0
    weights = np.linalg.solve(gram, x_tr.T @ onehot)
    pred = (x_te @ weights).reshape(-1, 60, 3).argmax(axis=2)
    accuracy = float((pred == y_te).mean())

    counts = np.stack([(y_te == c).mean(axis=0) for c in range(3)])
    baseline = float(counts.max(axis=0).mean())
    return accuracy, weights, baseline


def _legality_check(model, torch, games) -> float:
    hits = total = 0
    for tokens, boards, movers in games:
        ids = torch.tensor([tokens], dtype=torch.long)
        logits, _ = model.run(ids)
        for pos in range(len(tokens) - 1):
            board, mover = boards[pos], movers[pos]
            legal = legal_moves(board, -mover)
            if not legal:
                continue
            top = int(logits[0, pos].argmax().item())
            square = TOKEN_TO_SQUARE.get(top)
            hits += int(square in legal)
            total += 1
    return hits / max(total, 1)


def _intervene(
    model, torch, games, probe, *, layer: int, n: int, seed: int, strength: float = 1.0
) -> dict:
    """Flip one square's decoded state, see whether legal-move predictions follow.

    `strength` multiplies the minimal probe-flipping step. A minimal step
    satisfies the probe but may be too small for the rest of the network to
    notice; a huge one just destroys the representation (and the same-norm
    control then moves too). The sweep in main() reports the whole curve
    instead of choosing a flattering point.
    """
    rng = np.random.default_rng(seed)
    weights = probe  # rows: d_model feature weights + one bias row
    changed = toward = control_changed = attempted = 0

    for tokens, boards, movers, pos, j, real_legal, cf_legal in _intervention_candidates(
        games, rng
    ):
        if attempted >= n:
            break
        board, mover = boards[pos], movers[pos]

        ids = torch.tensor([tokens[: pos + 1]], dtype=torch.long)
        _, residuals = model.run(ids, stop_after=layer)
        resid = residuals[layer + 1].clone()

        current = _boards_to_targets([board], [mover], "mine_theirs")[0, j]
        target = 1 if current == 2 else 2
        w_cur = weights[:-1, j * 3 + current]
        w_tgt = weights[:-1, j * 3 + target]
        b_cur = float(weights[-1, j * 3 + current])
        b_tgt = float(weights[-1, j * 3 + target])
        delta = w_tgt - w_cur

        # Minimal step that flips the probe's own readout, rather than an
        # arbitrary magnitude: moving by alpha*delta changes the (target -
        # current) logit gap by alpha*|delta|^2, so solve for the alpha that
        # closes the gap plus a small margin. A fixed large magnitude simply
        # destroys the representation, which the control then also does.
        x = resid[0, -1].numpy().astype(np.float64)
        gap = float((x @ w_cur + b_cur) - (x @ w_tgt + b_tgt))
        denom = float(delta @ delta)
        if denom <= 0:
            continue
        alpha = strength * (gap + 0.5) / denom
        step = torch.tensor(alpha * delta, dtype=resid.dtype)
        resid[0, -1] = resid[0, -1] + step

        # Verify the intervention did what it claims before crediting it.
        x_new = resid[0, -1].numpy().astype(np.float64)
        readout = _probe_square_logits(x_new, weights, j)
        if int(readout.argmax()) != target:
            continue

        logits, _ = model.run(ids, inject=(layer, resid))
        base_logits, _ = model.run(ids)
        pred = _legal_pred_set(logits[0, -1])
        base_pred = _legal_pred_set(base_logits[0, -1])

        # Control: random direction with the SAME norm as the real edit.
        rand_dir = torch.tensor(rng.normal(size=step.shape), dtype=resid.dtype)
        rand_dir = rand_dir / (rand_dir.norm() + 1e-8) * step.norm()
        resid_c = residuals[layer + 1].clone()
        resid_c[0, -1] = resid_c[0, -1] + rand_dir
        ctrl_logits, _ = model.run(ids, inject=(layer, resid_c))
        ctrl_pred = _legal_pred_set(ctrl_logits[0, -1])

        attempted += 1
        wanted = cf_legal - real_legal
        removed = real_legal - cf_legal
        if pred != base_pred:
            changed += 1
        if (pred - base_pred) & wanted or (base_pred - pred) & removed:
            toward += 1
        if (ctrl_pred - base_pred) & wanted or (base_pred - ctrl_pred) & removed:
            control_changed += 1

    return {
        "n": float(attempted),
        "changed_rate": changed / max(attempted, 1),
        "toward_rate": toward / max(attempted, 1),
        "control_rate": control_changed / max(attempted, 1),
    }


def _probe_square_logits(x: np.ndarray, weights: np.ndarray, square_index: int) -> np.ndarray:
    """Three class logits for one square, including the learned intercept."""

    cols = slice(square_index * 3, square_index * 3 + 3)
    return x @ weights[:-1, cols] + weights[-1, cols]


def _intervene_multilayer(model, torch, games, probes, *, n: int, seed: int, strength: float):
    """Re-read and edit the decoded square at several successive layers.

    Each layer gets its own held-out probe.  The edit magnitude is recomputed
    from the live residual produced by all earlier edits, so this is genuinely
    sequential rather than one large precomputed vector.
    """

    rng = np.random.default_rng(seed)
    changed = toward = controlled = attempted = 0
    layers = sorted(probes)
    for tokens, boards, movers, pos, j, real_legal, cf_legal in _intervention_candidates(games, rng):
        if attempted >= n:
            break
        board, mover = boards[pos], movers[pos]
        current = _boards_to_targets([board], [mover], "mine_theirs")[0, j]
        target = 1 if current == 2 else 2
        ids = torch.tensor([tokens[: pos + 1]], dtype=torch.long)
        base_logits, _ = model.run(ids)
        base_pred = _legal_pred_set(base_logits[0, -1])
        random_units = {}
        for layer in layers:
            unit = torch.tensor(rng.normal(size=model.d_model), dtype=torch.float32)
            random_units[layer] = unit / (unit.norm() + 1e-8)

        norms = {}
        semantic_edits = {}
        for layer in layers:
            weights = probes[layer]
            w_cur = weights[:-1, j * 3 + current]
            w_tgt = weights[:-1, j * 3 + target]
            b_cur = float(weights[-1, j * 3 + current])
            b_tgt = float(weights[-1, j * 3 + target])
            delta = w_tgt - w_cur
            denom = float(delta @ delta)

            def edit(resid, *, delta=delta, denom=denom, b_cur=b_cur, b_tgt=b_tgt, weights=weights, layer=layer):
                out = resid.clone()
                x = out[0, -1].numpy().astype(np.float64)
                cols = slice(j * 3, j * 3 + 3)
                gap = float((x @ weights[:-1, cols.start + current] + b_cur) - (x @ weights[:-1, cols.start + target] + b_tgt))
                step = torch.tensor(strength * (gap + 0.5) / max(denom, 1e-12) * delta, dtype=out.dtype)
                out[0, -1] += step
                norms[layer] = float(step.norm())
                return out

            semantic_edits[layer] = edit
        logits, _ = model.run(ids, inject=semantic_edits)
        pred = _legal_pred_set(logits[0, -1])

        # Run semantic once first so `norms` contains the live per-layer edit
        # norms; the control applies independent directions at those norms.
        control_edits = {
            layer: (
                lambda resid, layer=layer: _add_last(
                    resid, random_units[layer].to(resid.dtype) * norms.get(layer, 0.0)
                )
            )
            for layer in layers
        }
        ctrl_logits, _ = model.run(ids, inject=control_edits)
        ctrl_pred = _legal_pred_set(ctrl_logits[0, -1])
        wanted, removed = cf_legal - real_legal, real_legal - cf_legal
        attempted += 1
        changed += int(pred != base_pred)
        toward += int(bool((pred - base_pred) & wanted or (base_pred - pred) & removed))
        controlled += int(bool((ctrl_pred - base_pred) & wanted or (base_pred - ctrl_pred) & removed))
    return {
        "n": float(attempted),
        "changed_rate": changed / max(attempted, 1),
        "toward_rate": toward / max(attempted, 1),
        "control_rate": controlled / max(attempted, 1),
    }


def _add_last(resid, step):
    out = resid.clone()
    out[0, -1] += step
    return out


def _intervention_candidates(games, rng):
    """Yield reproducible held-out flips whose board change affects legality."""

    for tokens, boards, movers in games:
        positions = np.arange(10, max(10, len(tokens) - 2))
        for pos in rng.permutation(positions):
            board, mover = boards[int(pos)], movers[int(pos)]
            to_move = -mover
            real_legal = set(legal_moves(board, to_move))
            occupied = [
                j for j, square in enumerate(PLAYABLE) if board.reshape(-1)[square] != EMPTY
            ]
            for j in rng.permutation(occupied):
                square = PLAYABLE[int(j)]
                cf_board = board.copy()
                cf_board.reshape(-1)[square] *= -1
                cf_legal = set(legal_moves(cf_board, to_move))
                if real_legal != cf_legal:
                    yield (
                        tokens,
                        boards,
                        movers,
                        int(pos),
                        int(j),
                        real_legal,
                        cf_legal,
                    )
                    break


def _legal_pred_set(logits, top_k: int = 8) -> set[int]:
    idx = logits.argsort(descending=True)[:top_k].tolist()
    return {TOKEN_TO_SQUARE[i] for i in idx if i in TOKEN_TO_SQUARE}


def _plot(legality, probe_rows, sweep, layer, path: Path, *, iterative=None) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    axes[0].bar(["top-1 legal"], [legality], color=TEAL, width=0.45)
    axes[0].axhline(1.0, color=MUTED, ls="--", lw=0.9)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("1. Does it play legally?", fontsize=11)
    axes[0].set_ylabel("rate")
    style_axes(axes[0])

    names = [r["coords"] for r in probe_rows]
    accs = [r["accuracy"] for r in probe_rows]
    bases = [r["majority_baseline"] for r in probe_rows]
    xs = np.arange(len(names))
    axes[1].bar(xs - 0.19, accs, width=0.38, color=BLUE, label="probe accuracy")
    axes[1].bar(xs + 0.19, bases, width=0.38, color=MUTED, alpha=0.7, label="majority baseline")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names, fontsize=9)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"2. Board probe (layer {layer})", fontsize=11)
    legend = axes[1].legend(fontsize=8)
    style_axes(axes[1])
    style_legend(legend)

    strengths = [r["strength"] for r in sweep]
    axes[2].plot(strengths, [r["toward_rate"] for r in sweep], "o-", color=ACCENT, lw=1.6, label="toward counterfactual")
    axes[2].plot(strengths, [r["control_rate"] for r in sweep], "s--", color=MUTED, lw=1.3, label="same-norm random control")
    axes[2].plot(strengths, [r["changed_rate"] for r in sweep], ":", color=BLUE, lw=1.1, label="any change")
    if iterative is not None:
        axes[2].axhline(
            iterative["toward_rate"],
            color=VIOLET,
            lw=1.5,
            label="sequential L4/5/6 toward",
        )
        axes[2].axhline(
            iterative["control_rate"],
            color=STONE,
            lw=1.2,
            ls="--",
            label="sequential random control",
        )
    axes[2].set_xscale("log")
    axes[2].set_xlabel("intervention strength (x minimal probe flip)")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("3. Intervention strength sweep", fontsize=11)
    legend2 = axes[2].legend(fontsize=7)
    style_axes(axes[2])
    style_legend(legend2)

    fig.suptitle(
        "Othello-GPT: probe + intervention on an emergent world model",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
