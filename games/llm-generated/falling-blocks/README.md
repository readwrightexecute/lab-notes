# Falling Blocks

A falling-block puzzle game in one self-contained HTML file (about 500 lines; no libraries, no network requests),
written by **Qwen4-35B-A3B** working as the model behind the [Hermes](https://github.com/NousResearch/hermes-agent)
agent, in December 2026, when it was asked for a Tetris-style browser game. The prompt and
sampling settings were not recorded.

Open [`index.html`](index.html) in a browser to play. Your best score is kept in the browser's `localStorage`.

**Controls:** ← → move · ↓ soft drop · ↑ or X rotate · Z rotate counter-clockwise · Space hard drop · C hold ·
P pause · M mute. On touch screens: on-screen buttons, plus swipes on the board.

![Start screen](screenshot.png)

## What the model built

- 10 × 20 board, seven pieces, a three-piece preview and a hold slot
- SRS rotation with wall kicks, lock delay, DAS/ARR key repeat for sideways moves
- Score, level, line count and best score; sound effects (Web Audio) with mute
- A responsive layout with touch buttons and swipe gestures for phones

## Files

| File | What it is |
| --- | --- |
| [`original.html`](original.html) | The game as the model first wrote it |
| [`index.html`](index.html) | The same game with three bugs fixed afterwards (below) |

In both files the only other edits are the name (the page said "Tetris"; that name is a trademark) and a removed
line that linked the site the game was first served from.

## Bugs fixed after generation

Play-testing found three bugs. Each fix is a line or two:

1. **Hold swap brought back the same piece.** `holdType = t` overwrote the held piece before it was spawned, so
   swapping always gave you the piece you had just put away. The fix keeps the old value first:
   `const h = holdType; holdType = t; cur = makePiece(h);`. A collision check after a swap now also ends the game
   when the swapped-in piece has no room.
2. **The next-piece preview showed only the last piece.** The three previews share one canvas, and each was drawn
   after clearing the whole canvas, so the first two were wiped. The fix clears only that preview's band.
3. **Lock delay carried over between pieces.** `lockTimer` and `lockResets` were not reset when a new piece spawned,
   so a piece could lock early. They are now reset per piece.

`diff original.html index.html` shows exactly these changes.
