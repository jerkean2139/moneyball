#!/usr/bin/env python3
"""Moneyball AI — Daily picks card image generator.

Produces a styled dark-theme PNG card for Telegram channel posts.
"""
import os
import io
from datetime import datetime, timezone, timedelta
from PIL import Image, ImageDraw, ImageFont

# ── Fonts ──────────────────────────────────────────────────────────────────
FONT_DIR   = "/usr/share/fonts/truetype/dejavu"
FONT_BOLD  = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
FONT_REG   = os.path.join(FONT_DIR, "DejaVuSans.ttf")
FONT_MONO  = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

def _font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()

# ── Palette ─────────────────────────────────────────────────────────────────
BG          = (10, 15, 28)        # #0a0f1c
CARD_BG     = (17, 25, 46)        # #11192e
HEADER_BG   = (15, 23, 42)        # #0f172a
BORDER      = (30, 45, 80)        # dividers
WHITE       = (245, 248, 255)
DIM         = (120, 140, 175)
GREEN       = (52, 211, 153)      # wins / standard
GOLD        = (251, 191, 36)      # confidence highlight
CYAN        = (34, 211, 238)      # edge highlight
RED         = (248, 113, 113)     # high risk
ACCENT      = (99, 102, 241)      # indigo — header accent

W = 760  # card width


def _fmt_time(iso: str) -> str:
    try:
        ET = timezone(timedelta(hours=-4))
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET)
        return dt.strftime("%-I:%M %p ET")
    except Exception:
        return ""


def _conf_color(conf: int):
    if conf >= 75: return GREEN
    if conf >= 65: return GOLD
    return CYAN


def _risk_color(label: str):
    l = label.lower()
    if "high" in l:   return RED
    if "mod" in l:    return GOLD
    return GREEN


def generate_card_image(card: dict) -> bytes:
    """Render the daily picks card and return PNG bytes."""
    picks   = card.get("picks", [])
    summary = card.get("summary", {})
    date    = card.get("date", "")
    n_games = len(card.get("games_reviewed", []))

    # ── Layout sizing ────────────────────────────────────────────────────────
    PAD        = 28
    HDR_H      = 88
    PICK_H     = 112
    FOOTER_H   = 64
    total_h    = HDR_H + (PICK_H * len(picks)) + (8 * max(0, len(picks) - 1)) + FOOTER_H + PAD

    img  = Image.new("RGB", (W, total_h), BG)
    draw = ImageDraw.Draw(img)

    # ── Fonts ────────────────────────────────────────────────────────────────
    f_title  = _font(FONT_BOLD, 22)
    f_date   = _font(FONT_REG,  16)
    f_game   = _font(FONT_BOLD, 19)
    f_bet    = _font(FONT_BOLD, 17)
    f_meta   = _font(FONT_REG,  14)
    f_small  = _font(FONT_REG,  13)
    f_footer = _font(FONT_BOLD, 15)

    # ── Header ───────────────────────────────────────────────────────────────
    draw.rectangle([(0, 0), (W, HDR_H)], fill=HEADER_BG)
    draw.rectangle([(0, HDR_H - 3), (W, HDR_H)], fill=ACCENT)

    draw.text((PAD, 18), "⚾  MONEYBALL AI", font=f_title, fill=WHITE)
    draw.text((PAD, 50), f"Daily Picks  ·  {date}", font=f_date, fill=DIM)

    picks_label = f"{len(picks)} plays  ·  {summary.get('total_stake', '?')} staked"
    draw.text((W - PAD, 50), picks_label, font=f_date, fill=DIM, anchor="ra")

    # ── Pick rows ────────────────────────────────────────────────────────────
    y = HDR_H + 8

    for i, p in enumerate(picks):
        # card background
        draw.rectangle([(PAD, y), (W - PAD, y + PICK_H - 4)], fill=CARD_BG)

        # rank pill
        rank_x, rank_y = PAD + 10, y + 12
        draw.rectangle([(rank_x, rank_y), (rank_x + 28, rank_y + 22)], fill=ACCENT)
        draw.text((rank_x + 14, rank_y + 11), str(p.get("rank", i+1)),
                  font=_font(FONT_BOLD, 13), fill=WHITE, anchor="mm")

        # game + time
        game_str = p.get("game", "")
        time_str = _fmt_time(p.get("time", ""))
        draw.text((rank_x + 40, y + 12), game_str, font=f_game, fill=WHITE)
        if time_str:
            draw.text((W - PAD - 10, y + 14), time_str,
                      font=f_meta, fill=DIM, anchor="ra")

        # side + odds
        side = p.get("side", "")
        odds = p.get("odds", "")
        draw.text((rank_x + 40, y + 38), f"{side}  ({odds})",
                  font=f_bet, fill=_conf_color(p.get("confidence", 60)))

        # confidence | edge | risk
        conf  = p.get("confidence", 0)
        edge  = p.get("edge", "0%")
        risk  = p.get("risk_label", "Standard")

        meta_y = y + 68
        draw.text((rank_x + 40, meta_y), f"{conf}% conf",
                  font=f_small, fill=GOLD)
        draw.text((rank_x + 130, meta_y), f"{edge} edge",
                  font=f_small, fill=CYAN)

        # risk badge
        rc = _risk_color(risk)
        bx = W - PAD - 10
        draw.text((bx, meta_y), risk, font=f_small, fill=rc, anchor="ra")

        # divider line at bottom of card
        if i < len(picks) - 1:
            div_y = y + PICK_H + 2
            draw.rectangle([(PAD, div_y), (W - PAD, div_y + 1)], fill=BORDER)

        y += PICK_H + 8

    # ── Footer ───────────────────────────────────────────────────────────────
    draw.rectangle([(0, total_h - FOOTER_H), (W, total_h)], fill=HEADER_BG)
    draw.rectangle([(0, total_h - FOOTER_H), (W, total_h - FOOTER_H + 2)], fill=ACCENT)

    footer_left  = f"t.me/moneyballai  ·  {n_games} games reviewed"
    footer_right = "Paper mode  ·  Not financial advice"
    draw.text((PAD, total_h - FOOTER_H + 20), footer_left,  font=f_footer, fill=DIM)
    draw.text((W - PAD, total_h - FOOTER_H + 20), footer_right,
              font=f_footer, fill=DIM, anchor="ra")

    # ── Export ───────────────────────────────────────────────────────────────
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
