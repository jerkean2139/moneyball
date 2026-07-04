def rate_risk(pick: dict) -> int:
    """Rate risk 1-5. 1=Lock, 5=Longshot."""
    confidence = pick.get("confidence", 50)
    edge = pick.get("edge_pct", 0)
    bet_type = pick.get("bet_type", "moneyline")

    # Base score from confidence + edge
    if confidence >= 85 and edge >= 0.08:
        score = 1
    elif confidence >= 75 and edge >= 0.06:
        score = 2
    elif confidence >= 55 and edge >= 0.03:
        score = 3
    else:
        score = 4

    # Adjustments by bet type
    if bet_type == "parlay":
        score = min(5, score + 2)
    elif bet_type == "prop":
        score = min(5, score + 1)
    elif bet_type == "run_line":
        score = min(5, score + 1)

    return score

def risk_label(rating: int) -> str:
    return {1: "Lock", 2: "Strong", 3: "Standard", 4: "Risky", 5: "Longshot"}.get(rating, "Unknown")
