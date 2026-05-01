"""
EduVision Alert Engine
Logs events, computes suspicion scores, and summarises session violations.
"""

import time
from typing import List, Dict, Any
from collections import defaultdict


# Weights for suspicion score computation
_WEIGHTS = {
    "phone":      40,
    "chit":       35,
    "head_turn":  15,
    "gaze_deviation": 10,
    "hand_gesture": 8,
}


class AlertEngine:
    """Central event log and scoring system for a monitoring session."""

    def __init__(self):
        self.events: List[Dict[str, Any]] = []
        self.scores: Dict[str, int] = defaultdict(int)   # seat_id -> cumulative raw score
        self._start_time = time.time()

    # ------------------------------------------------------------------
    def log_event(self, seat_id: str, event_type: str, confidence: float) -> Dict[str, Any]:
        """
        Record a detection event.
        Returns the constructed event dict (useful for Socket.IO emit).
        """
        if confidence > 0.8 or event_type in ("phone", "chit"):
            severity = "high"
        elif confidence > 0.6:
            severity = "medium"
        else:
            severity = "low"

        event = {
            "timestamp": time.time(),
            "timestamp_str": time.strftime("%H:%M:%S"),
            "seat_id":    seat_id,
            "event_type": event_type,
            "confidence": round(confidence, 3),
            "severity":   severity,
        }
        self.events.append(event)

        # Update running raw score for this seat
        weight = _WEIGHTS.get(event_type, 5)
        self.scores[seat_id] = min(self.scores[seat_id] + weight, 200)  # uncapped storage

        return event

    # ------------------------------------------------------------------
    def get_suspicion_score(self, seat_id: str) -> int:
        """
        Return a 0-100 suspicion score for a seat.
        Weighted sum over all recorded events for that seat.
        """
        seat_events = [e for e in self.events if e["seat_id"] == seat_id]
        raw = sum(_WEIGHTS.get(e["event_type"], 5) for e in seat_events)
        return min(raw, 100)

    # ------------------------------------------------------------------
    def get_alert_log(self) -> List[Dict[str, Any]]:
        """Return last 50 events sorted newest-first."""
        sorted_events = sorted(self.events, key=lambda e: e["timestamp"], reverse=True)
        return sorted_events[:50]

    # ------------------------------------------------------------------
    def get_summary(self) -> Dict[str, Any]:
        """Return aggregated stats for the current session."""
        counts: Dict[str, int] = defaultdict(int)
        for e in self.events:
            counts[e["event_type"]] += 1

        # Seats with suspicion score >= 30 are flagged
        all_seats = set(e["seat_id"] for e in self.events)
        flagged = [
            {"seat": s, "score": self.get_suspicion_score(s)}
            for s in all_seats
            if self.get_suspicion_score(s) >= 30
        ]
        flagged.sort(key=lambda x: x["score"], reverse=True)

        return {
            "total_alerts":    len(self.events),
            "counts":          dict(counts),
            "flagged_seats":   flagged,
            "duration_min":    int((time.time() - self._start_time) / 60),
            "phone_count":     counts.get("phone", 0),
            "chit_count":      counts.get("chit", 0),
            "head_turn_count": counts.get("head_turn", 0),
            "gaze_count":      counts.get("gaze_deviation", 0),
            "hand_count":      counts.get("hand_gesture", 0),
        }

    # ------------------------------------------------------------------
    def reset(self):
        """Clear all events and scores (new session)."""
        self.events.clear()
        self.scores.clear()
        self._start_time = time.time()
