from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Optional

import requests


class PredictionStore:
    def __init__(self) -> None:
        self.url = (os.getenv("SUPABASE_URL") or "").rstrip("/")
        self.key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY") or ""
        self.table = os.getenv("SUPABASE_TABLE", "prediction_history")
        self.local_history: list[dict[str, Any]] = []

    @property
    def configured(self) -> bool:
        return bool(self.url and self.key)

    def save(self, row: dict[str, Any]) -> None:
        stamped = {
            **row,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.local_history.insert(0, stamped)
        self.local_history = self.local_history[:8]

        if not self.configured:
            return

        endpoint = f"{self.url}/rest/v1/{self.table}"
        response = requests.post(
            endpoint,
            headers=self._headers(prefer="return=minimal"),
            json=stamped,
            timeout=8,
        )
        response.raise_for_status()

    def recent(self, limit: int = 8) -> list[dict[str, Any]]:
        if not self.configured:
            return self.local_history[:limit]

        endpoint = f"{self.url}/rest/v1/{self.table}"
        response = requests.get(
            endpoint,
            headers=self._headers(),
            params={
                "select": "*",
                "order": "created_at.desc",
                "limit": str(limit),
            },
            timeout=8,
        )
        response.raise_for_status()
        return response.json()

    def _headers(self, prefer: Optional[str] = None) -> dict[str, str]:
        headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        return headers

