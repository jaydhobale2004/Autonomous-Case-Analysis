from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from openai import OpenAI

_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
_EMBED_MODEL = "nvidia/nv-embedqa-e5-v5"
_PERSIST_DIR = Path(__file__).parent.parent / "rag_data"
_DB_PATH = _PERSIST_DIR / "memory.db"


class RAGStore:
    """
    Persistent memory for the courtroom system.

    Entry types stored:
      run      — full Q&A analysis result
      doc      — uploaded document chunk
      law      — live legal search result
      insight  — evolution insight generated after each run
    """

    def __init__(self, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        self._api_key = key
        self._lock = threading.Lock()
        self.embed_client = OpenAI(base_url=_NVIDIA_BASE_URL, api_key=key or "none")
        _PERSIST_DIR.mkdir(exist_ok=True)
        self.conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS entries (
                    id           TEXT PRIMARY KEY,
                    type         TEXT NOT NULL,
                    content      TEXT NOT NULL,
                    metadata     TEXT NOT NULL DEFAULT '{}',
                    embedding    BLOB,
                    jurisdiction TEXT NOT NULL DEFAULT 'General',
                    created_at   TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_type  ON entries(type);
                CREATE INDEX IF NOT EXISTS idx_jur   ON entries(jurisdiction);
                CREATE INDEX IF NOT EXISTS idx_ts    ON entries(created_at);
            """)
            self.conn.commit()

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def _embed(self, text: str, input_type: str = "passage") -> Optional[np.ndarray]:
        if not self._api_key:
            return None
        try:
            resp = self.embed_client.embeddings.create(
                model=_EMBED_MODEL,
                input=text[:3000],
                encoding_format="float",
                extra_body={"input_type": input_type, "truncate": "END"},
            )
            return np.array(resp.data[0].embedding, dtype=np.float32)
        except Exception:
            return None

    @staticmethod
    def _to_blob(emb: Optional[np.ndarray]) -> Optional[bytes]:
        return emb.tobytes() if emb is not None else None

    @staticmethod
    def _from_blob(blob: Optional[bytes]) -> Optional[np.ndarray]:
        return np.frombuffer(blob, dtype=np.float32) if blob else None

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_run(self, question: str, result, jurisdiction: str = "General") -> None:
        run_id = f"run_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
        content = "\n".join([
            f"Question: {question}",
            f"Answer: {result.answer_summary}",
            f"Prosecution: {result.prosecution_argument}",
            f"Defense: {result.defense_argument}",
            f"Judgment: {result.judgment_summary}",
            f"Contradictions: {'; '.join(result.contradictions) or 'None'}",
            f"Action: {result.recommended_action}",
            f"Follow-ups: {'; '.join(result.follow_up_questions)}",
        ])
        emb = self._embed(content)
        meta = json.dumps({
            "question": question[:300],
            "confidence": result.confidence_score,
            "jurisdiction": jurisdiction,
        })
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?)",
                (run_id, "run", content, meta, self._to_blob(emb),
                 jurisdiction, datetime.utcnow().isoformat()),
            )
            self.conn.commit()

    def save_document(self, filename: str, text: str,
                      jurisdiction: str = "General", chunk_size: int = 400) -> None:
        words = text.split()
        if not words:
            return
        chunks = [" ".join(words[i: i + chunk_size]) for i in range(0, len(words), chunk_size)]
        rows = []
        for i, chunk in enumerate(chunks[:25]):
            chunk_id = f"doc_{filename}_{i}"
            emb = self._embed(chunk)
            meta = json.dumps({"filename": filename, "chunk": i})
            rows.append((chunk_id, "doc", chunk, meta, self._to_blob(emb),
                         jurisdiction, datetime.utcnow().isoformat()))
        with self._lock:
            self.conn.executemany(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def save_legal_result(self, question: str, title: str, snippet: str,
                          source: str, jurisdiction: str = "General") -> None:
        entry_id = "law_" + hashlib.md5((title + question + jurisdiction).encode()).hexdigest()[:16]
        content = (f"Law: {title}\nSource: {source}\n"
                   f"Snippet: {snippet}\nJurisdiction: {jurisdiction}\n"
                   f"Retrieved for: {question}")
        emb = self._embed(content)
        meta = json.dumps({"title": title, "source": source, "jurisdiction": jurisdiction})
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?)",
                (entry_id, "law", content, meta, self._to_blob(emb),
                 jurisdiction, datetime.utcnow().isoformat()),
            )
            self.conn.commit()

    def save_insight(self, insight: str, jurisdiction: str = "General",
                     confidence: int = 0) -> None:
        insight_id = f"insight_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
        emb = self._embed(insight)
        meta = json.dumps({"jurisdiction": jurisdiction, "confidence": confidence})
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?)",
                (insight_id, "insight", insight, meta, self._to_blob(emb),
                 jurisdiction, datetime.utcnow().isoformat()),
            )
            self.conn.commit()

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def retrieve_context(
        self,
        query: str,
        jurisdiction: str = "General",
        n: int = 6,
        types: tuple[str, ...] = ("run", "doc", "law", "insight"),
    ) -> str:
        query_emb = self._embed(query, input_type="query")

        with self._lock:
            placeholders = ",".join("?" * len(types))
            # pull jurisdiction-specific + general entries
            rows = self.conn.execute(
                f"SELECT content, embedding, type, metadata FROM entries "
                f"WHERE type IN ({placeholders}) "
                f"AND (jurisdiction = ? OR jurisdiction = 'General')",
                (*types, jurisdiction),
            ).fetchall()

        if not rows:
            return ""

        if query_emb is not None:
            scored: list[tuple[float, str, str, str]] = []
            for content, blob, etype, meta in rows:
                emb = self._from_blob(blob)
                if emb is None:
                    continue
                q = query_emb / (np.linalg.norm(query_emb) + 1e-9)
                norm = np.linalg.norm(emb) + 1e-9
                sim = float(np.dot(emb / norm, q))
                scored.append((sim, content, etype, meta))
            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[:n]
        else:
            with self._lock:
                placeholders = ",".join("?" * len(types))
                fallback = self.conn.execute(
                    f"SELECT content, type, metadata FROM entries "
                    f"WHERE type IN ({placeholders}) "
                    f"AND (jurisdiction = ? OR jurisdiction = 'General') "
                    f"ORDER BY created_at DESC LIMIT ?",
                    (*types, jurisdiction, n),
                ).fetchall()
            top = [(0.0, c, t, m) for c, t, m in fallback]

        if not top:
            return ""

        parts: List[str] = []
        for _, content, etype, meta_str in top:
            meta = json.loads(meta_str)
            if etype == "run":
                label = "[Past Case Analysis]"
            elif etype == "doc":
                label = f"[Uploaded Document: {meta.get('filename', '?')}]"
            elif etype == "law":
                label = f"[Known Law: {meta.get('title', '?')}]"
            else:
                label = "[Strategic Insight]"
            parts.append(f"{label}\n{content}")

        return "\n\n---\n\n".join(parts)

    def recent_insights(self, jurisdiction: str = "General", n: int = 3) -> List[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT content FROM entries WHERE type='insight' "
                "AND (jurisdiction = ? OR jurisdiction = 'General') "
                "ORDER BY created_at DESC LIMIT ?",
                (jurisdiction, n),
            ).fetchall()
        return [r[0] for r in rows]

    def recent_questions(self, n: int = 5) -> List[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT metadata FROM entries WHERE type='run' "
                "ORDER BY created_at DESC LIMIT ?", (n,),
            ).fetchall()
        return [json.loads(r[0]).get("question", "") for r in rows]

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def counts(self) -> Dict[str, int]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT type, COUNT(*) FROM entries GROUP BY type"
            ).fetchall()
        return {r[0]: r[1] for r in rows}
