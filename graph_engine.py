# ============================================================
# Module: Graph Engine (graph_engine.py)
# 模块：联想图引擎
#
# SQLite-backed memory association graph.
# Implements Hebbian learning (co-activation builds edges),
# edge decay, neighbor lookup, and dream pass graph operations.
# 基于 SQLite 的记忆联想图。
# 实现 Hebbian 学习（共同激活建边）、边权衰减、邻居查询和 dream pass 图操作。
#
# Depended on by: server.py
# 被谁依赖：server.py
# ============================================================

import os
import sqlite3
import logging
from datetime import datetime

from utils import now_iso

logger = logging.getLogger("ombre_brain.graph")


class GraphEngine:
    """
    SQLite memory association graph.
    Tracks which memories co-occur and builds weighted edges over time.
    SQLite 记忆联想图，追踪记忆共同出现并随时间建立带权重的边。
    """

    def __init__(self, config: dict):
        db_path = os.path.join(config["buckets_dir"], "memory_graph.db")
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    id INTEGER PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    weight FLOAT DEFAULT 0.2,
                    created_at TEXT,
                    last_reinforced TEXT,
                    edge_type TEXT DEFAULT 'hebbian',
                    UNIQUE(source_id, target_id)
                )
            """)
            conn.commit()
        logger.debug(f"GraphEngine DB initialized: {self.db_path}")

    def _canonical(self, a: str, b: str) -> tuple[str, str]:
        """Return consistent ordering so (A,B) and (B,A) map to same row."""
        return (a, b) if a < b else (b, a)

    def connect(
        self,
        source_id: str,
        target_id: str,
        weight: float = 0.2,
        edge_type: str = "hebbian",
    ) -> None:
        """
        Add or reinforce an edge between two memory buckets.
        If edge already exists, increment weight (cap 10.0).
        如果边已存在则叠加权重（上限 10.0），否则新建。
        """
        if source_id == target_id:
            return
        a, b = self._canonical(source_id, target_id)
        now = now_iso()
        try:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT weight FROM edges WHERE source_id=? AND target_id=?", (a, b)
                ).fetchone()
                if row:
                    new_weight = min(10.0, row[0] + 0.2)
                    conn.execute(
                        "UPDATE edges SET weight=?, last_reinforced=? WHERE source_id=? AND target_id=?",
                        (new_weight, now, a, b),
                    )
                else:
                    conn.execute(
                        "INSERT INTO edges (source_id, target_id, weight, created_at, last_reinforced, edge_type) "
                        "VALUES (?,?,?,?,?,?)",
                        (a, b, weight, now, now, edge_type),
                    )
                conn.commit()
        except Exception as e:
            logger.warning(f"GraphEngine.connect failed: {e}")

    def connect_batch(
        self,
        pairs: list[tuple[str, str]],
        weight: float = 0.2,
        edge_type: str = "hebbian",
    ) -> None:
        """Add/reinforce edges for a list of (source_id, target_id) pairs."""
        for source_id, target_id in pairs:
            self.connect(source_id, target_id, weight, edge_type)

    def get_neighbors(
        self,
        bucket_id: str,
        min_weight: float = 1.5,
        limit: int = 2,
    ) -> list[tuple[str, float]]:
        """
        Return neighbors of bucket_id with weight >= min_weight, sorted desc.
        返回权重 >= min_weight 的邻居节点，按权重降序。
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT CASE WHEN source_id=? THEN target_id ELSE source_id END AS neighbor,
                           weight
                    FROM edges
                    WHERE (source_id=? OR target_id=?) AND weight >= ?
                    ORDER BY weight DESC
                    LIMIT ?
                    """,
                    (bucket_id, bucket_id, bucket_id, min_weight, limit),
                ).fetchall()
            return [(row[0], row[1]) for row in rows]
        except Exception as e:
            logger.warning(f"GraphEngine.get_neighbors failed: {e}")
            return []

    def decay_edges(self) -> dict:
        """
        Dream pass step: decay all edges.
        - All edges × 0.9
        - Strong edges (weight >= 1.5) additionally × 0.95 (applied after general decay)
        - Delete edges with weight < 0.05
        dream pass 图衰减步骤。
        """
        deleted = 0
        try:
            with sqlite3.connect(self.db_path) as conn:
                # General decay: all × 0.9
                conn.execute("UPDATE edges SET weight = weight * 0.9")
                # Extra slow decay for strong edges (still after general, so effectively ×0.855)
                conn.execute("UPDATE edges SET weight = weight * 0.95 WHERE weight >= 1.5")
                # Remove edges that are too weak
                deleted = conn.execute("DELETE FROM edges WHERE weight < 0.05").rowcount
                conn.commit()
        except Exception as e:
            logger.warning(f"GraphEngine.decay_edges failed: {e}")
        return {"deleted": deleted}

    def get_stats(self) -> dict:
        """Return total and strong edge counts."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                total = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
                strong = conn.execute(
                    "SELECT COUNT(*) FROM edges WHERE weight >= 1.5"
                ).fetchone()[0]
            return {"total_edges": total, "strong_edges": strong}
        except Exception as e:
            logger.warning(f"GraphEngine.get_stats failed: {e}")
            return {"total_edges": 0, "strong_edges": 0}

    def get_all_edges(self) -> list[dict]:
        """Return all edges as list of dicts (for API/pulse)."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT source_id, target_id, weight, edge_type, last_reinforced FROM edges ORDER BY weight DESC"
                ).fetchall()
            return [
                {
                    "source_id": r[0],
                    "target_id": r[1],
                    "weight": r[2],
                    "edge_type": r[3],
                    "last_reinforced": r[4],
                }
                for r in rows
            ]
        except Exception as e:
            logger.warning(f"GraphEngine.get_all_edges failed: {e}")
            return []
