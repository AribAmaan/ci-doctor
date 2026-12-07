"""Persistent SQLite WAL LangGraph Checkpointer (survives process restarts with zero extra deps)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)


class SqliteCheckpointSaver(BaseCheckpointSaver[str]):
    """SQLite-backed LangGraph checkpointer so paused HITL graphs survive server restarts."""

    def __init__(self, db_path: Path | str = "data/checkpoints.db") -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=15.0)

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    cp_type TEXT NOT NULL,
                    cp_blob BLOB NOT NULL,
                    meta_type TEXT NOT NULL,
                    meta_blob BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    val_type TEXT NOT NULL,
                    val_blob BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
                """
            )
            conn.commit()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        parent_id = configurable.get("checkpoint_id")
        checkpoint_id = str(checkpoint["id"])

        cp_type, cp_blob = self.serde.dumps_typed(checkpoint)
        meta_type, meta_blob = self.serde.dumps_typed(metadata)

        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO lg_checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, cp_type, cp_blob, meta_type, meta_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (thread_id, checkpoint_ns, checkpoint_id, parent_id, cp_type, cp_blob, meta_type, meta_blob),
            )
            conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])

        with closing(self._connect()) as conn:
            for idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                val_type, val_blob = self.serde.dumps_typed(value)
                verb = "INSERT OR REPLACE" if mapped_idx < 0 else "INSERT OR IGNORE"
                conn.execute(
                    f"""
                    {verb} INTO lg_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, val_type, val_blob)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, mapped_idx, channel, val_type, val_blob),
                )
            conn.commit()

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = configurable.get("checkpoint_id")

        with closing(self._connect()) as conn:
            if checkpoint_id:
                row = conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, cp_type, cp_blob, meta_type, meta_blob
                    FROM lg_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, str(checkpoint_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, cp_type, cp_blob, meta_type, meta_blob
                    FROM lg_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()

            if not row:
                return None

            cp_id, parent_id, cp_type, cp_blob, meta_type, meta_blob = row
            write_rows = conn.execute(
                """
                SELECT task_id, channel, val_type, val_blob
                FROM lg_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY idx ASC
                """,
                (thread_id, checkpoint_ns, cp_id),
            ).fetchall()

        checkpoint = self.serde.loads_typed((cp_type, cp_blob))
        metadata = self.serde.loads_typed((meta_type, meta_blob))
        pending_writes = [
            (task_id, channel, self.serde.loads_typed((val_type, val_blob)))
            for task_id, channel, val_type, val_blob in write_rows
        ]
        parent_cfg: RunnableConfig | None = (
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns, "checkpoint_id": parent_id}}
            if parent_id
            else None
        )
        return CheckpointTuple(
            config={"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns, "checkpoint_id": cp_id}},
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_cfg,
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        clauses: list[str] = []
        params: list[Any] = []
        if config and "configurable" in config:
            cfg = config["configurable"]
            if "thread_id" in cfg:
                clauses.append("thread_id = ?")
                params.append(str(cfg["thread_id"]))
            if "checkpoint_ns" in cfg:
                clauses.append("checkpoint_ns = ?")
                params.append(str(cfg["checkpoint_ns"]))
        if before and "configurable" in before and before["configurable"].get("checkpoint_id"):
            clauses.append("checkpoint_id < ?")
            params.append(str(before["configurable"]["checkpoint_id"]))

        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        query = f"SELECT thread_id, checkpoint_ns, checkpoint_id FROM lg_checkpoints {where_sql}ORDER BY checkpoint_id DESC"
        if limit is not None and not filter:
            query += " LIMIT ?"
            params.append(limit)
        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()
        yielded = 0
        for tid, ns, cid in rows:
            if limit is not None and yielded >= limit:
                break
            tup = self.get_tuple({"configurable": {"thread_id": tid, "checkpoint_ns": ns, "checkpoint_id": cid}})
            if tup is None:
                continue
            if filter and not all((tup.metadata or {}).get(k) == v for k, v in filter.items()):
                continue
            yielded += 1
            yield tup

    def delete_thread(self, thread_id: str) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM lg_checkpoints WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM lg_writes WHERE thread_id = ?", (thread_id,))
            conn.commit()
