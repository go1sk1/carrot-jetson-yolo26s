"""Transactional local draft with optimistic concurrency protection."""
import json
import sqlite3


class DraftStore:
    def __init__(self, path):
        self.connection = sqlite3.connect(path, timeout=1)
        self.connection.execute('PRAGMA synchronous=FULL')
        self.connection.execute('CREATE TABLE IF NOT EXISTS draft (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL, document TEXT NOT NULL)')
        self.connection.commit()
        row = self.connection.execute('SELECT revision, document FROM draft WHERE id=1').fetchone()
        self.revision = row[0] if row else 0
        try:
            self.document = json.loads(row[1]) if row else None
        except Exception:
            self.connection.close()
            raise

    def save(self, document):
        payload = json.dumps(document, ensure_ascii=False, allow_nan=False)
        with self.connection:
            self.connection.execute('BEGIN IMMEDIATE')
            row = self.connection.execute('SELECT revision FROM draft WHERE id=1').fetchone()
            if (row[0] if row else 0) != self.revision:
                raise RuntimeError('다른 편집창에서 저장했습니다. 편집 저장으로 별도 보관 후 창을 다시 여세요.')
            revision = self.revision + 1
            self.connection.execute('INSERT OR REPLACE INTO draft VALUES (1, ?, ?)', (revision, payload))
        self.revision = revision

    def close(self):
        self.connection.close()
