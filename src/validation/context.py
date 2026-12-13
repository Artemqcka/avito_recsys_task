from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from .io import connect, digest, view
from .eligibility import eligible_sql


@dataclass(frozen=True)
class FoldContext:
    """Read-only data access contract; deliberately contains no label access.

    The returned DuckDB connection may have temporary views, but all model inputs
    are physically bounded parquet files. This is API isolation, not an OS sandbox.
    """
    model_dir: Path
    cutoff_us: int
    fold: str
    policy: str
    fingerprint: str

    @classmethod
    def load(cls, path, *, allow_holdout=False):
        path = Path(path).resolve()
        m = json.loads(path.read_text(encoding='utf-8'))
        if m['fold']=='holdout' and not allow_holdout:
            raise PermissionError('Holdout is locked; explicitly pass allow_holdout=True.')
        return cls(path.parent, int(m['cutoff_us']), m['fold'], m['catalog_policy'], m['cache_key'])

    def open(self, *, memory='2GB', threads=4):
        con = connect(memory, threads, self.model_dir / 'tmp')
        for name in ['history', 'catalog', 'queries', 'exclusions', 'query_features', 'pool_counts']:
            view(con, name, self.model_dir / f'{name}.parquet')
        return con

    def filter_candidates(self, pairs, *, memory='2GB'):
        """Eligible long-format DataFrame, independent of labels; retain scores/source."""
        with self.open(memory=memory) as con:
            con.register('pairs', pairs)
            return con.execute(eligible_sql()).fetchdf()

    def artifact_key(self, model_config):
        """Safe cache namespace for a future model on this exact fold and policy."""
        return digest({'snapshot':self.fingerprint,'model_config':model_config})
