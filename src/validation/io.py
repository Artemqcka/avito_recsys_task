from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re
import time
import duckdb
import psutil

DAY_US = 86_400_000_000


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def identifier(value):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value):
        raise ValueError(f'Unsafe SQL identifier: {value!r}')
    return value


def parquet(path):
    return f'read_parquet({literal(Path(path).resolve().as_posix())})'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    def clean(x):
        if isinstance(x, dict):
            return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)):
            return [clean(v) for v in x]
        if hasattr(x, 'tolist'):
            return clean(x.tolist())
        if isinstance(x,float) and not math.isfinite(x):
            return None
        return x
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_hash():
    return digest({p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def connect(memory='2GB', threads=4, temp=None):
    con = duckdb.connect()
    con.execute(f'SET memory_limit={literal(memory)}')
    con.execute(f'SET threads={int(threads)}')
    con.execute('SET preserve_insertion_order=false')
    if temp is not None:
        Path(temp).mkdir(parents=True, exist_ok=True)
        con.execute(f'SET temp_directory={literal(Path(temp).resolve().as_posix())}')
    return con


def view(con, name, path):
    con.execute(f'CREATE OR REPLACE VIEW {identifier(name)} AS SELECT * FROM {parquet(path)}')


def copy_parquet(con, sql, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.building.parquet')
    con.execute(f'COPY ({sql}) TO {literal(tmp.resolve().as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)')
    tmp.replace(path)


class Recorder:
    def __init__(self, path):
        self.path = Path(path)
        self.entries = []
        self.started = time.perf_counter()

    def step(self, name, action):
        print(name, flush=True)
        start = time.perf_counter()
        entry = {'name': name}
        try:
            result = action()
            entry['status'] = 'ok'
            return result
        except Exception as e:
            entry.update(status='failed', error=str(e))
            raise
        finally:
            entry['seconds'] = round(time.perf_counter() - start, 3)
            mem = psutil.Process().memory_info()
            entry['rss_bytes'] = mem.rss
            entry['process_peak_bytes'] = getattr(mem, 'peak_wset', mem.rss)
            self.entries.append(entry)
            write_json(self.path, {'elapsed_seconds': time.perf_counter()-self.started, 'steps': self.entries})
