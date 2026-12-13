"""Remove only newly-created redundant official working data, not prior artifacts."""
import json,shutil
from _validation_bootstrap import ROOT

if __name__=='__main__':
    base=(ROOT/'data/final_official').resolve()
    if not (base/'features/complete.json').exists() or not (base/'natives/complete.json').exists():
        raise RuntimeError('Wait until official feature/native stages complete')
    removed=[]
    for relative in ['features/events','natives/reference']:
        target=(base/relative).resolve()
        if not target.is_relative_to(base) or target==base:raise RuntimeError('Unsafe scratch path')
        if target.exists():
            size=sum(p.stat().st_size for p in target.rglob('*') if p.is_file());shutil.rmtree(target)
            removed.append({'path':str(target),'bytes':size})
    (ROOT/'reports/final/scratch_cleanup.json').write_text(json.dumps({'removed_new_official_scratch':removed,'preexisting_artifacts_removed':False},indent=2),encoding='utf-8')
    print(removed)
