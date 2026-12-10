"""Fail the release if held-out quality is below course demo gates."""
import argparse,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('candidate',type=Path);p.add_argument('--baseline',type=Path)
    a=p.parse_args();c=json.loads(a.candidate.read_text());m=c['test']
    minimum={'precision':.70,'recall':.75,'f1':.72,'roc_auc':.90,'average_precision':.65}
    failed=[f'{k}={m[k]:.3f} < {v}' for k,v in minimum.items() if m[k]<v]
    if a.baseline:
        b=json.loads(a.baseline.read_text())
        if c['dataset_sha256']==b['dataset_sha256'] and c['seed']==b['seed']:
            for k in ['recall','f1','average_precision']:
                if m[k]<b['test'][k]-.03: failed.append(f'{k} regressed by more than 0.03')
    if failed: raise SystemExit('Quality gate FAILED: '+ '; '.join(failed))
    print('Quality gate PASSED',m)
if __name__=='__main__':main()
