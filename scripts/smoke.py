import json, time, urllib.request, sys
from pathlib import Path
BASE=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8000'
for _ in range(60):
    try:
        with urllib.request.urlopen(BASE+'/health', timeout=5) as r:
            health=json.load(r)
        assert health['status']=='healthy';break
    except Exception:time.sleep(2)
else:raise SystemExit('API health check failed')
print('HEALTH:',health)
for name in ['legitimate','fraud']:
    body=Path(f'artifacts/example_{name}.json').read_bytes()
    req=urllib.request.Request(BASE+'/predict',data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=15) as response:
        result=json.load(response)
    assert result['prediction']==int(result['fraud_score']>=result['threshold'])
    assert result['prediction']==int(name=='fraud')
    print(name.upper(),result)
with urllib.request.urlopen(BASE+'/metrics') as response:
    print('METRICS:',json.load(response))
