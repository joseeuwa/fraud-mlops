"""Retrieve a public Kaggle dataset or configured replacement; no secrets in source."""
import os, shutil
from pathlib import Path
import kagglehub
slug=os.getenv('DATASET_SLUG','mlg-ulb/creditcardfraud')
path=Path(kagglehub.dataset_download(slug))
matches=list(path.rglob('creditcard.csv'))
if len(matches)!=1: raise RuntimeError('Dataset must contain exactly one creditcard.csv')
Path('data').mkdir(exist_ok=True)
shutil.copyfile(matches[0],'data/creditcard.csv')
print('Dataset downloaded:',slug)
