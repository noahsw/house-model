"""Flatten Bambu Studio system profiles (inherits + include) for CLI slicing: python3 resolve_profiles.py OUTDIR"""
import json, os, sys, glob
R='/Applications/BambuStudio.app/Contents/Resources/profiles/BBL'
idx={}
for sub in ('machine','process','filament'):
    for f in glob.glob(f'{R}/{sub}/**/*.json', recursive=True):
        try: d=json.load(open(f))
        except Exception: continue
        if 'name' in d: idx[(sub,d['name'])]=f
def resolve(sub,name):
    d=json.load(open(idx[(sub,name)]))
    if 'inherits' in d and d['inherits']:
        base=resolve(sub,d['inherits']); base.update(d); d=base
    for inc in d.pop('include', None) or []:      # e.g. the A2L start/end G-code templates
        t=resolve(sub,inc); d.update({k:v for k,v in t.items() if k not in ('name','instantiation','type','from','setting_id')})
    return d
out=sys.argv[1]
for sub,name in [('machine','Bambu Lab A2L 0.4 nozzle'),('process','0.12mm High Quality @BBL A2L'),('filament','Bambu PLA Basic @BBL A2L 0.4 nozzle')]:
    d=resolve(sub,name); d.pop('inherits',None); d['from']='system'
    json.dump(d,open(f'{out}/{sub}.json','w'),indent=1); print(sub, len(d), d.get('layer_height'))
