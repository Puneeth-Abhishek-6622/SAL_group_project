import json,csv,numpy as np
W='/mnt/storage/puneeth/sal_project_experiments/'
R=W+'reference/layerwise-analysis/logs/librispeech_hubert_large'
for e,f in [('intra','cca-wrt-layer0'),('mel','cca_mel'),('phone','cca_phone'),('word','cca_word')]:
    off={}
    for s in (1,2,3):
        for k,v in json.load(open(f'{R}/{f}_dev-clean_sample{s}.json')).items():
            off.setdefault(k,[]).append(v)
    ours={r['stage']:float(r['mean_pwcca']) for r in csv.DictReader(open(f'{W}layerwise_cca/results/{e}/hubert_large.csv'))}
    m=lambda k: 'cnn_'+k[1:] if k[0]=='C' else 'layer_'+(k[1:] if k[0]=='T' else k)
    ks=[k for k in off if m(k) in ours]
    d=np.array([ours[m(k)]-np.mean(off[k]) for k in ks])
    po=max(ks,key=lambda k:np.mean(off[k])); pu=max(ks,key=lambda k:ours[m(k)])
    mo=min(ks,key=lambda k:np.mean(off[k])); mu=min(ks,key=lambda k:ours[m(k)])
    print(f'{e:5s} n={len(ks)} mean diff {d.mean():+.3f} max|d| {abs(d).max():.3f}  peak official {po} ours {pu}  min official {mo} ours {mu}')
