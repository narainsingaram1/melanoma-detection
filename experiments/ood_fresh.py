"""
Tests the website model's non-skin check on picture types that were not looked at when the check was designed.

  python3 -m experiments.ood_fresh   ->  results/cloud_distil/ood_fresh.json
"""
import json,numpy as np,onnxruntime as ort
from PIL import Image,ImageDraw,ImageFilter
from src.multi_site import crop_dark_border
so=ort.SessionOptions();so.intra_op_num_threads=2
S=ort.InferenceSession('web_next/model/lesion.onnx',so)
def run(im):
    a=np.asarray(crop_dark_border(im.convert('RGB')).resize((384,384),Image.BILINEAR)).astype('f4')/255
    x=((a-np.array([.485,.456,.406],'f4'))/np.array([.229,.224,.225],'f4')).transpose(2,0,1)[None].astype('f4')
    return S.run(None,{'image':x})[1][0]
r=np.random.default_rng(99);A=Image.fromarray;sets={k:[] for k in('gauss_noise_dim','coarse_noise','stripes','text_page','shapes','skin_tone_plain','skin_tone_soft_noise')}
for _ in range(40):
    sets['gauss_noise_dim'].append(A(np.clip(r.normal(r.integers(60,200),r.integers(8,50),(450,600,3)),0,255).astype('u1')))
    sets['coarse_noise'].append(A(r.integers(0,256,(15,20,3),dtype='u1')).resize((600,450),Image.BICUBIC))
    w=r.integers(4,60);st=((np.arange(600)//w)%2)[None,:,None]*r.integers(50,256,3);sets['stripes'].append(A(np.broadcast_to(st,(450,600,3)).astype('u1')))
    im=Image.new('RGB',(600,450),'white');d=ImageDraw.Draw(im)
    for y in range(20,430,16): d.text((20,y),''.join(r.choice(list('abcdefghij klmnop'),85)),fill='black')
    sets['text_page'].append(im)
    im=Image.new('RGB',(600,450),tuple(map(int,r.integers(0,256,3))));d=ImageDraw.Draw(im)
    for _ in range(12):
        x,y,k=r.integers(0,500),r.integers(0,400),r.integers(20,150);d.rectangle((x,y,x+k,y+k),fill=tuple(map(int,r.integers(0,256,3))))
    sets['shapes'].append(im)
    c=np.array([225,175,150])+r.integers(-25,25,3);sets['skin_tone_plain'].append(Image.new('RGB',(600,450),tuple(map(int,c))))
    sets['skin_tone_soft_noise'].append(A(np.clip(c+r.normal(0,12,(450,600,1)),0,255).astype('u1')).filter(ImageFilter.GaussianBlur(2)))
res={}
for k,v in sets.items():
    o=np.array([run(i) for i in v]);res[k]={'n':len(o),'rejected':float((o>1).mean())};print(f'{k:22s} n={len(o)} rejected {(o>1).mean():.0%} median {np.median(o):.2f}')
json.dump(res,open('results/cloud_distil/ood_fresh.json','w'),indent=1)
