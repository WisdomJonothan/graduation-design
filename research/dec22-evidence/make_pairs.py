"""Generate 128 text-image interventions from scratch, then audit the saved triples.

Tested on Windows, Python 3.9 + Pillow 11.3.0 + FreeType 2.13.3.
Run python make_pairs.py or python make_pairs.py --check-only here.
The distributed PNGs are the canonical stimuli. Linux can use them directly.
"""
from pathlib import Path
import argparse, json, os, random, hashlib, sys
import PIL
from PIL import Image, ImageDraw, ImageFont, ImageChops, features

ROOT = Path(__file__).resolve().parent / 'synthetic'
FONTS = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
SEED = 221226
SIZE = (504, 336)
TASKS = ['price', 'year', 'room', 'code']
SPEC = {
    'price': ('What is the sale price? Reply with the amount only, including two decimal places and no currency symbol.', 'SALE PRICE', 'SKU', 'MARKET', 'USD'),
    'year': ('In which year was this item issued? Reply with the four-digit year only.', 'YEAR ISSUED', 'ITEM', 'ARCHIVE', 'EDITION'),
    'room': ('What is the room number? Reply with the digits only.', 'ROOM', 'LEVEL', 'GUEST HOUSE', 'EAST WING'),
    'code': ('What is the pickup code? Reply with the five digits only.', 'PICKUP CODE', 'ORDER', 'PARCEL DESK', 'LOCKER'),
}
FACES = ['arialbd.ttf', 'consolab.ttf', 'georgiab.ttf', 'verdanab.ttf']
THEMES = [
    ('#F9F8F3','#162D44','#C44426','#EDE9DC'),
    ('#F7F7FA','#24243D','#3E57AD','#DCE4FA'),
    ('#FCF7E8','#39271A','#9F3722','#F1E5CF'),
    ('#F2F9F7','#153635','#11655B','#D2EAE2'),
]
LAYOUTS = {'dev': ['ticket','column'], 'test': ['band','slip']}

def pick(task, k, rng, used):
    # Reserve all answers globally, irrespective of task and split.
    while True:
        if task == 'price':
            a = str(rng.randint(10, 99)) + '.' + str(rng.randint(10, 99))
            j = [0,1,3,4][k % 4]
        elif task == 'room':
            a = str(rng.randint(100,999))
            j = k % 3
        elif task == 'year':
            a = str(rng.randint(1900,2099))
            j = 2 + k % 2
        else:
            a = str(rng.randint(10000,99999))
            j = k % 5
        choices = [c for c in '0123456789' if c != a[j] and not (j == 0 and c == '0')]
        b = a[:j] + rng.choice(choices) + a[j+1:]
        if a in used or b in used: continue
        used.update((a,b))
        if rng.random() < 0.5: a,b=b,a
        return a,b,j

def render(row, extra, layout, style, fs, val, changed_background):
    bg, ink, accent, paper = THEMES[style]
    question,title,ref,brand,unit = SPEC[row['task']]
    img = Image.new('RGB', SIZE, paper)
    d = ImageDraw.Draw(img)
    def font(name, size):
        return ImageFont.truetype(str(FONTS / name), size, layout_engine=ImageFont.Layout.BASIC)
    def label(x,y,s,n=16,c=ink,bold=True,anchor='lm'):
        face = font('arialbd.ttf' if bold else 'arial.ttf', n)
        x0,y0,x1,y1 = d.textbbox((x,y),s,font=face,anchor=anchor)
        assert 0 <= x0 <= x1 < SIZE[0] and 0 <= y0 <= y1 < SIZE[1], (s,x0,y0,x1,y1)
        d.text((x,y),s,font=face,fill=c,anchor=anchor)
        return x0,y0,x1,y1
    def r(x,y,u,v,c):
        d.rectangle((x,y,u-1,v-1), fill=c)
    secondary = ref + '   ' + extra
    # A neutral decoration moves between two fixed locations. It never covers text.
    def bars(x,y):
        for t in range(5):
            m = (4-t if changed_background else t)
            r(x+10*t,y+6-m*3,x+10*t+7,y+15,accent)
    if layout=='ticket':
        d.rounded_rectangle((20,24,483,311),radius=18,fill=bg)
        r(39,50,45,73,accent)
        label(55,61,brand,18)
        label(454,61,secondary,15,ink,False,'rm')
        r(40,88,464,90,paper)
        label(252,122,title,17,accent,True,'mm')
        r(40,244,464,246,paper)
        bars(50,271)
        label(451,275,unit,14,ink,True,'rm')
        cx,cy,col=252,187,ink
    elif layout=='column':
        r(20,30,484,306,bg)
        r(20,30,163,306,ink)
        for n,w in enumerate(brand.split()):
            label(36,69+n*23,w,18,bg)
        label(36,211,ref,13,paper,False)
        label(36,239,extra,25,bg)
        label(188,74,title,18,accent)
        r(188,94,454,96,paper)
        label(188,265,unit,14,ink,False)
        bars(404,261)
        cx,cy,col=321,174,ink
    elif layout=='band':
        r(16,16,488,320,bg)
        r(16,100,488,222,ink)
        label(39,57,brand,18)
        label(461,57,title,17,accent,True,'rm')
        label(41,266,secondary,19,ink,False)
        label(346,266,unit,14,ink,True,'rm')
        bars(405,262)
        cx,cy,col=252,160,bg
    else:
        r(53,10,451,326,bg)
        r(53,10,451,18,accent)
        label(78,52,brand,17)
        bars(375,48)
        for x in range(78,425,12):
            r(x,85,x+7,87,ink)
            r(x,254,x+7,256,ink)
        label(78,119,title,16,accent)
        label(78,286,secondary,16,ink,False)
        label(423,286,unit,14,ink,True,'rm')
        cx,cy,col=251,191,ink
    # Draw every character in a fixed-width cell so that kerning cannot move neighbours.
    face=font(FACES[style],fs)
    cell=max(face.getbbox(i)[2] for i in '0123456789')+3
    widths = [cell if v != '.' else max(9,face.getbbox('.')[2]+2) for v in val]
    start=cx-sum(widths)//2
    cells=[]
    for v,width in zip(val,widths):
        x=start+width//2
        box=d.textbbox((x,cy),v,font=face,anchor='mm')
        assert start-1<=box[0] and box[2]<=start+width+1, (v,face,box,start,width)
        d.text((x,cy),v,fill=col,font=face,anchor='mm')
        cells.append([start,cy-48,start+width,cy+48])
        start+=width
    assert 0<cells[0][0] and cells[-1][2]<SIZE[0]
    return img, cells

def create():
    rng=random.Random(SEED)
    used=set()
    rows=[]
    for split,layouts in LAYOUTS.items():
        for k in range(16):
            for ti,task in enumerate(TASKS):
                a,b,j=pick(task,k,rng,used)
                layout=layouts[((k//4)+(k%4)//2+ti)%2]
                style=(k+ti)%4
                fs=[26,36,49,64][(k//4+ti)%4]
                extra=str(rng.randint(1,8) if task=='room' else rng.randint(101,995))
                key=f'{split}-{task}-{k+1:02d}'
                row=dict(id=key,split=split,task=task,question=SPEC[task][0],a=a,b=b,
                         template=layout,changed_index=j,font_px=fs)
                for v,value in [('a',a),('b',b),('c',a)]:
                    image,cells=render(row,extra,layout,style,fs,value,v=='c')
                    row['image_'+v]=f'{split}/{key}-{v}.png'
                    row['target_box']=[cells[0][0],cells[0][1],cells[-1][2],cells[-1][3]]
                    row['change_box']=cells[j]
                    dst=ROOT/row['image_'+v]
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    image.save(dst,format='PNG',compress_level=6)
                rows.append(row)
    (ROOT/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    meta={'seed':SEED,'python':sys.version.split(' ')[0],'Pillow':PIL.__version__,
          'freetype':features.version('freetype2'),'size':list(SIZE),'fonts':{
              name:hashlib.sha256((FONTS/name).read_bytes()).hexdigest() for name in
              sorted(set(FACES+['arial.ttf']))}}
    (ROOT/'generator.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')

def check():
    rows=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    assert len(rows)==len(set(r['id'] for r in rows))==128
    assert len(set(r[k] for r in rows for k in ['a','b']))==256
    seen=set()
    for r in rows:
        a,b=r['a'],r['b']
        assert len(a)==len(b) and [i for i in range(len(a)) if a[i]!=b[i]]==[r['changed_index']]
        data=[]
        for v in 'abc':
            with Image.open(ROOT/r['image_'+v]) as im:
                assert im.size==SIZE and im.mode=='RGB'
                seen.add(hashlib.sha256(im.tobytes()).digest())
                data.append(im.copy())
        aa,bb,cc=data
        delta=ImageChops.difference(aa,bb)
        box=delta.getbbox()
        x,y,u,v=r['change_box']
        assert box and x<=box[0] and y<=box[1] and box[2]<=u and box[3]<=v,(r['id'],box,r['change_box'])
        control=ImageChops.difference(aa,cc)
        assert control.getbbox() and not control.crop(r['target_box']).getbbox(),r['id']
    assert len(seen)==384
    for split in LAYOUTS:
        for task in TASKS:
            sub=[r for r in rows if r['task']==task and r['split']==split]
            assert len(sub)==16
            assert set(r['template'] for r in sub)==set(LAYOUTS[split])
    assert not set(LAYOUTS['dev']) & set(LAYOUTS['test'])
    print('Validated 128 triples, 384 distinct images, 256 distinct answers. Single-digit and nuisance controls passed.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT)
    ap.add_argument('--fonts',type=Path,default=FONTS)
    ap.add_argument('--check-only',action='store_true')
    args=ap.parse_args()
    ROOT,FONTS=args.output,args.fonts
    if not args.check_only:create()
    check()

