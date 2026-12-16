"""Render the Plan10 publication figures and named CSVs from sealed aggregates only."""
from functools import lru_cache
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont

V,H='execution_validation','historical_test'
periods={V:'执行验证',H:'历史复核'}
assets={'ETF':'中证 1000 ETF','IM':'中证 1000 股指期货'}
sides={'execution':'固定执行方法，选择预测方法','prediction':'固定预测方法，选择执行方法','joint':'预测与执行联合选优'}
modes={'conservative':'两种撮合取较小节省','quality':'先检查成交质量再选优','queue':'排队撮合','cross':'穿价撮合'}


def setup(root,out):
    global R,folder,manifest
    R=root.name
    folder=out
    (folder/'figures').mkdir(parents=True,exist_ok=True)
    (folder/'report10_data').mkdir(exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_bytes())


def file(label):
    return folder/'figures'/f'report10_{label}_{R}.png'


def csv(label):
    return folder/'report10_data'/f'report10_{label}_{R}.csv'


def pct(v):
    return '—' if pd.isna(v) else f'{v:.1%}'


navy='#142E45';muted='#475F71';green='#00685D';orange='#9E4523';blue='#215D91'
@lru_cache(None)
def font(size,bold):
 return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',size,index=2 if bold else 0)
def start(w,h):
 global im,d
 im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im)
def text(x,y,s,size=28,color=navy,bold=False,align='l',w=None):
 f=font(size,bold)
 for j,t in enumerate(s.split('\n')):
  a,b,c,g=d.textbbox((0,0),t,font=f)
  if w:assert c-a<=w,(w,t,c-a)
  xx=x-{'l':0,'m':.5,'r':1}[align]*(c-a)
  assert xx>=0 and xx+c-a<=im.width,(t,xx,c-a)
  yy=y+(j-(len(s.split('\n'))-1)/2)*(size+7)
  d.text((round(xx-a),round(yy-(g+b)/2)),t,fill=color,font=f)
def rect(x,y,w,h,c,rad=0):d.rounded_rectangle((x,y,x+w-1,y+h-1),rad,fill=c)
def dot(x,y,r,c):d.ellipse((x-r,y-r,x+r,y+r),fill=c)
def save(n):im.save(file(n),optimize=True)
def mix(c1,c2,t):
 from PIL.ImageColor import getrgb
 return tuple(round(a+(b-a)*t) for a,b in zip(getrgb(c1),getrgb(c2)))

def timeline():
    start(1950,1000)
    text(36,55,'冻结模型后，两段历史分别检验',43,navy,True)
    text(1914,54,'每个品种 1,056 个交易日   /   长度按阶段示意',29,muted,False,'r')
    phases=[('预测初训','2022.07.22 – 2023.09.30',292,'训练初始预测模型'),('预测验证','2023.10.01 – 2023.12.31',60,'选参数与训练轮数'),
            ('执行训练','2024.01.01 – 2025.09.30',425,'七个季度的样本外预测'),('执行验证','2025.10.01 – 2025.12.31',60,'主检验'),('历史复核','2026.01.01 – 2026.11.30',219,'补充检验')]
    for i,(title,dates,n,purpose) in enumerate(phases):
        x=36+378*i
        col=[blue,blue,blue,green,orange][i]
        rect(x,110,362,182,mix('#ffffff',col,.079),11)
        rect(x,110,362,8,col,3)
        text(x+17,162,title,34,col,True)
        text(x+344,162,str(n)+' 日',30,col,True,'r')
        text(x+181,219,dates,26,navy,False,'m',350)
        text(x+181,263,purpose,26,muted,False,'m',350)
    text(36,364,'一次切分示例',35,navy,True)
    for x,c,t in [(1075,blue,'用这 5 块选出冠军'),(1503,green,'用另 5 块评价原冠军')]:
        rect(x,346,35,35,c,5)
        text(x+52,364,t,29,navy)
    for i,split in enumerate(periods):
        layout=manifest['index'][split]['ETF']['splits']['10']
        assert layout==manifest['index'][split]['IM']['splits']['10']
        y=447+241*i
        days=np.diff(layout['edges'])
        text(36,y,('2025 年第四季度   /   60 日' if not i else '2026 年 1 至 11 月   /   219 日'),31,navy,True)
        text(1912,y,('选优 30 日，评价 30 日' if not i else '选优 109 日，评价 110 日'),29,muted,False,'r')
        for j,((a,b),n) in enumerate(zip(layout['ranges'],days)):
            x=36+188*j
            color=blue if j%2==0 else green
            rect(x,y+44,181,135,mix('#ffffff',color,.10),9)
            rect(x,y+44,181,7,color,3)
            text(x+90,y+92,a[5:].replace('-','.')+'–'+b[5:].replace('-','.'),23,navy,True,'m',177)
            text(x+90,y+142,str(n)+' 日',27,color,True,'m')
    text(36,940,'每期穷举全部 252 种选法，含两侧互换的情形。同一天的全部订单、随机种子和撮合方式始终在同一侧。',29,muted)
    save('timeline')


def distribution(w):
    start(1950,1040)
    text(36,56,'选优冠军换到另一半交易日后排第几',42,navy,True)
    text(1915,55,'保守撮合   /   每期 252 次切分',29,muted,False,'r')
    text(36,123,'每条横线的长度表示冠军落在该名次区间的切分占比。两品种的候选数量不同。',29,muted)
    for j,sym in enumerate(assets):
        x=34+j*956
        n=len(manifest['pools'][sym]['groups'])
        mid=(n+1)//2
        text(x,211,assets[sym]+'   /   '+str(n)+' 个组合',34,navy,True)
        labels=['第 1 名','1 < 名次 ≤ 5','5 < 名次 ≤ 10','10 < 名次 ≤ 20','20 < 名次 < 中位',f'中位第 {mid} 名','落后于中位']
        for i,t in enumerate(periods):
            data=w[(sym,t)]
            a=data['rank'].to_numpy()
            pos=np.select([a==1,a<=5,a<=10,a<=20,a<mid,a==mid],[0,1,2,3,4,5],default=6)
            rates=np.bincount(pos,weights=data.weight,minlength=7)/252
            assert abs(rates.sum()-1)<1e-12
            l=x+222+i*342
            text(l+156,285,periods[t],30,blue if not i else green,True,'m')
            for k,rate in enumerate(rates):
                y=355+k*86
                col=orange if k==6 else blue if not i else green
                if not i:
                    text(x,y,labels[k],25,orange if k==6 else navy,k==6)
                rect(l,y-16,205,32,'#EFF3F5',5)
                if rate:
                    rect(l,y-16,max(3,round(205*rate)),32,col,4)
                text(l+318,y,pct(rate),28,col,k in [0,6],'r')
    text(36,965,'按评价侧平均名次分组，并列冠军平分权重。橙色一行是严格落后于中位名次的比例，即本报告的 PBO。',28,muted)
    save('rank')


def scatter(w):
    start(1950,1475)
    text(36,55,'同一冠军在选优侧与评价侧各节省多少',42,navy,True)
    text(1910,54,'两种撮合取较小节省   /   单位 bp',29,muted,False,'r')
    for x,c,label in [(37,green,'评价节省相同或更高'),(445,orange,'评价节省更低')]:
        dot(x+11,131,11,c)
        text(x+38,131,label,28)
    text(1910,131,'对角线表示两侧节省相同，每点代表一次切分选出的一个冠军。',28,muted,False,'r')
    for j,sym in enumerate(assets):
        data=pd.concat([w[sym,s] for s in periods])
        values=data[['selected','evaluated']].to_numpy()
        low,high=values.min(),values.max()
        pad=max(.001,(high-low)*.085)
        step=.005
        for v in [.0005,.001,.002,.005,.01,.02,.025,.04,.05,.1,.15,.2,.25,.5,1]:
            if (high-low+2*pad)/v<=5:
                step=v
                break
        lo=np.floor((low-pad)/step)*step
        hi=np.ceil((high+pad)/step)*step
        ticks=np.linspace(lo,hi,1+round((hi-lo)/step))
        for i,split in enumerate(periods):
            x=205+j*956
            y=285+i*620
            width=660
            height=418
            tx=lambda a: x+(a-lo)/(hi-lo)*width
            ty=lambda a: y+height-(a-lo)/(hi-lo)*height
            text(x+330,y-59,assets[sym]+'   /   '+periods[split],32,navy,True,'m')
            text(x-17,y-47,'评价侧节省',24,muted,False,'r')
            for v in ticks:
                label=f'{v:.3f}' if abs(v)>.00001 else '0'
                c='#A9B8C4' if abs(v)<1e-10 else '#E1E9EC'
                rect(tx(v),y,2,height,c)
                rect(x,ty(v),width,2,c)
                text(tx(v),y+height+31,label,25,muted,False,'m',101)
                text(x-22,ty(v)+2,label,25,muted,False,'r')
            d.line((x,y+height,x+width,y),fill='#8094A4',width=4)
            for a,b in w[sym,split][['selected','evaluated']].values:
                dot(tx(a),ty(b),6,green if b>=a else orange)
            text(x+330,y+height+81,'选优侧节省',27,navy,False,'m')
    save('scatter')

def load_results(root):
    tables=[]
    winners={}
    for sym in assets:
        for t in periods:
            where=root/'analysis'/t/sym
            a=pd.read_parquet(where/'summary.parquet').assign(symbol=sym,period=t)
            tables.append(a)
            w=pd.read_parquet(where/'winners.parquet')
            winners[sym,t]=w[(w.blocks==10)&(w.axis=='joint')&(w['mode']=='conservative')]
    table=pd.concat(tables,ignore_index=True)
    assert len(table)==1344
    return table,winners


def heat_cell(x,y,width,height,value,kind):
    if pd.isna(value):
        bg,fg,label='#F1F4F6',muted,'—'
    elif kind=='count':
        bg,fg,label='#ECF2F6',navy,str(int(value))
    else:
        if kind=='gain':
            strength=min(1,abs(value)/.25)
            color=green if value>0 else orange
            label=f'{value:+.3f}' if abs(value)>=.0005 else '≈ 0'
        else:
            bad=1-value if kind=='pass' else value
            strength=abs(2*bad-1)
            color=green if bad<.5 else orange
            label=pct(value)
        fade=.065+.92*strength
        bg,fg=mix('#ffffff',color,fade),('#FFFFFF' if fade>.62 else navy)
    rect(x,y,width-4,height-4,bg,6)
    text(x+(width-4)/2,y+(height-4)/2,label,29,fg,False,'m',width-9)


def order(sym,axis):
    options=list(dict.fromkeys(g[axis] for g in manifest['pools'][sym]['groups']))
    if axis=='prediction':
        return options
    def key(label):
        g=next(k for k in manifest['pools'][sym]['groups'] if k[axis]==label)
        s=g['specs'][0]
        return (s['method_id'],s['parameters'].get('gamma',0),s['variant'])
    return sorted(options,key=key)


def heatmap(table,axis,sym,quality):
    which=[sym] if sym else list(assets)
    mode='quality' if quality else 'conservative'
    subset=table[(table['mode']==mode)&(table.blocks==10)&(table.axis==axis)]
    lookup=subset.set_index(['symbol','period','fixed'])
    style=([('eligible','可选次数','count'),('fallback','回退率','rate'),('strict','排名退化','rate'),('passed','通过率','pass')]
           if quality else [('strict','PBO','rate'),('evaluated','节省 bp','gain'),('not_better','未胜基线','rate')])
    left=511
    width=round(696/len(style))
    height=62
    rows=sum(len(order(s,axis)) for s in which)
    header=292
    y=header
    h=header+height*rows+len(which)*68+135
    start(1950,h)
    title=(assets[sym]+'  /  ' if sym else '两品种  /  ')+sides[axis]
    text(36,57,title,41,navy,True)
    text(1911,55,'质量约束选优' if quality else '保守撮合选优',30,green,True,'r')
    text(36,125,'先在选择侧筛选全部种子和两种撮合均合格的组合，再按较小节省选优。' if quality else
         '每行独立选优。PBO 和未胜基线比例越低越好，评价侧节省越高越好。',28,muted)
    for x,c,label in [(1510,green,'较好'),(1715,orange,'较差')]:
        rect(x,110,33,30,c,5)
        text(x+45,125,label,27)
    text(36,237,'预测方法' if axis=='prediction' else '执行方法',31,navy,True)
    for i,t in enumerate(periods):
        x=left+i*706
        rect(x,177,692,53,'#E6EFF6' if i==0 else '#E0F0ED',6)
        text(x+346,204,periods[t],30,blue if i==0 else green,True,'m')
        for j,(_,label,_) in enumerate(style):
            text(x+width*(j+.5),261,label,27,navy,True,'m',width-6)
    for s in which:
        size=7 if sym else len(order(s,'execution'))
        rect(35,y,1879,55,'#F0F5F7',5)
        text(48,y+26,assets[s]+f'    /    每行从 {size} 种方法中选 1 种',28,navy,True)
        y+=68
        for i,label in enumerate(order(s,axis)):
            rect(35,y,470,height-4,['#EDF3F6','#F7F9FA'][i%2],5)
            text(47,y+height/2-2,label,26,navy,False,'l',452)
            for k,t in enumerate(periods):
                q=lookup.loc[(s,t,label)]
                for j,(key,_,fmt) in enumerate(style):
                    heat_cell(left+k*706+j*width,y,width,height,q[key],fmt)
            y+=height
    if quality:
        text(36,y+44,'可选次数为 252 次切分中至少有一个合格组合的次数。回退率以全部切分为分母。',27,muted)
        text(36,y+91,'排名退化和通过率均以可选次数为分母。横线表示从未选出合格组合，无法估计。',27,muted)
    else:
        text(36,y+44,'每列使用 252 次切分。基线为普通 TWAP，未胜基线表示该次切分的评价侧节省小于或等于零。',27,muted)
        text(36,y+91,'比例以 50% 为颜色中点，节省以 0 bp 为中点。颜色仅用于比较，不能代替质量检验。',27,muted)
    save(f'{axis}_{sym or "both"}_{mode}')


def failures(table):
    frame=table.query("axis=='joint' and blocks==10 and mode=='quality'").set_index(['symbol','period'])
    start(1950,684)
    text(36,56,'哪些条件在评价侧失守',43,navy,True)
    text(1915,56,'只统计选优侧有合格组合的切分',29,muted,False,'r')
    text(36,125,'同一冠军可能同时违反多项要求，各列不能相加。',29,muted)
    fields=['mean_is','cvar95','completion','unfilled']
    labels=['未降低平均成本','尾部成本上升','完成率下降','未成交量增加']
    for x,t in [(36,'品种'),(337,'时期'),(600,'可选次数')]:
        text(x,211,t,30,navy,True)
    for i,label in enumerate(labels):
        text(899+i*289,211,label,30,navy,True,'m')
    rect(35,249,1879,3,'#DCE6EC')
    for j,(sym,t) in enumerate((s,p) for s in assets for p in periods):
        q=frame.loc[sym,t]
        y=267+j*76
        rect(35,y,711,70,'#EFF4F7' if j%2==0 else '#F6F9FA',6)
        text(49,y+35,'ETF' if sym=='ETF' else '股指期货',30,navy,True)
        text(335,y+35,periods[t],29)
        text(657,y+35,str(int(q.eligible)),30,navy,True,'m')
        for i,k in enumerate(fields):
            heat_cell(755+i*289,y,289,74,q[k],'rate')
    text(36,629,'尾部成本使用 CVaR95。任一种子、任一撮合失守即记为失败。横线表示该期全部回退，无可评价冠军。',28,muted)
    save('failures')


def quality_by_method(table,sym):
    data=table[(table.blocks==10)&(table['mode']=='conservative')&(table.symbol==sym)]
    lookup=data.set_index(['axis','fixed','period'])
    h=56
    y=282
    start(1950,y+3*64+len(data)//2*h+112)
    text(36,54,assets[sym]+'   /   只按成本选优时，冠军在哪些条件上失格',39,navy,True)
    text(1910,54,'每期 252 次切分',27,muted,False,'r')
    text(36,121,'每格为评价侧未通过对应要求的比例。绿色表示较少，橙色表示较多。各项可同时发生。',29,muted)
    text(37,234,'固定的条件',30,navy,True)
    for j,t in enumerate(periods):
        x=511+706*j
        rect(x,168,692,53,'#E6EFF6' if j==0 else '#E0F0ED',6)
        text(x+346,195,periods[t],30,blue if j==0 else green,True,'m')
        for i,l in enumerate(('平均成本','CVaR95','完成率','未成交量')):
            text(x+174*(i+.5),251,l,27,navy,True,'m')
    for axis,title in [('joint','在所有组合中选择'),('prediction','固定预测方法，选择执行方法'),('execution','固定执行方法，选择预测方法')]:
        rect(35,y,1879,54,'#ECF2F5',5)
        text(48,y+26,title,28,navy,True)
        y+=64
        for i,l in enumerate(['all'] if axis=='joint' else order(sym,axis)):
            rect(35,y,470,h-4,['#EDF3F6','#F7F9FA'][i%2],5)
            text(47,y+h/2-2,l if axis!='joint' else '联合选优',26,navy,False,'l',452)
            for j,t in enumerate(periods):
                row=lookup.loc[axis,l,t]
                for k,field in enumerate(['mean_is','cvar95','completion','unfilled']):
                    heat_cell(511+j*706+174*k,y,174,h,row[field],'rate')
            y+=h
    text(36,y+41,'平均成本检查每个种子和两种撮合是否都节省，其他三项检查是否有任何一次比普通 TWAP 更差。',27,muted)
    save('risk_'+sym)


def named_tables(table,root):
    c=table.copy()
    c['symbol']=c.symbol.map(assets)
    c['period']=c.period.map(periods)
    c['axis']=c.axis.map(sides)
    c['fixed']=c.fixed.replace({'all':'全部组合'})
    c['mode']=c['mode'].map(modes)
    columns={'period':'时期','symbol':'品种','blocks':'块数','axis':'选优范围','fixed':'固定方法','mode':'评分方式',
             'candidates':'候选数','splits':'总切分数','eligible':'有冠军的切分数','fallback':'回退率',
             'strict':'严格排名退化率','median':'恰在中位比例','inclusive':'含中位退化率',
             'selected':'选优侧平均节省（bp）','evaluated':'评价侧平均节省（bp）','not_better':'未战胜普通 TWAP 比例',
             'passed':'评价侧质量通过率','mean_is':'均值未过比例','cvar95':'CVaR95 未过比例',
             'completion':'完成率未过比例','unfilled':'未成交量未过比例'}
    c[list(columns)].rename(columns=columns).to_csv(csv('summary'),index=False,encoding='utf-8-sig')
    output=[]
    for file_path in sorted((root/'analysis').glob('*/*/winners.parquet')):
        s,t=file_path.parent.name,file_path.parent.parent.name
        f=pd.read_parquet(file_path,filters=[('axis','=','joint'),('blocks','=',10)])
        assert f.groupby('mode').split_id.nunique().tolist()==[252]*4
        groups=manifest['pools'][s]['groups']
        for row in f.itertuples(index=False):
            fallback=row.winner<0
            g=groups[row.winner] if not fallback else {'prediction':'不适用','execution':'回退普通 TWAP'}
            checks=['']*4 if fallback else ['未通过' if int(row.fail)&(1<<i) else '通过' for i in range(4)]
            mask=manifest['index'][t][s]['splits']['10']['select'][row.split_id]
            output.append([assets[s],periods[t],modes[row.mode],row.split_id+1,'、'.join(str(i+1) for i in mask),
                g['prediction'],g['execution'],row.weight,row.selected,row.evaluated,row.rank,row.omega,row.logit,*checks])
    pd.DataFrame(output,columns=['品种','时期','评分方式','切分序号','选优块序','预测方法','执行方法','切分内权重',
        '选优侧节省（bp）','评价侧节省（bp）','评价名次','相对排名','对数几率','成本','CVaR95','完成率','未成交量']
        ).to_csv(csv('joint'),index=False,encoding='utf-8-sig')


def render(root,out):
    from development.execution.tests.check_plan10 import verify_all
    verify_all(root)
    setup(root,out)
    table,w=load_results(root)
    timeline()
    distribution(w)
    scatter(w)
    failures(table)
    for quality in (False,True):
        heatmap(table,'prediction',None,quality)
        for s in assets:
            heatmap(table,'execution',s,quality)
    for sym in assets:
        quality_by_method(table,sym)
    named_tables(table,root)


if __name__=='__main__':
    render(Path('development/execution/runs')/sys.argv[1],Path('development/report'))
