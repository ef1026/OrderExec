"""Plan11 figures, using the type and colour palette of the earlier reports."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from development.execution.experiments.plan10 import report as G
from development.execution.experiments.plan10.report import (
    start,text,rect,dot,save,mix,navy,muted,green,orange,blue,periods,V,H,heat_cell,pct)

assets={'AU':'黄金期货（AU）','AG':'白银期货（AG）'}
short={'AU':'黄金','AG':'白银'}
pred=['岭回归','Transformer','GRU 循环网络','多层感知机','LightGBM 方向与幅度','分期限选模','三模型等权集成']
cols=['岭回归','Transformer','GRU\n循环网络','多层\n感知机','LightGBM\n方向与幅度','分期限\n选模','三模型\n等权集成']
stages=[('预测初训','2020.05.12 – 2021.03.31',218,'拟合第一折预测模型'),
        ('预测验证','2021.04.01 – 2021.06.30',60,'选参数和训练轮数'),
        ('执行训练','2021.07.01 – 2023.03.31',426,'七季度样本外预测'),
        ('执行验证','2023.04.01 – 2023.06.30',59,'比较训练窗口，锁定名单'),
        ('历史复核','2023.07.01 – 2024.04.30',202,'复核锁定的策略')]


def setup(out,tag):
    G.assets=assets
    G.folder=Path(out)
    (G.folder/'figures').mkdir(exist_ok=True,parents=True)
    G.file=lambda label:G.folder/'figures'/f'report11_{label}_{tag}.png'


def timeline(layouts=None):
    start(1950,1000 if layouts else 665)
    text(36,55,'冻结模型后，两段历史分别检验' if layouts else '从训练预测模型到历史复核',43,navy,True)
    text(1914,54,'每个品种 965 个交易日   /   长度按阶段示意',29,muted,False,'r')
    for i,(title,dates,n,purpose) in enumerate(stages):
        x=36+378*i
        col=[blue,blue,green,green,orange][i]
        rect(x,110,362,201,mix('#ffffff',col,.079),11)
        rect(x,110,362,8,col,3)
        text(x+17,162,title,34,col,True)
        text(x+344,162,str(n)+' 日',30,col,True,'r')
        text(x+181,222,dates,26,navy,False,'m',350)
        text(x+181,273,purpose,26,muted,False,'m',350)
    if not layouts:
        text(36,387,'执行训练的 426 日如何组成',34,green,True)
        text(1914,387,'每季用前一季验证，用更早的历史拟合预测模型',29,muted,False,'r')
        counts=[64,61,58,59,65,60,59]
        for i,n in enumerate(counts):
            x=36+269*i
            rect(x,436,261,112,mix('#ffffff',green,.10+.06*(i%2)),9)
            text(x+130,470,f'{2021+(i+2)//4} 年第 {(i+2)%4+1} 季度',29,green,True,'m')
            text(x+130,518,f'{n} 日',28,navy,False,'m')
        text(36,606,'评价期预测模型在 2023 年第一季度结束后冻结。验证期选定执行配置，历史复核期不重训、不改选。',29,muted)
        return save('timeline')
    text(36,368,'一次切分示例',35,navy,True)
    for x,c,t in [(1075,blue,'用这 5 块选出冠军'),(1503,green,'用另 5 块评价原冠军')]:
        rect(x,349,35,35,c,5)
        text(x+52,368,t,29,navy)
    for i,split in enumerate(periods):
        layout=layouts[split]['10']
        y=447+241*i
        days=np.diff(layout['edges'])
        text(36,y,('2023 年第二季度   /   59 日' if not i else '2023 年 7 月至 2024 年 4 月   /   202 日'),31,navy,True)
        text(1912,y,f'选优 {sum(days[::2])} 日，评价 {sum(days[1::2])} 日',29,muted,False,'r')
        for j,((a,b),n) in enumerate(zip(layout['ranges'],days)):
            x=36+188*j
            color=blue if j%2==0 else green
            rect(x,y+44,181,135,mix('#ffffff',color,.10),9)
            rect(x,y+44,181,7,color,3)
            text(x+90,y+92,a[5:].replace('-','.')+'–'+b[5:].replace('-','.'),23,navy,True,'m',177)
            text(x+90,y+142,str(n)+' 日',27,color,True,'m')
    text(36,940,'每期穷举 252 种选法，含两侧互换的情形。同一天的全部订单、随机种子和撮合方式始终在同一侧。',29,muted)
    save('pbo_timeline')


def accuracy(data,split):
    start(1950,1270)
    text(36,55,periods[split]+'   /   未来中间价变化的预测误差',42,navy,True)
    text(1914,54,'均方根误差，单位为最小变动价位    /    越低越好',29,muted,False,'r')
    for j,sym in enumerate(assets):
        frame=data[sym,split].pivot(index='prediction',columns='horizon',values='rmse').loc[pred]
        assert frame.shape==(7,6) and np.isfinite(frame.to_numpy()).all()
        y=145+j*545
        text(40,y,assets[sym],35,navy,True)
        rect(36,y+37,1878,3,'#DBE7EB')
        for i,h in enumerate(frame):
            text(616+236*i,y,str(h)+' 秒',32,navy,True,'m')
        for i,label in enumerate(pred):
            top=y+44+60*i
            rect(36,top,1878,57,'#F1F5F7' if i%2==0 else '#FFFFFF')
            text(50,top+29,label,30,navy,False,'l',430)
            for k,h in enumerate(frame):
                z=frame.loc[label,h]
                best=abs(z-frame[h].min())<=1e-14
                x=616+236*k
                if best:rect(x-114,top,229,57,'#C4E9E2',7)
                if z>=100:rect(x-114,top,229,57,'#FCE1D4',7)
                text(x,top+29,f'{z:,.1f}' if z>=100 else f'{z:.5f}',32,orange if z>=100 else green if best else navy,bool(best),'m',227)
    text(36,1218,'同一品种和期限内，绿色标出最低误差。黄金 4 秒列的橙色为异常实测值，保留一位小数，未截尾。',28,muted)
    save('accuracy_'+split)


def matrix(df,sym,split,field='saving_bps'):
    base=df[(df.method_id=='E0')&(df['fill']=='queue')].iloc[0]
    part=df[(df.signal_mode=='normal')&(df.prediction.isin(pred))&(df['fill']=='queue')&
            df.window.isin(['fixed','D6'])].copy()
    assert len(part)==133
    part['gamma']=part.variant.map({'g8_b1':8,'g16_b1':16}).fillna(0)
    order=part.sort_values(['method_id','gamma','variant']).execution.unique()
    assert len(order)==19
    meta={'saving_bps':('相对普通 TWAP 的成本节省','bp',1),
          'cvar95_bps':('尾部平均成本 CVaR95','bp',-1),'p95_bps':('高成本门槛 P95','bp',-1),
          'completion_rate':('订单完成率','%',1),'unfilled':('累计未成交量','手',-1)}
    title,unit,side=meta[field]
    scale=100 if unit=='%' else 1
    ref=base[field]*scale
    effect=part.pivot(index='execution',columns='prediction',values=field).loc[order,pred]*scale
    flags=part.pivot(index='execution',columns='prediction',values='stable' if split==H else 'passed_all').loc[order,pred]
    assert flags.notna().all().all() and np.isfinite(effect.to_numpy()).all()
    high=max(abs(effect.to_numpy()-ref).max(),1e-14)
    gain=field=='saving_bps'
    start(1950,1488)
    text(36,56,assets[sym]+'   /   '+periods[split]+'期'+title,40,navy,True,'l',1195)
    value=f'{ref:.3f}' if unit!='手' else f'{ref:.0f}'
    text(1914,55,('单位 bp' if gain else '普通 TWAP   '+value+' '+unit)+'    /    越'+('高' if side>0 else '低')+'越好',29,muted,False,'r')
    text(36,126,'排队撮合   /   固定规则与训练 426 日的策略',29,muted)
    for x,c,t in [(1030,green,'改善'),(1194,orange,'恶化')]:
        rect(x,110,32,32,c,5)
        text(x+46,126,t,27,navy)
    dot(1375,126,10,navy)
    text(1399,126,('两期' if split==H else '验证期')+'、全部种子及两种撮合均合格',27,navy,False,'l',520)
    text(36,218,'执行方法   /   预测方法',31,navy,True)
    for k,h in enumerate(cols):
        text(579+k*205,219,h,29,navy,True,'m',200)
    rect(36,274,1878,3,'#DBE7EB')
    for i,label in enumerate(order):
        y=284+i*60
        rect(36,y,433,56,'#EDF3F6' if label.startswith('PPO') else '#F5F3EC',6)
        text(47,y+28,label,25,navy,False,'l',420)
        for j,c in enumerate(pred):
            z=effect.loc[label,c]
            imp=(z-ref)*side
            alpha=.045+.88*(abs(imp)/high)**.72
            bg=mix('#FFFFFF',green if imp>=0 else orange,alpha)
            ink='#FFFFFF' if alpha>.64 else navy
            x=475+205*j
            rect(x,y,201,56,bg,6)
            fmt=(f'{z:+.3f}' if abs(z)>=.0005 else '≈ 0') if gain else (f'{z:.2f}' if unit=='手' else f'{z:.3f}')
            text(x+99,y+28,fmt,30,ink,False,'m',169)
            if flags.loc[label,c]:dot(x+185,y+13,6,ink)
    text(36,1452,('自适应 TWAP 括号内为固定参数。多次训练时取平均值，绝对值小于 0.0005 bp 时显示为近零。' if gain else
         '格内为各随机种子的指标均值。颜色表示相对普通 TWAP 的变化，按本图范围着色，跨图请比较数值。'),26,muted)
    save(f'{field}_{sym}_{split}')


def distribution(w):
    start(1950,1040)
    text(36,56,'选优冠军换到另一半交易日后排第几',42,navy,True)
    text(1915,55,'保守撮合   /   每期 252 次切分',29,muted,False,'r')
    text(36,123,'每条横线的长度表示冠军落在该名次区间的切分占比。两品种各有 133 个候选组合。',29,muted)
    for j,sym in enumerate(assets):
        x=34+j*956
        n=133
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
        text(49,y+35,assets[sym],30,navy,True)
        text(335,y+35,periods[t],29)
        text(657,y+35,str(int(q.eligible)),30,navy,True,'m')
        for i,k in enumerate(fields):
            heat_cell(755+i*289,y,289,74,q[k],'rate')
    text(36,629,'尾部成本使用 CVaR95。任一种子、任一撮合失守即记为失败。横线表示该期全部回退，无可评价冠军。',28,muted)
    save('failures')


