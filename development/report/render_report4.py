"""Concise plan4 report with full parameter surfaces and frozen-choice comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from development.execution.experiment import sha,dump
from development.execution.sweep_run import read,guard,check_lock,GRID
COLORS=['#3974b5','#df8533']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})


def one(frame,**keys):
    mask=np.ones(len(frame),bool)
    for k,v in keys.items():mask &= frame[k].eq(v).to_numpy()
    p=frame[mask];assert len(p)==1,(keys,len(p));return p.iloc[0]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);args=parser.parse_args()
    run=args.run_id;out=ROOT/'development/execution/runs'/run;m=guard(out);check_lock(out,m)
    audit=read(out/'independent_audit.json');assert audit['all_checks_passed']
    folder=ROOT/'development/report';figdir=folder/'figures';figdir.mkdir(exist_ok=True)
    summary=pd.read_csv(out/'analysis/summary.csv');grid=pd.read_csv(out/'analysis/grid.csv')
    summary=summary[summary['fill']=='queue'];grid=grid[grid['fill']=='queue']
    selection=read(out/'selection.json');candidates={c['unit']:c for c in selection['candidates']}
    comparisons=pd.read_csv(out/'analysis/comparisons.csv')
    figures=[];pointrows=[];chosenrows=[]
    equivalent=[]
    for keys,p in summary[summary.kind!='twap'].groupby(['split','unit','seed','behavior_sequence_sha256'],dropna=False):
        if len(p)<2:continue
        split,u,seed,digest=keys
        equivalent.append(dict(split=split,unit=u,seed=seed,behavior_sequence_sha256=digest,
            grid_points=len(p),parameters=json.dumps(sorted(zip(p.gamma,p.xi_scale))),
            strategies=json.dumps(sorted(p.strategy))))
    pd.DataFrame(equivalent,columns=['split','unit','seed','behavior_sequence_sha256','grid_points','parameters','strategies']).to_csv(out/'analysis/behavior_equivalence.csv',index=False)
    signals=[('E3','ridge'),('E5','ridge'),('E3','mlp'),('E5','mlp'),(None,'oracle')]
    def unit(sym,scheme,g,method):return f'{sym}_{scheme}_{g}_{method}'
    def old(sym,scheme):return 4.,2. if (sym,scheme)==('ETF','A') else 1.
    def value(u,split='evaluation',new=True):
        c=candidates[u];pair=c['selected'] if new else dict(zip(('gamma','xi_scale'),old(c['symbol'],c['scheme'])))
        if pair is None:return None
        return one(grid,unit=u,split=split,gamma=pair['gamma'],xi_scale=pair['xi_scale'])
    def save(fig,name,title):
        fig.suptitle(title,fontsize=13);fig.tight_layout(rect=(0,0,1,.94))
        filename=f'report4_{name}_{run}.png';fig.savefig(figdir/filename,dpi=155);plt.close(fig)
        figures.append(filename);return 'figures/'+filename
    def annot(ax,x,y,err=0,digits=3):
        ax.annotate(f'{y:+.{digits}f}',(x,y+err if y>=0 else y-err),xytext=(0,4 if y>=0 else -12),
                    textcoords='offset points',ha='center',fontsize=7)
    for u,c in candidates.items():
        for split in ('validation','evaluation'):
            r=value(u,split);o=value(u,split,False)
            base=dict(unit=u,symbol=c['symbol'],scheme=c['scheme'],group=c['group'],method=c['method'],split=split,
                selected=r is not None,selection_mode=c['selection_mode'],eligible=c['eligible'],robust=c['robust'])
            if r is not None:
                for k in ('gamma','xi_scale','saving_bps','cvar_saving_bps','completion_delta_pp','unfilled_reduction',
                          'passes','passed_seeds','seeds','sweep_share','target_changed','optimized','upper_clipped','lower_clipped'):
                    base[k]=r[k]
                base['tuning_gain_bps']=r.saving_bps-o.saving_bps
            base['old_saving_bps']=o.saving_bps;chosenrows.append(base)
    pd.DataFrame(chosenrows).to_csv(out/'analysis/selected_summary.csv',index=False)

    heatmaps={};seedmaps=[]
    fields=[('saving_bps','Mean IS saving (bp)'),('cvar_saving_bps','CVaR95 saving (bp)'),
            ('completion_delta_pp','Completion change (pp)'),('unfilled_reduction','Unfilled reduction')]
    def heatmap(data,g,method,split,field,label,seed=None):
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        for j,sym in enumerate(('IM','ETF')):
            pool=data[(data.symbol==sym)&(data['method']==method)]
            if g:pool=pool[pool['group']==g]
            if seed is not None:pool=pool[pool.seed==seed]
            scale=10000 if sym=='ETF' and field=='unfilled_reduction' else 1
            limit=max(float(abs(pool[field]/scale).max()),1e-6)
            norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
            for i,scheme in enumerate(('A','B')):
                ax=axes[i,j];p=pool[(pool.scheme==scheme)&(pool.split==split)]
                matrix=p.pivot(index='gamma',columns='xi_scale',values=field).reindex(index=GRID,columns=GRID)/scale
                assert matrix.shape==(7,7) and not matrix.isna().any().any()
                im=ax.imshow(matrix.to_numpy(),cmap='RdBu',norm=norm,origin='lower',aspect='auto')
                for a in range(7):
                    for b in range(7):
                        r=one(p,gamma=GRID[a],xi_scale=GRID[b]);v=matrix.iloc[a,b]
                        text=f'{v:+.4f}' if field!='unfilled_reduction' else f'{v:+.1f}'
                        if not r.passes:text+=' ×'
                        color='white' if abs(v)>.55*limit else '#111'
                        ax.text(b,a,text,ha='center',va='center',fontsize=6.2,color=color)
                og,ob=old(sym,scheme)
                ax.add_patch(Rectangle((GRID.index(ob)-.47,GRID.index(og)-.47),.94,.94,fill=False,edgecolor='#f2b701',linewidth=2,linestyle='--'))
                c=candidates[unit(sym,scheme,g,method)]
                if c['selected']:
                    a,b=c['selected']['grid_i'],c['selected']['grid_j']
                    ax.add_patch(Rectangle((b-.5,a-.5),1,1,fill=False,edgecolor='#00b87a',linewidth=2.4))
                ax.set(title=f'{sym} / {scheme}'+(' | no eligible choice' if not c['selected'] else ''),xlabel='Future-cost multiplier b',ylabel='Gamma')
                ax.set_xticks(range(7),[f'{v:g}' for v in GRID]);ax.set_yticks(range(7),[f'{v:g}' for v in GRID])
                fig.colorbar(im,ax=ax,shrink=.85,label=label+(' (10k shares)' if scale==10000 else (' (contracts)' if field=='unfilled_reduction' else '')))
        tag=f'{g or "oracle"}_{method}'+(f'_seed{seed}' if seed is not None else '')
        title=f'{tag} | {split}: {label}\nHigher is better; × = fails a gate; green = development choice; dashed gold = old parameters'
        return save(fig,f'grid_{tag}_{split}_{field}',title)
    for g,method in signals:
        for split in ('validation','evaluation'):
            for field,label in fields:
                heatmaps[(g,method,split,field)]=heatmap(grid,g,method,split,field,label)
    for g in ('E3','E5'):
        for seed in (0,1,2):
            for split in ('validation','evaluation'):
                seedmaps.append((g,seed,split,heatmap(summary,g,'mlp',split,'saving_bps','Mean IS saving (bp)',seed)))

    panels={}
    for field,label,name in [('saving_bps','Mean IS saving (bp)','mean'),('cvar_saving_bps','CVaR95 saving (bp)','tail'),
        ('completion_delta_pp','Completion change (pp)','completion'),('unfilled_reduction','Unfilled reduction','unfilled')]:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for j,sym in enumerate(('IM','ETF')):
            allvals=[];scale=10000 if sym=='ETF' and field=='unfilled_reduction' else 1
            for i,g in enumerate(('E3','E5')):
                ax=axes[i,j]
                for x,(method,new) in enumerate([('ridge',False),('ridge',True),('mlp',False),('mlp',True)]):
                    for offset,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                        r=value(unit(sym,scheme,g,method),new=new)
                        if r is None:
                            ax.text(x+offset,0,'N/A',rotation=90,ha='center',va='bottom',fontsize=7,color=color);continue
                        y=r[field]/scale;err=r[field+'_std']/scale
                        ax.bar(x+offset,y,width=.36,color=color,alpha=1 if new else .5,hatch=None if new else '//',
                               label=scheme if x==1 else None,yerr=err,capsize=2)
                        annot(ax,x+offset,y,err,4 if field in ('saving_bps','completion_delta_pp') else 3)
                        allvals.extend([y-err,y+err]);pointrows.append(dict(figure=name,symbol=sym,scheme=scheme,group=g,method=method,new=new,value=y,std=err))
                ax.set_xticks(range(4),['Ridge\nold','Ridge\ntuned','MLP\nold','MLP\ntuned'])
                ax.set_xlim(-.6,3.6)
                ax.set(title=f'{g} | {sym}',ylabel=label+(' (10k shares)' if scale==10000 else (' (contracts)' if field=='unfilled_reduction' else '')))
                ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18)
                if i==0:
                    from matplotlib.patches import Patch
                    ax.legend(handles=[Patch(color=c,label=f'Scheme {s}') for c,s in zip(COLORS,('A','B'))],fontsize=8,ncol=2)
            lo=min([0]+allvals);hi=max([0]+allvals);pad=max(hi-lo,.001)*.3
            for ax in axes[:,j]:ax.set_ylim(lo-pad,hi+pad)
        panels[name]=save(fig,name,f'Old vs development-selected parameters | 2026 historical evaluation\n{label}; higher is better; MLP error bars = seed SD; N/A = no eligible development choice')

    # Direct paired improvement of selected parameters over old parameters.
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,g in enumerate(('E3','E5')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for k,method in enumerate(('ridge','mlp')):
                for off,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                    c=candidates[unit(sym,scheme,g,method)]
                    if not c['selected']:
                        ax.text(k+off,0,'N/A',ha='center',fontsize=8);continue
                    eid=f"{c['unit']}_g{c['selected']['grid_i']}_b{c['selected']['grid_j']}"
                    r=one(comparisons,split='evaluation',comparison='selected_minus_old',entity=eid)
                    y=-r.mean_is_bps_delta;lo=-r.mean_is_bps_ci_high;hi=-r.mean_is_bps_ci_low
                    ax.bar(k+off,y,width=.36,color=color)
                    ax.errorbar(k+off,y,yerr=np.array([[max(0,y-lo)],[max(0,hi-y)]]),fmt='none',ecolor='#333',capsize=3)
                    annot(ax,k+off,y,hi-y if y>=0 else y-lo,4)
            ax.set(title=f'{g} | {sym}',ylabel='Old IS minus tuned IS (bp)');ax.set_xticks([0,1],['Ridge','MLP seed mean'])
            ax.set_xlim(-.6,1.6)
            ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18);ax.margins(y=.35)
    panels['gain']=save(fig,'gain','What did execution tuning add? | same frozen prediction model\n2026 historical evaluation; positive = improvement; error bars = paired day-bootstrap 95% CI')

    # Selected Oracle vs selected models: same development rules, possibly different parameters.
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,scheme in enumerate(('A','B')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for k,(g,method) in enumerate([(None,'oracle'),('E3','ridge'),('E3','mlp'),('E5','ridge'),('E5','mlp')]):
                r=value(unit(sym,scheme,g,method))
                if r is None:ax.text(k,0,'N/A',ha='center',fontsize=8);continue
                y=r.saving_bps;err=r.saving_bps_std
                ax.bar(k,y,color=COLORS[i],yerr=err,capsize=3,hatch='//' if method=='mlp' else None)
                annot(ax,k,y,err)
            ax.set(title=f'{sym} / {scheme}',ylabel='Mean saving vs TWAP (bp)')
            ax.set_xticks(range(5),['Oracle','E3\nRidge','E3\nMLP','E5\nRidge','E5\nMLP'])
            ax.set_xlim(-.6,4.6)
            ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18);ax.margins(y=.3)
    panels['oracle']=save(fig,'oracle','Separately development-selected Oracle and model strategies\n2026 historical evaluation; parameters can differ; Oracle is not a mathematical execution bound')

    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,g in enumerate(('E3','E5')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for k,method in enumerate(('ridge','mlp')):
                c=candidates[unit(sym,'B',g,method)];a=candidates[unit(sym,'A',g,method)]
                if not c['selected'] or not a['selected']:
                    ax.text(k,0,'N/A',ha='center',fontsize=8);continue
                eid=f"{c['unit']}_g{c['selected']['grid_i']}_b{c['selected']['grid_j']}"
                r=one(comparisons,split='evaluation',comparison='selected_B_minus_A',entity=eid)
                y=r.mean_is_bps_delta;lo=r.mean_is_bps_ci_low;hi=r.mean_is_bps_ci_high
                ax.bar(k,y,width=.5,color=COLORS[1])
                ax.errorbar(k,y,yerr=np.array([[max(0,y-lo)],[max(0,hi-y)]]),fmt='none',ecolor='#333',capsize=3)
                annot(ax,k,y,hi-y if y>=0 else y-lo,4)
            ax.set(title=f'{g} | {sym}',ylabel='Actual IS: selected B minus selected A (bp)')
            ax.set_xticks([0,1],['Ridge','MLP seed mean']);ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18);ax.margins(y=.3)
            ax.set_xlim(-.6,1.6)
    panels['ab']=save(fig,'ab','Direct A / B comparison after separate development selection\nNegative favors B; error bars = paired day-bootstrap 95% CI; N/A = at least one choice missing')

    fig,axes=plt.subplots(3,2,figsize=(12,11))
    for j,sym in enumerate(('IM','ETF')):
        for i,(numerator,title) in enumerate([('target_changed','Targets changed vs feasible TWAP (%)'),
                                            ('upper_clipped','Continuous targets above full quantity (%)'),
                                            ('sweep_share','Actual tail-filled quantity / parent quantity (%)')]):
            ax=axes[i,j]
            for k,(g,method) in enumerate(signals[:4]):
                for off,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                    r=value(unit(sym,scheme,g,method))
                    if r is None:ax.text(k+off,0,'N/A',rotation=90,ha='center',fontsize=7);continue
                    y=100*r[numerator]/max(1,r.optimized) if numerator!='sweep_share' else 100*r.sweep_share
                    ax.bar(k+off,y,width=.36,color=color);annot(ax,k+off,y,digits=3 if sym=='IM' else 1)
                    pointrows.append(dict(figure='behavior',symbol=sym,scheme=scheme,group=g,method=method,metric=numerator,value=y))
            ax.set(title=sym,ylabel=title);ax.set_xticks(range(4),['E3\nRidge','E5\nRidge','E3\nMLP','E5\nMLP'])
            ax.set_xlim(-.6,3.6)
            ax.grid(axis='y',alpha=.18);ax.margins(y=.3)
    panels['behavior']=save(fig,'behavior','What changed in the selected execution behavior? | 2026 historical evaluation\nBlue = A; orange = B; MLP decision ratios use summed seed counts; tail share uses mean seed metric')

    slices=pd.read_csv(out/'analysis/evaluation/slices.csv.gz');slices=slices[slices['fill']=='queue']
    monthly_rows=[];direction_rows=[]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,g in enumerate(('E3','E5')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for scheme,color in zip(('A','B'),COLORS):
                base=f'{sym}_{scheme}_twap'
                for method,style in [('ridge','-'),('mlp','--')]:
                    c=candidates[unit(sym,scheme,g,method)]
                    if not c['selected']:continue
                    names=c['selected']['strategies'];month_values=[]
                    for kind in ('month','side'):
                        b=slices[(slices.strategy==base)&(slices['slice']==kind)].set_index('value')
                        byseed=[]
                        for n in names:
                            p=slices[(slices.strategy==n)&(slices['slice']==kind)].set_index('value').sort_index()
                            vals=b.loc[p.index,'mean_is_bps']-p.mean_is_bps;byseed.append(vals.to_numpy())
                        avg=np.mean(byseed,axis=0);std=np.std(byseed,axis=0,ddof=1) if len(names)==3 else np.zeros(len(avg))
                        records=[dict(unit=c['unit'],symbol=sym,scheme=scheme,group=g,method=method,value=str(v),saving_bps=float(y),std=float(e)) for v,y,e in zip(p.index,avg,std)]
                        if kind=='month':
                            monthly_rows+=records;x=np.arange(len(avg));ax.plot(x,avg,ls=style,color=color,marker='o',ms=3,label=f'{scheme} {method}')
                            if len(names)==3:ax.fill_between(x,avg-std,avg+std,color=color,alpha=.12)
                            ax.set_xticks(x,[str(v)[2:] for v in p.index],rotation=60,fontsize=7)
                        else:direction_rows+=records
            ax.set(title=f'{g} | {sym}',ylabel='Mean saving vs TWAP (bp)');ax.axhline(0,color='#777',lw=.7);ax.grid(alpha=.15)
            handles,labels=ax.get_legend_handles_labels()
            if handles:ax.legend(fontsize=7,ncol=2)
            else:ax.text(.5,.5,'No eligible development choice',transform=ax.transAxes,ha='center')
    panels['monthly']=save(fig,'monthly','Monthly performance of frozen development choices\n2026 historical evaluation; solid = Ridge; dashed = MLP; bands = seed SD')
    pd.DataFrame(monthly_rows).to_csv(out/'analysis/selected_monthly.csv',index=False)
    pd.DataFrame(direction_rows).to_csv(out/'analysis/selected_directions.csv',index=False)
    pd.DataFrame(pointrows).to_csv(out/'analysis/plot_values.csv',index=False)

    selected=pd.DataFrame(chosenrows);ev=selected[selected.split=='evaluation'];model=ev[ev.method!='oracle']
    chosen=model[model.selected];passing=chosen[chosen.passes.eq(True)]
    gooddev=sum(c['selected'] is not None for c in selection['candidates']);robust=sum(c['selection_mode']=='complete_neighborhood' for c in selection['candidates'])
    parameter_lines=[];performance=[];neighborhood=[]
    ng=pd.read_csv(out/'selection_grid.csv')
    for sym in ('IM','ETF'):
        for scheme in ('A','B'):
            parts=[]
            for g,method in signals:
                u=unit(sym,scheme,g,method);c=candidates[u];tag=f'{g} {method.upper()}' if g else 'Oracle'
                if not c['selected']:parts.append(f'{tag}：未选出');continue
                s=c['selected'];parts.append(f'{tag}：({s["gamma"]:g}, {s["xi_scale"]:g})')
                r=value(u);o=value(u,new=False)
                performance.append(f'- **{sym}／{scheme}／{tag}**：平均节省 **{r.saving_bps:+.4f} bp**；比旧参数再改善 **{r.saving_bps-o.saving_bps:+.4f} bp**；尾部节省 **{r.cvar_saving_bps:+.4f} bp**；完成率变化 **{r.completion_delta_pp:+.4f} 个百分点**；未成交量减少 **{r.unfilled_reduction:+.1f} {"手" if sym=="IM" else "份"}**。四项通过：**{int(r.passed_seeds)}/{int(r.seeds)}**。')
                n=one(ng,unit=u,grid_i=s['grid_i'],grid_j=s['grid_j']);coords=[(s['grid_i'],s['grid_j']),(s['grid_i']-1,s['grid_j']),(s['grid_i']+1,s['grid_j']),(s['grid_i'],s['grid_j']-1),(s['grid_i'],s['grid_j']+1)]
                q=grid[(grid.unit==u)&(grid.split=='evaluation')];q=q[[ (int(a),int(b)) in coords for a,b in zip(q.grid_i,q.grid_j)]]
                neighborhood.append(f'- {sym}／{scheme}／{tag}：开发期邻域 **{int(n.neighbor_passed)}/{int(n.neighbors)}** 通过，复核期 **{int(q.passes.sum())}/{len(q)}** 通过；复核期邻域节省范围 **{q.saving_bps.min():+.4f}～{q.saving_bps.max():+.4f} bp**。')
            parameter_lines.append(f'- **{sym}／{scheme}**：'+ '；'.join(parts)+'。')
    nulls=[c['unit'] for c in selection['candidates'] if c['selected'] is None]
    base=f'../execution/runs/{run}'
    interpretation=[]
    eb=value(unit('ETF','B','E3','ridge'))
    if eb is not None:
        interpretation.append(f'**ETF B 的 E3 Ridge** 采用 ({eb.gamma:g}, {eb.xi_scale:g}) 后，平均节省 **{eb.saving_bps:+.4f} bp**、尾部节省 **{eb.cvar_saving_bps:+.4f} bp**，未成交量减少 **{eb.unfilled_reduction/10000:+.2f} 万份**。这说明旧 Oracle 参数确实可能限制真实模型的执行表现；是否稳定仍结合区间和邻域。')
    im=value(unit('IM','B','E3','mlp'))
    if im is not None:
        c=candidates[unit('IM','B','E3','mlp')];s=c['selected'];eid=f"{c['unit']}_g{s['grid_i']}_b{s['grid_j']}"
        ci=one(comparisons,split='evaluation',entity=eid,comparison='vs_twap')
        interpretation.append(f'**IM B 的 E3 MLP** 平均节省 **{im.saving_bps:+.4f} bp**，日级 95% 区间 **[{-ci.mean_is_bps_ci_high:+.4f}, {-ci.mean_is_bps_ci_low:+.4f}] bp**，四项通过 **{int(im.passed_seeds)}/3**。'+
            ('区间跨零，不能把点估计改善表述为已证实的均值优势。' if ci.mean_is_bps_ci_low<=0<=ci.mean_is_bps_ci_high else '区间结论仅适用于这一历史比较，未经多重比较校正。')+
            '开发期没有完整合格邻域，参数稳健性仍弱于具有连续合格区域的候选。')
    aa=[value(unit('ETF','A',g,'mlp')) for g in ('E3','E5')]
    if all(r is not None for r in aa):
        interpretation.append(f'**ETF A 的 MLP 存在取舍**：E3／E5 的新参数在复核期分别只有 **{int(aa[0].passed_seeds)}/3、{int(aa[1].passed_seeds)}/3** 个种子通过四项要求。平均成本变好不能代替完成质量验收；开发期合格也不保证迁移后仍合格。')
    oa=[value(unit(sym,'A',None,'oracle')) for sym in ('IM','ETF')]
    if all(r is not None for r in oa):
        interpretation.append('**Oracle 重新扫参也不是必然更优。** 开发期邻域优先选出的 A 候选，在复核期可能出现均值收益回落或完成失败；完整结果在下方列出。不能看完复核期后再换成另一个 Oracle 最优格点。')
    surface_links=[]
    for g,method in signals:
        tag=f'{g or "Oracle"} {method}'
        for split in ('validation','evaluation'):
            surface_links.append(f'- {tag}／{split}：'+ ' · '.join(f'[{label}]({heatmaps[g,method,split,field]})' for field,label in fields)+'。')
    seed_links=['- '+f'{g}／seed {seed}／{split}：[均值参数面]({path})。' for g,seed,split,path in seedmaps]
    text=f'''# OrderExec：模型与 Oracle 的 7×7 执行参数扫描

**开发期为 {gooddev}/20 个选择单位选出了合格参数，其中 {robust} 个具有完整合格邻域。冻结后进入历史复核，模型的 {len(chosen)}/16 个单位有候选，{len(passing)} 个单位仍全部通过四项要求。** 未选出的配置保留为空，不用复核期赢家替补。

本轮复用 **4 个 Ridge＋12 个 MLP**，没有重新训练。模型 1568 组、Oracle 196 组、TWAP 4 组；两期、两种独立撮合共 **7072 个组合、112,176,064 次父单模拟**。运行编号 `{run}`；完整方案见 [plan4.md](../../plan/plan4.md)，此前报告保留在 [report3.md](report3.md)。

{chr(10).join('- '+s for s in interpretation)}

## 1. 参数怎么选

两轴均为 **0.25、0.5、1、2、4、8、16**。γ 控制偏离 TWAP 的代价，b＝xi_scale 乘完整未来成本；b 不只放大预测，还改变价差引起的成交倾向。输入仍为 E3／E5 一档特征，λ 登记 0.6，复用 λ＝0 的等价产物。

IM A／B 为 32 秒总长、4／2 秒控制，最后 4 秒收尾；ETF 为 96 秒总长、12／6 秒控制，最后 12 秒收尾。A/B 同时改变控制周期和预测期限。

2025 下半年 126 日用于选参，2026 年 1—11 月 219 日用于历史复核。先锁定候选和规则，再回放复核期全网格。两期均为已查看历史，不能当成全新样本外验证。

资格要求：**均值更低、CVaR95 不增加、完成率不下降、累计未成交量不增加**。优先选择中心及上下左右五格全部合格的内部候选，再按中心均值排序；没有完整邻域才退回合格单点。MLP 三个种子分别过关、共享参数，不挑 seed。候选是点估计通过，不等于已证明稳定获益。

以下括号均为 **(γ, b)**：

{chr(10).join(parameter_lines)}

## 2. 调参究竟增加了多少收益

**预测模型完全相同，比较旧参数与开发期选中参数。** 左 IM、右 ETF，蓝 A、橙 B；淡色斜线是旧参数，实色是选中参数。N/A 表示开发期未选出，不能当作零收益。MLP 误差条是三个独立种子的标准差。

![旧参数与选中参数的成本改善]({panels['mean']})

下面直接画 `旧参数 IS − 新参数 IS`，正值表示调参有增益；误差条是交易日配对 95% 区间。区间与上图的种子标准差不同，未作多重比较校正。

![调参本身的增益]({panels['gain']})

## 3. 是否牺牲尾部和完成质量

尾部节省是 `TWAP CVaR95 − 策略 CVaR95`；完成率变化是 `策略 − TWAP`；未成交减少量是 `TWAP − 策略`。三图均为正值更好。CVaR95 沿用成本不低于经验 P95 的尾部，包含并列值。

![尾部成本]({panels['tail']})

![完成率]({panels['completion']})

![未成交数量]({panels['unfilled']})

同一个完成率仍可能对应不同的剩余数量；期末估值不是真实成交。下列结果为冻结候选在复核期的表现，MLP 数字取三个种子指标均值，但通过数逐种子计算：

{chr(10).join(performance)}

## 4. 改善是否存在于相邻参数区域

热力图横轴 b、纵轴 γ；数字为相对匹配 TWAP 的节省，正值更好。**绿色框是开发期选择，金色虚框是旧参数，× 表示至少一项资格未通过。** 同一信号／品种／指标的 A/B 与两时期使用相同色标；MLP 家族格点资格要求三个种子都通过。

{chr(10).join(f'![{g or "Oracle"} {method} 均值参数面]({heatmaps[g,method,"evaluation","saving_bps"]})' for g,method in signals)}

{chr(10).join(neighborhood)}

邻域连续通过比孤立低成本点更有说服力，但这些结果高度相关，不是独立证据。邻域通过不代表数值足够平坦；范围、极差、行为等价与边界饱和仍应一起检查。两期共识别 **{len(equivalent)} 组**同一信号／种子内具有完全相同动作与成交序列的多格点集合，见 [行为等价明细]({base}/analysis/behavior_equivalence.csv)；这些格点都真正独立回放。没有通过的中心／邻居也完整保留。

## 5. 模型与 Oracle 的距离

下图使用**各自开发期选出的参数**。它比较最终策略表现，含信号与参数选择差异；不是纯预测误差。相同参数下逐格点的模型—Oracle 差异另见明细。

![分别选参后的模型和 Oracle]({panels['oracle']})

Oracle 利用实际未来变化；模型只能依据历史估计。Oracle 有额外未来标签／截止有效性检查，覆盖率不能强行对齐；Oracle 不是数学最优执行上界。即使调参使模型收益增加，也不能据此认为预测误差已经消失。

下面直接比较各自选参后的 A/B 实际成本，负值偏向 B；不是把两套不同 TWAP 的节省相减。若一方开发期无候选，则不强行比较。

![选参后的 A 与 B]({panels['ab']})

## 6. 月度、方向与动作

![冻结候选月度表现]({panels['monthly']})

实线 Ridge、虚线 MLP，阴影为种子标准差。月度均值正负不等于逐月统计显著，不能根据这些分组改成只做某个月或某个方向。

![冻结候选的目标变化与收尾]({panels['behavior']})

完整统计保存目标相对可行 TWAP 的改变次数、领先／落后、连续目标触及边界次数和真实收尾占比。前两行按既有执行器的全部有效优化更新统计，包含父单已成交完后仍记录的窗口更新，不是有剩余量时的报单比例；第三行是真实成交量比例。大 b、小 γ 下连续目标触顶需要结合实际订单解释；相同动作的格点不能当作多份预测择时证据。参见 [候选指标]({base}/analysis/selected_summary.csv)、[方向结果]({base}/analysis/selected_directions.csv)、[月度结果]({base}/analysis/selected_monthly.csv) 和全网格 summary。

## 7. 完整图表、数值与验收

{chr(10).join(surface_links)}

MLP 各种子均值参数面（全部种子的四项数值在 summary 中）：

{chr(10).join(seed_links)}

数据：[全策略指标]({base}/analysis/summary.csv) · [家族参数面]({base}/analysis/grid.csv) · [全格点对照差]({base}/analysis/all_point_contrasts.csv) · [预定配对区间]({base}/analysis/comparisons.csv) · [选参及邻域]({base}/selection_grid.csv) · [选择锁]({base}/selection.lock.json) · [图表数值]({base}/analysis/plot_values.csv)。配对差文件统一为策略减参照，A/B 项为 B 减 A；正文改善图按需要取相反数。

审计覆盖 **{audit['counts']['partitions']} 个品种日分片、{audit['counts']['traces']:,} 条代表轨迹、{audit['counts']['model_signal_checks']:,} 次模型信号核对、{audit['counts']['integer_optimality_checks']:,} 次整数最优性检查**。queue／cross 真正独立回放后逐父单一致，区间在这一精确一致性下共用同一配对分布。原模型、行情、历史结果与 report1—3 未改写。

完整原始父单、轨迹、缓存引用与失败／恢复证据保留在原运行环境中。普通异常按原规则回退并记录，未完成父单保留。纯 IOC、既有费率和撮合假设不等于已验证真实市场冲击。报告区分技术验收和经济通过，不把不合格策略隐藏或替换。

[回放验收]({base}/replay_complete.json) · [独立审计]({base}/independent_audit.json) · [统计定义]({base}/statistics_definition.json)。
'''
    report=folder/'report4.md';report.write_text(text)
    for link in re.findall(r'\]\(([^)]+)\)',text):
        if not link.startswith(('http','#')):assert (folder/link).exists(),link
    guard(out);check_lock(out,m)
    dump(out/'report_delivery.json',dict(report_sha256=sha(report),figures={n:sha(figdir/n) for n in figures},
        script_sha256=sha(Path(__file__)),files={p.name:sha(p) for p in (out/'analysis').glob('selected*.csv')},
        plot_values=sha(out/'analysis/plot_values.csv'),behavior_equivalence=sha(out/'analysis/behavior_equivalence.csv')))
    print(f'Report4 rendered with {len(figures)} figures.',flush=True)


if __name__=='__main__':main()
