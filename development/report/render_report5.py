"""Plan5 concise ETF report; all plots derived from audited frozen selections."""
import argparse,json,re,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from development.execution.local_run import GAMMA,B_VALUES,SOURCE,guard,check_lock,read
from development.execution.local_analysis import neighborhood
from development.execution.experiment import sha,dump,verify_partition
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#3974b5','#df8533']
FIELDS=[('saving_bps','Mean IS saving (bp)'),('cvar_saving_bps','CVaR95 saving (bp)'),('completion_delta_pp','Completion change (pp)'),('unfilled_reduction','Unfilled reduction (10k shares)')]


def one(frame,**keys):
    mask=np.ones(len(frame),bool)
    for k,v in keys.items():mask &= frame[k].eq(v).to_numpy()
    p=frame[mask];assert len(p)==1,(keys,len(p));return p.iloc[0]


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    run=args.run_id;out=ROOT/'development/execution/runs'/run;m=guard(out);check_lock(out,m)
    assert read(out/'independent_audit.json')['all_checks_passed']
    assert verify_partition(out/'analysis',m['identity'])
    summary=pd.read_csv(out/'analysis/summary.csv');grid=pd.read_csv(out/'analysis/grid.csv')
    summary=summary[summary['fill']=='queue'];grid=grid[grid['fill']=='queue']
    comps=pd.read_csv(out/'analysis/comparisons.csv');selection=read(out/'selection.json')
    candidates={c['unit']:c for c in selection['candidates']};regs=m['registry']
    folder=ROOT/'development/report';figdir=folder/'figures';figures={};values=[]
    def save(fig,name,title):
        fig.suptitle(title,fontsize=14);fig.tight_layout(rect=(0,0,1,.92))
        base=f'report5_{name}_{run}'
        for ext in ('png','svg'):
            dest=figdir/f'{base}.{ext}';fig.savefig(dest,dpi=150);figures[dest.name]=sha(dest)
        plt.close(fig);return f'figures/{base}.png'
    def point(u,split,which):
        c=candidates[u]
        if which=='old':
            r=next(r for r in regs if r['unit']==u and r['old_parameter']);pair=r
        else:pair=c[which]
        if pair is None:return None
        return one(grid,unit=u,split=split,gamma=pair['gamma'],xi_scale=pair['xi_scale'])
    selected=[];neighbors=[]
    for u,c in candidates.items():
        for split in ('validation','evaluation'):
            old=point(u,split,'old')
            for kind in ('selected','legacy_selected','old'):
                r=point(u,split,kind)
                if r is None:
                    selected.append(dict(unit=u,split=split,choice=kind,selected=False,method=c['method'],group=c['group'],scheme=c['scheme']));continue
                row={k:r[k] for k in ['unit','split','method','group','scheme','gamma','xi_scale','saving_bps','saving_bps_std','cvar_saving_bps','completion_delta_pp','unfilled_reduction','passes','passed_seeds','seeds','sweep_share','signal_coverage','optimized','target_changed','upper_clipped','lower_clipped']}
                row.update(choice=kind,selected=True,gain_vs_old=r.saving_bps-old.saving_bps)
                # Upgrade is a point-gate comparison against the old candidate, per seed.
                rs=summary[(summary.unit==u)&(summary.split==split)&(summary.gamma==r.gamma)&(summary.xi_scale==r.xi_scale)]
                bs=summary[(summary.unit==u)&(summary.split==split)&summary.old_parameter]
                upgrade=[]
                for _,rr in rs.iterrows():
                    bb=bs[bs.seed.eq(rr.seed)] if c['method']=='mlp' else bs
                    assert len(bb)==1;bb=bb.iloc[0]
                    upgrade.append(rr.mean_is_bps<bb.mean_is_bps-1e-10 and rr.cvar95_is_bps<=bb.cvar95_is_bps+1e-10 and rr.incomplete<=bb.incomplete and rr.unfilled<=bb.unfilled)
                row['point_upgrade_vs_old']=all(upgrade)
                eid=f"{u}_g{int(r.grid_i)}_b{int(r.grid_j)}"
                comparison='selected_minus_old' if kind=='selected' else 'legacy_minus_old'
                cc=comps[(comps.split==split)&(comps.entity==eid)&(comps.comparison==comparison)] if kind!='old' else pd.DataFrame()
                if not cc.empty:
                    assert len(cc)==1;cc=cc.iloc[0]
                    row['gain_vs_old_ci_low']=-cc.mean_is_bps_ci_high;row['gain_vs_old_ci_high']=-cc.mean_is_bps_ci_low
                selected.append(row)
                if kind=='selected':
                    ng,complete=neighborhood(int(r.grid_i),int(r.grid_j));q=grid[(grid.unit==u)&(grid.split==split)].set_index(['grid_i','grid_j']).loc[ng]
                    neighbors.append(dict(unit=u,split=split,complete=complete,points=len(q),passed=int(q.passes.sum()),
                        saving_min=q.saving_bps.min(),saving_max=q.saving_bps.max(),saving_mean=q.saving_bps.mean(),indices=json.dumps(ng)))
    chosen=pd.DataFrame(selected);chosen.to_csv(out/'analysis/selected_summary.csv',index=False)
    pd.DataFrame(neighbors).to_csv(out/'analysis/selected_neighbors.csv',index=False)
    heatmaps={}
    for group,method in [('E3','ridge'),('E3','mlp'),('E5','ridge'),('E5','mlp'),(None,'oracle')]:
        pool=grid[grid['method']==method]
        if group:pool=pool[pool['group']==group]
        for field,label in FIELDS:
            scale=10000 if field=='unfilled_reduction' else 1
            limit=max(abs(pool[field]/scale).max(),1e-6)
            for split in ('validation','evaluation'):
                fig,axes=plt.subplots(1,2,figsize=(17,8.5))
                for ax,scheme in zip(axes,('A','B')):
                    q=pool[(pool.split==split)&(pool.scheme==scheme)];u=q.unit.iloc[0]
                    mat=q.pivot(index='gamma',columns='xi_scale',values=field).reindex(index=GAMMA,columns=B_VALUES)/scale
                    assert mat.shape==(15,15) and mat.notna().all().all()
                    im=ax.imshow(mat,origin='lower',aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit))
                    for _,r in q.iterrows():
                        i,j=int(r.grid_i),int(r.grid_j)
                        if not r.passes:ax.text(j,i,'×',ha='center',va='center',fontsize=9,color='#444' if abs(r[field]/scale)<limit*.5 else 'white')
                        if r.gamma in (4,8,16) and r.xi_scale in (2,4):ax.plot(j-.32,i+.32,'o',ms=3,color='#777')
                        values.append(dict(figure=f'{group}_{method}_{split}_{field}',unit=u,gamma=r.gamma,b=r.xi_scale,value=r[field]/scale,passes=r.passes))
                    for which,color,style in [('old','#e3ad00','--'),('selected','#00ac79','-')]:
                        r=point(u,split,which)
                        if r is None:continue
                        i,j=int(r.grid_i),int(r.grid_j)
                        ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,color=color,lw=2.5,linestyle=style))
                        ax.text(j,i+.21,f'{r[field]/scale:+.3f}',ha='center',va='center',fontsize=6.5,color='black',bbox=dict(facecolor='white',alpha=.85,pad=.4,edgecolor='none'))
                    ax.set(title=f'ETF {scheme}'+(' | no robust candidate' if candidates[u]['selected'] is None else ''),xlabel='Future-cost multiplier b (sampled values)',ylabel='Gamma (sampled values)')
                    ax.set_xticks(range(15),[f'{v:g}' for v in B_VALUES],rotation=60);ax.set_yticks(range(15),[f'{v:g}' for v in GAMMA])
                    fig.colorbar(im,ax=ax,shrink=.8,label=label)
                title=f'{group or "Oracle"} {method if group else ""} | {split}: {label}\n× fails gate; green selected; gold old; gray dot reused; MLP = mean of 3 independent seeds'
                heatmaps[(group,method,split,field)]=save(fig,f'grid_{group or "oracle"}_{method}_{split}_{field}',title)
                # Full numerical vector appendix, separate from uncluttered main heatmaps.
                for ax,scheme in zip(axes,('A','B')):
                    for artist in list(ax.texts):artist.remove()
                    q=pool[(pool.split==split)&(pool.scheme==scheme)]
                    for _,r in q.iterrows():
                        v=r[field]/scale
                        ax.text(int(r.grid_j),int(r.grid_i),f'{v:+.4f}'+(' ×' if not r.passes else ''),ha='center',va='center',fontsize=5.5,
                            color='white' if abs(v)>.55*limit else '#111')
                detail=figdir/f'report5_grid_{group or "oracle"}_{method}_{split}_{field}_numbers_{run}.svg'
                fig.savefig(detail);figures[detail.name]=sha(detail)
    # New/old quality comparisons, two schemes; Oracle gets its own scale.
    bars={};groups=[('E3','ridge'),('E5','ridge'),('E3','mlp'),('E5','mlp')]
    for field,label in FIELDS:
        fig,axes=plt.subplots(2,2,figsize=(14,8),gridspec_kw={'height_ratios':[2,1]})
        scale=10000 if field=='unfilled_reduction' else 1
        for col,scheme in enumerate(('A','B')):
            for row,signals in enumerate([groups,[(None,'oracle')]]):
                ax=axes[row,col]
                for k,(group,method) in enumerate(signals):
                    u=f'ETF_{scheme}_{group}_{method}'
                    for off,which in [(-.18,'old'),(.18,'selected')]:
                        r=point(u,'evaluation',which)
                        if r is None:ax.text(k+off,0,'N/A',rotation=90,ha='center',va='bottom');continue
                        y=r[field]/scale;err=r[field+'_std']/scale if field+'_std' in r else 0
                        ax.bar(k+off,y,.34,color=COLORS[col],alpha=.4 if which=='old' else 1,hatch='//' if which=='old' else '',yerr=err,capsize=2)
                        ax.annotate(f'{y:+.4f}',(k+off,y+err if y>=0 else y-err),xytext=(0,4 if y>=0 else -12),textcoords='offset points',ha='center',fontsize=7)
                ax.axhline(0,color='#999',lw=.7);ax.set_xticks(range(len(signals)),[f'{g or ""} {me}' for g,me in signals]);ax.set_xlim(-.6,len(signals)-.4);ax.margins(y=.35);ax.set_ylabel(label);ax.set_title(f'ETF {scheme} — '+('Models' if row==0 else 'Oracle'))
        bars[field]=save(fig,'compare_'+field,'Historical evaluation | old vs robust candidate\nHatched = plan4 candidate; solid = plan5 candidate; MLP error bars = seed SD')
    # Oracle full coarse + local union: no interpolation of unobserved coordinates.
    source=ROOT/SOURCE;source_analysis=read(source/'analysis/complete.json')
    assert sha(source/'analysis/summary.csv')==source_analysis['files']['summary.csv']
    coarse=pd.read_csv(source/'analysis/summary.csv');coarse=coarse[(coarse.symbol=='ETF')&(coarse.kind=='oracle')&(coarse['fill']=='queue')]
    fine=summary[summary.kind=='oracle'];union=pd.concat([coarse,fine],ignore_index=True).drop_duplicates(['split','scheme','gamma','xi_scale'],keep='last')
    assert len(union)==268*4;union.to_csv(out/'analysis/oracle_union.csv',index=False)
    peaks=[];fig,axes=plt.subplots(2,2,figsize=(13,10));limit=max(abs(union.saving_bps).max(),1e-6)
    for i,split in enumerate(('validation','evaluation')):
        for j,scheme in enumerate(('A','B')):
            q=union[(union.split==split)&(union.scheme==scheme)];ax=axes[i,j]
            im=ax.scatter(q.xi_scale,q.gamma,c=q.saving_bps,cmap='RdBu',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),s=24)
            bad=q[~q.passes];ax.scatter(bad.xi_scale,bad.gamma,marker='x',c='#555',s=12,lw=.5)
            ax.set_xscale('log',base=2);ax.set_yscale('log',base=2);ax.set(title=f'Oracle ETF {scheme} / {split}',xlabel='b (log2)',ylabel='gamma (log2)');fig.colorbar(im,ax=ax,label='Mean IS saving (bp)')
            for label,part in [('mean_best',q),('eligible_best',q[q.passes])]:
                if part.empty:peaks.append(dict(split=split,scheme=scheme,type=label,selected=False));continue
                r=part.sort_values(['saving_bps','gamma','xi_scale'],ascending=[False,False,True]).iloc[0]
                peaks.append(dict(split=split,scheme=scheme,type=label,selected=True,**{k:r[k] for k in ['gamma','xi_scale','saving_bps','cvar_saving_bps','completion_delta_pp','unfilled_reduction','passes','gate_mean','gate_tail','gate_completion','gate_quantity']}))
    unionfig=save(fig,'oracle_union','Oracle historical potential: measured coarse + fine points only\n× fails at least one quality gate; no interpolation; historical peaks are not frozen choices')
    pd.DataFrame(peaks).to_csv(out/'analysis/oracle_peaks.csv',index=False)
    retained=[]
    for split in ('validation','evaluation'):
        for u,c in candidates.items():
            if c['kind']!='model':continue
            model=point(u,split,'selected');oracle=point(f"ETF_{c['scheme']}_None_oracle",split,'selected')
            record=dict(unit=u,split=split,ratio=None,reason='missing robust model or Oracle candidate')
            if model is not None and oracle is not None:
                eid=f"ETF_{c['scheme']}_None_oracle_g{int(oracle.grid_i)}_b{int(oracle.grid_j)}"
                cc=comps[(comps.split==split)&(comps.entity==eid)&(comps.comparison=='vs_twap')];assert len(cc)==1
                lower=-cc.iloc[0].mean_is_bps_ci_high
                record.update(model_saving=model.saving_bps,oracle_saving=oracle.saving_bps,oracle_saving_ci_low=lower)
                if oracle.saving_bps>0 and lower>0:record.update(ratio=model.saving_bps/oracle.saving_bps,reason='defined; not prediction accuracy')
                else:record['reason']='Oracle saving not positive with positive interval lower bound'
            retained.append(record)
    pd.DataFrame(retained).to_csv(out/'analysis/oracle_retention.csv',index=False)
    pd.DataFrame(values).to_csv(out/'analysis/plot_values.csv',index=False)
    equivalent=[]
    for keys,q in summary[summary.kind!='twap'].groupby(['split','unit','seed','behavior_sequence_sha256'],dropna=False):
        if len(q)>1:equivalent.append(dict(split=keys[0],unit=keys[1],seed=keys[2],hash=keys[3],points=len(q),parameters=json.dumps(sorted(zip(q.gamma,q.xi_scale)))))
    pd.DataFrame(equivalent,columns=['split','unit','seed','hash','points','parameters']).to_csv(out/'analysis/behavior_equivalence.csv',index=False)
    # Frozen candidate monthly/direction detail; retain old/legacy alongside selected.
    slices=[]
    for split in ('validation','evaluation'):
        data=pd.read_csv(out/'analysis'/split/'slices.csv.gz')
        names={r['strategy'] for r in regs if r['old_parameter']}
        for c in candidates.values():
            for k in ('selected','legacy_selected'):
                if c[k]:names.update(c[k]['strategies'])
        slices.append(data[data.strategy.isin(names)])
    pd.concat(slices,ignore_index=True).to_csv(out/'analysis/selected_slices.csv',index=False)
    ev=chosen[(chosen.split=='evaluation')&(chosen.choice=='selected')];models=ev[ev.method!='oracle'];nselected=int(models.selected.sum());npass=int(models.passes.eq(True).sum());nupgrade=int(models.point_upgrade_vs_old.eq(True).sum())
    lines=['# OrderExec：加密参数后，平台是否更可靠？','',
      '**找到了可延续的局部合格区域，但没有得到全面优于旧参数的模型候选。** 8 个模型候选及其两层邻域在历史复核中全部通过；8 个候选的平均节省却都低于第四轮候选。加密扫描支持“周围参数也能用”，不支持“新参数收益更高”。','',
      '本轮冻结已有预测，只对 ETF A／B 的执行参数做 15×15 加密；E3 使用一档 OFI 等原输入，E5 增加一档 Imbalance。MLP 为三个独立种子的指标均值，不是预测集成。A／B 总长均为 96 秒，每 12／6 秒调整，最后 12 秒收尾。','',
      '## 1. 是否值得替换原参数','',
      '选参优先中心及细邻域、较宽锚点邻域全部合格，再比较邻域最差收益。新排序更看重周围表现，不能把新旧差异全部归因于加密。斜线柱为第四轮候选，实色为本轮候选，N/A 表示没有稳健候选；正值表示比匹配 TWAP 更省。','',f'![新旧候选与 Oracle]({bars["saving_bps"]})','']
    lines += ['- **A：完成质量与收益之间有取舍。** 两个 MLP 新候选均通过要求，修复了旧候选的种子资格问题，但平均节省略降；新旧均值差区间跨零。两个 Ridge 新候选的平均收益也下降。',
      '- **B：保留旧候选作为收益基准更合理。** 四类模型新候选仍优于 TWAP，但对旧候选的平均收益下降都有日级区间支持；不能因新点处于合格区域，就把它称为升级。',
      '', '这是一项明确的取舍：八个模型新候选的 CVaR95 均低于旧候选，平均指标下的完成率不降低、未成交量更少，但平均成本更高。新排序优先邻域最差收益；沿用旧排序的局部候选也没有在复核中超过原候选，因此不能把收益回落全部归因于排序变保守。']
    lines+=['','## 2. Ridge／MLP、E3／E5 的合格区域','',
      '以下为历史复核平均节省，越高越好。绿色框是开发期选中点，金色虚框是旧候选，灰点为旧结果引用，× 表示至少一项要求失败；MLP 必须三个种子分别通过。网格按采样值排列、间距不等，颜色连续不代表未测参数也合格。','']
    lines += ['**八个模型候选的预设两层邻域全部延续合格，每个覆盖 7—8 个实测点。** 这比只看中心可靠；但右下角的小 γ、大 b 区域出现失败，不能把整片参数范围都当成安全区。', '',
      '**Ridge 与 MLP 没有统一赢家。** 冻结候选中，A 的 MLP 节省较高，B 的 E3 Ridge 略高；E5 没有带来一致增益，MLP 的 E3／E5 很接近，Ridge 的 E5 反而较弱。候选参数不同，这些是整套方案对比，不能单独归因于输入或网络。', '',
      '四类模型的 B 候选实际平均成本都低于对应 A 候选，配对区间同向；这项判断来自实际成本差，而不是两种 TWAP 下节省值的直接相减。', '']
    for group,method in groups:
        lines += [f'**{group} {method.upper()}'+('（三种子均值）**' if method=='mlp' else '**'),'',f'![{group} {method} 平均成本节省]({heatmaps[(group,method,"evaluation","saving_bps")]})','']
    lines+=['## 3. Oracle 给出的能力参照','',f'![Oracle 局部参数面]({heatmaps[(None,"oracle","evaluation","saving_bps")]})','']
    for scheme in ('A','B'):
        c=candidates[f'ETF_{scheme}_None_oracle'];r=point(c['unit'],'evaluation','selected');o=point(c['unit'],'evaluation','old')
        peak=next(p for p in peaks if p['split']=='evaluation' and p['scheme']==scheme and p['type']=='eligible_best')
        if r is None:desc='本轮未找到双层邻域全部合格的 Oracle 候选，不能用历史最优点替补。'
        else:desc=f'冻结候选平均节省 {r.saving_bps:.4f} bp，'+('复核四项通过。' if r.passes else '复核仍有质量项失败。')
        lines.append(f'- **Oracle {scheme}**：{desc}'+(f' 粗细联合搜索的历史合格最佳点节省 {peak["saving_bps"]:.4f} bp，仅用于描述潜力。' if peak['selected'] else ' 联合搜索未找到历史合格点。'))
    lines+=['',
      '**Oracle 也存在收益与完成质量的冲突。** A 的粗细联合搜索中，均值最佳点约省 1.1282 bp，却没有任何格点同时通过四项要求；冻结候选的邻域也全部失败。B 的冻结中心通过，但邻域仅 4/7 通过，尚不能称为稳定平台。','',
      'Oracle B 新候选相对旧候选约多省 0.0032 bp，但累计未成交量增加 5300 份，仍不满足本轮“全面升级”的定义。模型 B 保留约 8%—9% 的冻结 Oracle B 节省；同参数替换为 Oracle 时也仍有明显差距，说明仅调执行参数尚未消除差距。这个比率不是预测准确率。','',
      'Oracle 是指定短期期限内已知未来变化的信号参照，不是全路径最优执行上界。同参数模型—Oracle 差异仍含有效覆盖差异；分别选参的差异还包含参数匹配。完整宽网格保留，避免局部范围较窄而低估理想信号潜力。','',
      '## 4. 如何理解本轮证据','',
      '本轮区分“局部平台”“超过 TWAP”和“值得替换旧候选”。网格更密不会增加独立市场样本；行为相同的格点也不是重复的预测证据。若新候选更平稳但收益降低，应当作稳健性取舍，不称为全面升级。','',
      '2025 下半年用于本轮规则选参，2026 年 1—11 月作历史复核；选区已参考过这段历史，不能称新样本外验证。配对区间按交易日重采样，未作多重比较校正。MLP 种子标准差与日期置信区间分别保留。','',
      '下一步保留旧候选作收益基准，把本轮模型候选保留为完成质量／邻域稳定性对照，用未参与设计的数据验证。Oracle A 应优先分析未完成量的来源；本次不自动追加网格或调整预测模块。','',
      '## 5. 完整证据','']
    rel=f'../execution/runs/{run}/'
    lines += [f'[候选与旧参数]({rel}analysis/selected_summary.csv) · [双层邻域]({rel}analysis/selected_neighbors.csv) · [配对区间]({rel}analysis/comparisons.csv) · [同参数模型／Oracle、A/B 对照]({rel}analysis/all_point_contrasts.csv) · [Oracle 历史潜力]({rel}analysis/oracle_peaks.csv) · [收益保留率及有效条件]({rel}analysis/oracle_retention.csv) · [全部指标及种子]({rel}analysis/summary.csv) · [月份与方向]({rel}analysis/selected_slices.csv) · [行为等价]({rel}analysis/behavior_equivalence.csv)。','',
      f'[尾部]({bars["cvar_saving_bps"]}) · [完成率]({bars["completion_delta_pp"]}) · [未成交量]({bars["unfilled_reduction"]}) · [Oracle 粗细联合实测图]({unionfig})。','',
      '完整参数面与可放大的逐格数字见下方图册；单种子只保留明细，不在正文展示。','']
    index=figdir/f'report5_index_{run}.md';indexlines=['# 第五轮完整参数面','']
    for key,path in heatmaps.items():
        g,me,sp,field=key;name=Path(path).name
        numerical=f'report5_grid_{g or "oracle"}_{me}_{sp}_{field}_numbers_{run}.svg'
        indexlines.append(f'- {g or "Oracle"} {me}／{sp}／{field}：[图]({name}) · [逐格数字 SVG]({numerical})')
    index.write_text('\n'.join(indexlines)+'\n');figures[index.name]=sha(index)
    lines.append(f'[完整参数图册](figures/{index.name})')
    replay=read(out/'replay_complete.json')
    lines+=['',f'运行 `{run}`：4052 策略、16208 组合；实际新增回放 {replay["independent_simulations"]:,} 父单行，引用 {replay["referenced_parent_rows"]:,} 行，样本复现另计。8 个冻结模型、零训练；旧结果及 report1—4 保留。',
      f'[方案](../../plan/plan5.md) · [独立审计]({rel}independent_audit.json) · [回放验收]({rel}replay_complete.json)。']
    report=folder/'report5.md';report.write_text('\n'.join(lines)+'\n')
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):assert (report.parent/link).exists(),link
    dump(out/'report_delivery.json',dict(report_sha256=sha(report),script_sha256=sha(Path(__file__)),figures=figures,
      files={p.name:sha(p) for p in (out/'analysis').glob('*.csv')},source_oracle_summary_sha256=sha(source/'analysis/summary.csv')))
    print(f'Report5 generated: {len(figures)} figure/index files.',flush=True)

if __name__=='__main__':main()
