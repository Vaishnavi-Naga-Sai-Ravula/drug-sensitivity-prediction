"""Assay-scale interpretation; never a dosing, patient response or cost model."""
from io import BytesIO
import math
import threading
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

PLOT_LOCK=threading.Lock()
ROOT=Path(__file__).resolve().parents[1]
INTERPRETATION=('IC50 is an assay concentration associated with 50% inhibition of the assay endpoint under the measured conditions. '
    'Lower IC50 can indicate greater in-vitro potency only when assay conditions and endpoints are comparable. '
    'It is not a patient dose, a probability of success, a treatment duration, a toxicity threshold or a measure of patient progress.')


def concentration_from_target(target):
    target=float(target)
    if not math.isfinite(target) or abs(target)>300:
        raise ValueError('A finite, numerically representable log-scale target is required.')
    return 10.0 ** -target


@lru_cache(maxsize=1)
def _gdsc_fit_pairs():
    """Pairs used to fit the released GDSC model, for a fixed z-score baseline."""
    path=ROOT/'outputs'/'model_split_membership.csv'
    if not path.is_file():
        return frozenset()
    frame=pd.read_csv(path)
    required={'drug','cell','dataset','model_split'}
    if not required.issubset(frame.columns):
        return frozenset()
    selected=frame[(frame['dataset'].astype(str).str.upper()=='GDSC') & (frame['model_split'].astype(str).str.casefold()=='fit')]
    return frozenset((str(drug).strip().casefold(),str(cell).strip().casefold()) for drug,cell in zip(selected['drug'],selected['cell']))


@lru_cache(maxsize=1)
def _gdsc_reference_bundle():
    from .data import build_dataset
    return build_dataset('GDSC',include_examples=False)


def training_log_ic50_references(bundle):
    """Per-drug log10 reference: GDSC fit pairs, or separately labeled CCLE training cells."""
    source=bundle if str(bundle.name).upper()=='GDSC' else _gdsc_reference_bundle()
    fit_pairs=_gdsc_fit_pairs()
    if not fit_pairs:
        return {}
    grouped={}
    for row,target in zip(source.meta.itertuples(index=False),source.y):
        drug=str(row.drug).strip().casefold()
        cell=str(row.cell).strip().casefold()
        if (drug,cell) in fit_pairs and math.isfinite(float(target)):
            grouped.setdefault(drug,[]).append(-float(target))
    references={}
    for drug,values in grouped.items():
        values=np.asarray(values,dtype=float)
        scale=float(values.std(ddof=0))
        if len(values)>=2 and math.isfinite(scale) and scale>1e-12:
            references[drug]={'mean_log10_ic50':float(values.mean()),'sd_log10_ic50':scale,'fit_pairs':int(len(values)),'source':'GDSC fitting measurements; population SD (ddof=0)',
                              'q25_log10_ic50':float(np.quantile(values,.25)),'q75_log10_ic50':float(np.quantile(values,.75))}
    for drug, reference in _ccle_training_references().items():
        references.setdefault(drug, reference)
    return references


@lru_cache(maxsize=1)
def _ccle_training_references():
    """Within-source fallback; excludes validation/test cells and never pools assays."""
    from .data import build_dataset
    path=ROOT/'artifacts/ccle_adapted/split_membership.csv'
    if not path.is_file():
        return {}
    membership=pd.read_csv(path)
    cells=set(membership.loc[(membership.dataset=='CCLE') & (membership.model_split=='train'),'cell'].str.casefold())
    source=build_dataset('CCLE',include_examples=False)
    references={}
    for drug, row in source.response.iterrows():
        values=np.asarray([-float(value) for cell,value in row.items()
                           if str(cell).casefold() in cells and pd.notna(value) and math.isfinite(float(value))])
        if len(values)<2:
            continue
        sd=float(values.std(ddof=0))
        if sd>1e-12 and math.isfinite(sd):
            references[str(drug).strip().casefold()]={
                'mean_log10_ic50':float(values.mean()),'sd_log10_ic50':sd,
                'fit_pairs':len(values),'source':'CCLE candidate training-cell measurements; population SD (ddof=0)',
                'q25_log10_ic50':float(np.quantile(values,.25)),'q75_log10_ic50':float(np.quantile(values,.75))}
    return references


@lru_cache(maxsize=256)
def gdsc_fitting_log_concentrations(drug, reference_source=None):
    """Read the fitting measurements for the same reference used by the gauge."""
    source=_gdsc_reference_bundle()
    fit_pairs=_gdsc_fit_pairs()
    key=str(drug).strip().casefold()
    use_ccle = (str(reference_source).startswith('CCLE') if reference_source
                else key not in {str(v).strip().casefold() for v in source.response.index})
    if use_ccle:
        from .data import build_dataset
        path=ROOT/'artifacts/ccle_adapted/split_membership.csv'
        if not path.is_file():
            return ()
        source=build_dataset('CCLE',include_examples=False)
        membership=pd.read_csv(path)
        cells=set(membership.loc[(membership.dataset=='CCLE') & (membership.model_split=='train'),'cell'].str.casefold())
        matches=[v for v in source.response.index if str(v).strip().casefold()==key]
        if not matches: return ()
        return tuple(-float(v) for c,v in source.response.loc[matches[0]].items() if str(c).casefold() in cells and pd.notna(v) and math.isfinite(float(v)))
    return tuple(-float(target) for row,target in zip(source.meta.itertuples(index=False),source.y)
                 if str(row.drug).strip().casefold()==key
                 and (key,str(row.cell).strip().casefold()) in fit_pairs
                 and math.isfinite(float(target)))


def ic50_zscore(target, reference):
    """Standardize log10(IC50); negative is below the drug's GDSC-fit mean."""
    if target is None or pd.isna(target) or not isinstance(reference,dict):
        return None
    mean=reference.get('mean_log10_ic50',math.nan)
    sd=reference.get('sd_log10_ic50',math.nan)
    if not (math.isfinite(mean) and math.isfinite(sd) and sd>0):
        return None
    value=(-float(target)-mean)/sd
    return float(value) if math.isfinite(value) else None


def ic50_zscore_direction(value):
    if value is None or pd.isna(value):
        return 'Unavailable: no matching same-drug fitting reference'
    if value<0:
        return 'Below same-drug training mean; sensitivity direction'
    if value>0:
        return 'Above same-drug training mean; resistance direction'
    return 'At the same-drug training mean'


def ic50_zscore_for_target(target,drug,references):
    return ic50_zscore(target,references.get(str(drug).strip().casefold()))


def ic50_zscore_summary(bundle,drug,predicted_target,observed_target,references=None):
    references=training_log_ic50_references(bundle) if references is None else references
    reference=references.get(str(drug).strip().casefold())
    predicted=ic50_zscore(predicted_target,reference)
    observed=ic50_zscore(observed_target,reference)
    from .readiness import relative_direction_agreement
    return {
        **quartile_summary(predicted_target,observed_target,reference),
        'relative_direction_agreement':relative_direction_agreement(predicted, observed),
        'ic50_zscore_reference_source':None if not reference else reference.get('source','GDSC fitting measurements'),
        'predicted_ic50_zscore':predicted,
        'observed_ic50_zscore':observed,
        'predicted_neglog10_ic50_zscore':None if predicted is None else -predicted,
        'observed_neglog10_ic50_zscore':None if observed is None else -observed,
        'predicted_sensitivity_position':ic50_zscore_direction(predicted),
        'observed_sensitivity_position':ic50_zscore_direction(observed),
        'ic50_zscore_reference_fit_pairs':None if not reference else reference['fit_pairs'],
        'ic50_zscore_reference_mean_log10':None if not reference else reference['mean_log10_ic50'],
        'ic50_zscore_reference_sd_log10':None if not reference else reference['sd_log10_ic50'],
    }


def quartile_summary(predicted,observed,reference):
    """Descriptive training-panel categories, not biological/clinical cutoffs."""
    reference=reference if isinstance(reference,dict) else {}
    low=reference.get('q25_log10_ic50');high=reference.get('q75_log10_ic50')
    valid=(reference.get('fit_pairs',0)>=4 and low is not None and high is not None
           and math.isfinite(low) and math.isfinite(high) and high-low>1e-12)
    mean=reference.get('mean_log10_ic50');sd=reference.get('sd_log10_ic50')
    z_valid=valid and mean is not None and sd is not None and math.isfinite(mean) and math.isfinite(sd) and sd>1e-12
    q25_z=(low-mean)/sd if z_valid else None
    q75_z=(high-mean)/sd if z_valid else None
    def label(target):
        if target is None or not math.isfinite(float(target)):return 'Unmeasured / unavailable'
        if not valid:return 'Unavailable: insufficient or tied fitting-panel quartiles'
        value=ic50_zscore(target,reference) if z_valid else -float(target)
        if value<(q25_z if z_valid else low):return 'Lower quartile · relative sensitivity direction'
        if value>(q75_z if z_valid else high):return 'Upper quartile · relative resistance direction'
        return 'Middle reference range · Q25–Q75'
    return {'predicted_reference_quartile':label(predicted),'observed_reference_quartile':label(observed),
            'reference_q25_log10_ic50':low if valid else None,'reference_q75_log10_ic50':high if valid else None,
            'reference_q25_zscore':q25_z,'reference_q75_zscore':q75_z,
            'reference_q25_ic50_uM_assuming_source_unit':concentration_from_target(-low) if valid and abs(low)<=300 else None,
            'reference_q75_ic50_uM_assuming_source_unit':concentration_from_target(-high) if valid and abs(high)<=300 else None,
            'reference_q25_neglog10_ic50':-high if valid else None,
            'reference_q75_neglog10_ic50':-low if valid else None,
            'quartile_scale_basis':'Classification uses same-drug Z of log10(IC50) when available; otherwise log10(IC50). Negative-log quantiles reverse order. IC50 cutoffs are back-transformed log quantiles, not separately interpolated raw-concentration quantiles.',
            'quartile_interpretation':'Same-drug fitting rows only; log10(IC50) linear quantiles. Descriptive relative groups, not validated sensitive/intermediate/resistant clinical classes. Ties can prevent 25/50/25 proportions.'}


def quartile_threshold_table(summary):
    """Show the same concentration-relative cut points without reversing sensitivity."""
    rows=[]
    for percentile,reverse in [('q25','q75'),('q75','q25')]:
        log_value=summary.get('reference_'+percentile+'_log10_ic50')
        if log_value is None:continue
        concentration_z=summary.get('reference_'+percentile+'_zscore')
        rows.append({'Fitting-panel cut point':percentile.upper()+' of log10(IC50)',
                     'Relative IC50 Z-score':concentration_z,
                     'log10(IC50)':log_value,
                     'Same cut point on model scale':reverse.upper()+' of −log10(IC50)',
                     '−log10(IC50) at the same cut point':summary.get('reference_'+reverse+'_neglog10_ic50'),
                     'Model-target Z-score':None if concentration_z is None else -concentration_z,
                     'IC50 (µM assumed)':summary.get('reference_'+percentile+'_ic50_uM_assuming_source_unit')})
    return pd.DataFrame(rows)


def concentration_comparison(reference, comparison):
    reference,comparison=float(reference),float(comparison)
    if not all(math.isfinite(value) and value>0 for value in (reference,comparison)):
        raise ValueError('IC50 concentrations must be finite and greater than zero.')
    ratio=reference/comparison
    if not math.isfinite(ratio) or ratio<=0:
        raise ValueError('The concentration ratio is outside the finite numeric range.')
    log_ratio=math.log10(reference)-math.log10(comparison)
    return {'reference_ic50_uM':reference,'comparison_ic50_uM':comparison,
            'reference_target':-math.log10(reference),'comparison_target':-math.log10(comparison),
            'reference_divided_by_comparison':ratio,'target_change_comparison_minus_reference':log_ratio,
            'interpretation':'Concentration comparison only; no inference about patient benefit, safety or progress'}


def clinical_availability():
    return pd.DataFrame([
        {'Question':'Patient health or treatment response','Status':'Unavailable','What is needed':'Actual patient clinical records, validated response criteria and clinician assessment; cell-line IC50 is insufficient.'},
        {'Question':'Safe dose and treatment duration','Status':'Not determined from IC50','What is needed':'A patient-specific clinician-approved regimen, exposure/pharmacokinetic evidence and toxicity monitoring.'},
        {'Question':'Toxicity, survival or risk of death','Status':'Not determined from IC50','What is needed':'Clinical safety and outcome evidence; no validated patient-risk model exists in this project.'},
        {'Question':'Treatment cost','Status':'Unavailable','What is needed':'Drug formulation, prescribed quantity and regimen, local prices, currency, care setting and coverage; no price dataset is supplied.'},
        {'Question':'Universal sensitive/resistant cutoff','Status':'Not supplied','What is needed':'A validated drug-, assay- and context-specific threshold. Do not use arbitrary common cutoffs.'},
    ])


def scale_table():
    concentrations=np.array([.001,.01,.1,1,9,16.5,100,1000])
    return pd.DataFrame({'IC50_uM_assuming_source_unit':concentrations,'IC50_nM_assuming_source_unit':concentrations*1000,
                         'negative_log10_IC50_uM':-np.log10(concentrations)})


def interpretation_data(bundle, drug, predicted_target, observed_target):
    matching=bundle.meta['drug'].astype(str).str.casefold().eq(drug.casefold()).to_numpy()
    targets=bundle.y[matching]
    concentrations=np.power(10.0,-targets.astype(float))
    concentrations=concentrations[np.isfinite(concentrations)&(concentrations>0)]
    predicted=concentration_from_target(predicted_target)
    observed=None if observed_target is None or pd.isna(observed_target) else concentration_from_target(observed_target)
    zscore=ic50_zscore_summary(bundle,drug,predicted_target,observed_target)
    rows=[{'Measure':'Predicted IC50 (μM, assuming source unit)','Value':predicted},
          {'Measure':'Observed IC50 (μM, assuming source unit)','Value':observed},
          {'Measure':'Predicted IC50 z-score (same-drug reference)','Value':zscore['predicted_ic50_zscore']},
          {'Measure':'Predicted IC50 interpretation','Value':zscore['predicted_sensitivity_position']},
          {'Measure':'Observed IC50 z-score (same-drug reference)','Value':zscore['observed_ic50_zscore']},
          {'Measure':'Observed IC50 interpretation','Value':zscore['observed_sensitivity_position']},
          {'Measure':'Training reference pairs / log10(IC50) mean / SD','Value':None if zscore['ic50_zscore_reference_fit_pairs'] is None else f"{zscore['ic50_zscore_reference_fit_pairs']} / {zscore['ic50_zscore_reference_mean_log10']:.5g} / {zscore['ic50_zscore_reference_sd_log10']:.5g}"},
          {'Measure':'Usable measured cell-line responses for this drug','Value':len(concentrations)}]
    if len(concentrations):
        for label,value in zip(('Minimum','25th percentile','Median','75th percentile','Maximum'),np.percentile(concentrations,[0,25,50,75,100])):
            rows.append({'Measure':label+' measured IC50 for the same drug (μM)','Value':float(value)})
        rows.append({'Measure':'Percent of same-drug measured IC50 values at or below this prediction (descriptive, not a clinical score)','Value':float(100*np.mean(concentrations<=predicted))})
    tables={'ic50_scale_reference':scale_table(),'ic50_same_drug_context':pd.DataFrame(rows+[{'Measure':'Z-score reference source','Value':zscore.get('ic50_zscore_reference_source')}]),
            'clinical_dose_duration_cost_availability':clinical_availability()}
    tables['ic50_reference_quartile_thresholds']=quartile_threshold_table(zscore)
    tables['ic50_reference_quartile_interpretation']=pd.DataFrame([{
        'Predicted reference band':zscore['predicted_reference_quartile'],
        'Measured reference band':zscore['observed_reference_quartile'],
        'Reference source':zscore['ic50_zscore_reference_source'],
        'Scale convention':zscore['quartile_scale_basis'],
        'Interpretation limits':zscore['quartile_interpretation']}])
    if observed is not None:
        tables['ic50_prediction_observation_comparison']=pd.DataFrame([concentration_comparison(observed,predicted)])
    figures={}
    def save(name,title,draw):
        fig=Figure(figsize=(9,4.5),layout='constrained');ax=fig.subplots();draw(ax);ax.set_title(title,fontsize=11,pad=16)
        stream=BytesIO();fig.savefig(stream,format='png',dpi=125);figures[name]={'title':title,'png':stream.getvalue()}
    with PLOT_LOCK:
        if len(concentrations):
            def distribution(ax):
                ax.hist(np.log10(concentrations),bins=25,color='#80b8c5',edgecolor='white')
                ax.axvline(math.log10(predicted),color='#287f9b',linewidth=2,label='Selected prediction')
                if observed is not None:ax.axvline(math.log10(observed),color='#be6c42',linestyle='--',linewidth=2,label='Selected observation')
                ax.set_xlabel('log10(IC50 in μM) for this drug across usable cell lines');ax.set_ylabel('Measured cell-line pairs');ax.legend(fontsize=9)
            save('ic50_same_drug_distribution','Same-drug assay context · descriptive, not a patient-response scale',distribution)
    return tables,figures


def render_ic50_interpretation(bundle, drug, predicted_target, observed_target):
    import streamlit as st
    tables,figures=interpretation_data(bundle,drug,predicted_target,observed_target)
    from .interactive import ic50_charts, show_gallery
    response=bundle.meta.copy();response['actual_neglog10_ic50']=bundle.y
    with st.expander('📐 Understand the IC50 Scale · Same-Drug Context, Unit Converter & Research Boundaries'):
        st.caption(
            'Quick guide: The model outputs −log₁₀(IC50). Higher −log₁₀(IC50) means lower IC50 (µM), i.e., less drug needed '
            'to inhibit 50% of cell growth in lab assays. Every +1.0 step equals a 10× lower IC50 concentration.'
        )
        show_gallery(ic50_charts(response,drug,predicted_target,observed_target),dark=st.session_state.get('dark_mode',False))
        st.markdown('**1. Quick IC50 Unit Conversion Chart (µM ↔ nM ↔ −log₁₀ IC50)**')
        st.dataframe(tables['ic50_scale_reference'],hide_index=True,width='stretch')
        st.markdown('**2. Same-Drug Lab Distribution Summary**')
        st.dataframe(tables['ic50_same_drug_context'].astype(str),hide_index=True,width='stretch')
        st.markdown('**3. Assay Fold-Change Calculator (Compare Any Two IC50 Values)**')
        left,right=st.columns(2)
        reference=left.number_input('Reference IC50 (μM)',min_value=.000000001,max_value=1000000000.,value=16.5,format='%.6g',key='ic50_reference')
        comparison=right.number_input('Comparison IC50 (μM)',min_value=.000000001,max_value=1000000000.,value=9.,format='%.6g',key='ic50_comparison')
        result=concentration_comparison(reference,comparison)
        st.write(f"Fold difference: **{result['reference_divided_by_comparison']:.3g}×** · Log-scale shift: **{result['target_change_comparison_minus_reference']:+.3f}**.")
        st.markdown('**4. What Cell-Line IC50 Can and Cannot Tell Us (Clinical Boundary)**')
        st.dataframe(tables['clinical_dose_duration_cost_availability'],hide_index=True,width='stretch')
    return tables
