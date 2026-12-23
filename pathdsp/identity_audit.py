"""Audit recorded cross-source cell identities without changing serving models."""
import re
import pandas as pd
import numpy as np


def globally_grouped_splits(bundles, links, seed=42):
    """Assign linked biological cells one role across sources; unknown IDs remain unresolved."""
    from sklearn.model_selection import train_test_split
    groups={}
    for source,bundle in bundles.items():
        for cell in bundle.meta['cell'].astype(str).unique():
            groups[(source,cell)]=('GDSC:'+links[cell] if source=='CCLE' and cell in links
                                   else source+':'+cell)
    identities=sorted(set(groups.values()))
    development,test=train_test_split(identities,test_size=.20,random_state=seed)
    train,valid=train_test_split(development,test_size=.125,random_state=seed+1)
    roles={identity:role for role,values in [('train',train),('valid',valid),('test',test)] for identity in values}
    result={}
    for source,bundle in bundles.items():
        row_roles=np.asarray([roles[groups[(source,str(cell))]] for cell in bundle.meta['cell']])
        result[source]={role:np.flatnonzero(row_roles==role) for role in ('train','valid','test')}
        if any(len(rows)==0 for rows in result[source].values()):
            raise ValueError('A source has an empty role under global grouping; review dataset/seed.')
    return result


def exact_model_links(models):
    """Keep unique exact ACH/SIDM links only; no name/fuzzy identity guesses."""
    links={}
    for ach,sidm in zip(models['ModelID'],models['SangerModelID']):
        ach,sidm=str(ach).strip(),str(sidm).strip()
        if re.fullmatch(r'ACH-\d+',ach) and re.fullmatch(r'SIDM\d+',sidm):
            links.setdefault(ach,set()).add(sidm)
    reverse={}
    for ach,targets in links.items():
        for target in targets:
            reverse.setdefault(target,set()).add(ach)
    return {ach:next(iter(targets)) for ach,targets in links.items()
            if len(targets)==1 and len(reverse[next(iter(targets))])==1}


def audit_membership(membership, links):
    """Flag exact mapped cell overlap with other-source training/selection rows."""
    roles={(str(r.dataset),str(r.cell)):str(r.model_split)
           for r in membership.itertuples(index=False)}
    reverse={sidm:ach for ach,sidm in links.items()}
    records=[]
    for row in membership.itertuples(index=False):
        if row.model_split!='test':
            continue
        other='GDSC' if row.dataset=='CCLE' else 'CCLE'
        counterpart=(links if row.dataset=='CCLE' else reverse).get(row.cell)
        role=roles.get((other,counterpart)) if counterpart else None
        if role in ('train','valid'):
            status='other-source development exposure'
        elif counterpart is None:
            status='unresolved identity'
        elif role is None:
            status='mapped counterpart absent from candidate membership'
        elif role=='test':
            status='mapped counterpart also test'
        else:
            status='unrecognized counterpart role'
        records.append(dict(dataset=row.dataset,cell=row.cell,
                            other_source=other,counterpart=counterpart,
                            counterpart_role=role,identity_audit_status=status))
    return pd.DataFrame(records)
